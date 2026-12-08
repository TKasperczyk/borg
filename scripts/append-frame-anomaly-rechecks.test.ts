import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { EntityRepository } from "../src/memory/commitments/repository.js";
import { SessionsRepository } from "../src/sessions/repository.js";
import {
  StreamEntryIndexRepository,
  StreamReader,
  StreamWriter,
  filterActiveStreamEntries,
  getSessionStreamPath,
} from "../src/stream/index.js";
import { createSessionId, createStreamEntryId, type StreamEntryId } from "../src/util/ids.js";
import { appendFrameAnomalyRechecks } from "./append-frame-anomaly-rechecks.js";
import { repairBackupFixture, repairFixture } from "./audited-data-repair-test-support.js";
import { restorePeerFrameAnomalies } from "./restore-peer-frame-anomalies.js";

const RECHECK_NOTE = "2026-01-02: checked with the actual sender, two runs agreed.";
const SOURCE_TYPE = "kira";
const AUDIENCE_LABEL = "Fixture audience";

const cleanup: (() => void)[] = [];
afterEach(() => {
  while (cleanup.length) cleanup.pop()!();
});

function makeFixture(liveShape = false) {
  const fixture = repairFixture(liveShape);
  const { db, dataDir } = fixture;
  const entities = new EntityRepository({ db });
  const audienceId = entities.resolve(AUDIENCE_LABEL);
  const senderId = entities.resolve("Fixture sender");
  const sessionId = createSessionId();
  new SessionsRepository({ db }).ensure({
    session_id: sessionId,
    source_type: SOURCE_TYPE,
    label: "Fixture session",
    audience_entity_id: audienceId,
    audience_label: AUDIENCE_LABEL,
    conversation_kind: "demo",
  });
  const index = new StreamEntryIndexRepository({ db, dataDir });
  const writer = new StreamWriter({ dataDir, sessionId, entryIndex: index });
  cleanup.push(() => {
    writer.close();
    fixture.cleanup();
  });
  return {
    ...fixture,
    sessionId,
    senderId,
    index,
    writer,
    inputPath: join(dataDir, "input.json"),
    streamPath: getSessionStreamPath(dataDir, sessionId),
  };
}

function recheckRow(id: StreamEntryId) {
  return {
    source_stream_entry_id: id,
    kind: "normal",
    confidence: 0.9,
    rationale: "Synthetic classifier rationale.",
    classifier_model: "test-model",
    recheck_note: RECHECK_NOTE,
  };
}

describe("appendFrameAnomalyRechecks", () => {
  it("keeps old and new labels together and leaves active and inactive sources as they were", async () => {
    const f = makeFixture();
    const options = { dataDir: f.dataDir, inputPath: f.inputPath };
    const restored = await f.writer.append({
      kind: "user_msg",
      content: "Example message.",
      audience: AUDIENCE_LABEL,
      sender_entity_id: f.senderId,
    });
    await f.writer.append({
      kind: "internal_event",
      content: {
        event: "quarantined_user_entry",
        source_stream_entry_id: restored.id,
        kind: "frame_assignment_claim",
        confidence: 0.8,
        rationale: "Synthetic original rationale.",
      },
    });
    await restorePeerFrameAnomalies({ dataDir: f.dataDir, apply: true });
    const inactive = await f.writer.append({
      kind: "user_msg",
      content: "Example aborted message.",
      turn_status: "aborted",
    });
    const oldAnnotation = f.index.frameAnomalyAnnotations(restored.id)[0]!;
    const restoredRow = recheckRow(restored.id);
    writeFileSync(f.inputPath, JSON.stringify([restoredRow, recheckRow(inactive.id), restoredRow]));

    const before = readFileSync(f.streamPath, "utf8");
    const plan = await appendFrameAnomalyRechecks(options);
    expect(plan.map((row) => row.status)).toEqual(["append", "append", "skip"]);
    expect(readFileSync(f.streamPath, "utf8")).toBe(before);
    expect(f.index.frameAnomalyAnnotations(restored.id)).toEqual([oldAnnotation]);

    expect(await appendFrameAnomalyRechecks({ ...options, apply: true })).toEqual(plan);
    const annotations = f.index.frameAnomalyAnnotations(restored.id);
    const recheck = expect.objectContaining({
      ...restoredRow,
      label: `frame check re-run: normal (0.9); ${RECHECK_NOTE}`,
      source_type: SOURCE_TYPE,
      source_session_id: f.sessionId,
      audience: AUDIENCE_LABEL,
      sender_entity_id: f.senderId,
      disclosure_label: oldAnnotation.disclosure_label,
      source_disclosure_label: oldAnnotation.source_disclosure_label,
      restores_quarantine_marker_ids: [],
    });
    expect(oldAnnotation.label).toBe("frame anomaly suspected: frame_assignment_claim (0.8)");
    expect(annotations).toEqual([oldAnnotation, recheck]);
    expect(f.index.lookup(restored.id)?.active).toBe(true);
    expect(f.index.lookup(inactive.id)?.active).toBe(false);
    expect(f.index.frameAnomalyAnnotations(inactive.id)).toHaveLength(1);

    const after = readFileSync(f.streamPath, "utf8");
    // A committed event still de-duplicates while its projection is awaiting replay.
    f.db
      .prepare("DELETE FROM stream_frame_anomaly_annotations WHERE annotation_entry_id = ?")
      .run(annotations[1]!.annotation_entry_id);
    const rerun = await appendFrameAnomalyRechecks({ ...options, apply: true });
    expect(rerun.every((row) => row.status === "skip")).toBe(true);
    expect(readFileSync(f.streamPath, "utf8")).toBe(after);
    const transcript = filterActiveStreamEntries(
      new StreamReader({ dataDir: f.dataDir, sessionId: f.sessionId }).tail(10),
    );
    expect(transcript.find((entry) => entry.id === restored.id)?.frame_anomalies).toEqual(
      annotations,
    );
    expect(transcript.some((entry) => entry.id === inactive.id)).toBe(false);
    await f.index.backfillSession(f.sessionId);
    expect(f.index.frameAnomalyAnnotations(restored.id)).toEqual(annotations);
    expect(f.index.lookup(inactive.id)?.active).toBe(false);
  });

  it("checks the backup and refuses an unresolved source before appending any row", async () => {
    const f = makeFixture(true);
    const source = await f.writer.append({ kind: "user_msg", content: "Example input." });
    writeFileSync(
      f.inputPath,
      JSON.stringify([recheckRow(source.id), recheckRow(createStreamEntryId())]),
    );
    const options = { dataDir: f.dataDir, inputPath: f.inputPath, apply: true };
    await expect(appendFrameAnomalyRechecks(options)).rejects.toThrow(
      "live demo store is forbidden",
    );
    await expect(
      appendFrameAnomalyRechecks({ ...options, liveStoreConfirmed: f.dataDir }),
    ).rejects.toThrow("backup must differ from the target database");

    const backup = repairBackupFixture(f.dataDir);
    cleanup.push(backup.cleanup);
    const before = readFileSync(f.streamPath, "utf8");
    await expect(
      appendFrameAnomalyRechecks({ ...options, liveStoreConfirmed: backup.path }),
    ).rejects.toThrow("Unknown source stream entry");
    expect(readFileSync(f.streamPath, "utf8")).toBe(before);
    expect(f.index.frameAnomalyAnnotations(source.id)).toEqual([]);
  });
});
