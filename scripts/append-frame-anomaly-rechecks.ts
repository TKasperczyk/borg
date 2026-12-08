/** Run against a stopped, migrated bank. JSONL annotations are the recovery journal. */
import { readFileSync } from "node:fs";
import { z } from "zod";
import { EntityRepository } from "../src/memory/commitments/repository.js";
import { memoryDisclosureLabelFromMetadata } from "../src/memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../src/memory/common/disclosure-serializers.js";
import { SourceStreamAudienceDisclosureResolver } from "../src/memory/common/source-stream-audience-disclosure.js";
import { SessionsRepository } from "../src/sessions/repository.js";
import {
  StreamEntryIndexRepository,
  StreamWriter,
  getSessionStreamPath,
} from "../src/stream/index.js";
import {
  FRAME_ANOMALY_ANNOTATION_EVENT,
  frameAnomalyAnnotationEventSchema,
  readFrameAnomalyAnnotations,
} from "../src/stream/frame-anomaly.js";
import type { SessionId } from "../src/util/ids.js";
import { openDataRepairDatabase, refuse, repairArgs, runRepairCli } from "./audited-data-repair.js";

const recheckRowsSchema = z.array(
  frameAnomalyAnnotationEventSchema
    .pick({
      source_stream_entry_id: true,
      kind: true,
      confidence: true,
      rationale: true,
      classifier_model: true,
      recheck_note: true,
    })
    .required(),
);

export async function appendFrameAnomalyRechecks(options: {
  dataDir: string;
  inputPath: string;
  apply?: boolean;
  liveStoreConfirmed?: string;
}) {
  const rows = recheckRowsSchema.parse(JSON.parse(readFileSync(options.inputPath, "utf8")));
  const { dataDir } = options;
  const db = openDataRepairDatabase(dataDir, options.apply !== true, options.liveStoreConfirmed);
  try {
    const index = new StreamEntryIndexRepository({ db, dataDir });
    const sessions = new SessionsRepository({ db });
    const disclosure = new SourceStreamAudienceDisclosureResolver({
      dataDir,
      entryIndex: index,
      sessionsRepository: sessions,
      entityRepository: new EntityRepository({ db }),
    });
    const sources = disclosure.readStreamEntries(rows.map((row) => row.source_stream_entry_id));
    const projections = new Map<SessionId, ReturnType<typeof readFrameAnomalyAnnotations>>();
    const pending = new Map<SessionId, z.infer<typeof frameAnomalyAnnotationEventSchema>[]>();
    const planned = new Set<string>();

    // Validate every source before writing any rows. Also check JSONL for an
    // append that committed before its annotation reached the index.
    const result = rows.map((row) => {
      const source = sources.get(row.source_stream_entry_id)?.entry;
      if (source === undefined)
        refuse(`Unknown source stream entry: ${row.source_stream_entry_id}`);
      const sessionId = source.session_id;
      const session = sessions.get(sessionId);
      if (session === null) refuse(`Unknown source session: ${sessionId}`);

      let projection = projections.get(sessionId);
      if (projection === undefined) {
        projection = readFrameAnomalyAnnotations(getSessionStreamPath(dataDir, sessionId));
        projections.set(sessionId, projection);
      }
      const annotations = [...(source.frame_anomalies ?? []), ...(projection.get(source.id) ?? [])];
      const key = JSON.stringify([source.id, row.recheck_note]);
      const report = { source_stream_entry_id: source.id, kind: row.kind };
      if (
        planned.has(key) ||
        annotations.some(
          (annotation) =>
            annotation.source_stream_entry_id === source.id &&
            annotation.recheck_note === row.recheck_note,
        )
      ) {
        return { ...report, status: "skip" as const };
      }

      const label =
        memoryDisclosureLabelFromMetadata(source.metadata?.disclosure_label) ??
        disclosure.resolveStreamEntryLabel(source);
      const disclosureFields = memoryDisclosurePayloadFields(label);
      const events = pending.get(sessionId) ?? [];
      events.push(
        frameAnomalyAnnotationEventSchema.parse({
          ...row,
          event: FRAME_ANOMALY_ANNOTATION_EVENT,
          version: 1,
          source_session_id: sessionId,
          source_type: session.source_type,
          source_stream_entry_ids: [source.id],
          classifier_turn_id: null,
          classifier_source_event_id: null,
          restores_quarantine_marker_ids: [],
          audience: source.audience ?? null,
          sender_entity_id: source.sender_entity_id,
          source_disclosure_label: disclosureFields.disclosure_label,
          ...disclosureFields,
        }),
      );
      pending.set(sessionId, events);
      planned.add(key);
      return { ...report, status: "append" as const };
    });

    if (options.apply === true) {
      for (const [sessionId, events] of pending) {
        const writer = new StreamWriter({
          dataDir,
          sessionId,
          entryIndex: index,
          // A full replay can apply unrelated historical status markers.
          repairSession: async () =>
            refuse("Recover the stream index before applying more re-checks"),
        });
        try {
          await writer.appendMany(events.map((content) => ({ kind: "internal_event", content })));
        } finally {
          writer.close();
        }
      }
    }
    return result;
  } finally {
    db.close();
  }
}

runRepairCli(import.meta.url, async () => {
  const args = repairArgs(process.argv.slice(2), { input: { type: "string" } });
  const inputPath = args.values.input;
  if (typeof inputPath !== "string") refuse("--input is required");
  const rows = await appendFrameAnomalyRechecks({ ...args, inputPath });
  console.table(rows);
  console.log(
    args.apply
      ? "Applied frame re-check annotations."
      : "Dry run. Pass --apply to append frame re-check annotations.",
  );
});
