import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";

import {
  SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
  SelfDecisionRepository,
  selfDecisionMigrations,
  type SelfDecisionAct,
} from "../src/memory/self-decisions/index.js";
import { openDatabase } from "../src/storage/sqlite/index.js";
import { createStreamEntryId, DEFAULT_SESSION_ID } from "../src/util/ids.js";

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

it("keeps recorded acts, recorded empty acts and derived acts when rebuilding decisions", () => {
  const dataDir = mkdtempSync(join(tmpdir(), "borg-backfill-self-decisions-"));
  dirs.push(dataDir);
  const streamDir = join(dataDir, "stream");
  mkdirSync(streamDir);
  const db = openDatabase(join(dataDir, "borg.db"), { migrations: selfDecisionMigrations });
  const repository = new SelfDecisionRepository({ db });
  const triggerName = "scheduled_reflection";
  const triggerType = "trigger";
  const correctedSummary = "Recovered from the stream.";
  const derivation = SELF_DECISION_ACTS_DERIVED_FROM_STREAM;
  const cases: Array<{ acts?: SelfDecisionAct[]; derivation?: typeof derivation }> = [
    { acts: [{ kind: "tool_write", tool_name: "tool.journal.append", record_ids: [42] }] },
    { acts: [] },
    {},
    { acts: [], derivation },
  ];

  try {
    const streamEntries: object[] = [];
    const decisions = cases.map(
      ({ acts: decisionActs, derivation: decisionActsDerivation }, index) => {
        const occurredAt = (index + 1) * 1_000;
        const wakeId = createStreamEntryId();
        const fireEventId = createStreamEntryId();
        repository.record({
          occurredAt,
          sessionId: DEFAULT_SESSION_ID,
          triggerName,
          triggerType,
          sourceEventId: wakeId,
          fireEventId,
          decisionSummary: "Summary from before backfill.",
          decisionActs,
          decisionActsDerivation,
          sourceStreamEntryIds: [wakeId, fireEventId],
        });
        streamEntries.push(
          {
            kind: "internal_event",
            id: wakeId,
            content: {
              kind: "autonomous_wake",
              trigger_type: triggerType,
              source_name: triggerName,
            },
          },
          {
            kind: "internal_event",
            id: fireEventId,
            session_id: DEFAULT_SESSION_ID,
            timestamp: occurredAt,
            content: {
              kind: "autonomous_action",
              trigger: triggerName,
              outcome_summary: correctedSummary,
            },
          },
        );
        return { fireEventId, decisionActs, decisionActsDerivation };
      },
    );
    writeFileSync(
      join(streamDir, `${DEFAULT_SESSION_ID}.jsonl`),
      `${streamEntries.map((entry) => JSON.stringify(entry)).join("\n")}\n`,
    );

    const backfill = spawnSync(
      process.execPath,
      ["--import", "tsx", "scripts/backfill-self-decisions.ts", dataDir],
      {
        encoding: "utf8",
        timeout: 10_000,
      },
    );

    expect(backfill.status, backfill.stderr).toBe(0);
    for (const { fireEventId, decisionActs, decisionActsDerivation } of decisions) {
      expect(repository.getByFireEvent(fireEventId)).toMatchObject({
        decision_summary: correctedSummary,
        decision_acts: decisionActs ?? null,
        decision_acts_derivation: decisionActsDerivation ?? null,
      });
    }
  } finally {
    db.close();
  }
});
