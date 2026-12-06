import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";

import { createMigrations } from "../src/borg/storage-setup.js";
import {
  OUTBOUND_POST_DELIVERY_UNKNOWN,
  OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
  SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
  SelfDecisionRepository,
  type SelfDecisionAct,
} from "../src/memory/self-decisions/index.js";
import { openDatabase } from "../src/storage/sqlite/index.js";
import { OUTBOUND_POST_TOOL_NAME } from "../src/tools/index.js";
import { createStreamEntryId, DEFAULT_SESSION_ID } from "../src/util/ids.js";
import { backfillDecisionActs } from "./backfill-decision-acts.js";

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

type SpanCall = { tool: string; ok: boolean; output?: unknown };

it("derives unrecorded acts from each wake's stream span with the live rule, once", () => {
  const dataDir = mkdtempSync(join(tmpdir(), "borg-backfill-decision-acts-"));
  dirs.push(dataDir);
  mkdirSync(join(dataDir, "stream"));
  const db = openDatabase(join(dataDir, "borg.db"), { migrations: createMigrations() });
  const repository = new SelfDecisionRepository({ db });
  const journalId = "jrn_aaaaaaaaaaaaaaaa";
  const recordedLive: SelfDecisionAct[] = [
    { kind: "tool_write", tool_name: "tool.journal.append", record_ids: ["jrn_live"] },
  ];
  const stream: object[] = [];
  const wake = (input: {
    calls: SpanCall[];
    decisionActs?: SelfDecisionAct[];
    wakeInStream?: boolean;
  }) => {
    const wakeId = createStreamEntryId();
    const fireEventId = createStreamEntryId();
    const turnId = `turn-${stream.length}`;
    if (input.wakeInStream !== false) {
      stream.push({ kind: "internal_event", id: wakeId, content: { kind: "autonomous_wake" } });
    }
    for (const call of input.calls) {
      const callId = createStreamEntryId();
      stream.push(
        {
          kind: "tool_call",
          id: createStreamEntryId(),
          turn_id: turnId,
          content: { call_id: callId, tool_name: call.tool, input: {} },
        },
        {
          kind: "tool_result",
          id: createStreamEntryId(),
          turn_id: turnId,
          content: { call_id: callId, ok: call.ok, output: call.output },
        },
      );
    }
    stream.push({
      kind: "internal_event",
      id: fireEventId,
      content: { kind: "autonomous_action" },
    });
    repository.record({
      occurredAt: stream.length,
      sessionId: DEFAULT_SESSION_ID,
      triggerName: "scheduled_reflection",
      triggerType: "trigger",
      sourceEventId: wakeId,
      fireEventId,
      decisionSummary: "Stayed silent.",
      decisionActs: input.decisionActs,
      sourceStreamEntryIds: [wakeId, fireEventId],
    });
    return fireEventId;
  };

  try {
    const acted = wake({
      calls: [
        { tool: "tool.journal.append", ok: true, output: { journalEntry: { id: journalId } } },
        { tool: "tool.goals.retire", ok: false },
        { tool: "tool.openQuestions.create", ok: true, output: { status: "older_shape" } },
        { tool: "tool.episodic.search", ok: true, output: { episodes: [] } },
        { tool: "tool.retired.read", ok: true, output: {} },
        { tool: OUTBOUND_POST_TOOL_NAME, ok: true, output: { outbound: { emitted: true } } },
        {
          tool: OUTBOUND_POST_TOOL_NAME,
          ok: true,
          output: { outbound: { emitted: true, delivery: { status: "transport_failed" } } },
        },
      ],
    });
    const quiet = wake({ calls: [] });
    const liveEmpty = wake({ calls: [], decisionActs: [] });
    const liveActs = wake({ calls: [], decisionActs: recordedLive });
    const unreadable = wake({ calls: [], wakeInStream: false });
    writeFileSync(
      join(dataDir, "stream", `${DEFAULT_SESSION_ID}.jsonl`),
      `${stream.map((entry) => JSON.stringify(entry)).join("\n")}\n`,
    );

    expect(backfillDecisionActs({ db, dataDir })).toMatchObject({
      unrecordedBefore: 3,
      alreadyHoldingActs: 2,
      filled: 2,
      okWriteCallsPerRow: { "0": 1, ">3": 1 },
      rowsWithoutActs: 1,
      failedWriteCalls: 1,
      outboundActs: {
        [OUTBOUND_POST_DELIVERY_UNKNOWN]: 1,
        [`transport_failed from ${OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD}`]: 1,
      },
      idsUnrecovered: 1,
      toolsNotInRegistry: { "tool.retired.read": 1 },
      notDerived: { anchor_missing: [unreadable] },
    });
    expect(
      [acted, quiet, liveEmpty, liveActs, unreadable].map((fireEventId) => {
        const row = repository.getByFireEvent(fireEventId)!;
        return [row.decision_acts, row.decision_acts_derivation];
      }),
    ).toEqual([
      [
        [
          {
            kind: "outbound_attempt",
            delivery_state: OUTBOUND_POST_DELIVERY_UNKNOWN,
            record_ids: [],
          },
          {
            kind: "outbound_attempt",
            delivery_state: "transport_failed",
            state_source: OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
            record_ids: [],
          },
          { kind: "tool_write", tool_name: "tool.journal.append", record_ids: [journalId] },
          {
            kind: "tool_write",
            tool_name: "tool.openQuestions.create",
            record_ids: [],
            ids_unrecovered: true,
          },
        ],
        SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
      ],
      [[], SELF_DECISION_ACTS_DERIVED_FROM_STREAM],
      [[], null],
      [recordedLive, null],
      [null, null],
    ]);
    expect(backfillDecisionActs({ db, dataDir })).toMatchObject({
      unrecordedBefore: 1,
      filled: 0,
    });
  } finally {
    db.close();
  }
});
