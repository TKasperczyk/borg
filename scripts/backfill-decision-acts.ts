/*
 * One-off backfill of decision_acts on autonomous decision rows written before
 * the wake recorded them (decision_acts_json NULL). STRUCTURAL derive (no LLM):
 *   - a row's two stream anchors (autonomous_wake, autonomous_action) enclose
 *     the wake's turn; its tool_call entries are paired with their tool_result
 *     entries by call_id, in call order
 *   - the acts come from deriveDecisionActs, the rule the scheduler applies to
 *     a live turn, over today's tool registry
 *   - each filled row is marked derived_later_from_stream; rows that already
 *     hold acts, an empty list included, are left alone, so a rerun fills none
 * Rows whose span cannot be read are reported and stay unrecorded. Everything
 * is written in one transaction. The database is opened with Borg's migrations,
 * so the decision_acts_derivation column is added if it is missing.
 *
 * Usage: node --import tsx scripts/backfill-decision-acts.ts <data-dir>
 */
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

import { deriveDecisionActs } from "../src/autonomy/scheduler.js";
import { createMigrations } from "../src/borg/storage-setup.js";
import { buildToolDispatcher, type BuildToolDispatcherOptions } from "../src/borg/tools-setup.js";
import {
  SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
  SelfDecisionRepository,
  type SelfDecisionAct,
} from "../src/memory/self-decisions/index.js";
import { openDatabase, type SqliteDatabase } from "../src/storage/sqlite/index.js";
import { createOutboundPostTool, type ToolDispatcher } from "../src/tools/index.js";
import type { StreamEntryId } from "../src/util/ids.js";

type StreamEntry = {
  kind?: string;
  id?: string;
  turn_id?: string;
  timestamp?: number;
  content?: Record<string, unknown>;
};
type ToolCall = { name: string; ok: boolean; output?: unknown };
type SessionStream = { lines: string[]; indexById: Map<string, number> };
type UnrecordedRow = {
  fire_event_id: string;
  session_id: string;
  occurred_at: number;
  source_stream_entry_ids: string;
};

export type DecisionActsBackfillReport = {
  unrecordedBefore: number;
  alreadyHoldingActs: number;
  filled: number;
  okWriteCallsPerRow: Record<string, number>;
  rowsWithoutActs: number;
  failedWriteCalls: number;
  outboundActs: Record<string, number>;
  idsUnrecovered: number;
  firstRowWithOkWriteCall: string | null;
  toolsNotInRegistry: Record<string, number>;
  spanEntries: { median: number; max: number };
  notDerived: Record<string, string[]>;
};

/** Today's tool registry, composed as Borg composes it; definitions only, never invoked. */
function currentToolRegistry(db: SqliteDatabase): Pick<ToolDispatcher, "getDefinition"> {
  const dispatcher = buildToolDispatcher({
    db,
    recordCorrections: {},
  } as unknown as BuildToolDispatcherOptions);
  dispatcher.register(createOutboundPostTool({} as never));
  return dispatcher;
}

function readSessionStream(dataDir: string, sessionId: string): SessionStream {
  const lines = readFileSync(join(dataDir, "stream", `${sessionId}.jsonl`), "utf8").split("\n");
  const indexById = new Map<string, number>();
  for (const [index, line] of lines.entries()) {
    if (line.trim().length === 0) continue;
    try {
      const id = (JSON.parse(line) as StreamEntry).id;
      if (typeof id === "string") indexById.set(id, index);
    } catch {
      // A torn line names no entry.
    }
  }
  return { lines, indexById };
}

function parseLines(lines: readonly string[]): StreamEntry[] {
  return lines.flatMap((line) => {
    if (line.trim().length === 0) return [];
    try {
      return [JSON.parse(line) as StreamEntry];
    } catch {
      return [];
    }
  });
}

/** The wake's tool calls with their results, or why they cannot be read from the span. */
function spanToolCalls(
  stream: SessionStream,
  anchors: readonly string[],
): { calls: ToolCall[]; entryCount: number } | { reason: string } {
  if (anchors.length !== 2) return { reason: "anchor_count" };
  const [start, end] = anchors.map((id) => stream.indexById.get(id));
  if (start === undefined || end === undefined) return { reason: "anchor_missing" };
  if (start >= end) return { reason: "anchor_order" };
  const entries = parseLines(stream.lines.slice(start + 1, end));
  const turnIds = new Set(entries.flatMap((entry) => entry.turn_id ?? []));
  if (turnIds.size > 1) return { reason: "several_turns" };

  const results = new Map<unknown, Record<string, unknown>>();
  for (const entry of entries) {
    if (entry.kind === "tool_result" && entry.content !== undefined) {
      results.set(entry.content.call_id, entry.content);
    }
  }
  const calls: ToolCall[] = [];
  for (const entry of entries) {
    if (entry.kind !== "tool_call" || entry.content === undefined) continue;
    const result = results.get(entry.content.call_id);
    if (result === undefined || typeof entry.content.tool_name !== "string") {
      return { reason: "call_without_result" };
    }
    calls.push({ name: entry.content.tool_name, ok: result.ok === true, output: result.output });
  }
  return { calls, entryCount: entries.length };
}

function increment(counts: Record<string, number>, key: string): void {
  counts[key] = (counts[key] ?? 0) + 1;
}

function outboundActKey(act: SelfDecisionAct): string | null {
  switch (act.kind) {
    case "tool_write":
      return null;
    case "outbound_post":
      return "delivered";
    case "outbound_attempt":
      return act.state_source === undefined
        ? act.delivery_state
        : `${act.delivery_state} from ${act.state_source}`;
  }
}

export function backfillDecisionActs(input: {
  db: SqliteDatabase;
  dataDir: string;
  now?: number;
}): DecisionActsBackfillReport {
  const repository = new SelfDecisionRepository({ db: input.db });
  const tools = currentToolRegistry(input.db);
  const streams = new Map<string, SessionStream>();
  const spanSizes: number[] = [];
  const report: DecisionActsBackfillReport = {
    unrecordedBefore: 0,
    alreadyHoldingActs: 0,
    filled: 0,
    okWriteCallsPerRow: {},
    rowsWithoutActs: 0,
    failedWriteCalls: 0,
    outboundActs: {},
    idsUnrecovered: 0,
    firstRowWithOkWriteCall: null,
    toolsNotInRegistry: {},
    spanEntries: { median: 0, max: 0 },
    notDerived: {},
  };

  input.db
    .transaction(() => {
      const rows = input.db
        .prepare(
          `SELECT fire_event_id, session_id, occurred_at, source_stream_entry_ids
         FROM self_decision_events
         WHERE decision_acts_json IS NULL
         ORDER BY occurred_at ASC, id ASC`,
        )
        .all() as UnrecordedRow[];
      report.unrecordedBefore = rows.length;
      report.alreadyHoldingActs = Number(
        (
          input.db
            .prepare(
              `SELECT COUNT(*) AS n FROM self_decision_events WHERE decision_acts_json IS NOT NULL`,
            )
            .get() as { n: number }
        ).n,
      );

      for (const row of rows) {
        let stream = streams.get(row.session_id);
        if (stream === undefined) {
          stream = readSessionStream(input.dataDir, row.session_id);
          streams.set(row.session_id, stream);
        }
        const span = spanToolCalls(stream, JSON.parse(row.source_stream_entry_ids) as string[]);
        if ("reason" in span) {
          (report.notDerived[span.reason] ??= []).push(row.fire_event_id);
          continue;
        }
        spanSizes.push(span.entryCount);
        let okWriteCalls = 0;
        for (const call of span.calls) {
          const tool = tools.getDefinition(call.name);
          if (tool === null) increment(report.toolsNotInRegistry, call.name);
          else if (tool.writeScope === "write" && call.ok) okWriteCalls += 1;
          else if (tool.writeScope === "write") report.failedWriteCalls += 1;
        }

        const { decisionActs } = deriveDecisionActs(span.calls, tools);
        if (
          !repository.fillUnrecordedDecisionActs({
            fireEventId: row.fire_event_id as StreamEntryId,
            decisionActs,
            derivation: SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
            now: input.now,
          })
        ) {
          (report.notDerived.row_changed ??= []).push(row.fire_event_id);
          continue;
        }
        report.filled += 1;
        if (decisionActs.length === 0) report.rowsWithoutActs += 1;
        increment(report.okWriteCallsPerRow, okWriteCalls > 3 ? ">3" : String(okWriteCalls));
        if (okWriteCalls > 0) {
          report.firstRowWithOkWriteCall ??= new Date(row.occurred_at).toISOString();
        }
        for (const act of decisionActs) {
          if (act.kind === "tool_write" && act.ids_unrecovered === true) report.idsUnrecovered += 1;
          const key = outboundActKey(act);
          if (key !== null) increment(report.outboundActs, key);
        }
      }
    })
    .immediate();

  spanSizes.sort((left, right) => left - right);
  report.spanEntries = {
    median: spanSizes[Math.floor(spanSizes.length / 2)] ?? 0,
    max: spanSizes.at(-1) ?? 0,
  };
  return report;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const dataArg = process.argv[2]?.trim();
  if (dataArg === undefined || dataArg.length === 0) {
    process.stderr.write("usage: node --import tsx scripts/backfill-decision-acts.ts <data-dir>\n");
    process.exit(1);
  }
  const dataDir = resolve(dataArg);
  const db = openDatabase(join(dataDir, "borg.db"), { migrations: createMigrations() });
  try {
    process.stdout.write(`${JSON.stringify(backfillDecisionActs({ db, dataDir }), null, 2)}\n`);
  } finally {
    db.close();
  }
}
