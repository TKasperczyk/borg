import { closeSync, fsyncSync, mkdirSync, openSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { performance } from "node:perf_hooks";

import { SystemClock, type Clock } from "../util/clock.js";
import { serializeJsonValue, type JsonValue } from "../util/json-value.js";
import type { SessionId } from "../util/ids.js";

export type TurnTraceEventName =
  | "process.memory.sample"
  | "memory.annotations.skipped"
  | "memory.annotations.body_lookup_failed"
  | "memory.annotations.write_failed"
  | "memory.annotations.rejected"
  | "autonomy.tick"
  | "autonomy.tick_error"
  | "autonomy.preparation.completed"
  | "task_event.terminal_committed"
  | "task_event.delivery_created"
  | "attachment.write"
  | "attachment.quarantined"
  | "attachment.fetch_for_ledger"
  | "attachment.rejected"
  | "attachment.blob_corrupted"
  | "turn.token"
  | "turn.token.flush"
  | "turn.terminal"
  | "turn_phase.started"
  | "turn_phase.completed"
  | "turn_phase.failed"
  | "perception.start"
  | "perception.complete"
  | "perception.degraded"
  | "perception.cached_hit"
  | "perception.embedded"
  | "image_perception.deactivated"
  | "image_perception.reactivated"
  | "perception.started"
  | "perception.completed"
  | "perception.classifier.degraded"
  | "working_memory.degraded"
  | "working_memory.pending_action_resolved"
  | "recency.completed"
  | "participant_scan.skipped"
  | "retrieval.degraded"
  | "recall_expansion.completed"
  | "retrieval.started"
  | "retrieval.raw_query"
  | "retrieval.completed"
  | "retrieval.intent_candidates"
  | "retrieval.lane_settled"
  | "observed_event_recall.degraded"
  | "observed_event_embedding_backfill.started"
  | "observed_event_embedding_backfill.completed"
  | "observed_event_embedding_backfill.failed"
  | "creator_directive_rendered"
  | "evidence_ledger.reverse_scan"
  | "evidence_ledger.image_attach"
  | "evidence_ledger.completed"
  | "evidence_ledger.built"
  | "evidence_ledger.compaction.completed"
  | "session_reentry.continuity.evaluated"
  | "session_reentry.continuity.rendered"
  | "shared_state.compile.skipped"
  | "shared_state.compile.transitioned"
  | "shared_state.compile.completed"
  | "shared_state.compile.degraded"
  | "shared_state.compile.add_rejected_cap_exceeded"
  | "shared_state.compile.add_rejected_near_duplicate_state_key"
  | "shared_state.compile.add_rejected_missing_new_key_reason"
  | "shared_state.compile.claim_ungrounded"
  | "shared_state.compile.empty_update_dropped"
  | "shared_state.compile.repair_attempted"
  | "shared_state.compile.repair_succeeded"
  | "shared_state.compile.repair_failed"
  | "shared_state.lifecycle.demoted"
  | "shared_state.lifecycle.reactivated"
  | "shared_state.lifecycle.degraded"
  | "shared_state.reconcile.completed"
  | "shared_state.reconcile.skipped"
  | "shared_state.semantic_revision.degraded"
  | "semantic_revision.completed"
  | "semantic_revision.cache.completed"
  | "semantic_revision.degraded"
  | "deliberation.planner_ledger.completed"
  | "deliberation.finalizer_context.completed"
  | "deliberation.contradiction_routing.completed"
  | "deliberation.contradiction_routing.transitioned"
  | "deliberation.path.completed"
  | "deliberation.path.transitioned"
  | "llm_call.started"
  | "llm_call.retried"
  | "llm_call.tool_choice_translated"
  | "llm_call.completed"
  | "llm_call.schema_repair.attempted"
  | "llm_call.schema_repair.succeeded"
  | "llm_call.schema_repair.failed"
  | "provider_call.failed"
  | "deliberation.plan.completed"
  | "deliberation.planner.degraded"
  | "deliberation.planner_context_capture.captured"
  | "deliberation.planner_context_capture.skipped"
  | "deliberation.planner_context_capture.failed"
  | "deliberation.finalizer_context_capture.captured"
  | "deliberation.finalizer_context_capture.skipped"
  | "deliberation.finalizer_context_capture.failed"
  | "finalizer.completed"
  | "deliberation.plan_persistence.completed"
  | "deliberation.plan_persistence.skipped"
  | "post_generation.rejected"
  | "discourse_state.transitioned"
  | "discourse_state.rejected"
  | "citation_resolution.degraded"
  | "citation.image_filtered"
  | "shared_state.attachment_rejected"
  | "tool_call.started"
  | "tool_call.completed"
  | "tool_call.budget"
  | "extraction.commitments.degraded"
  | "extraction.commitments.rejected"
  | "extraction.commitments.transitioned"
  | "commitment_classification.downgraded"
  | "corrective_preference.candidate_rejected_ungrounded"
  | "corrective_preference.cross_audience_scope"
  | "corrective_preference.cross_audience_creator_deferred"
  | "corrective_preference.ingestion.completed"
  | "corrective_preference.ingestion.retry_scheduled"
  | "corrective_preference.ingestion.dead_lettered"
  | "creator_directive_candidate_extracted"
  | "creator_directive_policy_normalized"
  | "creator_directive_persisted"
  | "creator_directive_candidate_rejected"
  | "extraction.actions.rejected"
  | "action_persistence.dedup.skipped"
  | "action_persistence.dedup.degraded"
  | "action_state.transitioned"
  | "action_state.completion_hook_failed"
  | "action_state.continuation_rejected"
  | "action_state.borg_self_performance.completed"
  | "action_state.archived"
  | "action_session_scope.expired"
  | "action_session_scope.rolled_over"
  | "action_archive.completed"
  | "action_archive_scan.completed"
  | "action_inactivity_scan.completed"
  | "extraction.actions.completed"
  | "extraction.actions.selection_rejected"
  | "extraction.actions.selection_summary"
  | "extraction.actions.candidate_search_failed"
  | "extraction.actions.degraded"
  | "action_duplicate_pressure.completed"
  | "shared_state.canonicalization.completed"
  | "extraction.goals.degraded"
  | "extraction.goals.completed"
  | "extraction.goals.rejected"
  | "extraction.goals.transitioned"
  | "extraction.goals.skipped"
  | "extraction.goals.dedup.degraded"
  | "frame_anomaly.degraded"
  | "frame_anomaly.degraded_fail_open"
  | "frame_anomaly.completed"
  | "frame_anomaly.disposition"
  | "frame_anomaly.transitioned"
  | "closure_loop.degraded"
  | "closure_loop.transitioned"
  | "open_question_resolution.degraded"
  | "open_question_resolution.started"
  | "open_question_resolution.transitioned"
  | "open_question_resolution.rejected"
  | "goal_retirement.degraded"
  | "goal_retirement.started"
  | "goal_retirement.transitioned"
  | "open_question_rumination.connected_ids_dropped"
  | "reflector.intent_update.rejected"
  | "reflector.intent_update.completed"
  | "offline_process.started"
  | "offline_process.completed"
  | "review_resolver.started"
  | "review_resolver.decision.completed"
  | "review_resolver.completed"
  | "review_resolver.degraded"
  | "reflector.candidate.completed"
  | "overseer.flag.rejected"
  | "review_queue.completed"
  | "semantic_extractor.started"
  | "semantic_extractor.degraded"
  | "semantic_extractor.target_redirected"
  | "semantic_extractor.identity_description_preserved"
  | "semantic_insert.skipped"
  | "episodic_extractor.skipped"
  | "semantic_node.status.transitioned"
  | "sidecar.append_projection.degraded"
  | "sidecar.append_turn.completed"
  | "maintenance_snapshot.completed"
  | "storage.optimize.completed"
  | "commitment_guard.shadow_observation"
  | "commitment_guard.advisory_violation_observed"
  | "commitment_guard.enforce_suppression"
  | "commitment_guard.enforce_rewrite"
  | "commitment_guard.regeneration_requested"
  | "commitment_guard.regeneration_succeeded"
  | "commitment_guard.regeneration_failed"
  | "commitment_check.completed"
  | "closure_response_guard.completed"
  | "sidecar.guard_reply.completed"
  | "internal_identifier_guard.completed"
  | "closure_pressure_audit.degraded"
  | "reflection.completed"
  | "session.completed"
  | "turn.rollback_incomplete"
  | "turn.rejected";

export type TurnTraceData = {
  turnId: string;
  session_id?: SessionId;
  [key: string]: JsonValue | undefined;
};

export type TurnTerminalOutcome =
  | "reflected"
  | "suppressed_closure"
  | "suppressed_generation_gate"
  | "suppressed_action"
  | "aborted"
  | "error";

export type TurnTracer = {
  readonly enabled: boolean;
  readonly includePayloads: boolean;
  emit(event: TurnTraceEventName, data: TurnTraceData): void;
};

export type TurnTokenTracePhase = "delib" | "final";

export function emitTurnTokenTrace(input: {
  tracer: TurnTracer | undefined;
  turnId: string | undefined;
  sessionId?: SessionId;
  phase: TurnTokenTracePhase;
  chunkText: string;
  sequence: number;
}): void {
  if (
    input.tracer?.enabled !== true ||
    input.turnId === undefined ||
    input.chunkText.length === 0
  ) {
    return;
  }

  input.tracer.emit("turn.token", {
    turnId: input.turnId,
    turn_id: input.turnId,
    ...(input.sessionId === undefined ? {} : { session_id: input.sessionId }),
    phase: input.phase,
    chunk_text: input.chunkText,
    sequence: input.sequence,
  });
}

export function emitTurnTokenFlushTrace(input: {
  tracer: TurnTracer | undefined;
  turnId: string | undefined;
  sessionId?: SessionId;
  phase: TurnTokenTracePhase;
  fullText: string;
}): void {
  if (input.tracer?.enabled !== true || input.turnId === undefined) {
    return;
  }

  input.tracer.emit("turn.token.flush", {
    turnId: input.turnId,
    turn_id: input.turnId,
    ...(input.sessionId === undefined ? {} : { session_id: input.sessionId }),
    phase: input.phase,
    full_text: input.fullText,
  });
}

export class NoopTracer implements TurnTracer {
  readonly enabled = false;
  readonly includePayloads = false;

  emit(): void {
    // Intentionally empty.
  }
}

export const NOOP_TRACER = new NoopTracer();

export const PAYLOAD_GATED_TRACE_KEYS: ReadonlySet<string> = new Set([
  "candidate_description",
  "candidate_texts",
  "chunk_text",
  "contextText",
  "context_turns",
  "conversationContext",
  "description",
  "description_excerpt",
  "dropped_facets",
  "error",
  "facets",
  "focus",
  "identity_handles",
  "intent_query",
  "ledger",
  "matched_terms_by_candidate",
  "named_terms",
  "normalizedPayload",
  "original_response",
  "owner_recent_activity",
  "prompt",
  "rawToolInput",
  "record",
  "recall_intents",
  "rejected_flag",
  "reformulated_query",
  "resolved_query",
  "response",
  "rewritten_response",
  "semantic_variants",
  "skipped_promotions",
  "stopDetailsExplanation",
  "full_text",
  "typed_queries",
  "violations",
  "query",
]);

function stripPayloadGatedTraceData(event: TurnTraceEventName, data: TurnTraceData): TurnTraceData {
  let stripped: TurnTraceData | undefined;

  for (const key of PAYLOAD_GATED_TRACE_KEYS) {
    if (Object.hasOwn(data, key)) {
      stripped ??= { ...data };
      delete stripped[key];
    }
  }

  if (Object.hasOwn(data, "spans") && data.reason !== "mixed_closure_observed") {
    stripped ??= { ...data };
    delete stripped.spans;
  }

  // A composite tracer may have a payload-enabled live sink and a redacted
  // file sink. Gate nested autonomy messages per sink, using structured names
  // rather than attempting to recover an error class from exception text.
  if (event === "autonomy.tick" || event === "autonomy.tick_error") {
    for (const key of ["errors", "sourceErrors"] as const) {
      const errors = data[key];
      if (!Array.isArray(errors)) continue;
      stripped ??= { ...data };
      stripped[key] = errors.map((value) => {
        const fields =
          value !== null && typeof value === "object" && !Array.isArray(value) ? value : {};
        const errorName = typeof fields.errorName === "string" ? fields.errorName : "UnknownError";
        return {
          ...(typeof fields.sourceName === "string" ? { sourceName: fields.sourceName } : {}),
          errorName,
          error: errorName,
        };
      });
    }
  }

  return stripped ?? data;
}

export class CompositeTracer implements TurnTracer {
  private readonly tracers: readonly TurnTracer[];
  readonly enabled: boolean;
  readonly includePayloads: boolean;

  constructor(tracers: readonly TurnTracer[]) {
    this.tracers = tracers.filter((tracer) => tracer.enabled);
    this.enabled = this.tracers.length > 0;
    this.includePayloads = this.tracers.some((tracer) => tracer.includePayloads);
  }

  emit(event: TurnTraceEventName, data: TurnTraceData): void {
    const strippedData = stripPayloadGatedTraceData(event, data);

    for (const tracer of this.tracers) {
      tracer.emit(event, tracer.includePayloads ? data : strippedData);
    }
  }
}

export function compositeTracer(tracers: readonly (TurnTracer | undefined | null)[]): TurnTracer {
  const active = tracers.filter((tracer): tracer is TurnTracer => tracer?.enabled === true);

  if (active.length === 0) {
    return NOOP_TRACER;
  }

  if (active.length === 1) {
    return active[0]!;
  }

  return new CompositeTracer(active);
}

export type CallbackTraceEntry = Record<string, JsonValue> & {
  ts: number;
  wallMs: number;
  turnId: string;
  event: TurnTraceEventName;
};

export type CallbackTracerOptions = {
  includePayloads?: boolean;
  timestamp?: () => number;
  sink: (entry: CallbackTraceEntry) => void;
};

export class CallbackTracer implements TurnTracer {
  readonly enabled = true;
  readonly includePayloads: boolean;
  private readonly timestamp: () => number;
  private readonly sink: (entry: CallbackTraceEntry) => void;

  constructor(options: CallbackTracerOptions) {
    const clock = new SystemClock();
    this.includePayloads = options.includePayloads ?? false;
    this.timestamp = options.timestamp ?? (() => clock.now());
    this.sink = options.sink;
  }

  emit(event: TurnTraceEventName, data: TurnTraceData): void {
    const emittedData = this.includePayloads ? data : stripPayloadGatedTraceData(event, data);
    const { turnId, ...payload } = emittedData;
    const entry: Record<string, JsonValue> = {
      ts: this.timestamp(),
      wallMs: performance.now(),
      turnId,
      event,
    };

    for (const [key, value] of Object.entries(payload)) {
      if (value !== undefined) {
        entry[key] = value;
      }
    }

    this.sink(entry as CallbackTraceEntry);
  }
}

export function toTraceJsonValue(value: unknown): JsonValue {
  const serialized = JSON.stringify(value);

  if (serialized === undefined) {
    return null;
  }

  return JSON.parse(serialized) as JsonValue;
}

function traceValueType(value: unknown): string {
  if (value === null) {
    return "null";
  }

  if (Array.isArray(value)) {
    return "array";
  }

  return typeof value;
}

function uniqueTraceValueTypes(values: readonly unknown[]): string[] {
  return [...new Set(values.map((value) => traceValueType(value)))];
}

function summarizeTraceValueShapeInternal(value: unknown, depth: number): JsonValue {
  if (Array.isArray(value)) {
    return {
      type: "array",
      length: value.length,
      itemTypes: uniqueTraceValueTypes(value),
      sample:
        depth >= 3
          ? []
          : value.slice(0, 5).map((item) => summarizeTraceValueShapeInternal(item, depth + 1)),
    };
  }

  if (value !== null && typeof value === "object") {
    return {
      type: "object",
      fields: Object.entries(value as Record<string, unknown>).map(([name, fieldValue]) => ({
        name,
        type: traceValueType(fieldValue),
      })),
    };
  }

  return {
    type: traceValueType(value),
  };
}

export function summarizeTraceValueShape(value: unknown): JsonValue {
  return summarizeTraceValueShapeInternal(value, 0);
}

// Usage block builder that surfaces Anthropic prompt-cache token counts
// alongside fresh input/output tokens. Per Sprint 8d.6.4 cache fields
// (cache_creation_input_tokens / cache_read_input_tokens) live on the
// LLM result; callers should pass them through to the trace as separate
// keys, not summed into inputTokens. Cache reads cost ~0.1x fresh input
// and don't count against rate limits, so observability has to keep
// them in dedicated columns to be meaningful.
export type UsageTraceInput = {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
};

export function buildUsageTraceBlock(input: UsageTraceInput): {
  inputTokens: number;
  outputTokens: number;
  cacheCreationInputTokens?: number;
  cacheReadInputTokens?: number;
} {
  return {
    inputTokens: input.input_tokens,
    outputTokens: input.output_tokens,
    ...(input.cache_creation_input_tokens === undefined
      ? {}
      : { cacheCreationInputTokens: input.cache_creation_input_tokens }),
    ...(input.cache_read_input_tokens === undefined
      ? {}
      : { cacheReadInputTokens: input.cache_read_input_tokens }),
  };
}

export type JsonlTracerOptions = {
  path: string;
  clock?: Clock;
  includePayloads?: boolean;
};

function appendJsonlLine(filePath: string, line: string): void {
  mkdirSync(dirname(filePath), { recursive: true });

  let fileDescriptor: number | undefined;

  try {
    fileDescriptor = openSync(filePath, "a");
    // One O_APPEND write per event, followed by fsync, keeps each JSONL record
    // crash-visible without rewriting the whole trace file.
    writeFileSync(fileDescriptor, line);
    fsyncSync(fileDescriptor);
  } finally {
    if (fileDescriptor !== undefined) {
      closeSync(fileDescriptor);
    }
  }
}

export class JsonlTracer implements TurnTracer {
  readonly enabled = true;
  readonly includePayloads: boolean;
  private readonly clock: Clock;
  private readonly path: string;

  constructor(options: JsonlTracerOptions) {
    this.path = options.path;
    this.clock = options.clock ?? new SystemClock();
    this.includePayloads = options.includePayloads ?? false;
  }

  emit(event: TurnTraceEventName, data: TurnTraceData): void {
    const emittedData = this.includePayloads ? data : stripPayloadGatedTraceData(event, data);
    const { turnId, ...payload } = emittedData;
    // ts uses the injected logical clock (ManualClock in tests, SystemClock
    // in prod) so trace event ordering follows Borg's logical time.
    // wallMs is high-resolution monotonic real time -- needed for intra-
    // turn latency measurement (e.g., metrics.capture's
    // retrieval/deliberation latency calculations) because under a
    // ManualClock all events within one turn share the same logical ts.
    const entry: Record<string, JsonValue> = {
      ts: this.clock.now(),
      wallMs: performance.now(),
      turnId,
      event,
    };

    for (const [key, value] of Object.entries(payload)) {
      if (value !== undefined) {
        entry[key] = value;
      }
    }

    appendJsonlLine(this.path, `${serializeJsonValue(entry)}\n`);
  }
}

export type CreateTurnTracerOptions = {
  tracerPath?: string;
  env?: NodeJS.ProcessEnv;
  clock?: Clock;
  includePayloads?: boolean;
};

export function createTurnTracer(options: CreateTurnTracerOptions = {}): TurnTracer {
  const tracePath = options.tracerPath?.trim() || options.env?.BORG_TRACE?.trim() || "";

  if (tracePath.length === 0) {
    return NOOP_TRACER;
  }

  return new JsonlTracer({
    path: tracePath,
    clock: options.clock,
    includePayloads: options.includePayloads ?? options.env?.BORG_TRACE_PROMPTS === "1",
  });
}
