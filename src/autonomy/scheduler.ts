import { FailureReportTracker } from "../util/failure-reports.js";
import { runWithDeadline } from "../util/deadline.js";
import { TimeoutBudgetExceeded } from "../util/timeout-policy.js";
import type { GoalPresentation } from "../executive/goal-presentation.js";
import { StreamWatermarkRepository, StreamWriter, type StreamEntry } from "../stream/index.js";
import { SystemClock, type Clock } from "../util/clock.js";
import {
  AuthError,
  AutonomyError,
  CognitionError,
  LLMError,
  SessionBusyError,
  describeErrorWithCauses,
  findInErrorCauseChain,
} from "../util/errors.js";
import { DEFAULT_SESSION_ID, goalIdHelpers, type GoalId, type SessionId } from "../util/ids.js";
import type { ToolDefinition, ToolDispatcher } from "../tools/dispatcher.js";
import { classifySuppressionReason } from "../cognition/generation/suppression-outcome.js";
import { isLlmProviderTransportError } from "../llm/index.js";
import type { TurnOrchestrator, TurnResult } from "../cognition/index.js";
import { turnExecutionMetricsFromError } from "../cognition/turn-execution-metrics.js";
import { memoryDisclosurePayloadFields } from "../memory/common/disclosure-serializers.js";
import {
  OUTBOUND_POST_DELIVERY_UNKNOWN,
  OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
  outboundPostUndeliveredStateSchema,
  selfDecisionActRecordIdSchema,
  type SelfDecisionAct,
  type SelfDecisionOutboundAct,
  type SelfDecisionRepository,
} from "../memory/self-decisions/index.js";
import type { TrainOfThoughtRepository } from "../memory/train-of-thought/index.js";
import {
  goalStatusSchema,
  isTerminalGoalStatus,
  type GoalsRepository,
  type GoalStatus,
} from "../memory/self/index.js";
import { selfPrivateMemoryDisclosureLabel } from "../memory/common/disclosure-label.js";
import { OUTBOUND_POST_TOOL_NAME } from "../tools/internal/outbound-post-name.js";
import { dedupePreservingOrder } from "../util/collections.js";
import type { ScheduledReflectionTrigger } from "./triggers/scheduled-reflection.js";

import type {
  AutonomyConditionName,
  AutonomySchedulerDescription,
  AutonomySchedulerSourceDescription,
  AutonomySchedulerRuntimeHold,
  AutonomySchedulerWakeGroupDescription,
  AutonomyTickEventResult,
  AutonomyTriggerName,
  AutonomyWakeSource,
  AutonomyWakeSourceCategory,
  AutonomyWakeSourceName,
  TickResult,
  DueEvent,
} from "./types.js";
import {
  AUTONOMY_WAKE_SOURCE_METADATA,
  AUTONOMY_WAKE_SOURCE_NAMES,
  HEADWAY_EMISSION_KINDS,
} from "./types.js";
import type { OpenQuestionDormantPayload } from "./triggers/open-question-dormant.js";
import type { AutonomyWakeExecutionCounts, AutonomyWakesRepository } from "./wakes-repository.js";
import {
  getExecutiveFocusGoalStaleBackoffProcessName,
  readExecutiveFocusGoalStaleBackoffMetadata,
} from "./executive-focus-stale-backoff.js";
import {
  DEFAULT_FLEET_BRAKE_OPTIONS,
  FLEET_BRAKE_PROCESS_NAME,
  emptyFleetBrakeMetadata,
  fleetBrakeCooldownUntilMs,
  fleetBrakeErrorPausedUntilMs,
  fleetBrakeMetadataAfterOperationalWake,
  readFleetBrakeMetadata,
  type FleetBrakeMetadata,
  type FleetBrakeOperationalWakeDisposition,
  type FleetBrakeOptions,
} from "./fleet-brake.js";

type IntervalHandle = ReturnType<typeof setInterval>;
type RetryBackoffState = {
  delayMs: number;
  nextEligibleTs: number;
};
type FleetAdmissionDecision = {
  skipStatus: "fleet_cooldown_skipped" | "error_circuit_skipped" | null;
  bypassKind: "deadline" | "freshness" | null;
  metadata: FleetBrakeMetadata | null;
};
type GoalWakeSnapshot = {
  goalId: string;
  lastProgressTs: number | null;
  status: GoalStatus | null;
};
type GoalWakeOutcome = {
  bases: string[];
  backoffConcern: GoalWakeSnapshot | null;
};
type ScannedDueEvent = { source: AutonomyWakeSource; event: DueEvent };
type ScannedDueEvents = {
  events: ScannedDueEvent[];
  sourceErrors: NonNullable<TickResult["sourceErrors"]>;
  scannedSources: TickResult["scannedSources"];
  maintenanceHeldSources: NonNullable<TickResult["maintenanceHeldSources"]>;
};
type GoalWakePresentation = {
  source_name: DueEvent["sourceName"];
  source_event_id: string;
  sort_ts: number;
  goal_id: string;
  description: string;
  priority: number;
  target_at: number | null;
  last_progress_ts: number | null;
  status: GoalStatus | null;
  reason: unknown;
  disclosure: string;
  disclosure_label: Record<string, unknown>;
} & Record<string, unknown>;
type GoalWakeGroup = {
  presentation: GoalWakePresentation;
  presentationEvent: ScannedDueEvent;
  events: ScannedDueEvent[];
};
type WakeBatch = {
  primary: ScannedDueEvent;
  events: ScannedDueEvent[];
  goalGroups: GoalWakeGroup[];
};

const INITIAL_RETRY_BACKOFF_MS = 30_000;
const INITIAL_PREPARATION_RETRY_BACKOFF_MS = 10 * 60_000;
const MAX_RETRY_BACKOFF_MS = 3_600_000;
const WAKE_PRUNE_SAFETY_BUFFER_MS = 7 * 24 * 60 * 60 * 1_000;
// Autonomy wake PREPARATION runs a context-gathering tool (e.g. episodic
// search = embed + LanceDB vector search) before a background wake. It is not
// latency-sensitive, and the dispatcher's 5s default is too tight for that
// search under load, which made prep fail and the trigger retry-loop. Live/
// fast tools keep the 5s default; search tools have their own bounded policy.
const DEFAULT_AUTONOMY_PREP_TOOL_TIMEOUT_MS = 120_000;
const MAX_MAINTENANCE_HOLD_MS = 90 * 60_000;
const ZERO_TURN_EXECUTION_COUNTS: AutonomyWakeExecutionCounts = {
  finalizer_rounds: 0,
  stall_retries: 0,
};

function executionCountsForTurnResult(
  result: Pick<TurnResult, "finalizer_rounds" | "stall_retries">,
): AutonomyWakeExecutionCounts {
  return {
    finalizer_rounds: result.finalizer_rounds,
    stall_retries: result.stall_retries,
  };
}

export type AutonomySchedulerObserver = {
  onTick?(result: TickResult): void | Promise<void>;
  onError?(error: unknown): void | Promise<void>;
};

export type AutonomySchedulerStopOptions = {
  graceful?: boolean;
};

export type AutonomySchedulerOptions = {
  maintenancePassStartedAt?: () => number | null;
  beforeTick?: () => void;
  describeAnsweredWindow?: (
    sessionId: SessionId,
    observedAt: number,
  ) => import("../stream/answered-window.js").AnsweredWindowEvidence;
  enabled: boolean;
  intervalMs: number;
  prepToolTimeoutMs?: number;
  prepToolMaxTimeoutMs?: number;
  preparationMaxElapsedMs?: number;
  tracer?: import("../tracing/tracer.js").TurnTracer;
  maxWakesPerWindow: number;
  maxWakesPerWindowBySource?: Partial<Record<AutonomyWakeSourceName, number>>;
  goalWakeBatchMax?: number;
  budgetWindowMs: number;
  reservedContemplativeWakesPerWindow?: number;
  fleetBrake?: FleetBrakeOptions;
  respectGoalFollowupStaleBackoff?: boolean;
  sessionId?: SessionId;
  clock?: Clock;
  createStreamWriter: (sessionId: SessionId) => StreamWriter;
  watermarkRepository: StreamWatermarkRepository;
  wakeRepository: AutonomyWakesRepository;
  selfDecisionRepository?: Pick<SelfDecisionRepository, "record">;
  trainOfThoughtRepository?: Pick<TrainOfThoughtRepository, "get">;
  goalsRepository?: Pick<GoalsRepository, "get">;
  turnOrchestrator: Pick<TurnOrchestrator, "run">;
  toolDispatcher: ToolDispatcher;
  sources: readonly AutonomyWakeSource[];
  scheduledReflection?: Pick<ScheduledReflectionTrigger, "describeInterval">;
  setIntervalFn?: typeof setInterval;
  clearIntervalFn?: typeof clearInterval;
};

function summarizeOutcome(text: string): string {
  const collapsed = text.replace(/\s+/g, " ").trim();
  return collapsed.length <= 240 ? collapsed : `${collapsed.slice(0, 239)}…`;
}

function summarizeAutonomousEmission(
  turnResult: Pick<TurnResult, "response" | "emission">,
): string {
  const emitted = summarizeOutcome(turnResult.response);

  if (emitted.length > 0) {
    return emitted;
  }

  if (turnResult.emission?.kind === "suppressed") {
    const outcomeClass = classifySuppressionReason(turnResult.emission.reason).replaceAll("-", " ");
    const detail = (
      turnResult.emission.primary_no_output_reason ?? turnResult.emission.reason
    ).replaceAll("_", " ");

    return summarizeOutcome(`Stayed silent (${outcomeClass}): ${detail}`);
  }

  if (turnResult.emission?.kind === "continue_thought") {
    return "Continued private train of thought.";
  }

  return "";
}

/**
 * Every string this produces is stamped into a wake's `outcome_detail` or into
 * an event result, and the error object itself is gone by the time either is
 * read. The wrappers here -- `AutonomySourcePreparationError`,
 * `AutonomyBookkeepingError` -- carry a per-stage constant message and hold what
 * actually failed in `cause`, so the chain is the only thing that tells one
 * preparation failure from another once the record is all that is left.
 */
function formatError(error: unknown): string {
  return describeErrorWithCauses(error);
}

export class AutonomySourcePreparationError extends AutonomyError {
  constructor(sourceName: AutonomyWakeSource["name"], error: unknown) {
    super(`Autonomy source ${sourceName} could not prepare due events`, {
      code: "AUTONOMY_SOURCE_PREPARATION_FAILED",
      cause: error,
    });
  }
}

export class AutonomyBookkeepingError extends AutonomyError {
  constructor(event: DueEvent, error: unknown) {
    super(`Autonomy bookkeeping failed for ${event.sourceName}:${event.id}`, {
      code: "AUTONOMY_BOOKKEEPING_FAILED",
      cause: error,
    });
  }
}

function backoffKey(event: DueEvent): string {
  return `${event.sourceType}:${event.sourceName}:${event.id}`;
}

function isGlobalCircuitFailure(error: unknown): boolean {
  return (
    findInErrorCauseChain(
      error,
      (candidate): candidate is LLMError | AuthError =>
        candidate instanceof LLMError || candidate instanceof AuthError,
    ) !== undefined
  );
}

function structuralDeadlineTimestamp(event: DueEvent): number | null {
  const candidates = [event.payload.target_at, event.payload.expires_at].filter(
    (value): value is number => typeof value === "number" && Number.isFinite(value),
  );

  return candidates.length === 0 ? null : Math.min(...candidates);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function goalWakePresentation(event: DueEvent): GoalWakePresentation | null {
  const concern = goalConcernPayload(event);

  if (concern === null) {
    return null;
  }

  const sourceGoal =
    event.sourceName === "goal_followup_due"
      ? event.payload
      : isRecord(event.payload.selected_goal)
        ? event.payload.selected_goal
        : null;

  if (sourceGoal === null) {
    return null;
  }

  const description = sourceGoal.description;
  const priority = sourceGoal.priority;
  const targetAt = sourceGoal.target_at;
  const lastProgressTs = sourceGoal.last_progress_ts;
  const disclosure = sourceGoal.disclosure;
  const disclosureLabel = sourceGoal.disclosure_label;

  if (
    typeof description !== "string" ||
    typeof priority !== "number" ||
    (targetAt !== null && typeof targetAt !== "number") ||
    (lastProgressTs !== null && typeof lastProgressTs !== "number") ||
    typeof disclosure !== "string" ||
    !isRecord(disclosureLabel)
  ) {
    return null;
  }

  const goalDisclosure = sourceGoal.goal_disclosure;
  const goalDisclosureLabel = sourceGoal.goal_disclosure_label;
  const sourceDisclosure = sourceGoal.source_disclosure;
  const sourceDisclosureLabel = sourceGoal.source_disclosure_label;
  const daysStale = event.payload.days_stale;

  return {
    source_name: event.sourceName,
    source_event_id: event.id,
    sort_ts: event.sortTs,
    goal_id: concern.goalId,
    description,
    priority,
    target_at: targetAt,
    last_progress_ts: lastProgressTs,
    status: concern.status,
    reason: event.payload.reason,
    disclosure,
    disclosure_label: disclosureLabel,
    ...(typeof goalDisclosure === "string" && isRecord(goalDisclosureLabel)
      ? {
          goal_disclosure: goalDisclosure,
          goal_disclosure_label: goalDisclosureLabel,
        }
      : {}),
    ...(typeof sourceDisclosure === "string" && isRecord(sourceDisclosureLabel)
      ? {
          source_disclosure: sourceDisclosure,
          source_disclosure_label: sourceDisclosureLabel,
        }
      : {}),
    ...(typeof daysStale === "number" ? { days_stale: daysStale } : {}),
  };
}

function isDeadlineGoalWake(event: DueEvent): boolean {
  return (
    event.sourceName === "goal_followup_due" &&
    (event.payload.reason === "deadline" || event.payload.reason === "both")
  );
}

function executiveFocusGoalSnapshot(event: DueEvent): GoalWakeSnapshot | null {
  if (
    event.sourceType !== "trigger" ||
    event.sourceName !== "executive_focus_due" ||
    typeof event.payload.selected_goal_id !== "string" ||
    !isRecord(event.payload.selected_goal)
  ) {
    return null;
  }

  const lastProgressTs = event.payload.selected_goal.last_progress_ts;
  const parsedStatus = goalStatusSchema.safeParse(event.payload.selected_goal.status);

  if (lastProgressTs !== null && typeof lastProgressTs !== "number") {
    return null;
  }

  return {
    goalId: event.payload.selected_goal_id,
    lastProgressTs,
    status: parsedStatus.success ? parsedStatus.data : null,
  };
}

export function goalConcernPayload(event: DueEvent): GoalWakeSnapshot | null {
  if (event.sourceType !== "trigger") {
    return null;
  }

  const payload = event.payload;

  if (event.sourceName === "goal_followup_due") {
    const lastProgressTs = payload.last_progress_ts;
    const selectedGoal = isRecord(payload.selected_goal) ? payload.selected_goal : null;
    const parsedStatus = goalStatusSchema.safeParse(selectedGoal?.status);

    if (
      typeof payload.goal_id !== "string" ||
      (lastProgressTs !== null && typeof lastProgressTs !== "number")
    ) {
      return null;
    }

    return {
      goalId: payload.goal_id,
      lastProgressTs,
      status: parsedStatus.success ? parsedStatus.data : null,
    };
  }

  if (event.sourceName !== "executive_focus_due" || payload.reason !== "goal_stale") {
    return null;
  }

  return executiveFocusGoalSnapshot(event);
}

function namedGoalSnapshot(event: DueEvent): GoalWakeSnapshot | null {
  return goalConcernPayload(event) ?? executiveFocusGoalSnapshot(event);
}

function selectedGoalIdForWake(event: DueEvent): GoalId | null {
  if (event.sourceName !== "goal_followup_due" && event.sourceName !== "executive_focus_due") {
    return null;
  }

  const selectedGoalId = event.payload.selected_goal_id;
  return typeof selectedGoalId === "string" && goalIdHelpers.is(selectedGoalId)
    ? selectedGoalId
    : null;
}

function outboundPostAct(
  call: Pick<TurnResult["toolCalls"][number], "ok" | "output">,
): SelfDecisionOutboundAct {
  if (!call.ok) {
    return { kind: "outbound_attempt", delivery_state: "call_failed", record_ids: [] };
  }

  const outbound =
    isRecord(call.output) && isRecord(call.output.outbound) ? call.output.outbound : undefined;
  const outcome = isRecord(outbound?.delivery_outcome) ? outbound.delivery_outcome : undefined;
  const delivered = outcome?.state === "delivered";
  const reportedDelivery = isRecord(outbound?.delivery) ? outbound.delivery : undefined;
  const namedIds = [outcome?.agent_message_id, outbound?.target_session_id];
  if (!delivered) {
    namedIds.push(
      outcome?.stream_entry_id,
      outcome?.marker_entry_id,
      outbound?.agent_message_id,
      reportedDelivery?.stream_entry_id,
      outbound?.turn_id,
      outcome?.external_message_id,
      reportedDelivery?.external_message_id,
    );
  }
  const recordIds = dedupePreservingOrder(
    namedIds.filter((id): id is string => typeof id === "string" && id.length > 0),
  );
  if (delivered) return { kind: "outbound_post", record_ids: recordIds };
  // Results written before delivery outcomes existed say nothing about arrival, unless their
  // older delivery status recorded that the transport failed.
  if (outcome === undefined && reportedDelivery?.status === "transport_failed") {
    return {
      kind: "outbound_attempt",
      delivery_state: "transport_failed",
      state_source: OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
      record_ids: recordIds,
    };
  }
  if (outcome === undefined) {
    return {
      kind: "outbound_attempt",
      delivery_state: OUTBOUND_POST_DELIVERY_UNKNOWN,
      record_ids: recordIds,
    };
  }

  const state = outboundPostUndeliveredStateSchema.safeParse(outcome.state);
  return {
    kind: "outbound_attempt",
    delivery_state: state.success ? state.data : "unknown_state",
    record_ids: recordIds,
  };
}

const HEADWAY_EMISSION_DETAIL_BY_KIND = {
  message: "emitted message",
  continue_thought: "continue_thought",
} as const satisfies Record<(typeof HEADWAY_EMISSION_KINDS)[number], string>;

function writeReceipt(
  tool: ToolDefinition,
  output: unknown,
): Pick<Extract<SelfDecisionAct, { kind: "tool_write" }>, "record_ids" | "ids_unrecovered"> {
  if (tool.writeRecordIds === undefined) return { record_ids: [] };
  // The successful call remains a receipt when the ids its tool names cannot be extracted, and
  // says so, so it is not read as a call that named none.
  let ids: unknown;
  try {
    ids = tool.writeRecordIds(output);
  } catch {
    return { record_ids: [], ids_unrecovered: true };
  }
  if (!Array.isArray(ids)) return { record_ids: [], ids_unrecovered: true };
  const recordIds = Array.from(ids).filter(
    (id: unknown): id is string | number => selfDecisionActRecordIdSchema.safeParse(id).success,
  );
  return recordIds.length === ids.length
    ? { record_ids: recordIds }
    : { record_ids: recordIds, ids_unrecovered: true };
}

function headwayBasisForAct(act: SelfDecisionAct): string | null {
  switch (act.kind) {
    case "tool_write":
      return `ok write: ${act.tool_name}`;
    case "outbound_post":
      return "delivered outbound post";
    case "outbound_attempt":
      return null;
  }
}

/** A turn's acts from its tool calls: every outbound post, then each successful write call. */
export function deriveDecisionActs(
  toolCalls: readonly Pick<TurnResult["toolCalls"][number], "name" | "ok" | "output">[],
  tools: Pick<ToolDispatcher, "getDefinition">,
): { outboundActs: SelfDecisionOutboundAct[]; decisionActs: SelfDecisionAct[] } {
  const outboundActs: SelfDecisionOutboundAct[] = [];
  const writeActs: SelfDecisionAct[] = [];
  for (const call of toolCalls) {
    if (call.name === OUTBOUND_POST_TOOL_NAME) {
      outboundActs.push(outboundPostAct(call));
      continue;
    }
    if (!call.ok) continue;
    const tool = tools.getDefinition(call.name);
    if (tool?.writeScope !== "write") continue;
    writeActs.push({
      kind: "tool_write",
      tool_name: call.name,
      ...writeReceipt(tool, call.output),
    });
  }
  return { outboundActs, decisionActs: [...outboundActs, ...writeActs] };
}

export function deriveAutonomousDecision(
  turn: Pick<TurnResult, "response" | "emission" | "toolCalls">,
  tools: Pick<ToolDispatcher, "getDefinition">,
  goalHeadwayBases: readonly string[] = [],
) {
  const { outboundActs, decisionActs } = deriveDecisionActs(turn.toolCalls, tools);
  const emissionKind = HEADWAY_EMISSION_KINDS.find((kind) => kind === turn.emission?.kind);
  const headwayBases = [
    ...(emissionKind === undefined ? [] : [HEADWAY_EMISSION_DETAIL_BY_KIND[emissionKind]]),
    ...new Set(decisionActs.map(headwayBasisForAct).filter((basis) => basis !== null)),
    ...goalHeadwayBases,
  ];

  return {
    decisionSummary: summarizeAutonomousEmission(turn),
    decisionRationale:
      turn.emission?.kind === "suppressed" ? (turn.emission.decision_rationale ?? null) : null,
    decisionActs,
    headwayBases,
    silentOutcome:
      headwayBases.length === 0 ? silentWakeOutcome(turn.emission, outboundActs) : null,
  };
}

function goalRetiredByTurnTool(turnResult: TurnResult, goalId: string): boolean {
  return turnResult.toolCalls.some((call) => {
    if (
      call.name !== "tool.goals.retire" ||
      !call.ok ||
      !isRecord(call.input) ||
      call.input.goal_id !== goalId ||
      !isRecord(call.output) ||
      call.output.status !== "applied" ||
      !isRecord(call.output.goal)
    ) {
      return false;
    }

    return (
      call.output.goal.id === goalId &&
      typeof call.output.goal.status === "string" &&
      isTerminalGoalStatus(call.output.goal.status)
    );
  });
}

function goalRetiredByTurnReflection(turnResult: TurnResult, goalId: string): boolean {
  return (
    turnResult.reflectionRetiredGoalIds?.some((retiredGoalId) => retiredGoalId === goalId) ?? false
  );
}

type SilentWakeOutcome = {
  detail: string;
  fleetBrakeDisposition: Exclude<FleetBrakeOperationalWakeDisposition, "reset">;
};

/**
 * What ended a wake the scheduler is about to record as `silent`. The complement
 * of headway includes several outcomes: a closure the
 * entity chose, an emission that failed on its way out, and a guard that blocked
 * one all land in it. The first two advance the fleet brake's `empty_streak`; a
 * guard block leaves it unchanged. The class is already computed for the wake's
 * own narrative, so this one result drives both the counter and its diagnostic
 * row rather than making the same judgment twice.
 *
 * Structure only: emission kind, the suppression enum, and the outbound state
 * enum, never words from what was (or wasn't) said, so it is multilingual-safe
 * and groups exactly.
 *
 * An outbound post that did not come back `delivered` takes precedence over the
 * emission label. An unsuccessful post can coexist with `finalizer_no_output`.
 * This branch runs on the silent path, which has no delivered post.
 *
 * Reads the emission defensively even though the type declares it present: this
 * runs inside the block that persists the wake's outcome, so a throw here would
 * turn a wake that completed fine into a bookkeeping error. An absent emission
 * is a missing label, not a failed wake, and says so.
 */
function silentWakeOutcome(
  emission: TurnResult["emission"] | undefined,
  outboundActs: readonly SelfDecisionOutboundAct[],
): SilentWakeOutcome {
  const undelivered = outboundActs.find((act) => act.kind === "outbound_attempt");

  if (undelivered !== undefined) {
    return {
      detail: `outbound-undelivered: ${undelivered.delivery_state}`,
      fleetBrakeDisposition: "advance",
    };
  }

  if (emission === undefined || emission === null) {
    return { detail: "no emission recorded", fleetBrakeDisposition: "advance" };
  }

  if (emission.kind !== "suppressed") {
    return { detail: emission.kind, fleetBrakeDisposition: "advance" };
  }

  const outcomeClass = classifySuppressionReason(emission.reason);

  return {
    detail: `${outcomeClass}: ${emission.reason}`,
    fleetBrakeDisposition: outcomeClass === "guard-blocked" ? "hold" : "advance",
  };
}

function goalProgressAdvanced(input: { before: number | null; after: number | null }): boolean {
  return input.after !== null && (input.before === null || input.after > input.before);
}

export class AutonomyScheduler {
  private readonly clock: Clock;
  private readonly sessionId: SessionId;
  private readonly setIntervalFn: typeof setInterval;
  private readonly clearIntervalFn: typeof clearInterval;
  private readonly prepToolTimeoutMs: number;
  private readonly fleetBrakeOptions: FleetBrakeOptions;
  private readonly respectGoalFollowupStaleBackoff: boolean;
  private readonly retryBackoff = new Map<
    string,
    RetryBackoffState & {
      sourceName: AutonomyWakeSource["name"];
      eventId: string;
    }
  >();
  // Preparation history recovers on an empty scan or successful preparation.
  // Failed-turn history is independent and survives those recovery signals.
  private readonly sourceRetryBackoff = new Map<
    AutonomyWakeSource["name"],
    RetryBackoffState & { initialDelayMs: number }
  >();
  private readonly triggerErrorBackoff = new Map<AutonomyWakeSource["name"], RetryBackoffState>();
  private intervalHandle: IntervalHandle | null = null;
  private activeTick: Promise<TickResult> | null = null;
  private readonly failureReports = new FailureReportTracker("autonomy observer failure");
  private stopping = false;
  private admissionClosed = false;
  private abandonPreparingWake: (() => void) | null = null;
  private observer: AutonomySchedulerObserver | null = null;
  private intervalStartedTs: number | null = null;
  private lastTickTs: number | null = null;
  private reflectionWakeStartedAt: number | null = null;
  // A refused fire re-arms the interval exactly as an admitted one does, so once
  // the refusing tick has ended the handle counts from this fire, not from that
  // tick's entry.
  private lastRefusedFireTs: number | null = null;
  // Fires the interval callback refused because a tick was already running.
  // Counted here because the early return below is the one path in the
  // scheduler that produces no row anywhere: a refused fire is a wake that
  // could not start, and it is indistinguishable downstream from a minute in
  // which nothing was due.
  private droppedIntervalFires = 0;
  private droppedIntervalFiresForActiveTick = 0;

  constructor(private readonly options: AutonomySchedulerOptions) {
    this.clock = options.clock ?? new SystemClock();
    this.sessionId = options.sessionId ?? DEFAULT_SESSION_ID;
    this.setIntervalFn = options.setIntervalFn ?? setInterval;
    this.clearIntervalFn = options.clearIntervalFn ?? clearInterval;
    this.prepToolTimeoutMs = options.prepToolTimeoutMs ?? DEFAULT_AUTONOMY_PREP_TOOL_TIMEOUT_MS;
    this.fleetBrakeOptions = options.fleetBrake ?? { ...DEFAULT_FLEET_BRAKE_OPTIONS };
    this.respectGoalFollowupStaleBackoff = options.respectGoalFollowupStaleBackoff ?? true;
  }

  private compareGoalWakeEvents(left: ScannedDueEvent, right: ScannedDueEvent): number {
    const leftRank = left.event.executiveGoalRank ?? Number.MAX_SAFE_INTEGER;
    const rightRank = right.event.executiveGoalRank ?? Number.MAX_SAFE_INTEGER;
    const leftScore = left.event.executiveGoalScore?.score ?? 0;
    const rightScore = right.event.executiveGoalScore?.score ?? 0;

    return (
      leftRank - rightRank ||
      rightScore - leftScore ||
      left.event.sortTs - right.event.sortTs ||
      left.event.id.localeCompare(right.event.id)
    );
  }

  private compareGoalWakeGroups(left: GoalWakeGroup, right: GoalWakeGroup): number {
    return this.compareGoalWakeEvents(left.presentationEvent, right.presentationEvent);
  }

  private preferGoalPresentationEvent(
    current: ScannedDueEvent,
    candidate: ScannedDueEvent,
  ): ScannedDueEvent {
    const currentDeadline = isDeadlineGoalWake(current.event);
    const candidateDeadline = isDeadlineGoalWake(candidate.event);

    if (currentDeadline !== candidateDeadline) {
      return candidateDeadline ? candidate : current;
    }

    return this.compareGoalWakeEvents(candidate, current) < 0 ? candidate : current;
  }

  private buildWakeBatch(
    anchor: ScannedDueEvent,
    dueEvents: readonly ScannedDueEvent[],
    consumedEventKeys: ReadonlySet<string>,
  ): WakeBatch {
    const batchMax = Math.max(1, Math.floor(this.options.goalWakeBatchMax ?? 1));
    const anchorPresentation = goalWakePresentation(anchor.event);

    if (anchorPresentation === null) {
      return {
        primary: anchor,
        events: [anchor],
        goalGroups: [],
      };
    }

    const groupsByGoalId = new Map<string, GoalWakeGroup>();

    for (const candidate of dueEvents) {
      if (
        consumedEventKeys.has(backoffKey(candidate.event)) ||
        this.sourceRetryIsActive(candidate.event.sourceName, this.clock.now()) ||
        this.triggerErrorRetryIsActive(candidate.event.sourceName, this.clock.now())
      ) {
        continue;
      }

      const presentation = goalWakePresentation(candidate.event);

      if (presentation === null) {
        continue;
      }

      const existing = groupsByGoalId.get(presentation.goal_id);

      if (existing === undefined) {
        groupsByGoalId.set(presentation.goal_id, {
          presentation,
          presentationEvent: candidate,
          events: [candidate],
        });
        continue;
      }

      existing.events.push(candidate);
      const preferred = this.preferGoalPresentationEvent(existing.presentationEvent, candidate);

      if (preferred !== existing.presentationEvent) {
        existing.presentationEvent = preferred;
        existing.presentation = goalWakePresentation(preferred.event) ?? existing.presentation;
      }
    }

    const rankedGroups = [...groupsByGoalId.values()].sort((left, right) =>
      this.compareGoalWakeGroups(left, right),
    );

    if (rankedGroups.length === 0) {
      return {
        primary: anchor,
        events: [anchor],
        goalGroups: [],
      };
    }

    const deadlineGroups = rankedGroups.filter((group) =>
      group.events.some(({ event }) => isDeadlineGoalWake(event)),
    );
    const staleGroups = rankedGroups.filter(
      (group) => !group.events.some(({ event }) => isDeadlineGoalWake(event)),
    );
    // Deadline demand is admitted first, but it may not consume the final slot
    // while stale demand is also waiting. This lets old goals keep advancing
    // through the existing empty-wake/dormancy machinery under sustained
    // deadline arrivals instead of remaining permanently unpresented.
    const deadlineCapacity =
      deadlineGroups.length > 0 && staleGroups.length > 0 ? batchMax - 1 : batchMax;
    const admittedDeadlineGroups = deadlineGroups.slice(0, deadlineCapacity);
    const admittedStaleGroups = staleGroups.slice(0, batchMax - admittedDeadlineGroups.length);
    // Executive score order still chooses the primary focus after structural
    // lane admission, so the reserved stale goal need not displace the top
    // scored deadline goal from the primary position.
    const selectedGroups = [...admittedDeadlineGroups, ...admittedStaleGroups].sort((left, right) =>
      this.compareGoalWakeGroups(left, right),
    );
    const primaryGroup = selectedGroups[0];

    if (primaryGroup === undefined) {
      return {
        primary: anchor,
        events: [anchor],
        goalGroups: [],
      };
    }

    const primary = primaryGroup.presentationEvent;
    const secondaryDueGoals = selectedGroups.slice(1).map((group) => group.presentation);
    const primaryWithBatchPayload =
      secondaryDueGoals.length === 0
        ? primary
        : {
            ...primary,
            event: {
              ...primary.event,
              payload: {
                ...primary.event.payload,
                secondary_due_goals: secondaryDueGoals,
              },
            },
          };

    return {
      primary: primaryWithBatchPayload,
      events: selectedGroups.flatMap((group) => group.events),
      goalGroups: selectedGroups,
    };
  }

  private eventResultsForBatch(
    batch: WakeBatch,
    input: Pick<AutonomyTickEventResult, "status"> &
      Partial<
        Pick<
          AutonomyTickEventResult,
          "outcomeSummary" | "turnResultId" | "error" | "errorName" | "sourceBudget"
        >
      >,
  ): AutonomyTickEventResult[] {
    return batch.events.map(({ source, event }) => ({
      id: event.id,
      sourceName: event.sourceName,
      sourceType: event.sourceType,
      sourceCategory: source.sourceCategory,
      status: input.status,
      payload: event.payload,
      ...(input.outcomeSummary === undefined ? {} : { outcomeSummary: input.outcomeSummary }),
      ...(input.turnResultId === undefined ? {} : { turnResultId: input.turnResultId }),
      ...(input.error === undefined ? {} : { error: input.error }),
      ...(input.errorName === undefined ? {} : { errorName: input.errorName }),
      ...(input.sourceBudget === undefined ? {} : { sourceBudget: input.sourceBudget }),
    }));
  }

  private scheduleBatchRetryBackoff(batch: WakeBatch): void {
    for (const { event } of batch.events) {
      this.scheduleRetryBackoff(event);
    }
  }

  private goalOutcomeEvent(group: GoalWakeGroup): DueEvent {
    if (
      this.respectGoalFollowupStaleBackoff ||
      group.presentationEvent.event.sourceName !== "goal_followup_due"
    ) {
      return group.presentationEvent.event;
    }

    return (
      group.events.find(
        ({ event }) =>
          event.sourceName !== "goal_followup_due" && goalConcernPayload(event) !== null,
      )?.event ?? group.presentationEvent.event
    );
  }

  setObserver(observer: AutonomySchedulerObserver | null): void {
    this.observer = observer;
  }

  isEnabled(): boolean {
    return this.options.enabled;
  }

  start(): void {
    if (!this.options.enabled || this.admissionClosed || this.intervalHandle !== null) {
      return;
    }

    this.stopping = false;
    this.intervalStartedTs = this.clock.now();
    this.lastTickTs = null;
    this.lastRefusedFireTs = null;
    this.droppedIntervalFires = 0;
    this.droppedIntervalFiresForActiveTick = 0;
    this.intervalHandle = this.setIntervalFn(() => {
      if (this.activeTick !== null) {
        this.droppedIntervalFires += 1;
        this.droppedIntervalFiresForActiveTick += 1;
        this.lastRefusedFireTs = this.clock.now();
        return;
      }

      void this.runScheduledTick();
    }, this.options.intervalMs);
  }

  /** Hosts fence admission before awaiting HTTP/connector drain leases. */
  closeAdmission(): void {
    this.admissionClosed = true;
    this.stopScheduling();
  }

  private stopScheduling(): void {
    this.stopping = true;
    if (this.intervalHandle !== null) {
      this.clearIntervalFn(this.intervalHandle);
      this.intervalHandle = null;
    }
    this.intervalStartedTs = null;
    this.lastTickTs = null;
    this.lastRefusedFireTs = null;
    this.droppedIntervalFires = 0;
    this.droppedIntervalFiresForActiveTick = 0;
    // Record before waiting: preparation may outlive the host's drain deadline.
    this.abandonPreparingWake?.();
  }

  async stop(options: AutonomySchedulerStopOptions = {}): Promise<void> {
    this.stopScheduling();
    if (options.graceful === false) {
      return;
    }

    const activeTick = this.activeTick;

    const errors: unknown[] = [];
    try {
      await activeTick;
    } catch (error) {
      errors.push(error);
    }
    // Fleet metadata parsing reports synchronously and cannot await the observer.
    // Its asynchronous writes still belong to the scheduler's shutdown lifetime.
    try {
      await this.failureReports.flush();
    } catch (error) {
      errors.push(error);
    }
    if (errors.length > 0) throw new AggregateError(errors, "Autonomy scheduler failed to drain");
  }

  async tick(): Promise<TickResult> {
    return this.runTrackedTick();
  }

  describeReflectionInterval() {
    return this.options.scheduledReflection?.describeInterval(this.reflectionWakeStartedAt);
  }

  async describe(): Promise<AutonomySchedulerDescription> {
    const nowMs = this.clock.now();
    const answeredBySession = new Map<
      SessionId,
      import("../stream/answered-window.js").AnsweredWindowEvidence
    >();
    const answeredWindowForSession = (sessionId: SessionId | null) => {
      if (sessionId === null || this.options.describeAnsweredWindow === undefined) return null;
      let evidence = answeredBySession.get(sessionId);
      if (evidence === undefined) {
        evidence = this.options.describeAnsweredWindow(sessionId, nowMs);
        answeredBySession.set(sessionId, evidence);
      }
      return evidence;
    };
    const budgetCutoff = nowMs - this.options.budgetWindowMs;
    // Capture runtime holds and source charges before awaiting any nextDueAt read.
    const maintenanceStartedAt = this.options.maintenancePassStartedAt?.();
    const registeredSources = new Map(this.options.sources.map((source) => [source.name, source]));
    const holdsBySource = new Map(
      AUTONOMY_WAKE_SOURCE_NAMES.map((name) => {
        const holds: AutonomySchedulerRuntimeHold[] = [];
        for (const retry of this.retryBackoff.values()) {
          if (retry.sourceName === name && retry.nextEligibleTs > nowMs) {
            holds.push({
              kind: "event_retry",
              until: retry.nextEligibleTs,
              event_id: retry.eventId,
            });
          }
        }
        for (const [kind, retry] of [
          ["source_retry", this.sourceRetryBackoff.get(name)],
          ["trigger_error", this.triggerErrorBackoff.get(name)],
        ] as const) {
          if (retry !== undefined && retry.nextEligibleTs > nowMs) {
            holds.push({ kind, until: retry.nextEligibleTs });
          }
        }
        if (
          registeredSources.get(name)?.sourceCategory === "operational" &&
          maintenanceStartedAt != null &&
          nowMs < maintenanceStartedAt + MAX_MAINTENANCE_HOLD_MS
        ) {
          holds.push({
            kind: "maintenance",
            until: maintenanceStartedAt + MAX_MAINTENANCE_HOLD_MS,
          });
        }
        return [name, holds] as const;
      }),
    );
    const sourceBudgets = AUTONOMY_WAKE_SOURCE_NAMES.flatMap((source) => {
      const limit = this.options.maxWakesPerWindowBySource?.[source];
      return limit === undefined
        ? []
        : [
            {
              source,
              limit,
              usage: this.options.wakeRepository.countSince(budgetCutoff, {
                triggerName: source,
                excludePreparationFailures: true,
                excludeTurnProviderFailures: true,
              }),
            },
          ];
    });
    const sources: AutonomySchedulerSourceDescription[] = [];

    for (const name of AUTONOMY_WAKE_SOURCE_NAMES) {
      const metadata = AUTONOMY_WAKE_SOURCE_METADATA[name];
      const source = registeredSources.get(name);

      if (metadata.type === "condition") {
        sources.push({
          name: name as AutonomyConditionName,
          type: "condition",
          category: metadata.category,
          enabled: source !== undefined,
          runtime_holds: source === undefined ? [] : holdsBySource.get(name)!,
        });
        continue;
      }

      const reflectionInterval =
        name === "scheduled_reflection" ? this.describeReflectionInterval() : undefined;
      sources.push({
        name: name as AutonomyTriggerName,
        type: "trigger",
        category: metadata.category,
        enabled: source !== undefined,
        runtime_holds: source === undefined ? [] : holdsBySource.get(name)!,
        next_due_at:
          reflectionInterval !== undefined
            ? reflectionInterval.next_due_at
            : ((await source?.nextDueAt?.()) ?? null),
        ...(reflectionInterval === undefined ? {} : { reflection_interval: reflectionInterval }),
      });
    }

    const fleetBrakeMetadata = this.readFleetBrakeState();
    const usedInCurrentWindow = this.options.wakeRepository.countSince(budgetCutoff, {
      excludePreparationFailures: true,
      excludeTurnProviderFailures: true,
    });
    const currentWindowWakes = this.options.wakeRepository.listSince(
      budgetCutoff,
      this.options.wakeRepository.countSince(budgetCutoff),
    );
    const wakeGroups = new Map<AutonomyWakeSource["name"], AutonomySchedulerWakeGroupDescription>();
    let oldestWakeAt: number | null = null;

    for (const wake of currentWindowWakes) {
      let group = wakeGroups.get(wake.trigger_name);

      if (group === undefined) {
        group = {
          trigger_name: wake.trigger_name,
          wake_count: 0,
          in_flight: 0,
          in_flight_started_at: [],
          outcome_counts: {
            headway: 0,
            silent: 0,
            error: 0,
            busy: 0,
            interrupted: 0,
            not_run: 0,
          },
        };
        wakeGroups.set(wake.trigger_name, group);
      }

      group.wake_count += 1;
      if (wake.outcome === null) {
        group.in_flight += 1;
        // listSince returns ts DESC; the description states oldest first so a
        // stuck row keeps a stable leading position across reads.
        group.in_flight_started_at.unshift(wake.ts);
      } else {
        group.outcome_counts[wake.outcome] += 1;
      }
      if (!wake.preparation_failed && !wake.turn_provider_failed) {
        oldestWakeAt = oldestWakeAt === null ? wake.ts : Math.min(oldestWakeAt, wake.ts);
      }
    }

    const wakesInCurrentWindowByTrigger = AUTONOMY_WAKE_SOURCE_NAMES.flatMap((name) => {
      const group = wakeGroups.get(name);
      return group === undefined ? [] : [group];
    });

    const scheduledTickAt = this.describeScheduledTickAt(nowMs);

    return {
      dormant_goals: new Set(
        this.options.sources.flatMap((source) => source.dormantGoalIds?.() ?? []),
      ).size,
      observed_at: nowMs,
      enabled: this.options.enabled,
      tick_in_flight: this.activeTick !== null,
      interval_ms: this.options.intervalMs,
      dropped_interval_fires: {
        since_interval_armed: this.droppedIntervalFires,
        // Null rather than a stale tally: with no tick running the per-tick
        // counter still holds whatever the last one accumulated, and a number
        // that names a tick which has already finished reads as a live cost.
        current_tick: this.activeTick === null ? null : this.droppedIntervalFiresForActiveTick,
      },
      // The epoch the counter above resets against. Held since the first
      // start(); exported so a reader can tell an unmoved counter from one that
      // was reset and re-earned, which the count cannot express.
      interval_armed_at: this.intervalStartedTs,
      // Floored to the read so a "next evaluation" surface never shows a past
      // instant. The floor is where the overdue amount used to be lost; it is
      // preserved unfloored on the next line rather than recomputed downstream.
      next_tick_at: scheduledTickAt === null ? null : Math.max(scheduledTickAt, nowMs),
      scheduled_tick_at: scheduledTickAt,
      window_wakes: currentWindowWakes.map((wake) => ({
        ...(this.options.describeAnsweredWindow === undefined
          ? {}
          : { answered_window: answeredWindowForSession(wake.session_id) }),
        ts: wake.ts,
        trigger_name: wake.trigger_name,
        outcome: wake.outcome,
        preparation_failed: wake.preparation_failed,
        turn_provider_failed: wake.turn_provider_failed,
        headway_bases: wake.headway_bases,
        finalizer_rounds: wake.finalizer_rounds,
        stall_retries: wake.stall_retries,
      })),
      budget: {
        source_budgets: sourceBudgets,
        max_wakes_per_window: this.options.maxWakesPerWindow,
        window_ms: this.options.budgetWindowMs,
        window_started_at: budgetCutoff,
        used_in_current_window: usedInCurrentWindow,
        reserved_contemplative_wakes_per_window: Math.min(
          this.options.maxWakesPerWindow,
          Math.max(0, Math.floor(this.options.reservedContemplativeWakesPerWindow ?? 0)),
        ),
        contemplative_used_in_current_window: this.options.wakeRepository.countSince(budgetCutoff, {
          sourceCategory: "contemplative",
          excludePreparationFailures: true,
          excludeTurnProviderFailures: true,
        }),
        wakes_in_current_window_by_trigger: wakesInCurrentWindowByTrigger,
        // countSince/listSince admit ts === cutoff, so the oldest wake remains
        // in-window through oldestWakeAt + budgetWindowMs.
        next_budget_slot_frees_at:
          oldestWakeAt === null ? null : oldestWakeAt + this.options.budgetWindowMs + 1,
      },
      fleet_brake: {
        enabled: this.fleetBrakeOptions.enabled,
        empty_streak: fleetBrakeMetadata.empty_streak,
        empty_streak_threshold: this.fleetBrakeOptions.emptyStreakThreshold,
        streak_anchor_ts:
          fleetBrakeMetadata.streak_anchor_ts === 0 ? null : fleetBrakeMetadata.streak_anchor_ts,
        cooldown_until: fleetBrakeCooldownUntilMs(fleetBrakeMetadata, this.fleetBrakeOptions),
        error_streak: fleetBrakeMetadata.error_streak,
        error_streak_threshold: this.fleetBrakeOptions.errorStreakThreshold,
        error_paused_until: fleetBrakeErrorPausedUntilMs(
          fleetBrakeMetadata,
          this.fleetBrakeOptions,
        ),
        bypass_count: fleetBrakeMetadata.bypass_count,
        freshness_bypass_cap: this.fleetBrakeOptions.freshnessBypassCap,
        window_outcomes: {
          headway: this.options.wakeRepository.countSince(budgetCutoff, { outcome: "headway" }),
          silent: this.options.wakeRepository.countSince(budgetCutoff, { outcome: "silent" }),
          error: this.options.wakeRepository.countSince(budgetCutoff, { outcome: "error" }),
          busy: this.options.wakeRepository.countSince(budgetCutoff, { outcome: "busy" }),
          interrupted: this.options.wakeRepository.countSince(budgetCutoff, {
            outcome: "interrupted",
          }),
          not_run: this.options.wakeRepository.countSince(budgetCutoff, { outcome: "not_run" }),
        },
        // Same rows as window_outcomes.headway, one level down. Each detail is
        // the ordered structural basis recorded when the turn completed.
        window_headway_reasons: this.options.wakeRepository.summarizeOutcomeDetailsSince(
          budgetCutoff,
          "headway",
        ),
        // Same rows as window_outcomes.error, one level down. The scheduler
        // formats the failure that ends a wake and writes it to the stream; it
        // used to drop it before this table, leaving `error=N` as a count whose
        // discriminator had been computed and discarded a line earlier -- a
        // provider outage and N distinct faults printed identically.
        window_error_reasons: this.options.wakeRepository.summarizeOutcomeDetailsSince(
          budgetCutoff,
          "error",
        ),
        // Same rows as window_outcomes.silent, one level down. `silent` is the
        // complement of headway, so a closure the entity chose, an emission that
        // failed, and a guard that blocked one are one number here even though
        // only the first two advance empty_streak. The detail is the same
        // structural classification that selected the streak disposition.
        window_silent_reasons: this.options.wakeRepository.summarizeOutcomeDetailsSince(
          budgetCutoff,
          "silent",
        ),
        // Same rows as window_outcomes.interrupted, one level down, and the
        // split carries more here than anywhere else in this table: the two
        // writers of `interrupted` disagree about whether the turn ran. A
        // post-turn bookkeeping failure means the turn finished and only the
        // recording after it broke; a startup reconciliation means a later
        // process found the row unrecorded and says nothing about what the turn
        // did. Summed into one number they support both readings and settle
        // neither, and the discriminator was written at the same instant as the
        // outcome it explains.
        window_interrupted_reasons: this.options.wakeRepository.summarizeOutcomeDetailsSince(
          budgetCutoff,
          "interrupted",
        ),
      },
      sources,
    };
  }

  // When the tick the interval handle is counting toward is due, unfloored. The
  // handle is what actually fires; this is a derivation from the anchor for
  // description only, and it can sit in the past of `nowMs` -- an interval that
  // is behind (event-loop pressure) or a tick still running has a due time that
  // has already passed. That difference is the only place "how late is the loop"
  // is expressible, which is why the floor is applied at the field that needs it
  // rather than here. A running tick holds the anchor at its own entry; once it
  // has ended, the fires it refused count, since each re-armed the handle.
  private describeScheduledTickAt(nowMs: number): number | null {
    if (this.intervalHandle === null) {
      return null;
    }

    const tickAnchor =
      this.lastTickTs === null || this.intervalStartedTs === null
        ? (this.lastTickTs ?? this.intervalStartedTs ?? nowMs)
        : Math.max(this.lastTickTs, this.intervalStartedTs);
    const anchor =
      this.activeTick === null && this.lastRefusedFireTs !== null
        ? Math.max(tickAnchor, this.lastRefusedFireTs)
        : tickAnchor;

    return anchor + this.options.intervalMs;
  }

  private async tickOnce(): Promise<TickResult> {
    const nowMs = this.clock.now();
    this.lastTickTs = nowMs;
    const scannedSources = this.options.sources.map((source) => source.name);

    if (!this.options.enabled || this.stopping) {
      return {
        status: "disabled",
        ts: nowMs,
        scannedSources,
        dueEvents: 0,
        firedEvents: 0,
        budgetSkipped: 0,
        fleetCooldownSkipped: 0,
        errorCircuitSkipped: 0,
        busySkipped: 0,
        droppedIntervalFires: this.droppedIntervalFiresForActiveTick,
        errorCount: 0,
        sourceErrorCount: 0,
        bookkeepingErrorCount: 0,
        events: [],
      };
    }

    this.options.beforeTick?.();
    try {
      const scanResult = await this.scanDueEvents();
      const scannedDueEvents = this.orderDueEventsForAdmission(
        this.orderDueEventsForRecoveryProbe(scanResult.events, nowMs),
        this.clock.now(),
      );
      const dueEventKeys = new Set(scannedDueEvents.map(({ event }) => backoffKey(event)));

      for (const key of this.retryBackoff.keys()) {
        if (scanResult.maintenanceHeldSources.length === 0 && !dueEventKeys.has(key)) {
          this.retryBackoff.delete(key);
        }
      }

      const dueEvents = scannedDueEvents.filter(({ event }) => {
        const backoff = this.retryBackoff.get(backoffKey(event));
        return (
          (backoff === undefined || backoff.nextEligibleTs <= nowMs) &&
          !this.triggerErrorRetryIsActive(event.sourceName, nowMs)
        );
      });
      const writer = this.options.createStreamWriter(this.sessionId);
      const eventResults: AutonomyTickEventResult[] = [];
      let firedEvents = 0;
      let budgetSkipped = 0;
      let fleetCooldownSkipped = 0;
      let errorCircuitSkipped = 0;
      let busySkipped = 0;
      const sourceErrors = scanResult.sourceErrors;
      let errorCount = sourceErrors.length;
      let sourceErrorCount = sourceErrors.length;
      let bookkeepingErrorCount = 0;
      const consumedEventKeys = new Set<string>();

      try {
        while (!this.stopping) {
          this.reflectionWakeStartedAt = null;
          const scannedEvent = dueEvents.find(
            ({ event }) =>
              !consumedEventKeys.has(backoffKey(event)) &&
              !this.sourceRetryIsActive(event.sourceName, this.clock.now()) &&
              !this.triggerErrorRetryIsActive(event.sourceName, this.clock.now()),
          );
          if (scannedEvent === undefined) break;

          const wakeBatch = this.buildWakeBatch(scannedEvent, dueEvents, consumedEventKeys);
          let dueEvent = wakeBatch.primary.event;
          const reflectionInterval =
            dueEvent.sourceName === "scheduled_reflection"
              ? this.describeReflectionInterval()
              : undefined;
          // A prior wake in this tick may have changed the cadence after the scan.
          // Let the next scan derive a fresh event and its due window from the new interval.
          if (
            reflectionInterval !== undefined &&
            reflectionInterval.interval_ms !== dueEvent.payload.interval_ms
          ) {
            consumedEventKeys.add(backoffKey(dueEvent));
            continue;
          }
          const sourceCategory = wakeBatch.primary.source.sourceCategory;
          const budgetCutoff = this.clock.now() - this.options.budgetWindowMs;
          // Charge a mixed batch once to its stored primary. If that source is
          // exhausted, skip only its events and select again; the other members
          // have not been consumed and may supply an eligible primary.
          const sourceLimit = this.options.maxWakesPerWindowBySource?.[dueEvent.sourceName];
          if (sourceLimit !== undefined) {
            const usage = this.options.wakeRepository.countSince(budgetCutoff, {
              triggerName: dueEvent.sourceName,
              excludePreparationFailures: true,
              excludeTurnProviderFailures: true,
            });
            if (usage >= sourceLimit) {
              const rejectedEvents = dueEvents.filter(
                ({ event }) =>
                  event.sourceName === dueEvent.sourceName &&
                  !consumedEventKeys.has(backoffKey(event)),
              );
              for (const { event } of rejectedEvents) consumedEventKeys.add(backoffKey(event));
              budgetSkipped += rejectedEvents.length;
              eventResults.push(
                ...this.eventResultsForBatch(
                  { ...wakeBatch, events: rejectedEvents },
                  {
                    status: "budget_skipped",
                    outcomeSummary:
                      "Skipped because the source's autonomy wake budget was exhausted.",
                    sourceBudget: {
                      source: dueEvent.sourceName,
                      usage,
                      limit: sourceLimit,
                      reason: "source_limit",
                    },
                  },
                ),
              );
              continue;
            }
          }

          for (const member of wakeBatch.events) {
            consumedEventKeys.add(backoffKey(member.event));
          }

          if (sourceCategory === "operational" && this.maintenanceHoldActive()) {
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "maintenance_skipped",
                outcomeSummary: "Deferred while an offline maintenance pass was active.",
              }),
            );
            continue;
          }

          const fleetAdmission = this.fleetAdmissionDecisionForBatch(
            wakeBatch,
            sourceCategory,
            this.clock.now(),
          );

          if (fleetAdmission.skipStatus !== null) {
            if (fleetAdmission.skipStatus === "error_circuit_skipped") {
              errorCircuitSkipped += wakeBatch.events.length;
            } else {
              fleetCooldownSkipped += wakeBatch.events.length;
            }

            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: fleetAdmission.skipStatus,
                outcomeSummary:
                  fleetAdmission.skipStatus === "error_circuit_skipped"
                    ? "Skipped while the durable autonomy error circuit was paused."
                    : "Skipped while the durable operational fleet cooldown was active.",
              }),
            );
            continue;
          }

          const totalWakesInWindow = this.options.wakeRepository.countSince(budgetCutoff, {
            excludePreparationFailures: true,
            excludeTurnProviderFailures: true,
          });
          const reservedContemplativeWakes = Math.min(
            this.options.maxWakesPerWindow,
            Math.max(0, Math.floor(this.options.reservedContemplativeWakesPerWindow ?? 0)),
          );
          const contemplativeWakesInWindow = this.options.wakeRepository.countSince(budgetCutoff, {
            sourceCategory: "contemplative",
            excludePreparationFailures: true,
            excludeTurnProviderFailures: true,
          });
          const reservedContemplativeSlotsRemaining = Math.max(
            0,
            reservedContemplativeWakes - contemplativeWakesInWindow,
          );
          const operationalWakeLimit =
            this.options.maxWakesPerWindow - reservedContemplativeSlotsRemaining;

          if (
            totalWakesInWindow >= this.options.maxWakesPerWindow ||
            (sourceCategory !== "contemplative" && totalWakesInWindow >= operationalWakeLimit)
          ) {
            budgetSkipped += wakeBatch.events.length;
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "budget_skipped",
                outcomeSummary: "Skipped because autonomy wake budget was exhausted.",
              }),
            );
            continue;
          }

          // Admission is synchronous: shutdown cannot begin between the gate
          // above and recording the budget slot.
          const wakeRecord = this.options.wakeRepository.record({
            trigger_name: dueEvent.sourceName,
            condition_name:
              dueEvent.sourceType === "condition"
                ? (dueEvent.sourceName as AutonomyConditionName)
                : null,
            session_id: this.sessionId,
            wake_source_type: dueEvent.sourceType,
            source_category: sourceCategory,
            selected_goal_id: selectedGoalIdForWake(dueEvent),
          });
          if (reflectionInterval !== undefined) {
            this.reflectionWakeStartedAt = wakeRecord.ts;
            dueEvent = {
              ...dueEvent,
              payload: {
                ...dueEvent.payload,
                reflection_interval: {
                  ...reflectionInterval,
                  next_due_at: wakeRecord.ts + reflectionInterval.interval_ms,
                },
              },
            };
          }
          let abandoned = false;
          const abandonForDrain = () => {
            if (abandoned) return;
            const outcomeSummary =
              "Autonomous turn did not run: shutdown drain began before turn start.";
            // Like a busy wake, retain the admitted budget slot but leave error
            // circuits, freshness bypasses and source watermarks untouched.
            this.options.wakeRepository.recordOutcome(
              wakeRecord.id,
              "not_run",
              outcomeSummary,
              null,
              ZERO_TURN_EXECUTION_COUNTS,
            );
            abandoned = true;
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "not_run",
                outcomeSummary,
                turnResultId: null,
              }),
            );
          };
          this.abandonPreparingWake = abandonForDrain;
          let autonomousWakeEntry: StreamEntry | undefined;
          let preparedEvent: { source: AutonomyWakeSource; event: DueEvent };
          let turnInput;

          try {
            autonomousWakeEntry = await writer.append({
              kind: "internal_event",
              content: {
                kind: "autonomous_wake",
                trigger_type: dueEvent.sourceType,
                source_name: dueEvent.sourceName,
                source_category: sourceCategory,
                payload: dueEvent.payload,
                ts: this.clock.now(),
              },
            });
            if (this.stopping || abandoned) {
              abandonForDrain();
              break;
            }

            const preparation = await this.prepareEvent(dueEvent);

            if (this.stopping || abandoned) {
              abandonForDrain();
              break;
            }

            if ("toolError" in preparation) {
              throw new AutonomySourcePreparationError(dueEvent.sourceName, preparation.toolError);
            }

            preparedEvent = preparation;
            turnInput = preparedEvent.source.buildTurn(preparedEvent.event);
          } catch (error) {
            if (this.stopping || abandoned) {
              abandonForDrain();
              // A failed audit append still propagates even when the drain has
              // already recorded not_run. Preserve that terminal outcome.
              if (autonomousWakeEntry === undefined) throw error;
              break;
            }
            this.abandonPreparingWake = null;
            // Install retry state before any outcome, fleet, or stream write:
            // bookkeeping failures must not turn a source error into a hot loop.
            this.scheduleSourceRetryBackoff(
              dueEvent.sourceName,
              INITIAL_PREPARATION_RETRY_BACKOFF_MS,
            );
            errorCount += 1;
            sourceErrorCount += 1;
            const preparationError =
              error instanceof AutonomySourcePreparationError
                ? error
                : new AutonomySourcePreparationError(dueEvent.sourceName, error);
            sourceErrors.push({
              sourceName: dueEvent.sourceName,
              error: formatError(preparationError),
              errorName: preparationError.name,
            });
            const outcomeSummary = `Autonomous source preparation failed: ${formatError(error)}`;
            this.options.wakeRepository.recordOutcome(
              wakeRecord.id,
              "error",
              outcomeSummary,
              null,
              ZERO_TURN_EXECUTION_COUNTS,
              { preparationFailed: true },
            );
            // Admission precedes this fallible append. Finalize the row and
            // install preparation retry spacing before propagating its failure;
            // attempting another stream write here could obscure the cause.
            if (autonomousWakeEntry === undefined) throw error;
            // No turn opened, so the admitted freshness bypass remains available.
            await writer.append({
              kind: "internal_event",
              content: {
                kind: "autonomous_action",
                trigger: dueEvent.sourceName,
                outcome_summary: outcomeSummary,
                turn_result_id: null,
                ts: this.clock.now(),
              },
            });
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "error",
                outcomeSummary,
                turnResultId: null,
                error: formatError(preparationError),
                errorName: preparationError.name,
              }),
            );
            await this.notifyError(preparationError);
            continue;
          }

          this.sourceRetryBackoff.delete(dueEvent.sourceName);
          this.abandonPreparingWake = null;

          let turnResult: TurnResult;

          try {
            turnResult = await this.options.turnOrchestrator.run({
              ...turnInput,
              sessionId: this.sessionId,
              audience: "self",
              stakes: "low",
              origin: "autonomous",
            });
          } catch (error) {
            // Drain may begin while run() is acquiring its session lock. The
            // orchestrator rejects before opening a turn in that case.
            if (error instanceof CognitionError && error.code === "BORG_SHUTTING_DOWN") {
              abandonForDrain();
              break;
            }
            const busy = error instanceof SessionBusyError;
            this.scheduleBatchRetryBackoff(wakeBatch);
            if (!busy) {
              // Failed turns leave source watermarks unlatched. Install the
              // source-name latch before fallible bookkeeping so new event ids
              // cannot bypass retry spacing even when logging fails.
              this.scheduleBatchTriggerErrorBackoff(wakeBatch);
            }
            // The error carries the whole metrics snapshot; the wake row's strict
            // schema takes only the two counts, so project before recording.
            const errorMetrics = turnExecutionMetricsFromError(error);
            const executionCounts =
              errorMetrics === null
                ? busy
                  ? ZERO_TURN_EXECUTION_COUNTS
                  : undefined
                : executionCountsForTurnResult(errorMetrics);
            const outcomeSummary = busy
              ? "Skipped autonomous turn because the session was busy."
              : `Autonomous turn failed: ${formatError(error)}`;

            await writer.append({
              kind: "internal_event",
              content: {
                kind: "autonomous_action",
                trigger: dueEvent.sourceName,
                outcome_summary: outcomeSummary,
                turn_result_id: null,
                ts: this.clock.now(),
              },
            });

            if (busy) {
              busySkipped += 1;
              this.options.wakeRepository.recordOutcome(
                wakeRecord.id,
                "busy",
                outcomeSummary,
                null,
                executionCounts,
              );
            } else {
              errorCount += 1;
              const turnProviderFailed = isLlmProviderTransportError(error);
              this.options.wakeRepository.recordOutcome(
                wakeRecord.id,
                "error",
                outcomeSummary,
                null,
                executionCounts,
                { turnProviderFailed },
              );
              // Provider failures preserve the admitted freshness allowance;
              // source retry backoff and the global error circuit still apply.
              const bypassKind = turnProviderFailed ? null : fleetAdmission.bypassKind;
              if (isGlobalCircuitFailure(error)) {
                this.updateFleetBrakeAfterGlobalError(
                  dueEvent,
                  bypassKind,
                  fleetAdmission.metadata,
                );
              } else {
                this.consumeFleetFreshnessBypass(dueEvent, bypassKind, fleetAdmission.metadata);
              }
            }
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: busy ? "busy_skipped" : "error",
                outcomeSummary,
                turnResultId: null,
                ...(busy
                  ? {}
                  : {
                      error: formatError(error),
                      errorName: error instanceof Error ? error.name : "UnknownError",
                    }),
              }),
            );
            continue;
          }

          const outcomeSummary = summarizeOutcome(turnResult.response);
          let perGoalOutcomes: Array<{ event: DueEvent; outcome: GoalWakeOutcome }>;
          let decision: ReturnType<typeof deriveAutonomousDecision>;

          try {
            perGoalOutcomes = (
              wakeBatch.goalGroups.length === 0
                ? [preparedEvent.event]
                : wakeBatch.goalGroups.map((group) => this.goalOutcomeEvent(group))
            ).map((event) => ({ event, outcome: this.evaluateGoalWakeOutcome(event, turnResult) }));
            decision = deriveAutonomousDecision(
              turnResult,
              this.options.toolDispatcher,
              perGoalOutcomes.flatMap(({ outcome }) => outcome.bases),
            );
            const wakeHeadway = decision.headwayBases.length > 0;
            const silentOutcome = decision.silentOutcome;
            // A completed turn's structural outcome is authoritative. Persist
            // fleet headway before any stream/latch/introspection bookkeeping
            // can fail and accidentally preserve an empty streak.
            this.updateFleetBrakeAfterSuccess({
              event: dueEvent,
              sourceCategory,
              deliveredOutbound: decision.decisionActs.some((act) => act.kind === "outbound_post"),
              operationalDisposition:
                silentOutcome === null ? "reset" : silentOutcome.fleetBrakeDisposition,
              bypassKind: fleetAdmission.bypassKind,
              admissionMetadata: fleetAdmission.metadata,
            });
            this.options.wakeRepository.recordOutcome(
              wakeRecord.id,
              wakeHeadway ? "headway" : "silent",
              wakeHeadway ? null : (silentOutcome?.detail ?? null),
              wakeHeadway ? decision.headwayBases : null,
              executionCountsForTurnResult(turnResult),
            );
          } catch (error) {
            this.scheduleBatchRetryBackoff(wakeBatch);
            this.scheduleBatchTriggerErrorBackoff(wakeBatch);
            const outcomeSummary = `Autonomous turn completed; bookkeeping failed: ${formatError(error)}`;
            let interruptedOutcomeError: unknown;

            try {
              this.options.wakeRepository.recordOutcome(
                wakeRecord.id,
                "interrupted",
                outcomeSummary,
                null,
                executionCountsForTurnResult(turnResult),
              );
            } catch (recordError) {
              interruptedOutcomeError = recordError;
            }

            firedEvents += 1;
            bookkeepingErrorCount += 1;
            const bookkeepingError = new AutonomyBookkeepingError(dueEvent, error);
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "bookkeeping_error",
                outcomeSummary,
                turnResultId: turnResult.agentMessageId ?? null,
                error: formatError(bookkeepingError),
                errorName: bookkeepingError.name,
              }),
            );
            await this.notifyError(bookkeepingError);
            if (interruptedOutcomeError !== undefined) {
              await this.notifyError(
                new AutonomyBookkeepingError(dueEvent, interruptedOutcomeError),
              );
            }
            continue;
          }

          firedEvents += 1;

          try {
            const autonomousActionEntry = await writer.append({
              kind: "internal_event",
              content: {
                kind: "autonomous_action",
                trigger: dueEvent.sourceName,
                outcome_summary: outcomeSummary,
                turn_result_id: turnResult.agentMessageId ?? null,
                ts: this.clock.now(),
              },
            });

            this.options.watermarkRepository.runInTransaction(() => {
              // Per-goal outcome state is load-bearing: persist it before the
              // source latches even inside the transaction. Any write failure
              // rolls the whole group back, so a retry can never be hidden by
              // a committed source latch with missing goal accounting.
              for (const { event, outcome } of perGoalOutcomes) {
                this.applyPerGoalEmptyWakeBackoff(
                  event,
                  outcome,
                  turnResult.shownGoalPresentations,
                );
              }

              for (const { source, event } of wakeBatch.events) {
                const completionEvent =
                  event.id === preparedEvent.event.id &&
                  event.sourceName === preparedEvent.event.sourceName
                    ? preparedEvent.event
                    : event;
                const completion = source.commitFired?.(completionEvent, {
                  shownOpenQuestionIds: turnResult.shownOpenQuestionIds ?? [],
                });
                if (completion?.watermark === "source_owned") continue;
                // A coalesced source did not necessarily present this goal.
                // Its executive cooldown must follow the row's presentation owner.
                if (
                  event.sourceName === "executive_focus_due" &&
                  wakeBatch.goalGroups.some(
                    (group) =>
                      group.presentation.goal_id === selectedGoalIdForWake(event) &&
                      group.presentationEvent.event.sourceName !== "executive_focus_due",
                  )
                )
                  continue;
                this.options.watermarkRepository.set(event.watermarkProcessName, this.sessionId, {
                  // Anchor future reflections to the admitted wake so an overdue
                  // interval can't be followed immediately by the next old slot.
                  lastTs:
                    event.sourceName === "scheduled_reflection"
                      ? (this.reflectionWakeStartedAt ?? event.sortTs)
                      : event.sortTs,
                  lastEntryId: event.id,
                });
              }
            });

            this.options.selfDecisionRepository?.record({
              occurredAt: autonomousActionEntry.timestamp,
              sessionId: this.sessionId,
              triggerName: dueEvent.sourceName,
              triggerType: dueEvent.sourceType,
              sourceEventId: dueEvent.id,
              fireEventId: autonomousActionEntry.id,
              decisionSummary: decision.decisionSummary,
              decisionActs: decision.decisionActs,
              decisionRationale: decision.decisionRationale,
              turnResultId: turnResult.agentMessageId ?? null,
              sourceStreamEntryIds: [autonomousWakeEntry.id, autonomousActionEntry.id],
            });

            for (const member of wakeBatch.events) {
              try {
                await member.source.onFired?.(member.event);
              } catch {
                // Best-effort: each watermark already enforces one-time
                // semantics and scan() reconciles row state as a backstop.
              }

              this.retryBackoff.delete(backoffKey(member.event));
              this.triggerErrorBackoff.delete(member.event.sourceName);
            }

            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "fired",
                outcomeSummary,
                turnResultId: turnResult.agentMessageId ?? null,
              }),
            );
          } catch (error) {
            bookkeepingErrorCount += 1;
            this.scheduleBatchRetryBackoff(wakeBatch);
            this.scheduleBatchTriggerErrorBackoff(wakeBatch);
            const bookkeepingError = new AutonomyBookkeepingError(dueEvent, error);
            eventResults.push(
              ...this.eventResultsForBatch(wakeBatch, {
                status: "bookkeeping_error",
                outcomeSummary: `Autonomous turn completed; bookkeeping failed: ${formatError(error)}`,
                turnResultId: turnResult.agentMessageId ?? null,
                error: formatError(bookkeepingError),
                errorName: bookkeepingError.name,
              }),
            );
            await this.notifyError(bookkeepingError);
          }
        }

        return {
          status: "ok",
          ts: nowMs,
          scannedSources: scanResult.scannedSources,
          ...(scanResult.maintenanceHeldSources.length === 0
            ? {}
            : {
                maintenanceHeldSources: scanResult.maintenanceHeldSources,
              }),
          dueEvents: dueEvents.length,
          firedEvents,
          budgetSkipped,
          fleetCooldownSkipped,
          errorCircuitSkipped,
          busySkipped,
          droppedIntervalFires: this.droppedIntervalFiresForActiveTick,
          errorCount,
          sourceErrorCount,
          ...(sourceErrors.length === 0 ? {} : { sourceErrors }),
          bookkeepingErrorCount,
          events: eventResults,
        };
      } finally {
        this.reflectionWakeStartedAt = null;
        this.abandonPreparingWake = null;
        writer.close();
      }
    } finally {
      this.pruneWakeRecords();
    }
  }

  private evaluateGoalWakeOutcome(event: DueEvent, turnResult: TurnResult): GoalWakeOutcome {
    const attributionSnapshot = namedGoalSnapshot(event);
    const parsedBackoffConcern = goalConcernPayload(event);
    const backoffConcern =
      event.sourceName === "goal_followup_due" && !this.respectGoalFollowupStaleBackoff
        ? null
        : parsedBackoffConcern;
    if (attributionSnapshot === null) {
      return {
        bases: [],
        backoffConcern,
      };
    }

    const currentGoal =
      this.options.goalsRepository?.get(
        attributionSnapshot.goalId as Parameters<GoalsRepository["get"]>[0],
      ) ?? null;
    const currentLastProgressTs =
      currentGoal?.last_progress_ts ?? attributionSnapshot.lastProgressTs;
    const progressedDuringTurn = goalProgressAdvanced({
      before: attributionSnapshot.lastProgressTs,
      after: currentLastProgressTs,
    });
    const statusChangedToClosed =
      attributionSnapshot.status !== null &&
      attributionSnapshot.status === "active" &&
      currentGoal !== null &&
      currentGoal.status !== attributionSnapshot.status;
    const closedByTurn =
      statusChangedToClosed &&
      (goalRetiredByTurnTool(turnResult, attributionSnapshot.goalId) ||
        goalRetiredByTurnReflection(turnResult, attributionSnapshot.goalId));
    const goalId = attributionSnapshot.goalId;
    const bases = [
      ...(progressedDuringTurn ? [`progress recorded on ${goalId}`] : []),
      ...(closedByTurn ? [`goal ${goalId} retired by this turn`] : []),
    ];

    return {
      bases,
      backoffConcern,
    };
  }

  private applyPerGoalEmptyWakeBackoff(
    event: DueEvent,
    outcome: GoalWakeOutcome,
    presentations: readonly GoalPresentation[] | undefined,
  ): void {
    const concern = outcome.backoffConcern;
    if (concern === null) return;
    const presentation = presentations?.find((goal) => goal.goalId === concern.goalId);
    // Actual turns report even an empty set. Legacy custom runners without
    // presentation metadata retain timestamp-only bookkeeping, never a guessed generation.
    if (presentations !== undefined && presentation === undefined) return;
    const currentGoal = this.options.goalsRepository?.get(concern.goalId as GoalId) ?? null;

    if (
      currentGoal?.status === "blocked" ||
      (event.sourceName === "goal_followup_due" && !this.respectGoalFollowupStaleBackoff)
    ) {
      return;
    }

    const processName = getExecutiveFocusGoalStaleBackoffProcessName(concern.goalId);

    if (outcome.bases.length > 0) {
      this.options.watermarkRepository.reset(processName, this.sessionId);
      return;
    }

    const previousBackoff = this.options.watermarkRepository.get(processName, this.sessionId);
    const progressSincePreviousBackoff =
      previousBackoff !== null &&
      concern.lastProgressTs !== null &&
      concern.lastProgressTs >= previousBackoff.updatedAt;
    const previousMetadata = readExecutiveFocusGoalStaleBackoffMetadata(previousBackoff);
    const previousEmptyCount = progressSincePreviousBackoff ? 0 : previousMetadata.empty_count;
    // An absent event key means no action path was available for this wake; it
    // is not evidence that the last structural topology should be forgotten.
    // Preserving it prevents rolling-cap/unavailable intervals from turning a
    // later return to the same topology into another migration retry.
    const actionAvailabilityKey =
      event.goalStaleBackoffActionAvailabilityKey ?? previousMetadata.action_availability_key;

    this.options.watermarkRepository.set(processName, this.sessionId, {
      lastTs: event.sortTs,
      lastEntryId: event.id,
      metadata: {
        empty_count: previousEmptyCount + 1,
        ...(presentation === undefined ? {} : { input_generation: presentation.inputGeneration }),
        ...(actionAvailabilityKey === undefined
          ? {}
          : {
              action_availability_key: actionAvailabilityKey,
            }),
      },
    });
  }

  private fleetAdmissionDecision(
    event: DueEvent,
    sourceCategory: AutonomyWakeSourceCategory,
    nowMs: number,
  ): FleetAdmissionDecision {
    if (!this.fleetBrakeOptions.enabled) {
      return {
        skipStatus: null,
        bypassKind: null,
        metadata: null,
      };
    }

    const metadata = this.readFleetBrakeState({ notifyError: true });
    const errorPausedUntil = fleetBrakeErrorPausedUntilMs(metadata, this.fleetBrakeOptions);

    if (errorPausedUntil !== null && nowMs < errorPausedUntil) {
      return {
        skipStatus: "error_circuit_skipped",
        bypassKind: null,
        metadata,
      };
    }

    if (sourceCategory !== "operational") {
      return {
        skipStatus: null,
        bypassKind: null,
        metadata,
      };
    }

    const cooldownUntil = fleetBrakeCooldownUntilMs(metadata, this.fleetBrakeOptions);

    if (cooldownUntil === null || nowMs >= cooldownUntil) {
      return {
        skipStatus: null,
        bypassKind: null,
        metadata,
      };
    }

    const deadlineTs = structuralDeadlineTimestamp(event);

    if (deadlineTs !== null && deadlineTs <= cooldownUntil) {
      return {
        skipStatus: null,
        bypassKind: "deadline",
        metadata,
      };
    }

    const stateTs = event.stateTs;
    const freshConcern =
      typeof stateTs === "number" &&
      Number.isFinite(stateTs) &&
      stateTs > metadata.streak_anchor_ts;

    if (freshConcern && metadata.bypass_count < this.fleetBrakeOptions.freshnessBypassCap) {
      return {
        skipStatus: null,
        bypassKind: "freshness",
        metadata,
      };
    }

    return {
      skipStatus: "fleet_cooldown_skipped",
      bypassKind: null,
      metadata,
    };
  }

  private fleetAdmissionDecisionForBatch(
    batch: WakeBatch,
    sourceCategory: AutonomyWakeSourceCategory,
    nowMs: number,
  ): FleetAdmissionDecision {
    const deadlineTimestamps = batch.events.flatMap(({ event }) => {
      const timestamp = structuralDeadlineTimestamp(event);
      return timestamp === null ? [] : [timestamp];
    });
    const stateTimestamps = batch.events.flatMap(({ event }) =>
      event.stateTs === undefined ? [] : [event.stateTs],
    );
    const earliestDeadline =
      deadlineTimestamps.length === 0 ? null : Math.min(...deadlineTimestamps);
    const freshestState = stateTimestamps.length === 0 ? undefined : Math.max(...stateTimestamps);
    const admissionEvent =
      earliestDeadline === null && freshestState === undefined
        ? batch.primary.event
        : {
            ...batch.primary.event,
            ...(freshestState === undefined ? {} : { stateTs: freshestState }),
            ...(earliestDeadline === null
              ? {}
              : {
                  payload: {
                    ...batch.primary.event.payload,
                    target_at: earliestDeadline,
                  },
                }),
          };

    return this.fleetAdmissionDecision(admissionEvent, sourceCategory, nowMs);
  }

  private updateFleetBrakeAfterSuccess(input: {
    event: DueEvent;
    sourceCategory: AutonomyWakeSourceCategory;
    deliveredOutbound: boolean;
    operationalDisposition: FleetBrakeOperationalWakeDisposition;
    bypassKind: FleetAdmissionDecision["bypassKind"];
    admissionMetadata: FleetBrakeMetadata | null;
  }): void {
    if (!this.fleetBrakeOptions.enabled) {
      return;
    }

    const nowMs = this.clock.now();
    const current = input.admissionMetadata ?? emptyFleetBrakeMetadata();
    let next: FleetBrakeMetadata;

    if (input.sourceCategory === "operational") {
      next = fleetBrakeMetadataAfterOperationalWake(current, {
        disposition: input.operationalDisposition,
        nowMs,
        freshnessBypass: input.bypassKind === "freshness",
      });
    } else {
      next = {
        ...current,
        error_streak: 0,
        last_error_ts: 0,
      };

      if (input.deliveredOutbound) {
        next.empty_streak = 0;
        next.streak_anchor_ts = 0;
        next.bypass_count = 0;
      }
    }

    this.writeFleetBrakeState(input.event, next, nowMs);
  }

  private updateFleetBrakeAfterGlobalError(
    event: DueEvent,
    bypassKind: FleetAdmissionDecision["bypassKind"],
    admissionMetadata: FleetBrakeMetadata | null | undefined,
  ): void {
    if (!this.fleetBrakeOptions.enabled) {
      return;
    }

    const nowMs = this.clock.now();
    const current = admissionMetadata ?? this.readFleetBrakeState({ notifyError: true });

    this.writeFleetBrakeState(
      event,
      {
        ...current,
        error_streak: current.error_streak + 1,
        last_error_ts: nowMs,
        bypass_count: current.bypass_count + (bypassKind === "freshness" ? 1 : 0),
      },
      nowMs,
    );
  }

  private consumeFleetFreshnessBypass(
    event: DueEvent,
    bypassKind: FleetAdmissionDecision["bypassKind"],
    admissionMetadata: FleetBrakeMetadata | null | undefined,
  ): void {
    if (!this.fleetBrakeOptions.enabled || bypassKind !== "freshness") {
      return;
    }

    const nowMs = this.clock.now();
    const current = admissionMetadata ?? this.readFleetBrakeState({ notifyError: true });

    this.writeFleetBrakeState(
      event,
      {
        ...current,
        bypass_count: current.bypass_count + 1,
      },
      nowMs,
    );
  }

  private readFleetBrakeState(options: { notifyError?: boolean } = {}): FleetBrakeMetadata {
    const notify =
      options.notifyError === true ? (error: unknown) => void this.notifyError(error) : undefined;

    try {
      return readFleetBrakeMetadata(
        this.options.watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, this.sessionId),
        notify,
      );
    } catch (error) {
      notify?.(error);
      return emptyFleetBrakeMetadata();
    }
  }

  private writeFleetBrakeState(event: DueEvent, metadata: FleetBrakeMetadata, nowMs: number): void {
    this.options.watermarkRepository.set(FLEET_BRAKE_PROCESS_NAME, this.sessionId, {
      lastTs: nowMs,
      lastEntryId: event.id,
      metadata,
    });
  }

  private runTrackedTick(
    options: {
      notifyObserver?: boolean;
    } = {},
  ): Promise<TickResult> {
    const existing = this.activeTick;

    if (existing !== null) {
      return existing;
    }

    const notifyObserver = options.notifyObserver ?? false;
    // Scoped to the tick that is about to start, so the count on the page is
    // this freeze's cost rather than every freeze since the interval armed --
    // the running total is reported separately.
    this.droppedIntervalFiresForActiveTick = 0;
    const promise = (async () => {
      try {
        const result = await this.tickOnce();

        if (notifyObserver) {
          await this.notifyTick(result);
        }

        return result;
      } catch (error) {
        if (notifyObserver) {
          await this.notifyError(error);
        }

        throw error;
      }
    })().finally(() => {
      if (this.activeTick === promise) {
        this.activeTick = null;
      }
    });

    this.activeTick = promise;
    return promise;
  }

  private orderDueEventsForAdmission(
    events: ScannedDueEvents["events"],
    nowMs: number,
  ): ScannedDueEvents["events"] {
    const scheduledWakes: Array<{ candidate: ScannedDueEvent; fireAt: number }> = [];
    const remainingEvents: ScannedDueEvent[] = [];

    // Due self-scheduled times get first admission on every tick. Preserve the
    // existing order for equal fire times and all other sources; the normal
    // backoff, fleet brake, and budget checks still decide whether a wake runs.
    for (const candidate of events) {
      const fireAt = candidate.event.payload.fire_at;

      if (
        candidate.event.sourceName === "scheduled_wake" &&
        typeof fireAt === "number" &&
        Number.isFinite(fireAt) &&
        fireAt <= nowMs
      ) {
        scheduledWakes.push({ candidate, fireAt });
      } else {
        remainingEvents.push(candidate);
      }
    }

    scheduledWakes.sort((left, right) => left.fireAt - right.fireAt);
    return [...scheduledWakes.map(({ candidate }) => candidate), ...remainingEvents];
  }

  private orderDueEventsForRecoveryProbe(
    events: ScannedDueEvents["events"],
    nowMs: number,
  ): ScannedDueEvents["events"] {
    if (!this.fleetBrakeOptions.enabled) {
      return events;
    }

    const metadata = this.readFleetBrakeState();
    const pausedUntil = fleetBrakeErrorPausedUntilMs(metadata, this.fleetBrakeOptions);

    if (pausedUntil === null || nowMs < pausedUntil) {
      return events;
    }

    return [...events].sort((left, right) => {
      const recoveryRank = (candidate: (typeof events)[number]): number => {
        if (candidate.source.sourceCategory === "contemplative") {
          return 0;
        }

        return this.retryBackoff.has(backoffKey(candidate.event)) ||
          this.triggerErrorBackoff.has(candidate.event.sourceName)
          ? 2
          : 1;
      };
      const leftRank = recoveryRank(left);
      const rightRank = recoveryRank(right);

      return (
        leftRank - rightRank ||
        left.event.sortTs - right.event.sortTs ||
        left.event.id.localeCompare(right.event.id)
      );
    });
  }

  private maintenanceHoldActive(): boolean {
    const startedAt = this.options.maintenancePassStartedAt?.();
    return startedAt != null && this.clock.now() < startedAt + MAX_MAINTENANCE_HOLD_MS;
  }

  private async scanDueEvents(): Promise<ScannedDueEvents> {
    const dueEvents: Array<{ source: AutonomyWakeSource; event: DueEvent }> = [];
    const sourceErrors: NonNullable<TickResult["sourceErrors"]> = [];
    const scannedSources: TickResult["scannedSources"] = [];
    const maintenanceHeldSources: NonNullable<TickResult["maintenanceHeldSources"]> = [];

    for (const source of this.options.sources) {
      if (this.stopping) break;
      if (source.sourceCategory === "operational" && this.maintenanceHoldActive()) {
        maintenanceHeldSources.push(source.name);
        continue;
      }
      if (
        this.sourceRetryIsActive(source.name, this.clock.now()) ||
        this.triggerErrorRetryIsActive(source.name, this.clock.now())
      ) {
        continue;
      }

      let events: DueEvent[];
      scannedSources.push(source.name);

      try {
        events = await source.scan();
      } catch (error) {
        this.scheduleSourceRetryBackoff(source.name);
        const sourceError = new AutonomySourcePreparationError(source.name, error);
        sourceErrors.push({
          sourceName: source.name,
          error: formatError(sourceError),
          errorName: sourceError.name,
        });
        await this.notifyError(sourceError);
        continue;
      }

      if (events.length === 0) {
        this.sourceRetryBackoff.delete(source.name);
      }

      for (const event of events) {
        dueEvents.push({
          source,
          event,
        });
      }
    }

    return {
      events: dueEvents.sort(
        (left, right) =>
          left.event.sortTs - right.event.sortTs || left.event.id.localeCompare(right.event.id),
      ),
      sourceErrors,
      scannedSources,
      maintenanceHeldSources,
    };
  }

  private pruneWakeRecords(): void {
    this.options.wakeRepository.prune(
      this.clock.now() - this.options.budgetWindowMs - WAKE_PRUNE_SAFETY_BUFFER_MS,
    );
  }

  private async prepareEvent(dueEvent: DueEvent) {
    const timeoutMs = this.options.preparationMaxElapsedMs ?? 300_000;
    const deadlineAt = this.clock.now() + timeoutMs;
    const startedAt = performance.now();
    let outcome = "failed";
    try {
      const prepared = await runWithDeadline({
        timeoutMs,
        timeoutError: () => new TimeoutBudgetExceeded(timeoutMs),
        run: (signal) => this.prepareEventWithBudget(dueEvent, { deadlineAt, signal }),
      });
      outcome = "toolError" in prepared ? "failed" : "completed";
      return prepared;
    } catch (error) {
      outcome = error instanceof TimeoutBudgetExceeded ? "timed_out" : "failed";
      if (error instanceof TimeoutBudgetExceeded) return { toolError: error.message };
      throw error;
    } finally {
      this.options.tracer?.emit("autonomy.preparation.completed", {
        turnId: dueEvent.id,
        session_id: this.sessionId,
        source: dueEvent.sourceName,
        eventId: dueEvent.id,
        budgetMs: timeoutMs,
        elapsedMs: Math.max(0, performance.now() - startedAt),
        outcome,
      });
    }
  }

  private async prepareEventWithBudget(
    dueEvent: DueEvent,
    budget: { deadlineAt: number; signal: AbortSignal },
  ): Promise<
    | {
        source: AutonomyWakeSource;
        event: DueEvent;
      }
    | {
        toolError: string;
      }
  > {
    const prepared = await this.prepareSourceEvent(dueEvent, budget);

    if ("toolError" in prepared) {
      return prepared;
    }

    // The journal is the only place the entity narrates its own acts to itself,
    // and it is write-only on live turns. Carry the latest entry into every
    // autonomous wake rather than one trigger kind, so a wake that acts can see
    // what the previous acting wake recorded.
    const priorSelfThought = this.options.trainOfThoughtRepository?.get() ?? null;

    if (priorSelfThought === null) {
      return prepared;
    }

    return {
      source: prepared.source,
      event: {
        ...prepared.event,
        payload: {
          ...prepared.event.payload,
          prior_self_thought: {
            text: priorSelfThought.text,
            updated_at: priorSelfThought.updated_at,
            self_entity_id: priorSelfThought.self_entity_id,
            ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
          },
        },
      },
    };
  }

  private async prepareSourceEvent(
    dueEvent: DueEvent,
    budget: { deadlineAt: number; signal: AbortSignal },
  ): Promise<
    | {
        source: AutonomyWakeSource;
        event: DueEvent;
      }
    | {
        toolError: string;
      }
  > {
    const source = this.options.sources.find((entry) => entry.name === dueEvent.sourceName);

    if (source === undefined) {
      return {
        toolError: `Unknown autonomy source: ${dueEvent.sourceName}`,
      };
    }

    const provenance = {
      source_name: dueEvent.sourceName,
      event_id: dueEvent.id,
    };

    switch (dueEvent.sourceName) {
      case "commitment_expiring": {
        const result = await this.options.toolDispatcher.dispatch({
          toolName: "tool.commitments.list",
          input: {},
          origin: "autonomous",
          sessionId: this.sessionId,
          provenance,
          ...budget,
          timeoutPolicy: {
            timeoutMs: this.prepToolTimeoutMs,
            maxTimeoutMs: this.options.prepToolMaxTimeoutMs ?? 300_000,
          },
        });

        if (!result.ok) {
          return {
            toolError: result.error,
          };
        }

        const output = result.output as {
          commitments: unknown[];
        };

        return {
          source,
          event: {
            ...dueEvent,
            payload: {
              ...dueEvent.payload,
              active_commitments: output.commitments,
            },
          },
        };
      }

      case "open_question_dormant": {
        const payload = dueEvent.payload as OpenQuestionDormantPayload;
        const preparedQuestions = [];
        for (const question of [payload, ...(payload.additional_questions ?? [])]) {
          budget.signal.throwIfAborted();
          // Do not sacrifice completed preparation to a search with only the
          // tail of the shared deadline left. Unprepared questions keep their
          // source-owned watermarks unset and remain eligible for the next wake.
          if (
            preparedQuestions.length > 0 &&
            budget.deadlineAt - this.clock.now() < this.prepToolTimeoutMs
          ) {
            break;
          }
          const result = await this.options.toolDispatcher.dispatch({
            toolName: "tool.episodic.search",
            input: { query: question.question, limit: 5 },
            origin: "autonomous",
            sessionId: this.sessionId,
            provenance,
            ...budget,
            timeoutPolicy: {
              timeoutMs: this.prepToolTimeoutMs,
              maxTimeoutMs: this.options.prepToolMaxTimeoutMs ?? 300_000,
            },
          });
          if (!result.ok) return { toolError: result.error };
          const output = result.output as { episodes: unknown[] };
          preparedQuestions.push({ ...question, related_episodes: output.episodes });
        }
        return {
          source,
          event: {
            ...dueEvent,
            payload: {
              ...preparedQuestions[0],
              ...(payload.additional_questions === undefined
                ? {}
                : {
                    additional_questions: preparedQuestions.slice(1),
                  }),
            },
          },
        };
      }

      case "scheduled_reflection": {
        const result = await this.options.toolDispatcher.dispatch({
          toolName: "tool.identityEvents.listForCognition",
          input: {
            limit: 10,
          },
          origin: "autonomous",
          sessionId: this.sessionId,
          provenance,
          ...budget,
          timeoutPolicy: {
            timeoutMs: this.prepToolTimeoutMs,
            maxTimeoutMs: this.options.prepToolMaxTimeoutMs ?? 300_000,
          },
        });

        if (!result.ok) {
          return {
            toolError: result.error,
          };
        }

        const output = result.output as {
          events: unknown[];
        };
        return {
          source,
          event: {
            ...dueEvent,
            payload: {
              ...dueEvent.payload,
              recent_identity_events: output.events,
            },
          },
        };
      }
      default:
        return {
          source,
          event: dueEvent,
        };
    }
  }

  private async runScheduledTick(): Promise<void> {
    try {
      await this.runTrackedTick({
        notifyObserver: true,
      });
    } catch {
      // Scheduled ticks report failures through notifyError; the interval loop
      // should not surface an unhandled rejection.
    }
  }

  private async notifyTick(result: TickResult): Promise<void> {
    try {
      await this.observer?.onTick?.(result);
    } catch (error) {
      await this.notifyError(error);
    }
  }

  private async notifyError(error: unknown): Promise<void> {
    await this.failureReports.report(() => this.observer?.onError?.(error));
  }

  private scheduleRetryBackoff(dueEvent: DueEvent): void {
    const key = backoffKey(dueEvent);
    const previousBackoff = this.retryBackoff.get(key);
    const delayMs =
      previousBackoff === undefined
        ? INITIAL_RETRY_BACKOFF_MS
        : Math.min(previousBackoff.delayMs * 2, MAX_RETRY_BACKOFF_MS);

    this.retryBackoff.set(key, {
      sourceName: dueEvent.sourceName,
      eventId: dueEvent.id,
      delayMs,
      nextEligibleTs: this.clock.now() + delayMs,
    });
  }

  private triggerErrorRetryIsActive(
    sourceName: AutonomyWakeSource["name"],
    nowMs: number,
  ): boolean {
    const backoff = this.triggerErrorBackoff.get(sourceName);

    return backoff !== undefined && backoff.nextEligibleTs > nowMs;
  }

  private scheduleBatchTriggerErrorBackoff(batch: WakeBatch): void {
    const sourceNames = new Set(batch.events.map(({ event }) => event.sourceName));

    for (const sourceName of sourceNames) {
      this.scheduleTriggerErrorBackoff(sourceName);
    }
  }

  private scheduleTriggerErrorBackoff(sourceName: AutonomyWakeSource["name"]): void {
    const previousBackoff = this.triggerErrorBackoff.get(sourceName);
    const delayMs =
      previousBackoff === undefined
        ? INITIAL_RETRY_BACKOFF_MS
        : Math.min(previousBackoff.delayMs * 2, MAX_RETRY_BACKOFF_MS);

    this.triggerErrorBackoff.set(sourceName, {
      delayMs,
      nextEligibleTs: this.clock.now() + delayMs,
    });
  }

  private sourceRetryIsActive(sourceName: AutonomyWakeSource["name"], nowMs: number): boolean {
    const backoff = this.sourceRetryBackoff.get(sourceName);

    return backoff !== undefined && backoff.nextEligibleTs > nowMs;
  }

  private scheduleSourceRetryBackoff(
    sourceName: AutonomyWakeSource["name"],
    initialDelayMs = INITIAL_RETRY_BACKOFF_MS,
  ): void {
    const previousBackoff = this.sourceRetryBackoff.get(sourceName);
    const delayMs =
      previousBackoff === undefined || previousBackoff.initialDelayMs !== initialDelayMs
        ? initialDelayMs
        : Math.min(previousBackoff.delayMs * 2, MAX_RETRY_BACKOFF_MS);

    this.sourceRetryBackoff.set(sourceName, {
      initialDelayMs,
      delayMs,
      nextEligibleTs: this.clock.now() + delayMs,
    });
  }
}
