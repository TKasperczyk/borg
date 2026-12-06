import type { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import type { StreamWatermarkRepository } from "../../stream/index.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { DEFAULT_SESSION_ID, type EntityId, type SessionId } from "../../util/ids.js";
import type {
  ReflectionIntervalRepository,
  ReflectionIntervalStatus,
} from "../reflection-interval.js";
import type { AutonomyTrigger, DueEvent } from "../types.js";

const TRIGGER_NAME = "scheduled_reflection" as const;
const WATERMARK_PROCESS_NAME = "autonomy:scheduled-reflection";

type ScheduledReflectionPayload = {
  interval_ms: number;
  reflection_interval?: ReflectionIntervalStatus;
  recent_identity_events?: Array<Record<string, unknown>>;
  prior_self_thought?: {
    text: string;
    updated_at: number;
    self_entity_id: EntityId;
  } & ReturnType<typeof memoryDisclosurePayloadFields>;
};

export type ScheduledReflectionTriggerOptions = {
  watermarkRepository: StreamWatermarkRepository;
  intervalMs: number;
  intervalControl?: {
    enabled: boolean;
    minIntervalMs: number;
    maxIntervalMs: number;
    repository: Pick<ReflectionIntervalRepository, "storedIntervalMs">;
  };
  clock?: Clock;
  sessionId?: SessionId;
};

export type ScheduledReflectionTrigger = AutonomyTrigger<ScheduledReflectionPayload> & {
  describeInterval(activeWakeStartedAt?: number | null): ReflectionIntervalStatus;
};

export function createScheduledReflectionTrigger(
  options: ScheduledReflectionTriggerOptions,
): ScheduledReflectionTrigger {
  const clock = options.clock ?? new SystemClock();
  const sessionId = options.sessionId ?? DEFAULT_SESSION_ID;
  const initialWindowStartMs = clock.now();
  const control = options.intervalControl;
  const minIntervalMs = control?.minIntervalMs ?? options.intervalMs;
  const maxIntervalMs = control?.maxIntervalMs ?? options.intervalMs;

  function readSchedule(nowMs: number, activeWakeStartedAt?: number | null) {
    const storedInterval = control?.repository.storedIntervalMs() ?? null;
    const interval =
      storedInterval === null
        ? options.intervalMs
        : Math.min(maxIntervalMs, Math.max(minIntervalMs, storedInterval));
    const anchor =
      activeWakeStartedAt ??
      options.watermarkRepository.get(WATERMARK_PROCESS_NAME, sessionId)?.lastTs ??
      null;
    const windowStart = anchor === null ? initialWindowStartMs : anchor + interval;
    const status: ReflectionIntervalStatus = {
      interval_ms: interval,
      source: storedInterval === null ? "operator_default" : "self",
      stored_interval_ms: storedInterval,
      operator_default_ms: options.intervalMs,
      min_interval_ms: minIntervalMs,
      max_interval_ms: maxIntervalMs,
      bounds_adjusted: storedInterval !== null && interval !== storedInterval,
      next_due_at: control?.enabled === false ? null : Math.max(windowStart, nowMs),
    };
    return { windowStart, status };
  }

  return {
    name: TRIGGER_NAME,
    type: "trigger",
    sourceCategory: "contemplative",
    describeInterval(activeWakeStartedAt) {
      return readSchedule(clock.now(), activeWakeStartedAt).status;
    },
    async scan() {
      const nowMs = clock.now();
      const { windowStart, status } = readSchedule(nowMs);
      if (nowMs < windowStart) return [];

      const interval = status.interval_ms;
      const dueWindowStartMs =
        windowStart + Math.floor((nowMs - windowStart) / interval) * interval;

      return [
        {
          id: `scheduled-reflection:${dueWindowStartMs}`,
          sourceName: TRIGGER_NAME,
          sourceType: "trigger",
          watermarkProcessName: WATERMARK_PROCESS_NAME,
          sortTs: dueWindowStartMs,
          stateTs: dueWindowStartMs,
          payload: {
            interval_ms: interval,
            ...(control === undefined
              ? {}
              : { reflection_interval: { ...status, next_due_at: nowMs + interval } }),
          },
        } satisfies DueEvent<ScheduledReflectionPayload>,
      ];
    },
    async nextDueAt() {
      return readSchedule(clock.now()).status.next_due_at;
    },
    buildTurn(event) {
      return {
        audience: "self",
        stakes: "low",
        userMessage: "",
        autonomyTrigger: {
          source_name: event.sourceName,
          source_type: event.sourceType,
          event_id: event.id,
          sort_ts: event.sortTs,
          payload: event.payload,
        },
      };
    },
  };
}
