import { z } from "zod";

import {
  formatReflectionDuration,
  reflectionIntervalChangeSchema,
  reflectionIntervalStatusSchema,
  type ReflectionIntervalRepository,
  type ReflectionIntervalStatus,
} from "../../autonomy/reflection-interval.js";
import type { AutonomySchedulerOptions } from "../../autonomy/scheduler.js";
import {
  memoryDisclosureLabelMetadataSchema,
  selfPrivateMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import type { ToolDefinition, ToolInvocationContext } from "../dispatcher.js";

export const REFLECTION_INTERVAL_TOOL_NAMES = [
  "tool.reflectionInterval.get",
  "tool.reflectionInterval.set",
  "tool.reflectionInterval.clear",
] as const;

const DEFAULT_HISTORY_LIMIT = 10;
const allowedOrigins = ["autonomous", "deliberator"] as const;
const clearInputSchema = z.strictObject({ reason: z.string().min(1) });
const getInputSchema = z.strictObject({
  limit: z.number().int().positive().max(50).optional(),
  before_id: z.number().int().positive().optional(),
});
const statusSchema = reflectionIntervalStatusSchema.extend({
  interval_display: z.string(),
  next_due_at_iso: z.string().nullable(),
  wake_budget: z.object({
    window_ms: z.number().int().positive(),
    max_wakes: z.number().int().positive(),
    estimated_reflections: z.number().int().nonnegative(),
    other_wake_slots: z.number().int().nonnegative(),
    summary: z.string(),
  }),
});
const changeSchema = reflectionIntervalChangeSchema.extend({
  changed_at_iso: z.string().nullable(),
  disclosure: z.string(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
});
const getOutputSchema = z.object({
  state: statusSchema,
  history: z.array(changeSchema),
  next_before_id: z.number().int().positive().nullable(),
});
const writeOutputSchema = z.object({ state: statusSchema, change: changeSchema });

export type ReflectionIntervalToolOptions = {
  repository: ReflectionIntervalRepository;
  describeInterval: () => ReflectionIntervalStatus;
  minIntervalMs: number;
  maxIntervalMs: number;
  wakeBudget: Pick<
    AutonomySchedulerOptions,
    "budgetWindowMs" | "maxWakesPerWindow" | "maxWakesPerWindowBySource"
  >;
};

function discloseChange(change: z.infer<typeof reflectionIntervalChangeSchema>) {
  return {
    ...change,
    changed_at_iso: epochMsToIso(change.changed_at),
    ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
  };
}

export function createReflectionIntervalTools(options: ReflectionIntervalToolOptions) {
  const [getName, setName, clearName] = REFLECTION_INTERVAL_TOOL_NAMES;
  const { minIntervalMs, maxIntervalMs } = options;
  const { budgetWindowMs, maxWakesPerWindow, maxWakesPerWindowBySource } = options.wakeBudget;
  const min = `${formatReflectionDuration(minIntervalMs)} (${minIntervalMs} ms)`;
  const max = `${formatReflectionDuration(maxIntervalMs)} (${maxIntervalMs} ms)`;
  const range = `Reflection interval must be between ${min} and ${max} inclusive.`;
  const setInputSchema = clearInputSchema.extend({
    interval_ms: z
      .number()
      .min(minIntervalMs, { error: range })
      .max(maxIntervalMs, { error: range })
      .int()
      .describe(range),
  });

  function readStatus() {
    const state = options.describeInterval();
    const cadenceWakes =
      state.next_due_at === null ? 0 : Math.floor(budgetWindowMs / state.interval_ms);
    const estimatedReflections = Math.min(
      cadenceWakes,
      maxWakesPerWindow,
      maxWakesPerWindowBySource?.scheduled_reflection ?? maxWakesPerWindow,
    );
    const otherWakeSlots = maxWakesPerWindow - estimatedReflections;
    return {
      ...state,
      interval_display: formatReflectionDuration(state.interval_ms),
      next_due_at_iso: epochMsToIso(state.next_due_at),
      wake_budget: {
        window_ms: budgetWindowMs,
        max_wakes: maxWakesPerWindow,
        estimated_reflections: estimatedReflections,
        other_wake_slots: otherWakeSlots,
        summary: `Reflections would use about ${estimatedReflections} of ${maxWakesPerWindow} wake slots per rolling ${formatReflectionDuration(budgetWindowMs)} window, leaving ${otherWakeSlots} for all other wakes, including goal follow-ups and dormant-question wakes.`,
      },
    };
  }

  function recordChange(intervalMs: number | null, reason: string, context: ToolInvocationContext) {
    const change = options.repository.record({
      intervalMs,
      reason,
      sessionId: context.sessionId,
      turnId: context.turnId ?? null,
    });
    return { state: readStatus(), change: discloseChange(change) };
  }

  const writeFields = {
    allowedOrigins,
    writeScope: "write",
    outputSchema: writeOutputSchema,
    writeRecordIds: ({ change }: z.infer<typeof writeOutputSchema>) => [change.id],
  } as const;

  const get: ToolDefinition<z.infer<typeof getInputSchema>, z.infer<typeof getOutputSchema>> = {
    name: getName,
    description:
      "Read my effective scheduled reflection interval, its source, operator bounds, next due time, wake budget tradeoff, and change history. History is newest first. Pass next_before_id back as before_id to read older changes. A history row with interval_ms null cleared my setting.",
    allowedOrigins,
    writeScope: "read",
    inputSchema: getInputSchema,
    outputSchema: getOutputSchema,
    async invoke(input) {
      const limit = input.limit ?? DEFAULT_HISTORY_LIMIT;
      const changes = options.repository.history(limit + 1, input.before_id);
      const history = changes.slice(0, limit).map(discloseChange);
      return {
        state: readStatus(),
        history,
        next_before_id: changes.length > limit ? (history.at(-1)?.id ?? null) : null,
      };
    },
  };
  const set: ToolDefinition<z.infer<typeof setInputSchema>, z.infer<typeof writeOutputSchema>> = {
    ...writeFields,
    name: setName,
    description: `Set my scheduled reflection interval in milliseconds, with my reason in my own words. ${range}`,
    inputSchema: setInputSchema,
    async invoke(input, context) {
      return recordChange(input.interval_ms, input.reason, context);
    },
  };
  const clear: ToolDefinition<
    z.infer<typeof clearInputSchema>,
    z.infer<typeof writeOutputSchema>
  > = {
    ...writeFields,
    name: clearName,
    description:
      "Clear my scheduled reflection interval with my reason in my own words, returning to the operator default and keeping my change history.",
    inputSchema: clearInputSchema,
    async invoke(input, context) {
      return recordChange(null, input.reason, context);
    },
  };
  return { get, set, clear };
}
