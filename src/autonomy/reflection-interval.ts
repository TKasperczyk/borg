import { z } from "zod";

import type { SqliteDatabase } from "../storage/sqlite/index.js";
import type { Clock } from "../util/clock.js";
import { formatHoursAndMinutes, MINUTE_MS } from "../util/relative-time.js";

export const REFLECTION_HOUR_MS = 60 * MINUTE_MS;

export function formatReflectionDuration(ms: number): string {
  if (ms < MINUTE_MS) return "under 1m";
  const duration = formatHoursAndMinutes(ms);
  return ms % MINUTE_MS === 0 ? duration : `~${duration}`;
}

const intervalMsSchema = z.number().int().positive();
export const reflectionIntervalConfigSchema = z
  .object({
    enabled: z.boolean().default(false),
    intervalMs: intervalMsSchema.default(4 * REFLECTION_HOUR_MS),
    minIntervalMs: intervalMsSchema.default(REFLECTION_HOUR_MS),
    maxIntervalMs: intervalMsSchema.default(24 * REFLECTION_HOUR_MS),
  })
  .refine(({ minIntervalMs, maxIntervalMs }) => minIntervalMs <= maxIntervalMs, {
    path: ["maxIntervalMs"],
    message: "Reflection interval ceiling must be at least the floor",
  });

export const reflectionIntervalStatusSchema = z.object({
  interval_ms: intervalMsSchema,
  source: z.enum(["self", "operator_default"]),
  stored_interval_ms: intervalMsSchema.nullable(),
  operator_default_ms: intervalMsSchema,
  min_interval_ms: intervalMsSchema,
  max_interval_ms: intervalMsSchema,
  bounds_adjusted: z.boolean(),
  next_due_at: z.number().nullable(),
});

export type ReflectionIntervalStatus = z.infer<typeof reflectionIntervalStatusSchema>;

export const reflectionIntervalChangeSchema = z.object({
  id: z.number().int().positive(),
  interval_ms: intervalMsSchema.nullable(),
  changed_at: z.number().int(),
  turn_id: z.string().nullable(),
  session_id: z.string(),
  reason: z.string(),
});

type ReflectionIntervalChange = z.infer<typeof reflectionIntervalChangeSchema>;

export class ReflectionIntervalRepository {
  constructor(private readonly options: { db: SqliteDatabase; clock: Clock }) {}

  storedIntervalMs(): number | null {
    const row = this.options.db
      .prepare("SELECT interval_ms FROM reflection_interval_changes ORDER BY id DESC LIMIT 1")
      .get() as Pick<ReflectionIntervalChange, "interval_ms"> | undefined;
    return row?.interval_ms ?? null;
  }

  history(limit: number, beforeId?: number): ReflectionIntervalChange[] {
    const where = beforeId === undefined ? "" : "WHERE id < ?";
    const args = beforeId === undefined ? [limit] : [beforeId, limit];
    return this.options.db
      .prepare(`SELECT * FROM reflection_interval_changes ${where} ORDER BY id DESC LIMIT ?`)
      .all(...args) as ReflectionIntervalChange[];
  }

  record(input: {
    intervalMs: number | null;
    turnId: string | null;
    sessionId: string;
    reason: string;
  }): ReflectionIntervalChange {
    return reflectionIntervalChangeSchema.parse(
      this.options.db
        .prepare(
          `
          INSERT INTO reflection_interval_changes (interval_ms, changed_at, turn_id, session_id, reason)
          VALUES (?, ?, ?, ?, ?)
          RETURNING *
        `,
        )
        .get(
          input.intervalMs,
          this.options.clock.now(),
          input.turnId,
          input.sessionId,
          input.reason,
        ),
    );
  }
}
