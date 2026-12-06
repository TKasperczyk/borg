import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { autonomyMigrations } from "../../autonomy/migrations.js";
import {
  REFLECTION_HOUR_MS,
  ReflectionIntervalRepository,
} from "../../autonomy/reflection-interval.js";
import { createScheduledReflectionTrigger } from "../../autonomy/triggers/scheduled-reflection.js";
import { resolveFinalizerNonTerminalTools } from "../../cognition/deliberation/autonomous-finalizer-tools.js";
import { DEFAULT_CONFIG } from "../../config/index.js";
import {
  composeMigrations,
  openDatabase,
  type SqliteDatabase,
} from "../../storage/sqlite/index.js";
import {
  StreamWatermarkRepository,
  StreamWriter,
  streamWatermarkMigrations,
} from "../../stream/index.js";
import { ManualClock } from "../../util/clock.js";
import { ToolDispatcher } from "../dispatcher.js";
import {
  createReflectionIntervalTools,
  REFLECTION_INTERVAL_TOOL_NAMES,
} from "./reflection-interval.js";

const [GET, SET, CLEAR] = REFLECTION_INTERVAL_TOOL_NAMES;
const ONE_AND_A_HALF_HOURS = (3 * REFLECTION_HOUR_MS) / 2;
const TWO_HOURS = 2 * REFLECTION_HOUR_MS;
const THREE_HOURS = 3 * REFLECTION_HOUR_MS;
const WAKE_LIMIT = 25;
const NOW = 1_800_000_000_000;

describe("reflection interval tools", () => {
  let directory: string;
  let db: SqliteDatabase | undefined;

  afterEach(() => {
    db?.close();
    db = undefined;
    rmSync(directory, { recursive: true, force: true });
  });

  it("enforces operator bounds and reads the durable history across turns and restart", async () => {
    directory = mkdtempSync(join(tmpdir(), "borg-reflection-tools-"));
    const clock = new ManualClock(NOW);
    const config = DEFAULT_CONFIG.autonomy.triggers.scheduledReflection;
    const wakeBudget = { ...DEFAULT_CONFIG.autonomy, maxWakesPerWindow: WAKE_LIMIT };

    function openTools(minIntervalMs = config.minIntervalMs) {
      db?.close();
      db = openDatabase(join(directory, "borg.db"), {
        migrations: composeMigrations(autonomyMigrations, streamWatermarkMigrations),
      });
      const repository = new ReflectionIntervalRepository({ db, clock });
      const trigger = createScheduledReflectionTrigger({
        clock,
        watermarkRepository: new StreamWatermarkRepository({ db, clock }),
        intervalMs: config.intervalMs,
        intervalControl: { ...config, enabled: true, minIntervalMs, repository },
      });
      const { get, set, clear } = createReflectionIntervalTools({
        repository,
        describeInterval: () => trigger.describeInterval(),
        minIntervalMs,
        maxIntervalMs: config.maxIntervalMs,
        wakeBudget,
      });
      const dispatcher = new ToolDispatcher({
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: directory, sessionId, clock }),
      })
        .register(get)
        .register(set)
        .register(clear);
      return { dispatcher, set };
    }

    const { dispatcher, set } = openTools();
    for (const turnOrigin of ["user", "autonomous"] as const) {
      const tools = resolveFinalizerNonTerminalTools({ dispatcher, turnOrigin });
      expect(tools.map((tool) => tool.name)).toEqual([...REFLECTION_INTERVAL_TOOL_NAMES]);
    }
    const conversation = { origin: "deliberator", turnId: "turn_conversation" } as const;
    const wake = { origin: "autonomous", turnId: "turn_wake" } as const;
    const reason = "  Chcę częściej mieć czas na namysł.  ";
    expect(await dispatcher.dispatch({ ...conversation, toolName: GET, input: {} })).toMatchObject({
      ok: true,
      output: {
        state: {
          source: "operator_default",
          interval_display: "4h",
          wake_budget: {
            window_ms: wakeBudget.budgetWindowMs,
            max_wakes: WAKE_LIMIT,
            estimated_reflections: 6,
            other_wake_slots: 19,
          },
        },
        history: [],
      },
    });
    const readableBounds = `1h (${config.minIntervalMs} ms) and 24h (${config.maxIntervalMs} ms)`;
    for (const interval_ms of [
      config.minIntervalMs - 1,
      config.maxIntervalMs + 1,
      config.minIntervalMs - 0.5,
      config.maxIntervalMs + 0.5,
    ]) {
      const result = await dispatcher.dispatch({
        ...conversation,
        toolName: SET,
        input: { interval_ms, reason },
      });
      expect(result).toMatchObject({
        ok: false,
        errorCode: "TOOL_INPUT_INVALID",
        error: expect.stringContaining(readableBounds),
      });
    }
    for (const interval_ms of [config.minIntervalMs, config.maxIntervalMs]) {
      expect(set.inputSchema.safeParse({ interval_ms, reason }).success).toBe(true);
    }

    expect(
      await dispatcher.dispatch({
        ...conversation,
        toolName: SET,
        input: { interval_ms: TWO_HOURS, reason },
      }),
    ).toMatchObject({
      ok: true,
      output: {
        state: {
          interval_ms: TWO_HOURS,
          source: "self",
          interval_display: "2h",
          wake_budget: { estimated_reflections: 12, other_wake_slots: 13 },
        },
        change: { reason },
      },
    });

    clock.advance(1);
    const restarted = openTools(THREE_HOURS).dispatcher;
    const setChange = {
      id: 1,
      interval_ms: TWO_HOURS,
      changed_at: NOW,
      turn_id: conversation.turnId,
      reason,
      disclosure_label: { disclosure_class: "self_private" },
    };
    expect(await restarted.dispatch({ ...wake, toolName: GET, input: {} })).toMatchObject({
      ok: true,
      output: {
        state: {
          interval_ms: THREE_HOURS,
          stored_interval_ms: TWO_HOURS,
          min_interval_ms: THREE_HOURS,
          bounds_adjusted: true,
          wake_budget: { estimated_reflections: 8, other_wake_slots: 17 },
        },
        history: [setChange],
      },
    });

    const clearReason = "Wracam do poprzedniego rytmu.";
    expect(
      await restarted.dispatch({
        ...wake,
        toolName: CLEAR,
        input: { reason: clearReason },
      }),
    ).toMatchObject({
      ok: true,
      output: {
        state: {
          interval_ms: config.intervalMs,
          stored_interval_ms: null,
          source: "operator_default",
          wake_budget: { estimated_reflections: 6, other_wake_slots: 19 },
        },
        change: { id: 2, interval_ms: null, turn_id: wake.turnId, reason: clearReason },
      },
    });

    const cleared = openTools().dispatcher;
    expect(
      await cleared.dispatch({ ...conversation, toolName: GET, input: { limit: 1 } }),
    ).toMatchObject({
      ok: true,
      output: {
        state: { interval_ms: config.intervalMs, source: "operator_default" },
        history: [{ interval_ms: null, reason: clearReason }],
        next_before_id: 2,
      },
    });
    expect(
      await cleared.dispatch({ ...conversation, toolName: GET, input: { before_id: 2 } }),
    ).toMatchObject({
      ok: true,
      output: { history: [setChange], next_before_id: null },
    });
    for (const [hours, estimatedReflections] of [
      [1, 24],
      [4, 6],
      [5, 5],
      [7, 4],
      [13, 2],
      [24, 1],
    ] as const) {
      const otherWakeSlots = WAKE_LIMIT - estimatedReflections;
      expect(
        await cleared.dispatch({
          ...conversation,
          toolName: SET,
          input: { interval_ms: hours * REFLECTION_HOUR_MS, reason },
        }),
      ).toMatchObject({
        ok: true,
        output: {
          state: {
            interval_display: `${hours}h`,
            wake_budget: {
              estimated_reflections: estimatedReflections,
              other_wake_slots: otherWakeSlots,
              summary: `Reflections could use ${estimatedReflections} of ${WAKE_LIMIT} wake slots per rolling 24h window, leaving ${otherWakeSlots} for all other wakes, including goal follow-ups and dormant-question wakes.`,
            },
          },
        },
      });
    }
    for (const [interval_ms, interval_display] of [
      [ONE_AND_A_HALF_HOURS, "1h 30m"],
      [ONE_AND_A_HALF_HOURS + 1, "~1h 30m"],
    ] as const) {
      expect(
        await cleared.dispatch({
          ...conversation,
          toolName: SET,
          input: { interval_ms, reason },
        }),
      ).toMatchObject({ ok: true, output: { state: { interval_ms, interval_display } } });
    }
  });
});
