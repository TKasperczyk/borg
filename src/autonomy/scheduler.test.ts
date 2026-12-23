import { z } from "zod";
import { join } from "node:path";

import Anthropic from "@anthropic-ai/sdk";
import { afterEach, describe, expect, it, vi } from "vitest";

import { StreamReader, StreamWatermarkRepository, StreamWriter } from "../stream/index.js";
import {
  ToolDispatcher,
  createCommitmentsListTool,
  createGoalsRetireTool,
  createIdentityEventsListForCognitionTool,
} from "../tools/index.js";
import { OUTBOUND_POST_TOOL_NAME } from "../tools/internal/outbound-post-name.js";
import { ManualClock } from "../util/clock.js";
import { DEFAULT_SESSION_ID, createSessionId, createStreamEntryId } from "../util/ids.js";
import { createOfflineTestHarness } from "../offline/test-support.js";
import { openDatabase, type SqliteDatabase } from "../storage/sqlite/index.js";
import { CognitionError, LLMError, SessionBusyError } from "../util/errors.js";
import {
  OUTBOUND_POST_DELIVERY_UNKNOWN,
  OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
  SelfDecisionRepository,
} from "../memory/self-decisions/index.js";
import { selectSelfDecisionIntrospection } from "../memory/self-decisions/projection.js";
import { TrainOfThoughtRepository } from "../memory/train-of-thought/index.js";
import type { TurnResult } from "../cognition/index.js";
import { associateTurnExecutionMetricsWithError } from "../cognition/turn-execution-metrics.js";
import { TurnSelfContextBuilder } from "../cognition/self/turn-self-context.js";
import { NOOP_TRACER } from "../tracing/tracer.js";

import {
  createCommitmentExpiringTrigger,
  createOpenQuestionDormantTrigger,
  createGoalFollowupDueTrigger,
  createScheduledReflectionTrigger,
  createScheduledWakeTrigger,
} from "./index.js";
import { ScheduledWakesRepository } from "./scheduled-wakes-repository.js";
import {
  AutonomyScheduler,
  deriveAutonomousDecision,
  deriveDecisionActs,
  goalConcernPayload,
  type AutonomySchedulerOptions,
} from "./scheduler.js";
import type { AutonomyWakeSource, TickResult } from "./types.js";
import {
  AUTONOMY_WAKE_OUTCOME_DETAIL_MAX_LENGTH,
  AutonomyWakesRepository,
} from "./wakes-repository.js";
import {
  getExecutiveFocusGoalStaleBackoffProcessName,
  goalStaleBackoffState,
} from "./executive-focus-stale-backoff.js";
import {
  DEFAULT_FLEET_BRAKE_OPTIONS,
  FLEET_BRAKE_PROCESS_NAME,
  readFleetBrakeMetadata,
  type FleetBrakeMetadata,
  type FleetBrakeOptions,
} from "./fleet-brake.js";

function createScheduler(
  options: Omit<AutonomySchedulerOptions, "budgetWindowMs" | "wakeRepository"> & {
    db: SqliteDatabase;
    budgetWindowMs?: number;
    wakeRepository?: AutonomyWakesRepository;
  },
): AutonomyScheduler {
  const { db, budgetWindowMs = 3_600_000, wakeRepository, ...schedulerOptions } = options;

  return new AutonomyScheduler({
    ...schedulerOptions,
    fleetBrake: schedulerOptions.fleetBrake ?? {
      ...DEFAULT_FLEET_BRAKE_OPTIONS,
      enabled: false,
    },
    budgetWindowMs,
    wakeRepository:
      wakeRepository ??
      new AutonomyWakesRepository({
        db,
        clock: schedulerOptions.clock,
      }),
  });
}

function createTestDueSource(
  eventId = "goal_aaaaaaaaaaaaaaaa:no-target:1000",
  sourceName: AutonomyWakeSource["name"] = "goal_followup_due",
  sourceCategory: AutonomyWakeSource["sourceCategory"] = "operational",
): AutonomyWakeSource {
  return {
    name: sourceName,
    type: "trigger",
    sourceCategory,
    async scan() {
      return [
        {
          id: eventId,
          sourceName,
          sourceType: "trigger",
          watermarkProcessName: `autonomy:test:${eventId}`,
          sortTs: 1_000,
          payload: {
            goal_id: "goal_aaaaaaaaaaaaaaaa",
          },
        },
      ];
    },
    buildTurn() {
      return {
        audience: "self",
        stakes: "low",
        userMessage: "Follow up on a goal.",
      };
    },
  };
}

function createExecutiveFocusGoalStaleSource(goalId: string): AutonomyWakeSource {
  return {
    name: "executive_focus_due",
    type: "trigger",
    sourceCategory: "operational",
    async scan() {
      return [
        {
          id: `${goalId}:stale:1000`,
          sourceName: "executive_focus_due",
          sourceType: "trigger",
          watermarkProcessName: `autonomy:test:${goalId}:stale`,
          sortTs: 1_000,
          payload: {
            reason: "goal_stale",
            selected_goal_id: goalId,
            selected_goal: {
              last_progress_ts: 500,
              status: "active",
            },
          },
        },
      ];
    },
    buildTurn() {
      return {
        audience: "self",
        stakes: "low",
        userMessage: "Revisit the stale executive-focus goal.",
      };
    },
  };
}

const TEST_FLEET_BRAKE: FleetBrakeOptions = {
  ...DEFAULT_FLEET_BRAKE_OPTIONS,
  emptyStreakThreshold: 5,
  baseCooldownMs: 100,
  cooldownMultiplier: 2,
  maxCooldownMs: 600,
  errorStreakThreshold: 3,
  errorBasePauseMs: 50,
  errorMaxPauseMs: 300,
  freshnessBypassCap: 3,
};
const EMPTY_TOOL_REGISTRY = { getDefinition: () => null };

function silentWakeOutcomeDetail(turn: TurnResult): string | undefined {
  return deriveAutonomousDecision(turn, EMPTY_TOOL_REGISTRY).silentOutcome?.detail;
}

function createStructuralTurnResult(input: {
  emissionKind: "message" | "continue_thought" | "suppressed";
  deliveredOutbound?: boolean;
  undeliveredOutboundState?: string;
  outboundCallOk?: boolean;
  retiredGoalToolId?: string;
  retiredGoalDisposition?: "done" | "superseded" | "abandoned";
  reflectionRetiredGoalIds?: TurnResult["reflectionRetiredGoalIds"];
  suppressionReason?: Extract<TurnResult["emission"], { kind: "suppressed" }>["reason"];
  finalizerRounds?: number;
  stallRetries?: number;
}): TurnResult {
  const emission: TurnResult["emission"] =
    input.emissionKind === "message"
      ? {
          kind: "message",
          content: "",
          agentMessageId: "strm_test_message" as never,
        }
      : input.emissionKind === "continue_thought"
        ? { kind: "continue_thought" }
        : { kind: "suppressed", reason: input.suppressionReason ?? "finalizer_no_output" };

  return {
    turn_id: "turn_autonomy_test",
    mode: "idle",
    path: input.emissionKind === "suppressed" ? "suppressed" : "system_1",
    response: "",
    emitted: input.emissionKind === "message",
    emission,
    thoughts: [],
    usage: {
      input_tokens: 1,
      output_tokens: 1,
      stop_reason: "end_turn",
    },
    retrievedEpisodeIds: [],
    referencedEpisodeIds: [],
    intents: [],
    toolCalls: [
      ...(input.deliveredOutbound === true || input.undeliveredOutboundState !== undefined
        ? [
            {
              callId: "toolu_outbound",
              name: OUTBOUND_POST_TOOL_NAME,
              input: {},
              output: {
                outbound: {
                  emitted: input.deliveredOutbound === true,
                  delivery_outcome:
                    input.undeliveredOutboundState === undefined
                      ? {
                          state: "delivered",
                          agent_message_id: "strm_delivered",
                        }
                      : { state: input.undeliveredOutboundState },
                },
              },
              ok: input.outboundCallOk ?? true,
              durationMs: 1,
            },
          ]
        : []),
      ...(input.retiredGoalToolId === undefined
        ? []
        : [
            {
              callId: "toolu_goal_retire",
              name: "tool.goals.retire",
              input: {
                goal_id: input.retiredGoalToolId,
                disposition: input.retiredGoalDisposition ?? "abandoned",
                reason: "Superseded.",
              },
              output: {
                status: "applied",
                goal: {
                  id: input.retiredGoalToolId,
                  status: input.retiredGoalDisposition ?? "abandoned",
                },
              },
              ok: true,
              durationMs: 1,
            },
          ]),
    ],
    finalizer_rounds: input.finalizerRounds ?? 1,
    stall_retries: input.stallRetries ?? 0,
    ...(input.reflectionRetiredGoalIds === undefined
      ? {}
      : { reflectionRetiredGoalIds: input.reflectionRetiredGoalIds }),
    agentMessageId: "strm_autonomy_test" as never,
  };
}

function createPersistentDueSource(input: {
  watermarkRepository: StreamWatermarkRepository;
  eventIds: readonly string[];
  sourceName?: AutonomyWakeSource["name"];
  sourceCategory?: AutonomyWakeSource["sourceCategory"];
  sortTs?: (eventId: string, index: number) => number;
  stateTs?: (eventId: string, index: number) => number | undefined;
  payload?: (eventId: string, index: number) => Record<string, unknown>;
  executiveGoalRank?: (eventId: string, index: number) => number;
  goalStaleBackoffActionAvailabilityKey?: string;
}): AutonomyWakeSource {
  const sourceName = input.sourceName ?? "goal_followup_due";
  const sourceCategory = input.sourceCategory ?? "operational";

  return {
    name: sourceName,
    type: "trigger",
    sourceCategory,
    async scan() {
      return input.eventIds.flatMap((eventId, index) => {
        const watermarkProcessName = `autonomy:test:persistent:${eventId}`;

        if (input.watermarkRepository.get(watermarkProcessName, DEFAULT_SESSION_ID) !== null) {
          return [];
        }

        const stateTs = input.stateTs?.(eventId, index);

        return [
          {
            id: eventId,
            sourceName,
            sourceType: "trigger" as const,
            watermarkProcessName,
            sortTs: input.sortTs?.(eventId, index) ?? index + 1,
            ...(stateTs === undefined ? {} : { stateTs }),
            ...(input.executiveGoalRank === undefined
              ? {}
              : { executiveGoalRank: input.executiveGoalRank(eventId, index) }),
            ...(input.goalStaleBackoffActionAvailabilityKey === undefined
              ? {}
              : {
                  goalStaleBackoffActionAvailabilityKey:
                    input.goalStaleBackoffActionAvailabilityKey,
                }),
            payload: input.payload?.(eventId, index) ?? {},
          },
        ];
      });
    },
    buildTurn() {
      return {
        audience: "self",
        stakes: "low",
        userMessage: "",
      };
    },
  };
}

const TEST_SELF_PRIVATE_DISCLOSURE = {
  disclosure:
    "disclosure_class=self_private private-to=unknown; I can use this internally; I do not disclose it to the current audience unless authorized",
  disclosure_label: {
    disclosure_class: "self_private",
    origin_audience_entity_ids: [],
    private_to_entity_ids: [],
    public_to_entity_ids: [],
  },
} as const;

type BatchedGoalDueSpec = {
  eventId: string;
  goalId: string;
  description: string;
  priority: number;
  targetAt: number | null;
  lastProgressTs: number | null;
  reason: "deadline" | "stale" | "both" | "goal_stale";
  rank: number;
  sortTs?: number;
};

function createBatchedGoalDueSource(input: {
  watermarkRepository: StreamWatermarkRepository;
  sourceName: "goal_followup_due" | "executive_focus_due";
  goals: readonly BatchedGoalDueSpec[];
  actionAvailabilityKey?: string;
}): AutonomyWakeSource {
  return {
    name: input.sourceName,
    type: "trigger",
    sourceCategory: "operational",
    async scan() {
      return input.goals.flatMap((goal, index) => {
        const watermarkProcessName = `autonomy:test:batch:${input.sourceName}:${goal.eventId}`;

        if (input.watermarkRepository.get(watermarkProcessName, DEFAULT_SESSION_ID) !== null) {
          return [];
        }

        const selectedGoal = {
          goal_id: goal.goalId,
          description: goal.description,
          priority: goal.priority,
          status: "active" as const,
          target_at: goal.targetAt,
          last_progress_ts: goal.lastProgressTs,
          ...TEST_SELF_PRIVATE_DISCLOSURE,
        };
        const payload =
          input.sourceName === "goal_followup_due"
            ? {
                goal_id: goal.goalId,
                selected_goal_id: goal.goalId,
                description: goal.description,
                priority: goal.priority,
                target_at: goal.targetAt,
                last_progress_ts: goal.lastProgressTs,
                selected_goal: selectedGoal,
                days_stale: 10,
                reason: goal.reason,
                ...TEST_SELF_PRIVATE_DISCLOSURE,
              }
            : {
                reason: "goal_stale",
                selected_goal_id: goal.goalId,
                selected_goal: selectedGoal,
              };

        return [
          {
            id: goal.eventId,
            sourceName: input.sourceName,
            sourceType: "trigger" as const,
            watermarkProcessName,
            sortTs: goal.sortTs ?? index + 1,
            stateTs: goal.lastProgressTs ?? undefined,
            executiveGoalRank: goal.rank,
            ...(input.actionAvailabilityKey === undefined
              ? {}
              : { goalStaleBackoffActionAvailabilityKey: input.actionAvailabilityKey }),
            payload,
          },
        ];
      });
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

function setFleetBrakeState(
  watermarkRepository: StreamWatermarkRepository,
  clock: ManualClock,
  metadata: Partial<ReturnType<typeof readFleetBrakeMetadata>>,
): void {
  watermarkRepository.set(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID, {
    lastTs: clock.now(),
    lastEntryId: "fleet-state",
    metadata: {
      empty_streak: 0,
      streak_anchor_ts: 0,
      last_wake_ts: 0,
      error_streak: 0,
      last_error_ts: 0,
      bypass_count: 0,
      ...metadata,
    },
  });
}

describe("AutonomyScheduler", () => {
  let cleanup: (() => Promise<void>) | undefined;

  afterEach(async () => {
    vi.restoreAllMocks();
    await cleanup?.();
    cleanup = undefined;
  });

  it.each([
    { goalCount: 1, timing: "before" },
    { goalCount: 2, timing: "before" },
    { goalCount: 1, timing: "after" },
    { goalCount: 2, timing: "after" },
  ])(
    "accounts for input associated $timing the real self snapshot in a $goalCount-goal wake",
    async ({ goalCount, timing }) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const store = harness.goalsRepository.presentation!;
      const goals = Array.from({ length: goalCount }, (_, index) =>
        harness.goalsRepository.add({
          description: `Goal ${index}`,
          priority: 10 - index,
          createdAt: clock.now() - 20_000,
          provenance: { kind: "manual" },
        }),
      );
      // In a batch, new input targets the secondary goal, not just the primary.
      const changed = goals[goals.length - 1]!;
      store.associateInbound(changed.id, createStreamEntryId());
      const source = createGoalFollowupDueTrigger({
        goalsRepository: harness.goalsRepository,
        watermarkRepository,
        lookaheadMs: 0,
        staleMs: 1_000,
        respectStaleBackoff: true,
        staleBackoff: {
          baseCooldownMs: 1_000,
          multiplier: 2,
          maxCooldownMs: 60_000,
          dormancyCount: 1,
        },
        clock,
      });
      const selfContext = new TurnSelfContextBuilder({
        embeddingClient: harness.embeddingClient,
        valuesRepository: harness.valuesRepository,
        goalsRepository: harness.goalsRepository,
        traitsRepository: harness.traitsRepository,
        executiveStepsRepository: harness.executiveStepsRepository,
        clock,
        tracer: NOOP_TRACER,
        goalFocusThreshold: 0,
        goalFollowupLookaheadMs: 0,
        goalFollowupStaleMs: 1_000,
      });
      let shown: readonly ReturnType<typeof store.snapshot>[] = [];
      let turns = 0;
      const runner = {
        run: vi.fn(async () => {
          turns++;
          if (turns === 1 && timing === "before") {
            clock.advance(1);
            store.associateInbound(changed.id, createStreamEntryId());
          }
          // This is inside run(), after the scheduler's former capture point.
          shown = (await selfContext.buildSelfSnapshot(null)).goalPresentations ?? [];
          if (turns === 1 && timing === "after") {
            clock.advance(1);
            store.associateInbound(changed.id, createStreamEntryId());
          }
          store.presented(shown, `wake-${turns}`);
          clock.advance(1); // completion's timestamp is later than the new input
          return {
            ...createStructuralTurnResult({ emissionKind: "suppressed" }),
            shownGoalPresentations: shown,
          };
        }),
      };
      const writer = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        goalWakeBatchMax: goalCount,
        clock,
        createStreamWriter: writer,
        watermarkRepository,
        goalsRepository: harness.goalsRepository,
        turnOrchestrator: runner,
        toolDispatcher: new ToolDispatcher({ createStreamWriter: writer, clock }),
        sources: [source],
      });

      expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, bookkeepingErrorCount: 0 });
      for (const presentation of shown) {
        expect(
          watermarkRepository.get(
            getExecutiveFocusGoalStaleBackoffProcessName(presentation.goalId),
            DEFAULT_SESSION_ID,
          )?.metadata,
        ).toMatchObject({ empty_count: 1, input_generation: presentation.inputGeneration });
      }
      const current = harness.goalsRepository.get(changed.id)!;
      expect(store.snapshot(current).inputGeneration).toBe(2);
      expect(shown.find((goal) => goal.goalId === changed.id)?.inputGeneration).toBe(
        timing === "before" ? 2 : 1,
      );
      if (timing === "before") {
        expect(store.hasNewInput(current)).toBe(false);
        expect(await source.scan()).toEqual([]);
        expect(source.dormantGoalIds!()).toContain(changed.id);
        expect(await source.nextDueAt!()).toBeNull();
        expect(await scheduler.tick()).toMatchObject({ firedEvents: 0 });
        expect(runner.run).toHaveBeenCalledOnce();
        return;
      }
      expect(store.hasNewInput(current)).toBe(true);
      expect((await source.scan()).map((event) => event.payload.goal_id)).toEqual([changed.id]);
      expect(await source.nextDueAt!()).toBe(clock.now());
      expect(source.dormantGoalIds!()).toEqual(
        goals.filter((goal) => goal.id !== changed.id).map((goal) => goal.id),
      );

      // The next wake evaluates that new generation. Without further input its
      // completion may finally apply the shared brake to this goal too.
      expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, bookkeepingErrorCount: 0 });
      expect(
        watermarkRepository.get(
          getExecutiveFocusGoalStaleBackoffProcessName(changed.id),
          DEFAULT_SESSION_ID,
        )?.metadata,
      ).toMatchObject({ empty_count: 2, input_generation: 2 });
      expect(store.hasNewInput(harness.goalsRepository.get(changed.id)!)).toBe(false);
      expect(await source.scan()).toEqual([]);
      expect(source.dormantGoalIds!()).toContain(changed.id);
      expect(runner.run).toHaveBeenCalledTimes(2);
    },
  );

  it.each(["ended", "expired"])(
    "defers operational scans without consuming state until maintenance %s",
    async (release) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const writer = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const operational = createTestDueSource("operational");
      const contemplative = createTestDueSource("scheduled", "scheduled_wake", "contemplative");
      const operationalScan = vi.spyOn(operational, "scan");
      let passStartedAt: number | null = clock.now();
      const runner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "message" })),
      };
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter: writer,
        watermarkRepository,
        toolDispatcher: new ToolDispatcher({ createStreamWriter: writer, clock }),
        turnOrchestrator: runner,
        sources: [operational, contemplative],
        maintenancePassStartedAt: () => passStartedAt,
      });
      const first = await scheduler.tick();
      expect(first).toMatchObject({ firedEvents: 1, maintenanceHeldSources: [operational.name] });
      expect(operationalScan).not.toHaveBeenCalled();
      expect(watermarkRepository.get("autonomy:test:operational", DEFAULT_SESSION_ID)).toBeNull();
      expect((await scheduler.describe()).budget.used_in_current_window).toBe(1);
      expect((await scheduler.describe()).sources).toContainEqual(
        expect.objectContaining({
          name: operational.name,
          runtime_holds: [{ kind: "maintenance", until: clock.now() + 90 * 60_000 }],
        }),
      );
      expect((await scheduler.describe()).sources).toContainEqual(
        expect.objectContaining({ name: contemplative.name, runtime_holds: [] }),
      );
      // Repeated polls do not reset the fixed pass start, charge an operational wake, or mutate its brake.
      const brakeBefore = watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID);
      await scheduler.tick();
      expect(operationalScan).not.toHaveBeenCalled();
      expect(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)).toEqual(
        brakeBefore,
      );
      if (release === "ended") passStartedAt = null;
      else clock.advance(90 * 60_000);
      expect((await scheduler.describe()).sources).toContainEqual(
        expect.objectContaining({ name: operational.name, runtime_holds: [] }),
      );
      await scheduler.tick();
      expect(operationalScan).toHaveBeenCalledOnce();
      expect(
        watermarkRepository.get("autonomy:test:operational", DEFAULT_SESSION_ID),
      ).not.toBeNull();
    },
  );

  it("rechecks maintenance after a scan and graceful stop after completed bookkeeping", async () => {
    const harness = await createOfflineTestHarness();
    cleanup = harness.cleanup;
    const clock = harness.clock;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const writer = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    let passStartedAt: number | null = null;
    const first = createTestDueSource("first");
    const second = createTestDueSource("second");
    const scan = first.scan.bind(first);
    first.scan = async () => {
      const events = await scan();
      passStartedAt = clock.now();
      return events;
    };
    const runner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "message" })),
    };
    const dispatcher = new ToolDispatcher({ createStreamWriter: writer, clock });
    const preparation = vi.spyOn(dispatcher, "dispatch");
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: writer,
      watermarkRepository,
      toolDispatcher: dispatcher,
      turnOrchestrator: runner,
      sources: [first, second],
      maintenancePassStartedAt: () => passStartedAt,
    });
    expect(await scheduler.tick()).toMatchObject({
      firedEvents: 0,
      events: [expect.objectContaining({ status: "maintenance_skipped" })],
    });
    expect(preparation).not.toHaveBeenCalled();
    expect((await scheduler.describe()).budget.used_in_current_window).toBe(0);
    passStartedAt = null;
    first.scan = scan;
    let stop: Promise<void> | undefined;
    first.onFired = async () => {
      stop = scheduler.stop();
    };
    expect(await scheduler.tick()).toMatchObject({ firedEvents: 1 });
    await stop;
    expect(runner.run).toHaveBeenCalledOnce();
    expect(watermarkRepository.get("autonomy:test:first", DEFAULT_SESSION_ID)).not.toBeNull();
    expect(watermarkRepository.get("autonomy:test:second", DEFAULT_SESSION_ID)).toBeNull();
    expect((await scheduler.tick()).status).toBe("disabled");
  });

  it("snapshots runtime holds at observed_at before asynchronous source reads", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    let maintenance: number | null = clock.now();
    const source = createTestDueSource();
    source.nextDueAt = async () => {
      clock.advance(90 * 60_000);
      maintenance = null;
      return clock.now();
    };
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter,
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
      turnOrchestrator: { run: vi.fn() },
      sources: [source],
      maintenancePassStartedAt: () => maintenance,
    });
    const observed = await scheduler.describe();
    expect(observed.observed_at).toBe(1_000_000);
    expect(observed.sources).toContainEqual(
      expect.objectContaining({
        name: source.name,
        runtime_holds: [{ kind: "maintenance", until: 6_400_000 }],
      }),
    );
    expect((await scheduler.describe()).sources).toContainEqual(
      expect.objectContaining({ name: source.name, runtime_holds: [] }),
    );
  });

  it.each([
    {
      name: "tool.openQuestions.resolve",
      scope: "write",
      ok: true,
      status: "requires_review",
      headway: true,
    },
    { name: "tool.goals.retire", scope: "write", ok: true, status: "no_op", headway: true },
    { name: "tool.journal.append", scope: "write", ok: false, status: "error", headway: false },
    { name: "tool.episodic.search", scope: "read", ok: true, status: "ok", headway: false },
    { name: OUTBOUND_POST_TOOL_NAME, scope: "write", ok: true, status: "refused", headway: false },
  ] as const)(
    "counts registered write headway: $name $status",
    async ({ name, scope, ok, status, headway }) => {
      const harness = await createOfflineTestHarness();
      cleanup = harness.cleanup;
      const clock = harness.clock;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const writer = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter: writer, clock });
      const selfDecisionRepository = new SelfDecisionRepository({ db: harness.db, clock });
      const recordIds = ["record_first", "record_second"];
      const rejectedRecordId = 0;
      const receipts = [
        ...recordIds.map((id) => {
          const ids = [id];
          return { output: { status, ids }, expectedIds: ids, idsUnrecovered: false };
        }),
        { output: undefined, expectedIds: [], idsUnrecovered: true },
        { output: { status, ids: [rejectedRecordId] }, expectedIds: [], idsUnrecovered: true },
        {
          output: { status, ids: [rejectedRecordId, ...recordIds] },
          expectedIds: recordIds,
          idsUnrecovered: true,
        },
      ];
      dispatcher.register({
        name,
        writeScope: scope,
        description: "test",
        allowedOrigins: ["autonomous"],
        inputSchema: z.unknown(),
        outputSchema: z.object({
          status: z.string(),
          ids: z.array(z.union([z.string(), z.number()])),
        }),
        writeRecordIds: ({ ids }: { ids: (string | number)[] }) => ids,
        async invoke() {
          return { status, ids: recordIds };
        },
      });
      const result = createStructuralTurnResult({ emissionKind: "suppressed" });
      result.toolCalls = receipts.map(({ output }, index) => ({
        callId: `call-${index}`,
        name,
        ok,
        input: {},
        output,
        durationMs: 1,
      }));
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter: writer,
        watermarkRepository,
        selfDecisionRepository,
        toolDispatcher: dispatcher,
        turnOrchestrator: { run: vi.fn().mockResolvedValue(result) },
        fleetBrake: TEST_FLEET_BRAKE,
        sources: [createTestDueSource()],
      });
      expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, bookkeepingErrorCount: 0 });
      const description = await scheduler.describe();
      expect(description.fleet_brake.empty_streak).toBe(headway ? 0 : 1);
      expect(description.window_wakes[0]?.headway_bases).toEqual(
        headway ? [`ok write: ${name}`] : null,
      );
      const [decision] = selfDecisionRepository.listRecentAutonomousSelfPrivate({
        sinceMs: 0,
        limit: 1,
      });
      if (name === OUTBOUND_POST_TOOL_NAME) {
        expect(decision?.decisionActs).toEqual(
          receipts.map(() => ({
            kind: "outbound_attempt",
            delivery_state: OUTBOUND_POST_DELIVERY_UNKNOWN,
            record_ids: [],
          })),
        );
        return;
      }
      expect(decision?.decisionActs).toEqual(
        headway
          ? receipts.map(({ expectedIds, idsUnrecovered }) => ({
              kind: "tool_write",
              tool_name: name,
              record_ids: expectedIds,
              ...(idsUnrecovered ? { ids_unrecovered: true } : {}),
            }))
          : [],
      );
    },
  );

  it("recognizes only the two structural per-goal empty-wake payload shapes", () => {
    const baseEvent = {
      id: "goal-event",
      sourceType: "trigger" as const,
      watermarkProcessName: "autonomy:test:goal-event",
      sortTs: 1_000,
    };

    expect(
      goalConcernPayload({
        ...baseEvent,
        sourceName: "goal_followup_due",
        payload: {
          goal_id: "goal_aaaaaaaaaaaaaaaa",
          last_progress_ts: null,
        },
      }),
    ).toEqual({
      goalId: "goal_aaaaaaaaaaaaaaaa",
      lastProgressTs: null,
      status: null,
    });
    expect(
      goalConcernPayload({
        ...baseEvent,
        sourceName: "executive_focus_due",
        payload: {
          reason: "goal_stale",
          selected_goal_id: "goal_bbbbbbbbbbbbbbbb",
          selected_goal: { last_progress_ts: 900 },
        },
      }),
    ).toEqual({
      goalId: "goal_bbbbbbbbbbbbbbbb",
      lastProgressTs: 900,
      status: null,
    });
    expect(
      goalConcernPayload({
        ...baseEvent,
        sourceName: "executive_focus_due",
        payload: {
          reason: "step_due",
          selected_goal_id: "goal_bbbbbbbbbbbbbbbb",
          selected_goal: { last_progress_ts: 900 },
        },
      }),
    ).toBeNull();
    expect(
      goalConcernPayload({
        ...baseEvent,
        sourceName: "goal_followup_due",
        payload: { goal_id: "goal_aaaaaaaaaaaaaaaa" },
      }),
    ).toBeNull();
  });

  it("derives emission headway and delivery acts from the same structural decision", () => {
    const message = createStructuralTurnResult({ emissionKind: "message" });
    const continued = createStructuralTurnResult({ emissionKind: "continue_thought" });
    const outbound = createStructuralTurnResult({
      emissionKind: "suppressed",
      deliveredOutbound: true,
    });
    const unconfirmed = {
      ...outbound,
      toolCalls: outbound.toolCalls.map((call) => ({
        ...call,
        output: { outbound: { emitted: true } },
      })),
    };
    expect(deriveAutonomousDecision(message, EMPTY_TOOL_REGISTRY).headwayBases).toEqual([
      "emitted message",
    ]);
    expect(deriveAutonomousDecision(continued, EMPTY_TOOL_REGISTRY)).toMatchObject({
      headwayBases: ["continue_thought"],
      decisionActs: [],
    });
    expect(deriveAutonomousDecision(outbound, EMPTY_TOOL_REGISTRY)).toMatchObject({
      headwayBases: ["delivered outbound post"],
      decisionActs: [{ kind: "outbound_post", record_ids: ["strm_delivered"] }],
      silentOutcome: null,
    });
    expect(deriveAutonomousDecision(unconfirmed, EMPTY_TOOL_REGISTRY)).toMatchObject({
      headwayBases: [],
      decisionActs: [
        {
          kind: "outbound_attempt",
          delivery_state: OUTBOUND_POST_DELIVERY_UNKNOWN,
          record_ids: [],
        },
      ],
    });
    const unrecognized = {
      ...outbound,
      toolCalls: outbound.toolCalls.map((call) => ({
        ...call,
        output: { outbound: { delivery_outcome: { state: "unrecognized" } } },
      })),
    };
    expect(deriveAutonomousDecision(unrecognized, EMPTY_TOOL_REGISTRY).decisionActs).toEqual([
      { kind: "outbound_attempt", delivery_state: "unknown_state", record_ids: [] },
    ]);
    const olderDelivery = (status: string) => ({
      ...outbound,
      toolCalls: outbound.toolCalls.map((call) => ({
        ...call,
        output: { outbound: { emitted: true, delivery: { status } } },
      })),
    });
    const olderFailure = deriveAutonomousDecision(
      olderDelivery("transport_failed"),
      EMPTY_TOOL_REGISTRY,
    );
    expect(olderFailure).toMatchObject({
      headwayBases: [],
      decisionActs: [
        {
          kind: "outbound_attempt",
          delivery_state: "transport_failed",
          state_source: OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
          record_ids: [],
        },
      ],
    });
    expect(olderFailure.silentOutcome?.fleetBrakeDisposition).toBe("advance");
    expect(
      deriveAutonomousDecision(olderDelivery("transported"), EMPTY_TOOL_REGISTRY).decisionActs,
    ).toEqual([
      {
        kind: "outbound_attempt",
        delivery_state: OUTBOUND_POST_DELIVERY_UNKNOWN,
        record_ids: [],
      },
    ]);
  });

  it("marks a write's ids unrecovered only when its tool names ids the result lacks", () => {
    const toolName = "tool.test.write";
    const call = { name: toolName, ok: true, output: { status: "ok" } };
    const registry = (writeRecordIds?: (output: never) => readonly (string | number)[]) => ({
      getDefinition: () => ({ writeScope: "write" as const, writeRecordIds }) as never,
    });

    expect(deriveDecisionActs([call], registry()).decisionActs).toEqual([
      { kind: "tool_write", tool_name: toolName, record_ids: [] },
    ]);
    expect(
      deriveDecisionActs(
        [call],
        registry(() => []),
      ).decisionActs,
    ).toEqual([{ kind: "tool_write", tool_name: toolName, record_ids: [] }]);
    expect(
      deriveDecisionActs(
        [call],
        registry(({ record }: { record: { id: string } }) => [record.id]),
      ).decisionActs,
    ).toEqual([{ kind: "tool_write", tool_name: toolName, record_ids: [], ids_unrecovered: true }]);
  });

  it("labels the complement of headway with the class that produced it", () => {
    // The predicate above answers "did anything come out"; every no lands in
    // `silent`, but a guard block now holds the streak while the other endings
    // advance it. The same class keeps the diagnostic and policy aligned.
    expect(
      silentWakeOutcomeDetail(createStructuralTurnResult({ emissionKind: "suppressed" })),
    ).toBe("deliberate-silence: finalizer_no_output");
    expect(
      silentWakeOutcomeDetail(
        createStructuralTurnResult({
          emissionKind: "suppressed",
          suppressionReason: "commitment_violation_after_regenerate",
        }),
      ),
    ).toBe("guard-blocked: commitment_violation_after_regenerate");
    expect(
      silentWakeOutcomeDetail(
        createStructuralTurnResult({
          emissionKind: "suppressed",
          suppressionReason: "closure_pressure_only",
        }),
      ),
    ).toBe("guard-blocked: closure_pressure_only");
    expect(
      silentWakeOutcomeDetail(
        createStructuralTurnResult({
          emissionKind: "suppressed",
          suppressionReason: "empty_finalizer",
        }),
      ),
    ).toBe("emission-failed: empty_finalizer");
    // Never throws on a shape it did not expect: this runs inside the block that
    // persists the wake's outcome, so a throw would recast a completed wake as a
    // bookkeeping failure.
    expect(
      silentWakeOutcomeDetail({
        ...createStructuralTurnResult({ emissionKind: "suppressed" }),
        emission: undefined as never,
      }),
    ).toBe("no emission recorded");
  });

  it("names a reach that did not land rather than the closure its emission looks like", () => {
    // A wake whose only act was an outbound post closes with
    // `finalizer_no_output` whatever the post did. The diagnostic uses the
    // actual delivery state on the silent path.
    for (const state of [
      "target_busy",
      "transport_failed",
      "not_transportable",
      "not_emitted",
      "suppressed",
    ]) {
      const turn = createStructuralTurnResult({
        emissionKind: "suppressed",
        undeliveredOutboundState: state,
      });
      expect(deriveAutonomousDecision(turn, EMPTY_TOOL_REGISTRY)).toMatchObject({
        headwayBases: [],
        decisionActs: [{ kind: "outbound_attempt", delivery_state: state }],
        silentOutcome: { detail: `outbound-undelivered: ${state}` },
      });
    }

    // An unrecognised state widens the tally by one bucket, not one per value,
    // so a new state cannot fragment the counter it is summarised into.
    expect(
      silentWakeOutcomeDetail(
        createStructuralTurnResult({
          emissionKind: "suppressed",
          undeliveredOutboundState: "some_future_state",
        }),
      ),
    ).toBe("outbound-undelivered: unknown_state");

    // A call the dispatcher failed is still a reach that did not land.
    const failed = createStructuralTurnResult({
      emissionKind: "suppressed",
      undeliveredOutboundState: "transport_failed",
      outboundCallOk: false,
    });
    expect(deriveAutonomousDecision(failed, EMPTY_TOOL_REGISTRY)).toMatchObject({
      headwayBases: [],
      decisionActs: [{ kind: "outbound_attempt", delivery_state: "call_failed", record_ids: [] }],
      silentOutcome: { detail: "outbound-undelivered: call_failed" },
    });

    const skipped = {
      ...failed,
      toolCalls: failed.toolCalls.map((call) => ({
        ...call,
        output: undefined,
        skipped: true as const,
      })),
    };
    expect(deriveAutonomousDecision(skipped, EMPTY_TOOL_REGISTRY)).toMatchObject({
      headwayBases: [],
      decisionActs: [],
      silentOutcome: { detail: "deliberate-silence: finalizer_no_output" },
    });
  });

  it("batches due goals into one budgeted wake while firing every per-goal event", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const goals = [
      harness.goalsRepository.add({
        description: "Highest scored due goal",
        priority: 9,
        provenance: { kind: "manual" },
      }),
      harness.goalsRepository.add({
        description: "Second due goal",
        priority: 7,
        provenance: { kind: "manual" },
      }),
      harness.goalsRepository.add({
        description: "Third due goal",
        priority: 5,
        provenance: { kind: "manual" },
      }),
    ];
    const source = createBatchedGoalDueSource({
      watermarkRepository,
      sourceName: "goal_followup_due",
      goals: goals.map((goal, index) => ({
        eventId: `batch-event-${index}`,
        goalId: goal.id,
        description: goal.description,
        priority: goal.priority,
        targetAt: null,
        lastProgressTs: null,
        reason: "stale",
        rank: index,
      })),
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      goalWakeBatchMax: 5,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      goalsRepository: harness.goalsRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const result = await scheduler.tick();

    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(wakeRepository.countSince(0)).toBe(1);
    expect(result).toMatchObject({
      dueEvents: 3,
      firedEvents: 1,
      budgetSkipped: 0,
    });
    expect(result.events).toHaveLength(3);
    expect(result.events.every((event) => event.status === "fired")).toBe(true);
    expect(turnRunner.run.mock.calls[0]?.[0].autonomyTrigger?.payload).toMatchObject({
      goal_id: goals[0]!.id,
      secondary_due_goals: [
        {
          goal_id: goals[1]!.id,
          description: goals[1]!.description,
          disclosure_label: { disclosure_class: "self_private" },
        },
        {
          goal_id: goals[2]!.id,
          description: goals[2]!.description,
          disclosure_label: { disclosure_class: "self_private" },
        },
      ],
    });
    for (let index = 0; index < goals.length; index += 1) {
      expect(
        watermarkRepository.get(
          `autonomy:test:batch:goal_followup_due:batch-event-${index}`,
          DEFAULT_SESSION_ID,
        ),
      ).toMatchObject({ lastEntryId: `batch-event-${index}` });
    }
  });

  it.each([1, 2, 3, 4, 5, 6])(
    "atomically rolls back all goal accounting and source latches when watermark write %i fails",
    async (failurePosition) => {
      const clock = new ManualClock(1_050_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const actionAvailabilityKey = "outbound_action_surface_v1:atomic-batch";
      const goals = Array.from({ length: 3 }, (_, index) =>
        harness.goalsRepository.add({
          description: `Atomic batch goal ${index}`,
          priority: 10 - index,
          provenance: { kind: "manual" },
        }),
      );
      const source = createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "goal_followup_due",
        actionAvailabilityKey,
        goals: goals.map((goal, index) => ({
          eventId: `atomic-event-${index}`,
          goalId: goal.id,
          description: goal.description,
          priority: goal.priority,
          targetAt: null,
          lastProgressTs: null,
          reason: "stale",
          rank: index,
          sortTs: 800 + index,
        })),
      });
      const seedByProcess = new Map<
        string,
        NonNullable<ReturnType<typeof watermarkRepository.get>>
      >();

      for (const [index, goal] of goals.entries()) {
        const processName = getExecutiveFocusGoalStaleBackoffProcessName(goal.id);
        watermarkRepository.set(processName, DEFAULT_SESSION_ID, {
          lastTs: 400 + index,
          lastEntryId: `prior-empty-${index}`,
          metadata: {
            empty_count: 2,
            action_availability_key: actionAvailabilityKey,
          },
        });
        seedByProcess.set(processName, watermarkRepository.get(processName, DEFAULT_SESSION_ID)!);
      }

      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        goalWakeBatchMax: 5,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository,
        goalsRepository: harness.goalsRepository,
        turnOrchestrator: {
          run: vi.fn(async () => {
            harness.goalsRepository.updateProgress(goals[1]!.id, "Atomic acted-goal progress", {
              kind: "manual",
            });
            return createStructuralTurnResult({ emissionKind: "suppressed" });
          }),
        },
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: [source],
      });
      const originalSet = watermarkRepository.set.bind(watermarkRepository);
      const originalReset = watermarkRepository.reset.bind(watermarkRepository);
      let writePosition = 0;
      const failAfterWrite = <T>(result: T): T => {
        writePosition += 1;

        if (writePosition === failurePosition) {
          throw new Error(`Injected watermark failure at position ${failurePosition}`);
        }

        return result;
      };
      const setSpy = vi
        .spyOn(watermarkRepository, "set")
        .mockImplementation((...args: Parameters<StreamWatermarkRepository["set"]>) => {
          return failAfterWrite(originalSet(...args));
        });
      const resetSpy = vi
        .spyOn(watermarkRepository, "reset")
        .mockImplementation((...args: Parameters<StreamWatermarkRepository["reset"]>) => {
          originalReset(...args);
          failAfterWrite(undefined);
        });

      const failed = await scheduler.tick();

      expect(writePosition).toBe(failurePosition);
      expect(failed).toMatchObject({ firedEvents: 1, bookkeepingErrorCount: 1 });
      expect(failed.events.every((event) => event.status === "bookkeeping_error")).toBe(true);
      const expectedHeadwayBasis = `progress recorded on ${goals[1]!.id}`;
      expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
        outcome: "headway",
        outcome_detail: expectedHeadwayBasis,
        headway_bases: [expectedHeadwayBasis],
      });
      for (const [index, goal] of goals.entries()) {
        const processName = getExecutiveFocusGoalStaleBackoffProcessName(goal.id);
        expect(watermarkRepository.get(processName, DEFAULT_SESSION_ID)).toEqual(
          seedByProcess.get(processName),
        );
        expect(
          watermarkRepository.get(
            `autonomy:test:batch:goal_followup_due:atomic-event-${index}`,
            DEFAULT_SESSION_ID,
          ),
        ).toBeNull();
      }

      setSpy.mockRestore();
      resetSpy.mockRestore();
      clock.advance(30_000);
      const retried = await scheduler.tick();

      expect(retried).toMatchObject({ firedEvents: 1, bookkeepingErrorCount: 0 });
      expect(retried.events.every((event) => event.status === "fired")).toBe(true);
      for (const [index, goal] of goals.entries()) {
        expect(
          watermarkRepository.get(
            `autonomy:test:batch:goal_followup_due:atomic-event-${index}`,
            DEFAULT_SESSION_ID,
          ),
        ).not.toBeNull();
        const backoff = watermarkRepository.get(
          getExecutiveFocusGoalStaleBackoffProcessName(goal.id),
          DEFAULT_SESSION_ID,
        );

        if (index === 1) {
          expect(backoff).toBeNull();
        } else {
          expect(backoff?.metadata).toEqual({
            empty_count: 3,
            action_availability_key: actionAvailabilityKey,
          });
        }
      }
    },
  );

  it("reserves capped batch admission for a deadline goal before stale demand", async () => {
    const clock = new ManualClock(1_100_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const goals = [
      harness.goalsRepository.add({
        description: "Top stale candidate",
        priority: 10,
        provenance: { kind: "manual" },
      }),
      harness.goalsRepository.add({
        description: "Second stale candidate",
        priority: 9,
        provenance: { kind: "manual" },
      }),
      harness.goalsRepository.add({
        description: "Low-score deadline candidate",
        priority: 1,
        provenance: { kind: "manual" },
        targetAt: clock.now() + 1_000,
      }),
      harness.goalsRepository.add({
        description: "Third stale candidate",
        priority: 8,
        provenance: { kind: "manual" },
      }),
    ];
    const source = createBatchedGoalDueSource({
      watermarkRepository,
      sourceName: "goal_followup_due",
      goals: goals.map((goal, index) => ({
        eventId: `capped-event-${index}`,
        goalId: goal.id,
        description: goal.description,
        priority: goal.priority,
        targetAt: goal.target_at,
        lastProgressTs: null,
        reason: index === 2 ? "deadline" : "stale",
        rank: index === 2 ? 99 : index,
      })),
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      goalWakeBatchMax: 2,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      wakeRepository,
      goalsRepository: harness.goalsRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const result = await scheduler.tick();
    const payload = turnRunner.run.mock.calls[0]?.[0].autonomyTrigger?.payload;

    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(wakeRepository.countSince(0)).toBe(1);
    expect(result).toMatchObject({ firedEvents: 1, budgetSkipped: 2 });
    expect(payload).toMatchObject({
      goal_id: goals[0]!.id,
      secondary_due_goals: [{ goal_id: goals[2]!.id, reason: "deadline" }],
    });
    expect(JSON.stringify(payload)).not.toContain(goals[1]!.id);
    expect(JSON.stringify(payload)).not.toContain(goals[3]!.id);
  });

  it("reserves one stale slot across consecutive batches under sustained deadline demand", async () => {
    const clock = new ManualClock(1_150_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const actionAvailabilityKey = "outbound_action_surface_v1:stale-reserve";
    const deadlineGoals = Array.from({ length: 6 }, (_, index) =>
      harness.goalsRepository.add({
        description: `Deadline pressure goal ${index}`,
        priority: 10 - index,
        targetAt: clock.now() + 1_000 + index,
        provenance: { kind: "manual" },
      }),
    );
    const staleGoals = Array.from({ length: 3 }, (_, index) =>
      harness.goalsRepository.add({
        description: `Reserved stale goal ${index}`,
        priority: 3 - index,
        provenance: { kind: "manual" },
      }),
    );

    for (const [index, goal] of staleGoals.entries()) {
      watermarkRepository.set(
        getExecutiveFocusGoalStaleBackoffProcessName(goal.id),
        DEFAULT_SESSION_ID,
        {
          lastTs: 500 + index,
          lastEntryId: `stale-prior-empty-${index}`,
          metadata: {
            empty_count: 2,
            action_availability_key: actionAvailabilityKey,
          },
        },
      );
    }

    const allGoals = [...deadlineGoals, ...staleGoals];
    const source = createBatchedGoalDueSource({
      watermarkRepository,
      sourceName: "goal_followup_due",
      actionAvailabilityKey,
      goals: allGoals.map((goal, index) => ({
        eventId: `reserve-event-${index}`,
        goalId: goal.id,
        description: goal.description,
        priority: goal.priority,
        targetAt: goal.target_at,
        lastProgressTs: null,
        reason: index < deadlineGoals.length ? "deadline" : "stale",
        rank: index,
        sortTs: 700 + index,
      })),
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 3,
      goalWakeBatchMax: 3,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      goalsRepository: harness.goalsRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const result = await scheduler.tick();
    const deadlineIds = new Set<string>(deadlineGoals.map((goal) => goal.id));
    const staleIds = new Set<string>(staleGoals.map((goal) => goal.id));

    expect(result).toMatchObject({ firedEvents: 3, budgetSkipped: 0 });
    expect(result.events).toHaveLength(9);
    expect(turnRunner.run).toHaveBeenCalledTimes(3);
    for (const [turnInput] of turnRunner.run.mock.calls) {
      const payload = turnInput.autonomyTrigger?.payload;
      const presentedIds = [
        typeof payload?.goal_id === "string" ? payload.goal_id : "",
        ...((payload?.secondary_due_goals as Array<{ goal_id: string }> | undefined) ?? []).map(
          (goal) => goal.goal_id,
        ),
      ];

      expect(presentedIds.filter((goalId) => staleIds.has(goalId))).toHaveLength(1);
      expect(presentedIds.filter((goalId) => deadlineIds.has(goalId))).toHaveLength(2);
    }

    for (const goal of staleGoals) {
      const backoff = watermarkRepository.get(
        getExecutiveFocusGoalStaleBackoffProcessName(goal.id),
        DEFAULT_SESSION_ID,
      );
      expect(backoff?.metadata).toEqual({
        empty_count: 3,
        action_availability_key: actionAvailabilityKey,
      });
      expect(
        goalStaleBackoffState({
          watermark: backoff,
          lastProgressTs: null,
          baseCooldownMs: 100,
          multiplier: 2,
          maxCooldownMs: 1_000,
          dormancyCount: 3,
          actionAvailabilityKey,
        }).endMs,
      ).toBe(backoff!.updatedAt + 14 * 86_400_000);
    }
  });

  it("combines followup and executive goal-stale lanes into one scored wake", async () => {
    const clock = new ManualClock(1_200_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const executiveGoal = harness.goalsRepository.add({
      description: "Executive stale primary",
      priority: 10,
      provenance: { kind: "manual" },
    });
    const followupGoal = harness.goalsRepository.add({
      description: "Followup stale secondary",
      priority: 7,
      provenance: { kind: "manual" },
    });
    const sources = [
      createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "goal_followup_due",
        goals: [
          {
            eventId: "combined-followup",
            goalId: followupGoal.id,
            description: followupGoal.description,
            priority: followupGoal.priority,
            targetAt: null,
            lastProgressTs: null,
            reason: "stale",
            rank: 1,
          },
        ],
      }),
      createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "executive_focus_due",
        goals: [
          {
            eventId: "combined-executive",
            goalId: executiveGoal.id,
            description: executiveGoal.description,
            priority: executiveGoal.priority,
            targetAt: null,
            lastProgressTs: null,
            reason: "goal_stale",
            rank: 0,
          },
        ],
      }),
    ];
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      goalWakeBatchMax: 5,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      wakeRepository,
      goalsRepository: harness.goalsRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources,
    });

    const result = await scheduler.tick();

    expect(wakeRepository.countSince(0)).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(result.firedEvents).toBe(1);
    expect(result.events.map((event) => event.sourceName)).toEqual([
      "executive_focus_due",
      "goal_followup_due",
    ]);
    expect(turnRunner.run.mock.calls[0]?.[0].autonomyTrigger).toMatchObject({
      source_name: "executive_focus_due",
      payload: {
        selected_goal_id: executiveGoal.id,
        secondary_due_goals: [
          {
            source_name: "goal_followup_due",
            goal_id: followupGoal.id,
          },
        ],
      },
    });
  });

  it("keeps a single due goal payload byte-identical when batching is enabled", async () => {
    const clock = new ManualClock(1_300_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const goal = harness.goalsRepository.add({
      description: "Only due goal",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const source = createBatchedGoalDueSource({
      watermarkRepository,
      sourceName: "goal_followup_due",
      goals: [
        {
          eventId: "single-batch-compatible",
          goalId: goal.id,
          description: goal.description,
          priority: goal.priority,
          targetAt: null,
          lastProgressTs: null,
          reason: "stale",
          rank: 0,
        },
      ],
    });
    const originalPayload = (await source.scan())[0]?.payload;
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      goalWakeBatchMax: 5,
      wakeRepository,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      goalsRepository: harness.goalsRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    await scheduler.tick();

    expect(JSON.stringify(turnRunner.run.mock.calls[0]?.[0].autonomyTrigger?.payload)).toBe(
      JSON.stringify(originalPayload),
    );
    expect(wakeRepository.listSince(0, 1)[0]?.selected_goal_id).toBe(goal.id);
  });

  it("accounts for an untouched batched goal exactly like a silent single-goal wake", async () => {
    const harnesses: Array<Awaited<ReturnType<typeof createOfflineTestHarness>>> = [];

    const runCase = async (batched: boolean) => {
      const clock = new ManualClock(1_400_000);
      const harness = await createOfflineTestHarness({ clock });
      harnesses.push(harness);
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const untouchedGoal = harness.goalsRepository.add({
        description: "Untouched due goal",
        priority: 7,
        provenance: { kind: "manual" },
      });
      const actedGoal = batched
        ? harness.goalsRepository.add({
            description: "Acted secondary goal",
            priority: 10,
            provenance: { kind: "manual" },
          })
        : null;
      const untouchedBackoffName = getExecutiveFocusGoalStaleBackoffProcessName(untouchedGoal.id);
      watermarkRepository.set(untouchedBackoffName, DEFAULT_SESSION_ID, {
        lastTs: 500,
        lastEntryId: "prior-untouched-empty",
        metadata: { empty_count: 2 },
      });

      if (actedGoal !== null) {
        watermarkRepository.set(
          getExecutiveFocusGoalStaleBackoffProcessName(actedGoal.id),
          DEFAULT_SESSION_ID,
          {
            lastTs: 500,
            lastEntryId: "prior-acted-empty",
            metadata: { empty_count: 2 },
          },
        );
      }

      const specs: BatchedGoalDueSpec[] = [
        ...(actedGoal === null
          ? []
          : [
              {
                eventId: "acted-batch-event",
                goalId: actedGoal.id,
                description: actedGoal.description,
                priority: actedGoal.priority,
                targetAt: null,
                lastProgressTs: null,
                reason: "stale" as const,
                rank: 1,
                sortTs: 700,
              },
            ]),
        {
          eventId: "untouched-batch-event",
          goalId: untouchedGoal.id,
          description: untouchedGoal.description,
          priority: untouchedGoal.priority,
          targetAt: null,
          lastProgressTs: null,
          reason: "stale",
          rank: 0,
          sortTs: 700,
        },
      ];
      const source = createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "goal_followup_due",
        goals: specs,
        actionAvailabilityKey: "outbound_action_surface_v1:batch-test",
      });
      const turnRunner = {
        run: vi.fn(async () => {
          if (actedGoal !== null) {
            harness.goalsRepository.updateProgress(actedGoal.id, "Concrete autonomous headway", {
              kind: "manual",
            });
          }

          return createStructuralTurnResult({ emissionKind: "suppressed" });
        }),
      };
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        goalWakeBatchMax: batched ? 5 : 1,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository,
        goalsRepository: harness.goalsRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: [source],
      });

      await scheduler.tick();

      return {
        untouched: watermarkRepository.get(untouchedBackoffName, DEFAULT_SESSION_ID),
        acted:
          actedGoal === null
            ? undefined
            : watermarkRepository.get(
                getExecutiveFocusGoalStaleBackoffProcessName(actedGoal.id),
                DEFAULT_SESSION_ID,
              ),
      };
    };

    try {
      const batched = await runCase(true);
      const single = await runCase(false);

      expect(batched.untouched).toMatchObject({
        lastTs: 700,
        lastEntryId: "untouched-batch-event",
        metadata: {
          empty_count: 3,
          action_availability_key: "outbound_action_surface_v1:batch-test",
        },
      });
      expect(batched.untouched).toMatchObject({
        lastTs: single.untouched?.lastTs,
        lastEntryId: single.untouched?.lastEntryId,
        sessionId: single.untouched?.sessionId,
        updatedAt: single.untouched?.updatedAt,
        metadata: single.untouched?.metadata,
      });
      expect(batched.acted).toBeNull();
    } finally {
      await Promise.all(harnesses.map((harness) => harness.cleanup()));
    }
  });

  it("records ordered goal headway bases and limits self-decision acts to receipts", async () => {
    const runCase = async (input: {
      mutation:
        | "progress_and_tool_retire"
        | "reflection_retire"
        | "external_retire"
        | "external_progress"
        | "none";
      emissionKind: "message" | "continue_thought" | "suppressed";
      deliveredOutbound?: boolean;
    }) => {
      const clock = new ManualClock(1_450_000);
      const harness = await createOfflineTestHarness({ clock });
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const selfDecisionRepository = new SelfDecisionRepository({ db: harness.db, clock });
      const goal = harness.goalsRepository.add({
        description: "Attribution target",
        priority: 8,
        provenance: { kind: "manual" },
      });
      const backoffProcessName = getExecutiveFocusGoalStaleBackoffProcessName(goal.id);
      watermarkRepository.set(backoffProcessName, DEFAULT_SESSION_ID, {
        lastTs: 500,
        lastEntryId: "prior-empty-wake",
        metadata: { empty_count: 2 },
      });
      const source = createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "goal_followup_due",
        goals: [
          {
            eventId: `attribution-${input.mutation}`,
            goalId: goal.id,
            description: goal.description,
            priority: goal.priority,
            targetAt: null,
            lastProgressTs: null,
            reason: "stale",
            rank: 0,
          },
        ],
      });
      const turnRunner = {
        run: vi.fn(async () => {
          if (
            input.mutation === "progress_and_tool_retire" ||
            input.mutation === "external_progress"
          ) {
            harness.goalsRepository.updateProgress(goal.id, "Concrete result produced", {
              kind: "manual",
            });
          }
          if (input.mutation === "progress_and_tool_retire") {
            harness.goalsRepository.retire(goal.id, "Goal superseded", { kind: "manual" });
          } else if (input.mutation === "reflection_retire") {
            harness.goalsRepository.updateStatus(goal.id, "abandoned", { kind: "manual" });
          } else if (input.mutation === "external_retire") {
            harness.goalsRepository.updateStatus(goal.id, "done", { kind: "manual" });
          }

          return createStructuralTurnResult({
            emissionKind: input.emissionKind,
            deliveredOutbound: input.deliveredOutbound,
            ...(input.mutation === "progress_and_tool_retire"
              ? { retiredGoalToolId: goal.id }
              : {}),
            ...(input.mutation === "reflection_retire"
              ? { reflectionRetiredGoalIds: [goal.id] }
              : {}),
          });
        }),
      };
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const toolDispatcher = new ToolDispatcher({ createStreamWriter, clock });
      toolDispatcher.register(createGoalsRetireTool({ goalsRepository: harness.goalsRepository }));
      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter,
        watermarkRepository,
        goalsRepository: harness.goalsRepository,
        selfDecisionRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher,
        sources: [source],
      });

      try {
        await scheduler.tick();
        return {
          goalId: goal.id,
          wake: wakeRepository.listSince(0, 1)[0],
          decision: selfDecisionRepository.listRecentAutonomousSelfPrivate({
            sinceMs: 0,
            limit: 1,
          })[0],
          backoff: watermarkRepository.get(backoffProcessName, DEFAULT_SESSION_ID),
        };
      } finally {
        await harness.cleanup();
      }
    };

    const toolClosure = await runCase({
      mutation: "progress_and_tool_retire",
      emissionKind: "message",
      deliveredOutbound: true,
    });
    expect(toolClosure.wake).toMatchObject({
      selected_goal_id: toolClosure.goalId,
      outcome: "headway",
      outcome_detail: `emitted message; delivered outbound post; ok write: tool.goals.retire; progress recorded on ${toolClosure.goalId}; goal ${toolClosure.goalId} retired by this turn`,
    });
    expect(toolClosure.decision?.decisionActs).toEqual([
      { kind: "outbound_post", record_ids: ["strm_delivered"] },
      { kind: "tool_write", tool_name: "tool.goals.retire", record_ids: [toolClosure.goalId] },
    ]);
    expect(toolClosure.backoff).toBeNull();

    const reflectionClosure = await runCase({
      mutation: "reflection_retire",
      emissionKind: "suppressed",
    });
    expect(reflectionClosure.wake).toMatchObject({
      outcome: "headway",
      outcome_detail: `goal ${reflectionClosure.goalId} retired by this turn`,
    });
    expect(reflectionClosure.backoff).toBeNull();
    expect(reflectionClosure.decision?.decisionActs).toEqual([]);

    const externalProgress = await runCase({
      mutation: "external_progress",
      emissionKind: "suppressed",
    });
    expect(externalProgress.wake).toMatchObject({
      outcome: "headway",
      headway_bases: [`progress recorded on ${externalProgress.goalId}`],
    });
    expect(externalProgress.decision?.decisionActs).toEqual([]);

    const externalClosure = await runCase({
      mutation: "external_retire",
      emissionKind: "suppressed",
    });
    expect(externalClosure.wake).toMatchObject({
      outcome: "silent",
      outcome_detail: "deliberate-silence: finalizer_no_output",
    });
    expect(externalClosure.backoff).toMatchObject({ metadata: { empty_count: 3 } });

    const continuedThought = await runCase({
      mutation: "none",
      emissionKind: "continue_thought",
    });
    expect(continuedThought.wake).toMatchObject({
      outcome: "headway",
      outcome_detail: "continue_thought",
    });
    expect(continuedThought.backoff).toMatchObject({ metadata: { empty_count: 3 } });
  });

  it.each([
    { mutation: "progress", disposition: "abandoned" },
    { mutation: "tool_closure", disposition: "done" },
    { mutation: "tool_closure", disposition: "superseded" },
    { mutation: "tool_closure", disposition: "abandoned" },
    { mutation: "reflection_closure", disposition: "abandoned" },
  ] as const)(
    "attributes $mutation ($disposition) headway to the named goal on an executive step_due wake",
    async ({ mutation, disposition }) => {
      const clock = new ManualClock(1_475_000);
      const harness = await createOfflineTestHarness({ clock });
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const goal = harness.goalsRepository.add({
        description: "Complete the due executive step",
        priority: 9,
        provenance: { kind: "manual" },
      });
      const backoffProcessName = getExecutiveFocusGoalStaleBackoffProcessName(goal.id);
      watermarkRepository.set(backoffProcessName, DEFAULT_SESSION_ID, {
        lastTs: 500,
        lastEntryId: "stale-lane-backoff",
        metadata: { empty_count: 2 },
      });
      const source = createPersistentDueSource({
        watermarkRepository,
        sourceName: "executive_focus_due",
        eventIds: [`step:${mutation}`],
        payload: () => ({
          reason: "step_due",
          selected_goal_id: goal.id,
          selected_goal: {
            status: "active",
            last_progress_ts: null,
          },
        }),
      });
      const turnRunner = {
        run: vi.fn(async () => {
          if (mutation === "progress") {
            harness.goalsRepository.updateProgress(goal.id, "Completed a concrete step", {
              kind: "manual",
            });
          } else if (mutation === "tool_closure") {
            harness.goalsRepository.retire(
              goal.id,
              "Completed by the autonomous turn",
              {
                kind: "manual",
              },
              disposition,
            );
          } else {
            harness.goalsRepository.updateStatus(goal.id, "abandoned", { kind: "manual" });
          }

          return createStructuralTurnResult({
            emissionKind: "suppressed",
            ...(mutation === "tool_closure"
              ? { retiredGoalToolId: goal.id, retiredGoalDisposition: disposition }
              : {}),
            ...(mutation === "reflection_closure" ? { reflectionRetiredGoalIds: [goal.id] } : {}),
          });
        }),
      };
      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository,
        goalsRepository: harness.goalsRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: [source],
      });

      try {
        await scheduler.tick();
        const progressBasis = `progress recorded on ${goal.id}`;
        const closureBasis = `goal ${goal.id} retired by this turn`;
        const expectedBases =
          mutation === "progress"
            ? [progressBasis]
            : mutation === "tool_closure"
              ? [progressBasis, closureBasis]
              : [closureBasis];

        expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
          trigger_name: "executive_focus_due",
          selected_goal_id: goal.id,
          outcome: "headway",
          outcome_detail: expectedBases.join("; "),
          headway_bases: expectedBases,
        });
        // step_due is attributed to its goal, but remains outside the stale-lane
        // empty-wake dampener exactly as it was before attribution was added.
        expect(watermarkRepository.get(backoffProcessName, DEFAULT_SESSION_ID)).toMatchObject({
          lastTs: 500,
          lastEntryId: "stale-lane-backoff",
          metadata: { empty_count: 2 },
        });
      } finally {
        await harness.cleanup();
      }
    },
  );

  it("preserves every goal id in the structural detail for a maximum goal batch", async () => {
    const clock = new ManualClock(1_490_000);
    const harness = await createOfflineTestHarness({ clock });
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const goals = Array.from({ length: 5 }, (_, index) =>
      harness.goalsRepository.add({
        description: `Maximum batch goal ${index + 1}`,
        priority: 10 - index,
        provenance: { kind: "manual" },
      }),
    );
    const source = createBatchedGoalDueSource({
      watermarkRepository,
      sourceName: "goal_followup_due",
      goals: goals.map((goal, index) => ({
        eventId: `maximum-batch-${index}`,
        goalId: goal.id,
        description: goal.description,
        priority: goal.priority,
        targetAt: null,
        lastProgressTs: null,
        reason: "stale",
        rank: index,
      })),
    });
    const turnRunner = {
      run: vi.fn(async () => {
        for (const goal of goals) {
          harness.goalsRepository.updateProgress(goal.id, "Produced a concrete batch result", {
            kind: "manual",
          });
          harness.goalsRepository.updateStatus(goal.id, "abandoned", { kind: "manual" });
        }

        return createStructuralTurnResult({
          emissionKind: "suppressed",
          reflectionRetiredGoalIds: goals.map((goal) => goal.id),
        });
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      goalWakeBatchMax: 5,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      goalsRepository: harness.goalsRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    try {
      await scheduler.tick();
      const wake = wakeRepository.listSince(0, 1)[0];
      const renderedDetail = (await scheduler.describe()).fleet_brake.window_headway_reasons
        .reasons[0]?.detail;

      expect(wake?.headway_bases).toHaveLength(10);
      expect(wake?.outcome_detail?.length).toBeGreaterThan(AUTONOMY_WAKE_OUTCOME_DETAIL_MAX_LENGTH);
      expect(wake?.outcome_detail).toBe(wake?.headway_bases?.join("; "));
      expect(renderedDetail).toBe(wake?.outcome_detail);
      for (const goal of goals) {
        expect(wake?.headway_bases).toEqual(
          expect.arrayContaining([
            `progress recorded on ${goal.id}`,
            `goal ${goal.id} retired by this turn`,
          ]),
        );
        expect(renderedDetail).toContain(goal.id);
      }
    } finally {
      await harness.cleanup();
    }
  });

  it("deduplicates the same goal across both lanes while preserving exact single-wake dormancy accounting", async () => {
    const harnesses: Array<Awaited<ReturnType<typeof createOfflineTestHarness>>> = [];
    const sharedGoalId = "goal_cccccccccccccccc" as never;
    const actionAvailabilityKey = "outbound_action_surface_v1:duplicate-lanes";
    const backoffProcessName = getExecutiveFocusGoalStaleBackoffProcessName(sharedGoalId);

    const runCase = async (includeExecutiveLane: boolean) => {
      const clock = new ManualClock(1_600_000);
      const harness = await createOfflineTestHarness({ clock });
      harnesses.push(harness);
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const goal = harness.goalsRepository.add({
        id: sharedGoalId,
        description: "One goal surfaced through two due lanes",
        priority: 8,
        provenance: { kind: "manual" },
      });
      watermarkRepository.set(backoffProcessName, DEFAULT_SESSION_ID, {
        lastTs: 400,
        lastEntryId: "prior-duplicate-empty",
        metadata: {
          empty_count: 2,
          action_availability_key: actionAvailabilityKey,
        },
      });
      const followupSource = createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "goal_followup_due",
        actionAvailabilityKey,
        goals: [
          {
            eventId: "shared-accounting-event",
            goalId: goal.id,
            description: goal.description,
            priority: goal.priority,
            targetAt: null,
            lastProgressTs: null,
            reason: "stale",
            rank: 0,
            sortTs: 700,
          },
        ],
      });
      const executiveSource = createBatchedGoalDueSource({
        watermarkRepository,
        sourceName: "executive_focus_due",
        actionAvailabilityKey,
        goals: [
          {
            eventId: "zz-duplicate-executive-event",
            goalId: goal.id,
            description: goal.description,
            priority: goal.priority,
            targetAt: null,
            lastProgressTs: null,
            reason: "goal_stale",
            rank: 0,
            sortTs: 700,
          },
        ],
      });
      followupSource.dormantGoalIds = () => [goal.id];
      executiveSource.dormantGoalIds = () => [goal.id];
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        goalWakeBatchMax: includeExecutiveLane ? 5 : 1,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository,
        goalsRepository: harness.goalsRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: includeExecutiveLane ? [followupSource, executiveSource] : [followupSource],
      });

      const result = await scheduler.tick();

      expect((await scheduler.describe()).dormant_goals).toBe(1);
      return {
        backoff: watermarkRepository.get(backoffProcessName, DEFAULT_SESSION_ID),
        followupLatch: watermarkRepository.get(
          "autonomy:test:batch:goal_followup_due:shared-accounting-event",
          DEFAULT_SESSION_ID,
        ),
        executiveLatch: watermarkRepository.get(
          "autonomy:test:batch:executive_focus_due:zz-duplicate-executive-event",
          DEFAULT_SESSION_ID,
        ),
        result,
        turnRunner,
      };
    };

    try {
      const batched = await runCase(true);
      const control = await runCase(false);

      expect(batched.turnRunner.run).toHaveBeenCalledTimes(1);
      expect(batched.result).toMatchObject({ firedEvents: 1 });
      expect(batched.result.events).toHaveLength(2);
      expect(batched.turnRunner.run.mock.calls[0]?.[0].autonomyTrigger?.payload).not.toHaveProperty(
        "secondary_due_goals",
      );
      expect(batched.followupLatch).toMatchObject({ lastEntryId: "shared-accounting-event" });
      expect(batched.executiveLatch).toBeNull(); // The follow-up row owned this presentation.
      expect(batched.backoff).toEqual(control.backoff);
      expect(batched.backoff).toEqual({
        processName: backoffProcessName,
        sessionId: DEFAULT_SESSION_ID,
        lastTs: 700,
        lastEntryId: "shared-accounting-event",
        updatedAt: 1_600_000,
        metadata: {
          empty_count: 3,
          action_availability_key: actionAvailabilityKey,
        },
      });
      expect(
        goalStaleBackoffState({
          watermark: batched.backoff,
          lastProgressTs: null,
          baseCooldownMs: 100,
          multiplier: 2,
          maxCooldownMs: 1_000,
          dormancyCount: 3,
          actionAvailabilityKey,
        }).endMs,
      ).toBe(batched.backoff!.updatedAt + 14 * 86_400_000);
    } finally {
      await Promise.all(harnesses.map((harness) => harness.cleanup()));
    }
  });

  it.each([
    { provider: true, category: "operational" as const },
    { provider: false, category: "operational" as const },
    { provider: true, category: "contemplative" as const },
    { provider: false, category: "contemplative" as const },
  ])(
    "accounts for $category turn failures (provider=$provider)",
    async ({ provider, category }) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const failure = new Error("turn failed", {
        cause: new LLMError("arbitrary wording", {
          code: provider ? "LLM_CALL_TIMED_OUT" : "LLM_STRUCTURED_OUTPUT_PARSE_FAILED",
        }),
      });
      const turnRunner = {
        run: vi
          .fn()
          .mockRejectedValueOnce(failure)
          .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      const source = createTestDueSource(
        "typed-failure",
        category === "contemplative" ? "scheduled_wake" : "goal_followup_due",
        category,
      );
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: category === "contemplative" ? 1 : 2,
        reservedContemplativeWakesPerWindow: 1,
        clock,
        createStreamWriter,
        watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
        sources: [source],
      });
      try {
        expect(await scheduler.tick()).toMatchObject({ errorCount: 1 });
        expect(await scheduler.describe()).toMatchObject({
          budget: {
            used_in_current_window: provider ? 0 : 1,
            contemplative_used_in_current_window: !provider && category === "contemplative" ? 1 : 0,
            next_budget_slot_frees_at: provider ? null : clock.now() + 3_600_001,
            wakes_in_current_window_by_trigger: [{ wake_count: 1, outcome_counts: { error: 1 } }],
          },
          window_wakes: [
            { outcome: "error", preparation_failed: false, turn_provider_failed: provider },
          ],
        });
        clock.advance(30_000);
        expect(await scheduler.tick()).toMatchObject(
          provider ? { firedEvents: 1, budgetSkipped: 0 } : { firedEvents: 0, budgetSkipped: 1 },
        );
        expect(turnRunner.run).toHaveBeenCalledTimes(provider ? 2 : 1);
        expect((await scheduler.describe()).budget.next_budget_slot_frees_at).toBe(
          (provider ? clock.now() : clock.now() - 30_000) + 3_600_001,
        );
      } finally {
        await harness.cleanup();
      }
    },
  );

  it.each([
    { fleetEnabled: false, shown: [0, 1, 2] },
    { fleetEnabled: true, shown: [0, 1, 2] },
    { fleetEnabled: false, shown: [1] },
    { fleetEnabled: false, shown: [] },
  ])(
    "runs one prepared turn for three dormant questions (fleet governor enabled=%s)",
    async ({ fleetEnabled, shown }) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const questions = Array.from({ length: 3 }, (_, index) =>
        harness.openQuestionsRepository.add({
          question: `Question ${index}`,
          urgency: 0.5,
          source: "user",
          provenance: { kind: "system" },
          last_touched: clock.now() - 100_000 + index,
        }),
      );
      // The oldest question predates the fleet anchor; only the third is fresh.
      setFleetBrakeState(watermarkRepository, clock, {
        empty_streak: 5,
        streak_anchor_ts: questions[1]!.last_touched,
        last_wake_ts: clock.now(),
        bypass_count: 2,
      });
      const source = createOpenQuestionDormantTrigger({
        openQuestionsRepository: harness.openQuestionsRepository,
        watermarkRepository,
        dormantMs: 50_000,
        clock,
      });
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      const dispatch = vi.spyOn(dispatcher, "dispatch").mockResolvedValue({
        callId: "prep",
        toolName: "tool.episodic.search",
        ok: true,
        output: { episodes: [] },
        durationMs: 1,
      });
      const turnRunner = {
        run: vi.fn().mockResolvedValue({
          ...createStructuralTurnResult({ emissionKind: "suppressed" }),
          shownOpenQuestionIds: shown.map((index) => questions[index]!.id),
        }),
      };
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 1,
        fleetBrake: { ...DEFAULT_FLEET_BRAKE_OPTIONS, enabled: fleetEnabled },
        clock,
        createStreamWriter,
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [source],
      });
      try {
        expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, fleetCooldownSkipped: 0 });
        expect(turnRunner.run).toHaveBeenCalledTimes(1);
        expect(dispatch.mock.calls.map(([input]) => input.input)).toEqual(
          questions.map((question) => ({ query: question.question, limit: 5 })),
        );
        const payload = turnRunner.run.mock.calls[0]![0].autonomyTrigger.payload;
        expect(payload.additional_questions).toHaveLength(2);
        expect(
          payload.additional_questions.every((question: Record<string, unknown>) =>
            Array.isArray(question.related_episodes),
          ),
        ).toBe(true);
        expect(
          [payload, ...payload.additional_questions].map((question) => question.last_touched),
        ).toEqual(questions.map((question) => question.last_touched));
        for (const [index, question] of questions.entries()) {
          if (!shown.includes(index)) {
            expect(harness.openQuestionsRepository.get(question.id)?.last_ruminated_at).toBeNull();
            expect(
              watermarkRepository.get(
                `autonomy:open-question-dormant:${question.id}:${question.last_touched}`,
                DEFAULT_SESSION_ID,
              ),
            ).toBeNull();
            continue;
          }
          expect(harness.openQuestionsRepository.get(question.id)).toMatchObject({
            last_touched: question.last_touched,
            last_ruminated_at: clock.now(),
            unresolved_rumination_ticks: 1,
          });
          expect(
            watermarkRepository.get(
              `autonomy:open-question-dormant:${question.id}:${question.last_touched}`,
              DEFAULT_SESSION_ID,
            ),
          ).toMatchObject({ lastTs: question.last_touched });
        }
        expect(await scheduler.describe()).toMatchObject({
          budget: { used_in_current_window: 1 },
          fleet_brake: {
            enabled: fleetEnabled,
            ...(fleetEnabled ? { empty_streak: 6, bypass_count: 3 } : {}),
          },
        });
        expect((await scheduler.tick()).firedEvents).toBe(0);
      } finally {
        await harness.cleanup();
      }
    },
  );

  it("fires due events once and respects trigger watermarks", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );

    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        turn_id: "turn_scheduler_execution_counts",
        mode: "idle",
        path: "system_1",
        response: "Reflected on recent changes.",
        emitted: true,
        emission: {
          kind: "message",
          content: "Reflected on recent changes.",
          agentMessageId: "strm_agent_result",
        },
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 3,
        stall_retries: 2,
        agentMessageId: "strm_agent_result",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      wakeRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const firstTick = await scheduler.tick();
    expect(firstTick.firedEvents).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
      outcome: "headway",
      finalizer_rounds: 3,
      stall_retries: 2,
    });
    expect((await scheduler.describe()).window_wakes[0]).toMatchObject({
      trigger_name: "scheduled_reflection",
      outcome: "headway",
      finalizer_rounds: 3,
      stall_retries: 2,
    });
    expect(
      watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID),
    ).toMatchObject({
      lastTs: 1_000_000,
      lastEntryId: expect.any(String),
    });

    const secondTick = await scheduler.tick();
    expect(secondTick.firedEvents).toBe(0);
    expect(secondTick.dueEvents).toBe(0);

    const kinds = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    })
      .tail(4)
      .map((entry) => entry.kind);
    expect(kinds).toEqual(["internal_event", "tool_call", "tool_result", "internal_event"]);
  });

  it("merges prior self thought into scheduled reflection payload with self-private labels", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const trainOfThoughtRepository = new TrainOfThoughtRepository({
      db: harness.db,
      clock,
    });
    const selfEntityId = harness.entityRepository.resolve("self", {
      kind: "self",
      provenance: "assistant_seeded",
    });
    trainOfThoughtRepository.upsert({
      text: "I am still circling the open question.",
      selfEntityId,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "system_1",
        response: "Reflected.",
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_agent_prior_thought",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      trainOfThoughtRepository,
      sources: [trigger],
    });

    await scheduler.tick();

    const turnInput = turnRunner.run.mock.calls[0]?.[0];
    expect(turnInput?.autonomyTrigger?.payload).toMatchObject({
      prior_self_thought: {
        text: "I am still circling the open question.",
        self_entity_id: selfEntityId,
        disclosure_label: {
          disclosure_class: "self_private",
          private_to_entity_ids: [],
          public_to_entity_ids: [],
        },
      },
    });
  });

  it("merges prior self thought into every autonomous wake payload, not only reflection", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const trainOfThoughtRepository = new TrainOfThoughtRepository({
      db: harness.db,
      clock,
    });
    const selfEntityId = harness.entityRepository.resolve("self", {
      kind: "self",
      provenance: "assistant_seeded",
    });
    trainOfThoughtRepository.upsert({
      text: "Third retire tonight, and it worked again.",
      selfEntityId,
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(
        createStructuralTurnResult({
          emissionKind: "continue_thought",
        }),
      ),
    };
    const baseSource = createTestDueSource();
    const passthroughSource: AutonomyWakeSource = {
      ...baseSource,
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
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      trainOfThoughtRepository,
      sources: [passthroughSource],
    });

    await scheduler.tick();

    const turnInput = turnRunner.run.mock.calls[0]?.[0];
    expect(turnInput?.autonomyTrigger?.source_name).toBe("goal_followup_due");
    expect(turnInput?.autonomyTrigger?.payload).toMatchObject({
      goal_id: "goal_aaaaaaaaaaaaaaaa",
      prior_self_thought: {
        text: "Third retire tonight, and it worked again.",
        self_entity_id: selfEntityId,
        disclosure_label: {
          disclosure_class: "self_private",
        },
      },
    });
  });

  it("records a self decision only after a successful autonomous turn", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const selfDecisionRepository = {
      record: vi.fn(),
    };
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "system_1",
        response: "  Decidí revisar los objetivos pendientes.  ",
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_agent_decision",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      selfDecisionRepository,
      sources: [createTestDueSource()],
    });

    const result = await scheduler.tick();

    expect(result.firedEvents).toBe(1);
    expect(selfDecisionRepository.record).toHaveBeenCalledTimes(1);
    expect(selfDecisionRepository.record).toHaveBeenCalledWith(
      expect.objectContaining({
        occurredAt: 1_000_000,
        sessionId: DEFAULT_SESSION_ID,
        triggerName: "goal_followup_due",
        triggerType: "trigger",
        sourceEventId: "goal_aaaaaaaaaaaaaaaa:no-target:1000",
        fireEventId: expect.any(String),
        decisionSummary: "Decidí revisar los objetivos pendientes.",
        turnResultId: "strm_agent_decision",
        sourceStreamEntryIds: [expect.any(String), expect.any(String)],
      }),
    );
  });

  it("records separate decisions for recurring committed fires with the same due event id", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const selfDecisionRepository = new SelfDecisionRepository({
      db: harness.db,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "system_1",
        response: "Rechecked the same recurring condition.",
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_agent_same_due_event",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      selfDecisionRepository,
      sources: [createTestDueSource("recurring-source-event")],
    });

    const firstResult = await scheduler.tick();
    clock.advance(3_600_000);
    const secondResult = await scheduler.tick();

    expect(firstResult.firedEvents).toBe(1);
    expect(secondResult.firedEvents).toBe(1);
    expect(
      selfDecisionRepository.listRecentAutonomousSelfPrivate({
        sinceMs: 0,
        limit: 10,
      }),
    ).toHaveLength(2);
  });

  it("records and recalls the finalizer rationale for a no-output autonomous wake", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const selfDecisionRepository = new SelfDecisionRepository({ db: harness.db, clock });
    const decisionRationale = "Nie pojawiło się nic nowego, więc odpowiedź byłaby tylko echem.";
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "suppressed",
        response: "",
        emitted: false,
        emission: {
          kind: "suppressed",
          reason: "finalizer_no_output",
          primary_no_output_reason: "low_value_echo",
          decision_rationale: decisionRationale,
        },
        thoughts: [],
        usage: { input_tokens: 1, output_tokens: 1, stop_reason: "end_turn" },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_agent_suppressed",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      selfDecisionRepository,
      sources: [createTestDueSource("suppressed-source-event")],
    });

    const result = await scheduler.tick();
    expect(result.firedEvents).toBe(1);

    const rows = selfDecisionRepository.listRecentAutonomousSelfPrivate({
      sinceMs: 0,
      limit: 10,
    });
    expect(rows).toHaveLength(1);
    expect(rows[0]?.decisionSummary).toContain("Stayed silent");
    expect(rows[0]?.decisionSummary).toContain("low value echo");
    expect(rows[0]?.decisionRationale).toBe(decisionRationale);

    const recallRows = selectSelfDecisionIntrospection({
      repository: selfDecisionRepository,
      nowMs: clock.now(),
    });
    expect(recallRows).toHaveLength(1);
    expect(recallRows[0]?.text).toContain(rows[0]?.decisionSummary);
    expect(recallRows[0]?.text).toContain(`because ${decisionRationale}`);
  });

  it("does not reset stale-goal wake backoff for outbound emission alone", async () => {
    const runCase = async (input: {
      deliveryOutcome: Record<string, unknown>;
      emitted: boolean;
    }) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({
        clock,
      });
      const watermarkRepository = new StreamWatermarkRepository({
        db: harness.db,
        clock,
      });
      const goalId = "goal_aaaaaaaaaaaaaaaa";
      const otherGoalId = "goal_bbbbbbbbbbbbbbbb";
      const backoffProcessName = getExecutiveFocusGoalStaleBackoffProcessName(goalId);
      const otherBackoffProcessName = getExecutiveFocusGoalStaleBackoffProcessName(otherGoalId);
      watermarkRepository.set(backoffProcessName, DEFAULT_SESSION_ID, {
        lastTs: 750,
        lastEntryId: "previous-stale-wake",
        metadata: {
          empty_count: 2,
        },
      });
      watermarkRepository.set(otherBackoffProcessName, DEFAULT_SESSION_ID, {
        lastTs: 700,
        lastEntryId: "other-goal-stale-wake",
        metadata: {
          empty_count: 3,
        },
      });
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        watermarkRepository,
        turnOrchestrator: {
          run: vi.fn().mockResolvedValue({
            turn_id: "turn-stale-goal",
            mode: "idle",
            path: "suppressed",
            response: "",
            emitted: false,
            emission: {
              kind: "suppressed",
              reason: "finalizer_no_output",
            },
            thoughts: [],
            usage: {
              input_tokens: 1,
              output_tokens: 1,
              stop_reason: "end_turn",
            },
            retrievedEpisodeIds: [],
            referencedEpisodeIds: [],
            intents: [],
            toolCalls: [
              {
                callId: "toolu_outbound",
                name: OUTBOUND_POST_TOOL_NAME,
                input: {},
                output: {
                  outbound: {
                    emitted: input.emitted,
                    delivery_outcome: input.deliveryOutcome,
                  },
                },
                ok: true,
                durationMs: 1,
              },
            ],
            finalizer_rounds: 1,
            stall_retries: 0,
            agentMessageId: "strm_stale_goal",
          }),
        },
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({
              dataDir: harness.tempDir,
              sessionId,
              clock,
            }),
          clock,
        }),
        sources: [createExecutiveFocusGoalStaleSource(goalId)],
      });

      try {
        const result = await scheduler.tick();

        expect(result.firedEvents).toBe(1);
        return {
          progressedGoal: watermarkRepository.get(backoffProcessName, DEFAULT_SESSION_ID),
          otherGoal: watermarkRepository.get(otherBackoffProcessName, DEFAULT_SESSION_ID),
        };
      } finally {
        await harness.cleanup();
      }
    };

    await expect(
      runCase({
        deliveryOutcome: {
          state: "delivered",
          agent_message_id: "strm_delivered",
        },
        emitted: true,
      }),
    ).resolves.toMatchObject({
      progressedGoal: {
        lastTs: 1_000,
        lastEntryId: "goal_aaaaaaaaaaaaaaaa:stale:1000",
        metadata: {
          empty_count: 3,
        },
      },
      otherGoal: expect.objectContaining({
        lastEntryId: "other-goal-stale-wake",
        metadata: { empty_count: 3 },
      }),
    });

    await expect(
      runCase({
        deliveryOutcome: {
          state: "suppressed",
          reason: "finalizer_no_output",
        },
        emitted: false,
      }),
    ).resolves.toMatchObject({
      progressedGoal: {
        lastTs: 1_000,
        lastEntryId: "goal_aaaaaaaaaaaaaaaa:stale:1000",
        metadata: {
          empty_count: 3,
        },
      },
      otherGoal: {
        lastEntryId: "other-goal-stale-wake",
        metadata: { empty_count: 3 },
      },
    });

    await expect(
      runCase({
        deliveryOutcome: {
          state: "transport_failed",
          reason: "transport_failed",
          agent_message_id: "strm_transport_failed",
          stream_entry_id: "strm_transport_failed",
          source_type: "demo",
          error: "connector unavailable",
        },
        emitted: true,
      }),
    ).resolves.toMatchObject({
      progressedGoal: {
        lastTs: 1_000,
        lastEntryId: "goal_aaaaaaaaaaaaaaaa:stale:1000",
        metadata: {
          empty_count: 3,
        },
      },
      otherGoal: {
        lastEntryId: "other-goal-stale-wake",
        metadata: { empty_count: 3 },
      },
    });
  });

  it("stamps the per-goal brake when a followup wake only emits outbound", async () => {
    const clock = new ManualClock(1_100_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const emptyGoalId = "goal_aaaaaaaaaaaaaaaa";
    const headwayGoalId = "goal_bbbbbbbbbbbbbbbb";
    const untouchedGoalId = "goal_cccccccccccccccc";

    for (const goalId of [emptyGoalId, headwayGoalId, untouchedGoalId]) {
      watermarkRepository.set(
        getExecutiveFocusGoalStaleBackoffProcessName(goalId),
        DEFAULT_SESSION_ID,
        {
          lastTs: 500,
          lastEntryId: `prior-${goalId}`,
          metadata: { empty_count: 2 },
        },
      );
    }

    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["followup-empty", "followup-headway"],
      goalStaleBackoffActionAvailabilityKey: "outbound_action_surface_v1:test",
      payload: (_eventId, index) => ({
        goal_id: index === 0 ? emptyGoalId : headwayGoalId,
        last_progress_ts: 500,
      }),
    });
    const turnRunner = {
      run: vi
        .fn()
        .mockResolvedValueOnce(createStructuralTurnResult({ emissionKind: "suppressed" }))
        .mockResolvedValueOnce(
          createStructuralTurnResult({
            emissionKind: "suppressed",
            deliveredOutbound: true,
          }),
        ),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const result = await scheduler.tick();

    expect(result.firedEvents).toBe(2);
    expect(
      watermarkRepository.get(
        getExecutiveFocusGoalStaleBackoffProcessName(emptyGoalId),
        DEFAULT_SESSION_ID,
      ),
    ).toMatchObject({
      metadata: {
        empty_count: 3,
        action_availability_key: "outbound_action_surface_v1:test",
      },
    });
    expect(
      watermarkRepository.get(
        getExecutiveFocusGoalStaleBackoffProcessName(headwayGoalId),
        DEFAULT_SESSION_ID,
      ),
    ).toMatchObject({
      metadata: {
        empty_count: 3,
        action_availability_key: "outbound_action_surface_v1:test",
      },
    });
    expect(
      watermarkRepository.get(
        getExecutiveFocusGoalStaleBackoffProcessName(untouchedGoalId),
        DEFAULT_SESSION_ID,
      ),
    ).toMatchObject({
      lastEntryId: `prior-${untouchedGoalId}`,
      metadata: { empty_count: 2 },
    });
  });

  it("preserves the stamped action topology across an empty wake with no available action", async () => {
    const clock = new ManualClock(1_125_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const goalId = "goal_aaaaaaaaaaaaaaaa";
    const processName = getExecutiveFocusGoalStaleBackoffProcessName(goalId);
    const actionAvailabilityKey = "outbound_action_surface_v1:stable-topology";
    watermarkRepository.set(processName, DEFAULT_SESSION_ID, {
      lastTs: 500,
      lastEntryId: "prior-empty-wake",
      metadata: {
        empty_count: 2,
        action_availability_key: actionAvailabilityKey,
      },
    });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["followup-empty-without-action"],
          payload: () => ({
            goal_id: goalId,
            last_progress_ts: 500,
          }),
        }),
      ],
    });

    expect((await scheduler.tick()).firedEvents).toBe(1);
    expect(watermarkRepository.get(processName, DEFAULT_SESSION_ID)).toMatchObject({
      metadata: {
        empty_count: 3,
        action_availability_key: actionAvailabilityKey,
      },
    });
  });

  it("leaves the shared goal watermark untouched when followup stale-backoff respect is disabled", async () => {
    const clock = new ManualClock(1_150_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const goalId = "goal_aaaaaaaaaaaaaaaa";
    const processName = getExecutiveFocusGoalStaleBackoffProcessName(goalId);
    watermarkRepository.set(processName, DEFAULT_SESSION_ID, {
      lastTs: 500,
      lastEntryId: "rollback-shared-watermark",
      metadata: { empty_count: 3 },
    });
    const before = watermarkRepository.get(processName, DEFAULT_SESSION_ID);
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      respectGoalFollowupStaleBackoff: false,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["rollback-followup"],
          payload: () => ({
            goal_id: goalId,
            last_progress_ts: 500,
          }),
        }),
      ],
    });

    expect((await scheduler.tick()).firedEvents).toBe(1);
    expect(watermarkRepository.get(processName, DEFAULT_SESSION_ID)).toEqual(before);
  });

  it("classifies post-turn watermark failures as bookkeeping without recording a self decision", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const selfDecisionRepository = new SelfDecisionRepository({
      db: harness.db,
      clock,
    });
    const wakeRepository = new AutonomyWakesRepository({
      db: harness.db,
      clock,
    });
    const throwingWatermarkRepository = {
      set: vi.fn(() => {
        throw new Error("watermark unavailable");
      }),
    } as unknown as StreamWatermarkRepository;
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: throwingWatermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue({
          mode: "idle",
          path: "system_1",
          response: "The turn succeeded but the watermark will fail.",
          thoughts: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_agent_watermark_failure",
        }),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      selfDecisionRepository,
      sources: [createTestDueSource("watermark-failure-event")],
    });

    const result = await scheduler.tick();

    expect(result).toMatchObject({
      firedEvents: 1,
      errorCount: 0,
      bookkeepingErrorCount: 1,
      events: [expect.objectContaining({ status: "bookkeeping_error" })],
    });
    expect(
      selfDecisionRepository.listRecentAutonomousSelfPrivate({
        sinceMs: 0,
        limit: 10,
      }),
    ).toEqual([]);
    expect(wakeRepository.listSince(0, 1)[0]?.outcome).not.toBe("interrupted");
    expect(wakeRepository.listSince(0, 1)[0]?.outcome).not.toBeNull();
  });

  it("preserves the original bookkeeping failure when recording interrupted also fails", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const originalError = new Error("primary terminal outcome write failed");
    const interruptionError = new Error("interrupted outcome write failed");
    vi.spyOn(wakeRepository, "recordOutcome")
      .mockImplementationOnce(() => {
        throw originalError;
      })
      .mockImplementationOnce(() => {
        throw interruptionError;
      });
    const onError = vi.fn();
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [createTestDueSource("double-outcome-write-failure")],
    });
    scheduler.setObserver({ onError });

    const result = await scheduler.tick();

    expect(result).toMatchObject({
      firedEvents: 1,
      bookkeepingErrorCount: 1,
      events: [
        expect.objectContaining({
          status: "bookkeeping_error",
          outcomeSummary: expect.stringContaining(originalError.message),
        }),
      ],
    });
    expect(onError).toHaveBeenCalledTimes(2);
    expect(onError.mock.calls[0]?.[0]).toMatchObject({ cause: originalError });
    expect(onError.mock.calls[1]?.[0]).toMatchObject({ cause: interruptionError });
  });

  it.each([true, false])(
    "preserves error execution counts or null when recorded=%s",
    async (recorded) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const failure = new Error("Turn failed at its outer rejection boundary");
      if (recorded) {
        associateTurnExecutionMetricsWithError(failure, { finalizer_rounds: 2, stall_retries: 3 });
      }
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter,
        watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
        turnOrchestrator: { run: vi.fn().mockRejectedValue(failure) },
        toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
        sources: [createTestDueSource("error-execution-counts")],
      });
      expect(await scheduler.tick()).toMatchObject({
        errorCount: 1,
        events: [expect.objectContaining({ errorName: "Error" })],
      });
      expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
        outcome: "error",
        finalizer_rounds: recorded ? 2 : null,
        stall_retries: recorded ? 3 : null,
      });
    },
  );

  it("records the error outcome when the failed turn's metrics name the questions it showed", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const failure = new Error("Failed to complete Anthropic request: Overloaded");
    associateTurnExecutionMetricsWithError(failure, {
      shownOpenQuestionIds: ["oq_shown"],
      finalizer_rounds: 1,
      stall_retries: 0,
    });
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter,
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: { run: vi.fn().mockRejectedValue(failure) },
      toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
      sources: [createTestDueSource("shown-question-error-counts")],
    });

    expect(await scheduler.tick()).toMatchObject({
      errorCount: 1,
      events: [expect.objectContaining({ status: "error", errorName: "Error" })],
    });
    expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
      outcome: "error",
      outcome_detail: expect.stringContaining("Overloaded"),
      finalizer_rounds: 1,
      stall_retries: 0,
    });
  });

  it("records interrupted with executed counts when completed-turn outcome bookkeeping fails", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const originalRecordOutcome = wakeRepository.recordOutcome.bind(wakeRepository);
    const originalError = new Error("terminal outcome write failed");
    vi.spyOn(wakeRepository, "recordOutcome")
      .mockImplementationOnce(() => {
        throw originalError;
      })
      .mockImplementation(originalRecordOutcome);
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(
          createStructuralTurnResult({
            emissionKind: "suppressed",
            finalizerRounds: 2,
            stallRetries: 3,
          }),
        ),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [createTestDueSource("interrupted-outcome")],
    });

    const result = await scheduler.tick();

    expect(result.events[0]).toMatchObject({
      status: "bookkeeping_error",
      outcomeSummary: expect.stringContaining(originalError.message),
      errorName: "AutonomyBookkeepingError",
    });
    expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
      outcome: "interrupted",
      outcome_detail: expect.stringContaining(originalError.message),
      finalizer_rounds: 2,
      stall_retries: 3,
    });
  });

  it("names the failure behind a preparation error in the stored outcome detail", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: turnRunner,
      // Nothing is registered, so the source's preparation dispatch fails. The
      // wrapper sentence is the same for every preparation failure of this
      // source: without the cause the record cannot tell them apart.
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [createTestDueSource("preparation-cause-event", "scheduled_reflection")],
    });

    expect(await scheduler.tick()).toMatchObject({
      errorCount: 1,
      events: [expect.objectContaining({ errorName: "AutonomySourcePreparationError" })],
    });
    expect(turnRunner.run).not.toHaveBeenCalled();
    expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
      outcome: "error",
      outcome_detail:
        "Autonomous source preparation failed: AutonomySourcePreparationError: Autonomy source scheduled_reflection could not prepare due events; caused by Unknown tool",
    });
  });

  it("does not record self decisions for budget skips, preparation errors, busy skips, or turn errors", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;

    const runCase = async (input: {
      source: AutonomyWakeSource;
      maxWakesPerWindow?: number;
      seedBudgetWake?: boolean;
      turnResult: unknown;
    }) => {
      const selfDecisionRepository = {
        record: vi.fn(),
      };
      const wakeRepository = new AutonomyWakesRepository({
        db: harness.db,
        clock,
      });

      if (input.seedBudgetWake === true) {
        wakeRepository.record({
          trigger_name: "scheduled_reflection",
          condition_name: null,
          session_id: DEFAULT_SESSION_ID,
          wake_source_type: "trigger",
        });
      }

      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        budgetWindowMs: 60_000,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: input.maxWakesPerWindow ?? 6,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        watermarkRepository: new StreamWatermarkRepository({
          db: harness.db,
          clock,
        }),
        turnOrchestrator: {
          run:
            input.turnResult instanceof Error
              ? vi.fn().mockRejectedValue(input.turnResult)
              : vi.fn().mockResolvedValue(input.turnResult),
        },
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({
              dataDir: harness.tempDir,
              sessionId,
              clock,
            }),
          clock,
        }),
        selfDecisionRepository,
        sources: [input.source],
      });

      const result = await scheduler.tick();

      expect(selfDecisionRepository.record).not.toHaveBeenCalled();
      return result;
    };

    await expect(
      runCase({
        source: createTestDueSource("budget-skipped-event"),
        maxWakesPerWindow: 1,
        seedBudgetWake: true,
        turnResult: {
          mode: "idle",
          path: "system_1",
          response: "Should not run.",
          thoughts: [],
          usage: { input_tokens: 1, output_tokens: 1, stop_reason: "end_turn" },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_agent_budget_skip",
        },
      }),
    ).resolves.toMatchObject({ budgetSkipped: 1 });

    await expect(
      runCase({
        source: createTestDueSource("preparation-error-event", "scheduled_reflection"),
        turnResult: {
          mode: "idle",
          path: "system_1",
          response: "Should not run.",
          thoughts: [],
          usage: { input_tokens: 1, output_tokens: 1, stop_reason: "end_turn" },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_agent_preparation_error",
        },
      }),
    ).resolves.toMatchObject({ errorCount: 1 });

    await expect(
      runCase({
        source: createTestDueSource("busy-skipped-event"),
        turnResult: new SessionBusyError("busy"),
      }),
    ).resolves.toMatchObject({ busySkipped: 1 });

    await expect(
      runCase({
        source: createTestDueSource("turn-error-event"),
        turnResult: new Error("turn failed"),
      }),
    ).resolves.toMatchObject({ errorCount: 1 });
  });

  it.each([undefined, 45_000])(
    "passes preparation-tool timeout %s to the dispatcher",
    async (prepToolTimeoutMs) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const dispatcher = new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      });
      dispatcher.register(
        createCommitmentsListTool({
          listCommitments: () => [],
        }),
      );
      const dispatch = vi.spyOn(dispatcher, "dispatch");
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        prepToolTimeoutMs,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
        turnOrchestrator: {
          run: vi
            .fn()
            .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
        },
        toolDispatcher: dispatcher,
        sources: [createTestDueSource("prep-timeout-event", "commitment_expiring")],
      });

      expect((await scheduler.tick()).firedEvents).toBe(1);
      expect(dispatch).toHaveBeenCalledWith(
        expect.objectContaining({
          timeoutPolicy: { timeoutMs: prepToolTimeoutMs ?? 120_000, maxTimeoutMs: 300_000 },
          deadlineAt: 1_300_000,
        }),
      );
    },
  );

  it.each([
    { firstElapsedMs: 180_000, preparedCount: 3 },
    { firstElapsedMs: 180_001, preparedCount: 1 },
    { firstElapsedMs: 299_000, preparedCount: 1 },
  ])(
    "preserves $preparedCount prepared questions after a $firstElapsedMs ms search and defers the rest",
    async ({ firstElapsedMs, preparedCount }) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const questions = Array.from({ length: 3 }, (_, index) =>
        harness.openQuestionsRepository.add({
          question: `Question ${index}`,
          urgency: 0.5,
          source: "user",
          provenance: { kind: "system" },
          last_touched: clock.now() - 100_000 + index,
        }),
      );
      const source = createOpenQuestionDormantTrigger({
        openQuestionsRepository: harness.openQuestionsRepository,
        watermarkRepository,
        dormantMs: 50_000,
        clock,
      });
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      let searches = 0;
      const dispatch = vi.spyOn(dispatcher, "dispatch").mockImplementation(async () => {
        if (searches++ === 0) clock.advance(firstElapsedMs);
        return {
          callId: "prep",
          toolName: "tool.episodic.search",
          ok: true,
          output: { episodes: [{ id: "ep_prepared" }] },
          durationMs: 0,
        };
      });
      const turnRunner = {
        run: vi.fn().mockResolvedValue({
          ...createStructuralTurnResult({ emissionKind: "suppressed" }),
          // Other prompt sections can show questions too. Only this admission's
          // prepared payload may advance the trigger's completion watermarks.
          shownOpenQuestionIds: questions.map((question) => question.id),
        }),
      };
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1000,
        prepToolTimeoutMs: 120_000,
        prepToolMaxTimeoutMs: 300_000,
        preparationMaxElapsedMs: 300_000,
        maxWakesPerWindow: 6,
        clock,
        createStreamWriter,
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [source],
      });
      expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, errorCount: 0 });
      expect(dispatch).toHaveBeenCalledTimes(preparedCount);
      expect(dispatch.mock.calls.map(([call]) => call.deadlineAt)).toEqual(
        Array(preparedCount).fill(1_300_000),
      );
      const payload = turnRunner.run.mock.calls[0]![0].autonomyTrigger.payload;
      expect(
        [payload, ...payload.additional_questions].map((question) => question.open_question_id),
      ).toEqual(questions.slice(0, preparedCount).map((question) => question.id));
      expect(payload.related_episodes).toEqual([{ id: "ep_prepared" }]);
      for (const [index, question] of questions.entries()) {
        const watermark = watermarkRepository.get(
          `autonomy:open-question-dormant:${question.id}:${question.last_touched}`,
          DEFAULT_SESSION_ID,
        );
        if (index < preparedCount) expect(watermark).not.toBeNull();
        else {
          expect(watermark).toBeNull();
          expect(
            harness.openQuestionsRepository.get(question.id)?.unresolved_rumination_ticks,
          ).toBe(0);
        }
      }
      if (preparedCount === 1) {
        expect((await source.scan())[0]?.payload.open_question_id).toBe(questions[1]!.id);
        expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, errorCount: 0 });
        expect(dispatch).toHaveBeenCalledTimes(3);
        expect(turnRunner.run.mock.calls[1]![0].autonomyTrigger.payload.open_question_id).toBe(
          questions[1]!.id,
        );
      }
      expect(await source.scan()).toEqual([]);
    },
  );

  it("spends one preparation deadline across question searches and traces a bounded timeout", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    const dispatch = vi
      .spyOn(dispatcher, "dispatch")
      .mockImplementationOnce(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
        clock.advance(20);
        return {
          callId: "first",
          toolName: "tool.episodic.search",
          ok: true,
          output: { episodes: [] },
          durationMs: 20,
        };
      })
      .mockImplementationOnce(
        async (call) =>
          await new Promise((_, reject) => {
            call.signal?.addEventListener("abort", () => reject(call.signal?.reason), {
              once: true,
            });
          }),
      );
    const source = createTestDueSource("prep-questions", "open_question_dormant", "contemplative");
    const events = await source.scan();
    source.scan = async () => [
      {
        ...events[0]!,
        payload: {
          open_question_id: "oq_aaaaaaaaaaaaaaaa",
          question: "First question",
          urgency: 1,
          last_touched: 0,
          unresolved_rumination_ticks: 0,
          last_ruminated_at: null,
          additional_questions: [
            {
              open_question_id: "oq_bbbbbbbbbbbbbbbb",
              question: "Second question",
              urgency: 1,
              last_touched: 0,
              unresolved_rumination_ticks: 0,
              last_ruminated_at: null,
            },
            {
              open_question_id: "oq_cccccccccccccccc",
              question: "Third question",
              urgency: 1,
              last_touched: 0,
              unresolved_rumination_ticks: 0,
              last_ruminated_at: null,
            },
          ],
        },
      },
    ];
    const run = vi.fn();
    const emit = vi.fn();
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1000,
      prepToolTimeoutMs: 80,
      prepToolMaxTimeoutMs: 150,
      preparationMaxElapsedMs: 100,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: { run },
      toolDispatcher: dispatcher,
      sources: [source],
      tracer: { enabled: true, includePayloads: false, emit },
    });
    expect(await scheduler.tick()).toMatchObject({ errorCount: 1 });
    expect(run).not.toHaveBeenCalled();
    expect(dispatch).toHaveBeenCalledTimes(2);
    expect(dispatch.mock.calls.map(([call]) => call.deadlineAt)).toEqual([1_000_100, 1_000_100]);
    expect(dispatch.mock.calls[1]?.[0].signal?.aborted).toBe(true);
    expect(emit).toHaveBeenCalledWith(
      "autonomy.preparation.completed",
      expect.objectContaining({ outcome: "timed_out", budgetMs: 100 }),
    );
  });

  it.each(["operational", "contemplative"] as const)(
    "retains %s preparation failures without spending budget, with 10m-to-1h retry spacing",
    async (sourceCategory) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const source = createTestDueSource(
        "loaded-retrieval",
        "open_question_dormant",
        sourceCategory,
      );
      const [event] = await source.scan();
      source.scan = vi.fn(async () => [
        {
          ...event!,
          id: `loaded-retrieval:${clock.now()}`,
          payload: { question: "What remains open?" },
        },
      ]);
      const dispatcher = new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      });
      const dispatch = vi.spyOn(dispatcher, "dispatch").mockResolvedValue({
        callId: "prep",
        toolName: "tool.episodic.search",
        ok: false,
        error: "retrieval timed out",
        durationMs: 90_000,
      });
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "message" })),
      };
      const options = {
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 60_000,
        maxWakesPerWindow: 1,
        budgetWindowMs: 86_400_000,
        reservedContemplativeWakesPerWindow: sourceCategory === "contemplative" ? 1 : 0,
        clock,
        createStreamWriter: (sessionId: typeof DEFAULT_SESSION_ID) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [source],
      };
      const scheduler = createScheduler(options);
      expect(await scheduler.tick()).toMatchObject({ sourceErrorCount: 1, budgetSkipped: 0 });
      let failures = 1;
      for (const delay of [600_000, 1_200_000, 2_400_000, 3_600_000, 3_600_000]) {
        clock.advance(delay - 1);
        expect((await scheduler.tick()).events).toEqual([]);
        expect(dispatch).toHaveBeenCalledTimes(failures);
        clock.advance(1);
        expect(await scheduler.tick()).toMatchObject({ sourceErrorCount: 1, budgetSkipped: 0 });
        failures += 1;
      }
      expect(turnRunner.run).not.toHaveBeenCalled();
      expect(wakeRepository.countSince(0)).toBe(failures);
      expect(
        wakeRepository
          .listSince(0, failures)
          .every((wake) => wake.preparation_failed && wake.outcome === "error"),
      ).toBe(true);
      expect(await scheduler.describe()).toMatchObject({
        budget: {
          used_in_current_window: 0,
          contemplative_used_in_current_window: 0,
          next_budget_slot_frees_at: null,
          wakes_in_current_window_by_trigger: [
            { wake_count: failures, outcome_counts: { error: failures } },
          ],
        },
        fleet_brake: {
          window_outcomes: { error: failures },
          window_error_reasons: { total: failures },
        },
        window_wakes: Array.from({ length: failures }, () =>
          expect.objectContaining({ outcome: "error", preparation_failed: true }),
        ),
      });

      // Recover on this scheduler and source after escalation reached its cap.
      clock.advance(3_600_000);
      dispatch.mockResolvedValueOnce({
        callId: "prep",
        toolName: "tool.episodic.search",
        ok: true,
        output: { episodes: [] },
        durationMs: 1,
      });
      expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, budgetSkipped: 0 });
      expect(await scheduler.describe()).toMatchObject({
        budget: {
          used_in_current_window: 1,
          contemplative_used_in_current_window: sourceCategory === "contemplative" ? 1 : 0,
          next_budget_slot_frees_at: clock.now() + options.budgetWindowMs + 1,
        },
      });
      expect((await scheduler.tick()).budgetSkipped).toBe(1);

      // Once that completed wake ages out, a new failure must restart at 10m.
      // Expiry alone does not clear source escalation history; successful prep does.
      clock.advance(options.budgetWindowMs + 1);
      expect((await scheduler.tick()).sourceErrorCount).toBe(1);
      expect(dispatch).toHaveBeenCalledTimes(failures + 2);
      clock.advance(599_999);
      expect((await scheduler.tick()).events).toEqual([]);
      expect(dispatch).toHaveBeenCalledTimes(failures + 2);
      clock.advance(1);
      expect((await scheduler.tick()).sourceErrorCount).toBe(1);
      expect(dispatch).toHaveBeenCalledTimes(failures + 3);
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
    },
  );

  it.each(["operational", "contemplative"] as const)(
    "finalizes a failed initial %s wake append before rethrowing, waiving budget and spacing retries",
    async (sourceCategory) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const source = createTestDueSource(
        "synthetic-initial-append-failure",
        "goal_followup_due",
        sourceCategory,
      );
      source.buildTurn = vi.fn(source.buildTurn);
      source.onFired = vi.fn();
      const [event] = await source.scan();
      const failure = new Error("synthetic initial wake append failed");
      const failedAppend = vi.fn(async () => {
        throw failure;
      });
      let rejectAppend = true;
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) => {
        const writer = new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
        if (rejectAppend) vi.spyOn(writer, "append").mockImplementation(failedAppend);
        return writer;
      };
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      const dispatch = vi.spyOn(dispatcher, "dispatch");
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "message" })),
      };
      const options = {
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 60_000,
        maxWakesPerWindow: 1,
        maxWakesPerWindowBySource: { goal_followup_due: 1 },
        budgetWindowMs: 86_400_000,
        reservedContemplativeWakesPerWindow: sourceCategory === "contemplative" ? 1 : 0,
        clock,
        createStreamWriter,
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [source],
      };
      const scheduler = createScheduler(options);
      await expect(scheduler.tick()).rejects.toBe(failure);
      expect(failedAppend).toHaveBeenCalledOnce(); // No second append to report a failed writer.
      expect(wakeRepository.listSince(0, 10)).toMatchObject([
        {
          outcome: "error",
          preparation_failed: true,
          turn_provider_failed: false,
          finalizer_rounds: 0,
          stall_retries: 0,
          outcome_detail:
            "Autonomous source preparation failed: Error: synthetic initial wake append failed",
        },
      ]);
      expect(await scheduler.describe()).toMatchObject({
        budget: { used_in_current_window: 0, next_budget_slot_frees_at: null },
      });
      expect(await createScheduler(options).describe()).toMatchObject({
        budget: { used_in_current_window: 0 },
      });
      expect(await scheduler.tick()).toMatchObject({
        firedEvents: 0,
        budgetSkipped: 0,
        events: [],
      });
      clock.advance(599_999);
      expect((await scheduler.tick()).events).toEqual([]);
      expect(failedAppend).toHaveBeenCalledOnce();
      clock.advance(1);
      await expect(scheduler.tick()).rejects.toBe(failure);
      expect(failedAppend).toHaveBeenCalledTimes(2);
      expect(dispatch).not.toHaveBeenCalled();
      expect(source.buildTurn).not.toHaveBeenCalled();
      expect(source.onFired).not.toHaveBeenCalled();
      expect(turnRunner.run).not.toHaveBeenCalled();
      expect(watermarkRepository.get(event!.watermarkProcessName, DEFAULT_SESSION_ID)).toBeNull();
      expect(
        new StreamReader({ dataDir: harness.tempDir, sessionId: DEFAULT_SESSION_ID }).tail(10),
      ).toEqual([]);

      // A second pre-turn failure doubles the same source retry delay to 20m.
      rejectAppend = false;
      clock.advance(1_199_999);
      expect((await scheduler.tick()).events).toEqual([]);
      expect(turnRunner.run).not.toHaveBeenCalled();
      clock.advance(1);
      expect(await scheduler.tick()).toMatchObject({ firedEvents: 1, budgetSkipped: 0 });
      expect(turnRunner.run).toHaveBeenCalledOnce();
      expect(await scheduler.describe()).toMatchObject({ budget: { used_in_current_window: 1 } });
      scheduler.closeAdmission();
      expect(wakeRepository.listSince(0, 10).filter((wake) => wake.outcome === null)).toEqual([]);
      expect(wakeRepository.countSince(0, { outcome: "error" })).toBe(2);
    },
  );

  it("preserves the last freshness bypass after prep failure and admits its retry during cooldown", async () => {
    const clock = new ManualClock(2_400_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 5,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now(),
      bypass_count: 2,
    });
    const fleetBefore = watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID);
    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["fresh-question"],
      sourceName: "open_question_dormant",
      stateTs: () => clock.now(),
      payload: () => ({ question: "What remains open?" }),
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    const dispatch = vi
      .spyOn(dispatcher, "dispatch")
      .mockResolvedValueOnce({
        callId: "prep",
        toolName: "tool.episodic.search",
        ok: false,
        error: "retrieval timed out",
        durationMs: 90_000,
      })
      .mockResolvedValue({
        callId: "prep",
        toolName: "tool.episodic.search",
        ok: true,
        output: { episodes: [] },
        durationMs: 1,
      });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    // Direct construction intentionally retains the production fleet brake.
    const scheduler = new AutonomyScheduler({
      enabled: true,
      intervalMs: 60_000,
      maxWakesPerWindow: 1,
      budgetWindowMs: 86_400_000,
      clock,
      wakeRepository,
      watermarkRepository,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [source],
    });
    expect(await scheduler.describe()).toMatchObject({
      fleet_brake: {
        enabled: true,
        bypass_count: 2,
        freshness_bypass_cap: 3,
        cooldown_until: clock.now() + 1_800_000,
      },
    });
    expect(await scheduler.tick()).toMatchObject({
      sourceErrorCount: 1,
      fleetCooldownSkipped: 0,
      budgetSkipped: 0,
    });
    expect(turnRunner.run).not.toHaveBeenCalled();
    expect(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)).toEqual(
      fleetBefore,
    );
    expect(wakeRepository.countSince(0)).toBe(1);
    expect(wakeRepository.countSince(0, { excludePreparationFailures: true })).toBe(0);
    expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
      outcome: "error",
      preparation_failed: true,
    });
    expect(await scheduler.describe()).toMatchObject({
      budget: { used_in_current_window: 0 },
      fleet_brake: { bypass_count: 2 },
    });
    clock.advance(599_999);
    expect((await scheduler.tick()).events).toEqual([]);
    expect(dispatch).toHaveBeenCalledTimes(1);
    clock.advance(1);
    expect((await scheduler.describe()).fleet_brake.cooldown_until).toBeGreaterThan(clock.now());
    expect(await scheduler.tick()).toMatchObject({
      firedEvents: 1,
      sourceErrorCount: 0,
      fleetCooldownSkipped: 0,
      budgetSkipped: 0,
    });
    expect(dispatch).toHaveBeenCalledTimes(2);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(wakeRepository.countSince(0)).toBe(2);
    expect(wakeRepository.countSince(0, { excludePreparationFailures: true })).toBe(1);
    expect(await scheduler.describe()).toMatchObject({
      budget: { used_in_current_window: 1 },
      fleet_brake: { empty_streak: 6, bypass_count: 3 },
    });
  });

  it.each([
    {
      kind: "wrapped transport",
      failure: new LLMError("任意の文言", { code: "LLM_CALL_TIMED_OUT" }),
      globalCircuit: true,
    },
    {
      kind: "unwrapped streamed provider",
      failure: new Anthropic.APIError(undefined, {}, "任意の文言", undefined, "overloaded_error"),
      globalCircuit: false,
    },
  ])(
    "preserves the last freshness bypass after a $kind failure while retaining error brakes",
    async ({ failure, globalCircuit }) => {
      const clock = new ManualClock(2_400_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const failedAt = clock.now();
      setFleetBrakeState(watermarkRepository, clock, {
        empty_streak: 5,
        streak_anchor_ts: failedAt - 1_000,
        last_wake_ts: failedAt,
        error_streak: 2,
        last_error_ts: failedAt - 1_000,
        bypass_count: 2,
      });
      const source = createPersistentDueSource({
        watermarkRepository,
        eventIds: ["provider-recovery"],
        sourceName: "open_question_dormant",
        stateTs: () => failedAt,
        payload: () => ({ question: "What remains open?" }),
      });
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      vi.spyOn(dispatcher, "dispatch").mockResolvedValue({
        callId: "prep",
        toolName: "tool.episodic.search",
        ok: true,
        output: { episodes: [] },
        durationMs: 1,
      });
      const turnRunner = {
        run: vi
          .fn()
          .mockRejectedValueOnce(failure)
          .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      // Keep the production fleet governor enabled, with only one bypass left.
      const scheduler = new AutonomyScheduler({
        enabled: true,
        intervalMs: 60_000,
        maxWakesPerWindow: 1,
        budgetWindowMs: 86_400_000,
        clock,
        wakeRepository,
        watermarkRepository,
        createStreamWriter,
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [source],
      });
      expect(await scheduler.tick()).toMatchObject({
        errorCount: 1,
        fleetCooldownSkipped: 0,
        budgetSkipped: 0,
      });
      expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
        outcome: "error",
        preparation_failed: false,
        turn_provider_failed: true,
      });
      expect(await scheduler.describe()).toMatchObject({
        budget: { used_in_current_window: 0, next_budget_slot_frees_at: null },
        fleet_brake: {
          enabled: true,
          bypass_count: 2,
          error_streak: globalCircuit ? 3 : 2,
          error_paused_until: globalCircuit ? failedAt + 300_000 : null,
        },
      });

      clock.advance(29_999);
      expect((await scheduler.tick()).events).toEqual([]);
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
      clock.advance(1);
      if (globalCircuit) {
        expect(await scheduler.tick()).toMatchObject({ errorCircuitSkipped: 1, firedEvents: 0 });
        expect(turnRunner.run).toHaveBeenCalledTimes(1);
        clock.advance(270_000);
      }
      expect((await scheduler.describe()).fleet_brake.cooldown_until).toBeGreaterThan(clock.now());
      expect(await scheduler.tick()).toMatchObject({
        firedEvents: 1,
        budgetSkipped: 0,
        fleetCooldownSkipped: 0,
        errorCircuitSkipped: 0,
      });
      expect(turnRunner.run).toHaveBeenCalledTimes(2);
      expect(wakeRepository.countSince(0)).toBe(2);
      expect(wakeRepository.countSince(0, { excludeTurnProviderFailures: true })).toBe(1);
      expect(await scheduler.describe()).toMatchObject({
        budget: { used_in_current_window: 1 },
        fleet_brake: { empty_streak: 6, error_streak: 0, bypass_count: 3 },
      });
    },
  );

  it("keeps a long retrieval preparation single-flight and counts every refused interval fire", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const source = createTestDueSource("slow-question", "open_question_dormant");
    const [event] = await source.scan();
    source.scan = vi
      .fn()
      .mockResolvedValue([{ ...event!, payload: { question: "What remains open?" } }]);
    source.buildTurn = vi.fn(source.buildTurn);
    const relatedEpisodes = [{ id: "ep_aaaaaaaaaaaaaaaa", narrative: "Full retrieval result" }];
    let finishPreparation!: (value: Awaited<ReturnType<ToolDispatcher["dispatch"]>>) => void;
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    const dispatch = vi.spyOn(dispatcher, "dispatch").mockImplementation(
      () =>
        new Promise((resolve) => {
          finishPreparation = resolve;
        }),
    );
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "message" })),
    };
    let intervalCallback!: () => void;
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 10_000,
      maxWakesPerWindow: 1,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [source],
      setIntervalFn: ((callback: () => void) => {
        intervalCallback = callback;
        return 1;
      }) as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });
    scheduler.start();
    const tick = scheduler.tick();
    await vi.waitFor(() => expect(dispatch).toHaveBeenCalledTimes(1));
    for (let fire = 0; fire < 8; fire += 1) {
      clock.advance(10_000);
      intervalCallback();
    }
    expect(turnRunner.run).not.toHaveBeenCalled();
    expect(source.scan).toHaveBeenCalledTimes(1);
    expect(await scheduler.describe()).toMatchObject({
      tick_in_flight: true,
      dropped_interval_fires: { since_interval_armed: 8, current_tick: 8 },
      budget: { used_in_current_window: 1 },
    });
    expect(dispatch).toHaveBeenCalledWith(
      expect.objectContaining({
        timeoutPolicy: { timeoutMs: 120_000, maxTimeoutMs: 300_000 },
        toolName: "tool.episodic.search",
        input: { query: "What remains open?", limit: 5 },
      }),
    );
    finishPreparation({
      callId: "prep",
      toolName: "tool.episodic.search",
      ok: true,
      output: { episodes: relatedEpisodes },
      durationMs: 80_000,
    });
    expect((await tick).firedEvents).toBe(1);
    expect(source.buildTurn).toHaveBeenCalledWith(
      expect.objectContaining({
        payload: { question: "What remains open?", related_episodes: relatedEpisodes },
      }),
    );
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(await scheduler.describe()).toMatchObject({
      tick_in_flight: false,
      dropped_interval_fires: { since_interval_armed: 8, current_tick: null },
    });
    await scheduler.stop();
  });

  // What the in-flight clause on a non-autonomous page may claim: the refused
  // fire is a tick that cannot start, not a wake -- the in-flight tick starts
  // its next admitted wake itself, with the flag still true.
  it("starts the next admitted wake inside a tick whose interval fires are refused", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const goalSource = createTestDueSource();
    goalSource.scan = vi.fn(goalSource.scan);
    const conditionSource = createTestDueSource("condition-1", "commitment_revoked");
    conditionSource.scan = vi.fn().mockResolvedValue([
      {
        id: "condition-1",
        sourceName: "commitment_revoked",
        sourceType: "trigger",
        watermarkProcessName: "autonomy:test:condition-1",
        sortTs: 2_000,
        payload: { commitment_id: "cmt_aaaaaaaaaaaaaaaa" },
      },
    ]);
    let finishFirstTurn!: (result: TurnResult) => void;
    const inFlightWhenSecondTurnStarted: boolean[] = [];
    let scheduler!: AutonomyScheduler;
    const turnRunner = {
      run: vi
        .fn()
        .mockImplementationOnce(
          () =>
            new Promise<TurnResult>((resolve) => {
              finishFirstTurn = resolve;
            }),
        )
        .mockImplementationOnce(async () => {
          inFlightWhenSecondTurnStarted.push((await scheduler.describe()).tick_in_flight);
          return createStructuralTurnResult({ emissionKind: "message" });
        }),
    };
    let intervalCallback!: () => void;
    scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 10_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [goalSource, conditionSource],
      setIntervalFn: ((callback: () => void) => {
        intervalCallback = callback;
        return 1;
      }) as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });
    scheduler.start();
    const tick = scheduler.tick();
    await vi.waitFor(() => expect(turnRunner.run).toHaveBeenCalledTimes(1));
    clock.advance(10_000);
    intervalCallback();
    expect(await scheduler.describe()).toMatchObject({
      tick_in_flight: true,
      dropped_interval_fires: { since_interval_armed: 1, current_tick: 1 },
    });
    finishFirstTurn(createStructuralTurnResult({ emissionKind: "message" }));
    expect(await tick).toMatchObject({ firedEvents: 2, droppedIntervalFires: 1 });
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
    expect(inFlightWhenSecondTurnStarted).toEqual([true]);
    expect(goalSource.scan).toHaveBeenCalledTimes(1);
    await scheduler.stop();
  });

  it("respects maxWakesPerWindow", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    harness.commitmentRepository.add({
      type: "promise",
      directiveFamily: "first_expiring_commitment",
      directive: "First expiring commitment",
      priority: 5,
      provenance: { kind: "manual" },
      expiresAt: clock.now() + 5_000,
    });
    harness.commitmentRepository.add({
      type: "promise",
      directiveFamily: "second_expiring_commitment",
      directive: "Second expiring commitment",
      priority: 4,
      provenance: { kind: "manual" },
      expiresAt: clock.now() + 6_000,
    });

    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createCommitmentsListTool({
        listCommitments: () =>
          harness.commitmentRepository.list({
            activeOnly: true,
          }),
      }),
    );
    const trigger = createCommitmentExpiringTrigger({
      commitmentRepository: harness.commitmentRepository,
      watermarkRepository,
      lookaheadMs: 20_000,
      clock,
    });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue({
          mode: "idle",
          path: "system_1",
          response: "Processed one commitment.",
          thoughts: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_agent_budget",
        }),
      },
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const result = await scheduler.tick();
    expect(result.firedEvents).toBe(1);
    expect(result.budgetSkipped).toBe(1);
  });

  it("caps only the stored primary source, reports usage, and admits it after window roll-off", async () => {
    const clock = new ManualClock(1_000_000);
    const h = await createOfflineTestHarness({ clock });
    cleanup = h.cleanup;
    const wakes = new AutonomyWakesRepository({ db: h.db, clock });
    wakes.record({
      trigger_name: "open_question_dormant",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
    });
    const failed = wakes.record({
      trigger_name: "open_question_dormant",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
    });
    wakes.recordOutcome(failed.id, "error", "preparation failed", null, undefined, {
      preparationFailed: true,
    });
    const providerFailed = wakes.record({
      trigger_name: "open_question_dormant",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
    });
    wakes.recordOutcome(providerFailed.id, "error", "provider failed", null, undefined, {
      turnProviderFailed: true,
    });
    const run = vi
      .fn()
      .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" }));
    const dispatcher = new ToolDispatcher({
      clock,
      createStreamWriter: (sessionId) => new StreamWriter({ dataDir: h.tempDir, sessionId, clock }),
    });
    vi.spyOn(dispatcher, "dispatch").mockResolvedValue({
      callId: "prep",
      toolName: "tool.episodic.search",
      ok: true,
      output: { episodes: [] },
      durationMs: 0,
    });
    const scheduler = createScheduler({
      db: h.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 25,
      maxWakesPerWindowBySource: { open_question_dormant: 1 },
      budgetWindowMs: 1_000,
      clock,
      createStreamWriter: (sessionId) => new StreamWriter({ dataDir: h.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: h.db, clock }),
      turnOrchestrator: { run },
      toolDispatcher: dispatcher,
      sources: [
        createTestDueSource("a-capped", "open_question_dormant"),
        createTestDueSource("b-other", "scheduled_wake", "contemplative"),
      ],
    });
    const first = await scheduler.tick();
    expect((await scheduler.describe()).budget.source_budgets).toEqual([
      { source: "open_question_dormant", usage: 1, limit: 1 },
    ]);
    expect((await scheduler.describe()).budget).toMatchObject({
      window_ms: 1_000,
      window_started_at: clock.now() - 1_000,
    });
    expect(first.events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "a-capped",
          status: "budget_skipped",
          sourceBudget: {
            source: "open_question_dormant",
            usage: 1,
            limit: 1,
            reason: "source_limit",
          },
        }),
        expect.objectContaining({ id: "b-other", status: "fired" }),
      ]),
    );
    clock.advance(1_001);
    expect((await scheduler.describe()).budget.source_budgets).toEqual([
      { source: "open_question_dormant", usage: 0, limit: 1 },
    ]);
    expect((await scheduler.tick()).events).toContainEqual(
      expect.objectContaining({ id: "a-capped", status: "fired" }),
    );
    expect(run).toHaveBeenCalledTimes(3);
  });

  it.each([1, 2])(
    "reselects a batch after source rejection and charges admitted batches once (source limit %s)",
    async (limit) => {
      const clock = new ManualClock(1_000_000);
      const h = await createOfflineTestHarness({ clock });
      cleanup = h.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: h.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: h.db, clock });
      wakeRepository.record({
        trigger_name: "executive_focus_due",
        session_id: DEFAULT_SESSION_ID,
        wake_source_type: "trigger",
      });
      const sources = (["executive_focus_due", "goal_followup_due"] as const).map(
        (sourceName, index) => {
          const goal = h.goalsRepository.add({
            description: sourceName,
            priority: 9 - index,
            provenance: { kind: "manual" },
          });
          return createBatchedGoalDueSource({
            watermarkRepository,
            sourceName,
            goals: [
              {
                eventId: sourceName,
                goalId: goal.id,
                description: goal.description,
                priority: goal.priority,
                targetAt: null,
                lastProgressTs: null,
                reason: "stale",
                rank: index,
              },
            ],
          });
        },
      );
      const run = vi
        .fn()
        .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" }));
      const scheduler = createScheduler({
        db: h.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 25,
        maxWakesPerWindowBySource: { executive_focus_due: limit },
        budgetWindowMs: 1_000,
        goalWakeBatchMax: 5,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: h.tempDir, sessionId, clock }),
        watermarkRepository,
        goalsRepository: h.goalsRepository,
        turnOrchestrator: { run },
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: h.tempDir, sessionId, clock }),
          clock,
        }),
        sources,
      });
      const first = await scheduler.tick();
      expect(first).toMatchObject({ firedEvents: 1, budgetSkipped: limit === 1 ? 1 : 0 });
      expect(run).toHaveBeenCalledTimes(1);
      expect(wakeRepository.countSince(0)).toBe(2);
      expect(first.events).toHaveLength(2);
      expect(first.events).toContainEqual(
        expect.objectContaining({ sourceName: "goal_followup_due", status: "fired" }),
      );
      expect(run.mock.calls[0]![0].autonomyTrigger.source_name).toBe(
        limit === 1 ? "goal_followup_due" : "executive_focus_due",
      );
      expect(wakeRepository.countSince(0, { triggerName: "goal_followup_due" })).toBe(
        limit === 1 ? 1 : 0,
      );
      if (limit === 1) {
        expect(first.events).toContainEqual(
          expect.objectContaining({
            sourceName: "executive_focus_due",
            status: "budget_skipped",
            sourceBudget: {
              source: "executive_focus_due",
              usage: 1,
              limit: 1,
              reason: "source_limit",
            },
          }),
        );
        expect(
          watermarkRepository.get(
            "autonomy:test:batch:executive_focus_due:executive_focus_due",
            DEFAULT_SESSION_ID,
          ),
        ).toBeNull();
        expect(run.mock.calls[0]![0].autonomyTrigger.payload).not.toHaveProperty(
          "secondary_due_goals",
        );
        expect((await scheduler.tick()).events).toEqual([
          expect.objectContaining({
            sourceName: "executive_focus_due",
            status: "budget_skipped",
          }),
        ]);
        clock.advance(1_001);
        expect((await scheduler.tick()).events).toEqual([
          expect.objectContaining({ sourceName: "executive_focus_due", status: "fired" }),
        ]);
        expect(run).toHaveBeenCalledTimes(2);
      } else {
        expect(first.events.every((event) => event.status === "fired")).toBe(true);
        expect(run.mock.calls[0]![0].autonomyTrigger.payload.secondary_due_goals).toHaveLength(1);
      }
    },
  );

  it("reserves configured budget slots for contemplative wake sources", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "system_1",
        response: "Handled wake.",
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_reserved_budget",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 2,
      reservedContemplativeWakesPerWindow: 1,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [
        createTestDueSource("a-operational", "goal_followup_due", "operational"),
        createTestDueSource("b-operational", "goal_followup_due", "operational"),
        createTestDueSource("c-contemplative", "scheduled_wake", "contemplative"),
      ],
    });

    const result = await scheduler.tick();

    expect(result.firedEvents).toBe(2);
    expect(result.budgetSkipped).toBe(1);
    expect(result.events.map((event) => [event.id, event.status, event.sourceCategory])).toEqual([
      ["a-operational", "fired", "operational"],
      ["b-operational", "budget_skipped", "operational"],
      ["c-contemplative", "fired", "contemplative"],
    ]);
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
  });

  it.each([false, true])(
    "admits a due scheduled wake into the first freed slot with fleet brake enabled=%s",
    async (fleetBrakeEnabled) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const scheduledWakesRepository = new ScheduledWakesRepository({ db: harness.db, clock });
      const wake = scheduledWakesRepository.schedule({ delaySeconds: 1, note: "check in" });
      wakeRepository.record({
        trigger_name: "goal_followup_due",
        wake_source_type: "trigger",
        source_category: "operational",
      });
      clock.advance(1_000);
      // The rolling window is full, and reflection already spent the reservation.
      wakeRepository.record({
        trigger_name: "scheduled_reflection",
        wake_source_type: "trigger",
        source_category: "contemplative",
      });
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 2,
        budgetWindowMs: 60_000,
        reservedContemplativeWakesPerWindow: 1,
        fleetBrake: { ...TEST_FLEET_BRAKE, enabled: fleetBrakeEnabled },
        clock,
        createStreamWriter,
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
        sources: [
          createPersistentDueSource({
            watermarkRepository,
            eventIds: ["operational-event"],
            sortTs: () => 1,
          }),
          createScheduledWakeTrigger({ scheduledWakesRepository, watermarkRepository, clock }),
        ],
      });

      await expect(scheduler.tick()).resolves.toMatchObject({ firedEvents: 0, budgetSkipped: 2 });
      clock.advance(59_000);
      // Wakes at the cutoff still count; priority cannot bypass the full cap.
      await expect(scheduler.tick()).resolves.toMatchObject({ firedEvents: 0, budgetSkipped: 2 });
      expect(scheduledWakesRepository.get(wake.id)?.status).toBe("pending");
      expect(turnRunner.run).not.toHaveBeenCalled();

      clock.advance(1);
      const cutoff = clock.now() - 60_000;
      expect(wakeRepository.countSince(cutoff)).toBe(1);
      expect(wakeRepository.countSince(cutoff, { sourceCategory: "contemplative" })).toBe(1);
      const result = await scheduler.tick();

      expect(result).toMatchObject({ firedEvents: 1, budgetSkipped: 1, errorCount: 0 });
      expect(result.events.map((event) => [event.id, event.status])).toEqual([
        [wake.id, "fired"],
        ["operational-event", "budget_skipped"],
      ]);
      expect(scheduledWakesRepository.get(wake.id)?.status).toBe("fired");
      expect(wakeRepository.countSince(cutoff)).toBe(2);
      expect(turnRunner.run).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({
          autonomyTrigger: expect.objectContaining({ event_id: wake.id }),
        }),
      );
    },
  );

  it.each([false, true])(
    "admits scheduled wakes oldest fire_at first ahead of all other sources with recovery=%s",
    async (recovering) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      if (recovering) {
        setFleetBrakeState(watermarkRepository, clock, {
          error_streak: TEST_FLEET_BRAKE.errorStreakThreshold,
          last_error_ts: clock.now() - TEST_FLEET_BRAKE.errorBasePauseMs,
        });
      }
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      dispatcher.register(
        createIdentityEventsListForCognitionTool({
          listEvents: (options) => harness.identityService.listEvents(options),
        }),
      );
      const latestFireAt = clock.now() + 1_000;
      const scheduledSource = createPersistentDueSource({
        watermarkRepository,
        eventIds: ["a-newer-wake", "z-older-wake"],
        sourceName: "scheduled_wake",
        sourceCategory: "contemplative",
        // Admission must use fire_at even when scan/sortTs order disagrees.
        sortTs: (_id, index) => 10 + index,
        payload: (_id, index) => ({ fire_at: latestFireAt - index * 2_000 }),
      });
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 2,
        fleetBrake: TEST_FLEET_BRAKE,
        clock,
        createStreamWriter,
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [
          createPersistentDueSource({
            watermarkRepository,
            eventIds: ["operational-event"],
            sortTs: () => 1,
          }),
          createPersistentDueSource({
            watermarkRepository,
            eventIds: ["reflection-event"],
            sourceName: "scheduled_reflection",
            sourceCategory: "contemplative",
            sortTs: () => 2,
          }),
          {
            ...scheduledSource,
            async scan() {
              // The newer wake becomes due while source scans are in flight.
              clock.advance(1_000);
              return scheduledSource.scan();
            },
          },
        ],
      });

      const result = await scheduler.tick();

      expect(result).toMatchObject({ firedEvents: 2, budgetSkipped: 2, errorCount: 0 });
      expect(result.events.map((event) => [event.id, event.status])).toEqual([
        ["z-older-wake", "fired"],
        ["a-newer-wake", "fired"],
        ...(recovering
          ? [
              ["reflection-event", "budget_skipped"],
              ["operational-event", "budget_skipped"],
            ]
          : [
              ["operational-event", "budget_skipped"],
              ["reflection-event", "budget_skipped"],
            ]),
      ]);
      expect(turnRunner.run).toHaveBeenCalledTimes(2);
    },
  );

  it.each([false, true])(
    "preserves existing admission order when no scheduled wake is due with recovery=%s",
    async (recovering) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const scheduledWakesRepository = new ScheduledWakesRepository({ db: harness.db, clock });
      const futureWake = scheduledWakesRepository.schedule({ delaySeconds: 60, note: "later" });
      if (recovering) {
        setFleetBrakeState(watermarkRepository, clock, {
          error_streak: TEST_FLEET_BRAKE.errorStreakThreshold,
          last_error_ts: clock.now() - TEST_FLEET_BRAKE.errorBasePauseMs,
        });
      }
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      dispatcher.register(
        createIdentityEventsListForCognitionTool({
          listEvents: (options) => harness.identityService.listEvents(options),
        }),
      );
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 1,
        fleetBrake: TEST_FLEET_BRAKE,
        clock,
        createStreamWriter,
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: dispatcher,
        sources: [
          createScheduledWakeTrigger({ scheduledWakesRepository, watermarkRepository, clock }),
          createPersistentDueSource({
            watermarkRepository,
            eventIds: ["reflection-event"],
            sourceName: "scheduled_reflection",
            sourceCategory: "contemplative",
            sortTs: () => 15,
          }),
          createPersistentDueSource({
            watermarkRepository,
            eventIds: ["z-earlier", "b-tied", "a-tied", "c-later"],
            sortTs: (_id, index) => [5, 10, 10, 20][index]!,
          }),
        ],
      });

      const result = await scheduler.tick();

      expect(result).toMatchObject({ firedEvents: 1, budgetSkipped: 4, errorCount: 0 });
      expect(result.events.map((event) => [event.id, event.status])).toEqual(
        recovering
          ? [
              ["reflection-event", "fired"],
              ["z-earlier", "budget_skipped"],
              ["a-tied", "budget_skipped"],
              ["b-tied", "budget_skipped"],
              ["c-later", "budget_skipped"],
            ]
          : [
              ["z-earlier", "fired"],
              ["a-tied", "budget_skipped"],
              ["b-tied", "budget_skipped"],
              ["reflection-event", "budget_skipped"],
              ["c-later", "budget_skipped"],
            ],
      );
      expect(scheduledWakesRepository.get(futureWake.id)?.status).toBe("pending");
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
    },
  );

  it("admits every due event in one tick when the ceiling is nowhere near", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 10,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter,
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["reflection-event"],
          sourceName: "scheduled_reflection",
          sourceCategory: "contemplative",
          sortTs: () => 15,
        }),
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["z-earlier", "c-later"],
          sortTs: (_id, index) => [5, 20][index]!,
        }),
      ],
    });

    const result = await scheduler.tick();

    // Admission order decides who waits at any budget state, not only at the
    // ceiling: the freshest source-minted stamp is admitted last with seven
    // slots free, so its wait is the turns ahead of it inside this one tick
    // rather than a refusal or a later tick.
    expect(result).toMatchObject({ firedEvents: 3, budgetSkipped: 0, errorCount: 0 });
    expect(result.events.map((event) => [event.id, event.status])).toEqual([
      ["z-earlier", "fired"],
      ["reflection-event", "fired"],
      ["c-later", "fired"],
    ]);
    expect(turnRunner.run).toHaveBeenCalledTimes(3);
  });

  it("checks persisted wake history when a fresh scheduler enforces budget", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const wakeRepository = new AutonomyWakesRepository({
      db: harness.db,
      clock,
    });
    wakeRepository.record({
      trigger_name: "scheduled_reflection",
      condition_name: null,
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "system_1",
        response: "Should not run.",
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_should_not_run",
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository: new AutonomyWakesRepository({
        db: harness.db,
        clock,
      }),
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      budgetWindowMs: 60_000,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [
        {
          name: "scheduled_reflection",
          type: "trigger",
          sourceCategory: "contemplative",
          async scan() {
            return [
              {
                id: "persisted-budget-event",
                sourceName: "scheduled_reflection",
                sourceType: "trigger",
                watermarkProcessName: "autonomy:test:persisted-budget",
                sortTs: clock.now(),
                payload: {},
              },
            ];
          },
          buildTurn() {
            return {
              audience: "self",
              stakes: "low",
              userMessage: "Reflect",
            };
          },
        },
      ],
    });

    const result = await scheduler.tick();
    expect(result.firedEvents).toBe(0);
    expect(result.budgetSkipped).toBe(1);
    expect(turnRunner.run).not.toHaveBeenCalled();
  });

  it("shares persisted budget across SQLite connections", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const secondDb = openDatabase(join(harness.tempDir, "borg.db"), {
      // The harness already migrated this file. A second connection only needs
      // to attach to the existing schema; re-running a divergent migration
      // subset would collide on tables the harness already created.
      migrations: [],
    });

    try {
      const firstTurnRunner = {
        run: vi.fn().mockResolvedValue({
          mode: "idle",
          path: "system_1",
          response: "Process A wake.",
          thoughts: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_process_a",
        }),
      };
      const firstScheduler = createScheduler({
        db: harness.db,
        wakeRepository: new AutonomyWakesRepository({
          db: harness.db,
          clock,
        }),
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 1,
        budgetWindowMs: 60_000,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        watermarkRepository: new StreamWatermarkRepository({
          db: harness.db,
          clock,
        }),
        turnOrchestrator: firstTurnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({
              dataDir: harness.tempDir,
              sessionId,
              clock,
            }),
          clock,
        }),
        sources: [
          {
            name: "goal_followup_due",
            type: "trigger",
            sourceCategory: "operational",
            async scan() {
              return [
                {
                  id: "process-a-event",
                  sourceName: "goal_followup_due",
                  sourceType: "trigger",
                  watermarkProcessName: "autonomy:test:process-a",
                  sortTs: 1,
                  payload: {
                    goal_id: "goal_aaaaaaaaaaaaaaaa",
                  },
                },
              ];
            },
            buildTurn() {
              return {
                audience: "self",
                stakes: "low",
                userMessage: "Process A",
              };
            },
          },
        ],
      });
      const firstResult = await firstScheduler.tick();
      expect(firstResult.firedEvents).toBe(1);

      const secondTurnRunner = {
        run: vi.fn(),
      };
      const secondScheduler = createScheduler({
        db: secondDb,
        wakeRepository: new AutonomyWakesRepository({
          db: secondDb,
          clock,
        }),
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 1,
        budgetWindowMs: 60_000,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        watermarkRepository: new StreamWatermarkRepository({
          db: secondDb,
          clock,
        }),
        turnOrchestrator: secondTurnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({
              dataDir: harness.tempDir,
              sessionId,
              clock,
            }),
          clock,
        }),
        sources: [
          {
            name: "goal_followup_due",
            type: "trigger",
            sourceCategory: "operational",
            async scan() {
              return [
                {
                  id: "process-b-event",
                  sourceName: "goal_followup_due",
                  sourceType: "trigger",
                  watermarkProcessName: "autonomy:test:process-b",
                  sortTs: 2,
                  payload: {
                    goal_id: "goal_bbbbbbbbbbbbbbbb",
                  },
                },
              ];
            },
            buildTurn() {
              return {
                audience: "self",
                stakes: "low",
                userMessage: "Process B",
              };
            },
          },
        ],
      });

      const secondResult = await secondScheduler.tick();
      expect(secondResult.firedEvents).toBe(0);
      expect(secondResult.budgetSkipped).toBe(1);
      expect(secondTurnRunner.run).not.toHaveBeenCalled();
    } finally {
      secondDb.close();
    }
  });

  it("prunes wake records after each enabled tick", async () => {
    const clock = new ManualClock(10_000_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const budgetWindowMs = 60_000;
    const safetyBufferMs = 7 * 24 * 60 * 60 * 1_000;
    const pruneCutoff = clock.now() - budgetWindowMs - safetyBufferMs;
    const wakeRepository = new AutonomyWakesRepository({
      db: harness.db,
      clock,
    });

    clock.set(pruneCutoff - 1);
    const oldWake = wakeRepository.record({
      trigger_name: "scheduled_reflection",
      condition_name: null,
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
    });
    clock.set(pruneCutoff);
    const retainedWake = wakeRepository.record({
      trigger_name: "scheduled_reflection",
      condition_name: null,
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
    });
    clock.set(10_000_000_000);

    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      budgetWindowMs,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [],
    });

    await scheduler.tick();
    const wakeIds = wakeRepository.listSince(0, 10).map((wake) => wake.id);
    expect(wakeIds).not.toContain(oldWake.id);
    expect(wakeIds).toContain(retainedWake.id);
  });

  it("skips busy autonomous turns", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 4,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now() - 1_000,
      error_streak: 2,
      last_error_ts: clock.now() - 1_000,
      bypass_count: 1,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockRejectedValue(new SessionBusyError("busy")),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const result = await scheduler.tick();
    expect(result.busySkipped).toBe(1);
    expect(result.events[0]?.status).toBe("busy_skipped");
    expect(wakeRepository.countSince(0, { outcome: "busy" })).toBe(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 4, error_streak: 2, bypass_count: 1 });
    expect(watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID)).toBeNull();

    const secondResult = await scheduler.tick();
    expect(secondResult.busySkipped).toBe(0);
    expect(secondResult.events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);

    clock.advance(30_000);
    const thirdResult = await scheduler.tick();
    expect(thirdResult.busySkipped).toBe(1);
    expect(thirdResult.events[0]?.status).toBe("busy_skipped");
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
    expect(wakeRepository.countSince(0, { outcome: "busy" })).toBe(2);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 4, error_streak: 2, bypass_count: 1 });
  });

  it("reuses scheduled reflection backoff within a due window and refreshes it in the next window", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 60_000,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockRejectedValue(new SessionBusyError("busy")),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const firstTick = await scheduler.tick();
    expect(firstTick.events[0]?.id).toBe("scheduled-reflection:1000000");
    expect(firstTick.busySkipped).toBe(1);
    expect((await scheduler.describe()).sources).toContainEqual(
      expect.objectContaining({
        name: trigger.name,
        runtime_holds: [
          { kind: "event_retry", event_id: "scheduled-reflection:1000000", until: 1_030_000 },
        ],
      }),
    );
    expect(turnRunner.run).toHaveBeenCalledTimes(1);

    clock.advance(10_000);
    const secondTick = await scheduler.tick();
    expect(secondTick.events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);

    clock.advance(19_999);
    const thirdTick = await scheduler.tick();
    expect(thirdTick.events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);

    clock.advance(30_001);
    expect((await scheduler.describe()).sources).toContainEqual(
      expect.objectContaining({ name: trigger.name, runtime_holds: [] }),
    );
    const fourthTick = await scheduler.tick();
    expect(fourthTick.events[0]?.id).toBe("scheduled-reflection:1060000");
    expect(fourthTick.busySkipped).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
  });

  it("leaves an aborted watermark unlatched while trigger backoff spans new due windows", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockRejectedValue(new Error("turn failed")),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const result = await scheduler.tick();
    expect(result.errorCount).toBe(1);
    expect(result.events[0]?.status).toBe("error");
    expect(watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID)).toBeNull();
    expect((await scheduler.describe()).sources).toContainEqual(
      expect.objectContaining({
        name: trigger.name,
        runtime_holds: expect.arrayContaining([{ kind: "trigger_error", until: 1_030_000 }]),
      }),
    );

    clock.advance(10_000);
    const secondResult = await scheduler.tick();
    expect(secondResult.errorCount).toBe(0);
    expect(secondResult.events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID)).toBeNull();

    clock.advance(19_999);
    const thirdResult = await scheduler.tick();
    expect(thirdResult.events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);

    clock.advance(1);
    const fourthResult = await scheduler.tick();
    expect(fourthResult.errorCount).toBe(1);
    expect(fourthResult.events[0]).toMatchObject({
      id: "scheduled-reflection:1030000",
      status: "error",
    });
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
    expect(watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID)).toBeNull();
  });

  it.each(["recordOutcome", "action log"])(
    "installs failed-turn backoff before a throwing %s write",
    async (failureSite) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const source = createTestDueSource("failed-turn-bookkeeping", "scheduled_wake");
      const [event] = await source.scan();
      source.scan = vi.fn(async () => [{ ...event!, id: `changing-event:${clock.now()}` }]);
      const bookkeepingError = new Error(`${failureSite} failed`);
      if (failureSite === "recordOutcome") {
        vi.spyOn(wakeRepository, "recordOutcome").mockImplementation(() => {
          throw bookkeepingError;
        });
      }
      const turnRunner = { run: vi.fn().mockRejectedValue(new Error("turn failed")) };
      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 20,
        clock,
        createStreamWriter: (sessionId) => {
          const writer = new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
          if (failureSite === "action log") {
            const append = writer.append.bind(writer);
            vi.spyOn(writer, "append").mockImplementation(async (entry) => {
              if (
                typeof entry.content === "object" &&
                entry.content !== null &&
                "kind" in entry.content &&
                entry.content.kind === "autonomous_action"
              ) {
                throw bookkeepingError;
              }
              return await append(entry);
            });
          }
          return writer;
        },
        watermarkRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: [source],
      });

      await expect(scheduler.tick()).rejects.toThrow(bookkeepingError);
      expect(wakeRepository.countSince(0)).toBe(1);

      for (const elapsed of [1_000, 28_999]) {
        clock.advance(elapsed);
        expect((await scheduler.tick()).events).toEqual([]);
        expect(turnRunner.run).toHaveBeenCalledTimes(1);
        expect(wakeRepository.countSince(0)).toBe(1);
      }
      expect(source.scan).toHaveBeenCalledTimes(1);

      clock.advance(1);
      await expect(scheduler.tick()).rejects.toThrow(bookkeepingError);
      expect(turnRunner.run).toHaveBeenCalledTimes(2);
      expect(wakeRepository.countSince(0)).toBe(2);
      expect(watermarkRepository.get(event!.watermarkProcessName, DEFAULT_SESSION_ID)).toBeNull();
    },
  );

  it.each([false, true])(
    "backs off rejected event preparation when outcome bookkeeping throws=%s",
    async (bookkeepingThrows) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      const trainOfThoughtRepository = new TrainOfThoughtRepository({ db: harness.db, clock });
      const preparationError = new Error("prior thought read failed");
      vi.spyOn(trainOfThoughtRepository, "get").mockImplementation(() => {
        throw preparationError;
      });
      if (bookkeepingThrows) {
        vi.spyOn(wakeRepository, "recordOutcome").mockImplementation(() => {
          throw new Error("outcome write failed");
        });
      }
      const source = createTestDueSource("rejected-preparation", "scheduled_wake");
      const turnRunner = { run: vi.fn() };
      const onError = vi.fn();
      const scheduler = createScheduler({
        db: harness.db,
        wakeRepository,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 20,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository,
        trainOfThoughtRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: [source],
      });
      scheduler.setObserver({ onError });

      if (bookkeepingThrows) {
        await expect(scheduler.tick()).rejects.toThrow("outcome write failed");
      } else {
        expect(await scheduler.tick()).toMatchObject({ errorCount: 1, sourceErrorCount: 1 });
        expect(onError).toHaveBeenCalledWith(expect.objectContaining({ cause: preparationError }));
      }

      for (const elapsed of [1_000, 598_999]) {
        clock.advance(elapsed);
        expect((await scheduler.tick()).events).toEqual([]);
        expect(trainOfThoughtRepository.get).toHaveBeenCalledTimes(1);
        expect(wakeRepository.countSince(0)).toBe(1);
      }

      clock.advance(1);
      if (bookkeepingThrows) {
        await expect(scheduler.tick()).rejects.toThrow("outcome write failed");
      } else {
        expect((await scheduler.tick()).sourceErrorCount).toBe(1);
      }
      expect(trainOfThoughtRepository.get).toHaveBeenCalledTimes(2);
      expect(turnRunner.run).not.toHaveBeenCalled();
      expect(wakeRepository.countSince(0)).toBe(2);
    },
  );

  it("backs off a failing trigger across event ids, admits healthy work, and resets on success", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const failingWatermarkProcessName = "autonomy:test:trigger-error-backoff";
    const failingSource: AutonomyWakeSource = {
      name: "goal_followup_due",
      type: "trigger",
      sourceCategory: "operational",
      async scan() {
        if (watermarkRepository.get(failingWatermarkProcessName, DEFAULT_SESSION_ID) !== null) {
          return [];
        }

        return [
          {
            id: `changing-error-event:${clock.now()}`,
            sourceName: "goal_followup_due",
            sourceType: "trigger",
            watermarkProcessName: failingWatermarkProcessName,
            sortTs: 1,
            payload: {},
          },
        ];
      },
      buildTurn() {
        return {
          audience: "self",
          stakes: "low",
          userMessage: "Retry changing trigger event.",
        };
      },
    };
    const healthySource = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["healthy-during-trigger-backoff"],
      sourceName: "scheduled_wake",
      sourceCategory: "contemplative",
      sortTs: () => 2,
    });
    const successfulTurn = createStructuralTurnResult({ emissionKind: "suppressed" });
    const turnRunner = {
      run: vi
        .fn()
        .mockRejectedValueOnce(new Error("first changing-id failure"))
        .mockResolvedValueOnce(successfulTurn)
        .mockRejectedValueOnce(new Error("second changing-id failure"))
        .mockResolvedValueOnce(successfulTurn)
        .mockRejectedValueOnce(new Error("failure after success"))
        .mockResolvedValue(successfulTurn),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [failingSource, healthySource],
    });

    const first = await scheduler.tick();
    expect(first.events.map((event) => [event.sourceName, event.status])).toEqual([
      ["goal_followup_due", "error"],
      ["scheduled_wake", "fired"],
    ]);
    expect(turnRunner.run).toHaveBeenCalledTimes(2);

    clock.advance(10_000);
    expect((await scheduler.tick()).events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(2);

    clock.advance(20_000);
    const secondFailure = await scheduler.tick();
    expect(secondFailure.events[0]).toMatchObject({
      id: "changing-error-event:1030000",
      status: "error",
    });
    expect(turnRunner.run).toHaveBeenCalledTimes(3);

    clock.advance(30_000);
    expect((await scheduler.tick()).events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(3);

    clock.advance(30_000);
    expect((await scheduler.tick()).firedEvents).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(4);

    watermarkRepository.reset(failingWatermarkProcessName, DEFAULT_SESSION_ID);
    expect((await scheduler.tick()).errorCount).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(5);

    clock.advance(29_999);
    expect((await scheduler.tick()).events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(5);

    clock.advance(1);
    expect((await scheduler.tick()).firedEvents).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(6);
  });

  it("engages the fleet cooldown after five operational silences and escalates durably", async () => {
    const clock = new ManualClock(2_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["empty-1", "empty-2", "empty-3", "empty-4", "empty-5", "empty-6", "empty-7"],
      stateTs: () => clock.now() - 10_000,
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      budgetWindowMs: 60_000,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const first = await scheduler.tick();
    expect(first.firedEvents).toBe(5);
    expect(first.fleetCooldownSkipped).toBe(2);
    expect(wakeRepository.countSince(0, { outcome: "silent" })).toBe(5);
    // The rows driving the streak carry what ended them, so the count above can
    // be read as a composition rather than as one behaviour repeated five times.
    expect(wakeRepository.summarizeOutcomeDetailsSince(0, "silent")).toEqual({
      total: 5,
      without_detail: 0,
      reasons: [
        {
          detail: "deliberate-silence: finalizer_no_output",
          count: 5,
          triggers: [{ trigger: "goal_followup_due", count: 5 }],
        },
      ],
    });
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({
      empty_streak: 5,
      streak_anchor_ts: 2_000_000,
      last_wake_ts: 2_000_000,
    });

    clock.advance(100);
    const second = await scheduler.tick();
    expect(second.firedEvents).toBe(1);
    expect(second.fleetCooldownSkipped).toBe(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID))
        .empty_streak,
    ).toBe(6);

    const restartedScheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      budgetWindowMs: 60_000,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });
    const beforeEscalatedEnd = await restartedScheduler.tick();
    expect(beforeEscalatedEnd.fleetCooldownSkipped).toBe(1);

    clock.advance(200);
    const third = await restartedScheduler.tick();
    expect(third.firedEvents).toBe(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID))
        .empty_streak,
    ).toBe(7);
    await expect(restartedScheduler.describe()).resolves.toMatchObject({
      fleet_brake: {
        enabled: true,
        empty_streak: 7,
        cooldown_until: clock.now() + 400,
        window_outcomes: {
          headway: 0,
          silent: 7,
          error: 0,
          busy: 0,
          interrupted: 0,
          not_run: 0,
        },
      },
    });
  });

  it("holds guard-blocked wakes out of the empty streak while preserving its other outcomes", async () => {
    const clock = new ManualClock(2_025_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const selfDecisionRepository = new SelfDecisionRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 2,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now() - 100,
    });
    const fleetUpdates: FleetBrakeMetadata[] = [];
    const originalSet = watermarkRepository.set.bind(watermarkRepository);
    vi.spyOn(watermarkRepository, "set").mockImplementation((processName, sessionId, input) => {
      const result = originalSet(processName, sessionId, input);

      if (processName === FLEET_BRAKE_PROCESS_NAME) {
        fleetUpdates.push(readFleetBrakeMetadata(watermarkRepository.get(processName, sessionId)));
      }

      return result;
    });
    const failedEventId = "transport-failure";
    const deliveryState = "transport_failed";
    const agentMessageId = createStreamEntryId();
    const targetSessionId = createSessionId();
    const targetTurnId = "turn_outbound_target";
    const failedTurn = createStructuralTurnResult({
      emissionKind: "suppressed",
      undeliveredOutboundState: deliveryState,
    });
    failedTurn.toolCalls[0]!.output = {
      outbound: {
        agent_message_id: agentMessageId,
        target_session_id: targetSessionId,
        turn_id: targetTurnId,
        delivery_outcome: {
          state: deliveryState,
          agent_message_id: agentMessageId,
          stream_entry_id: agentMessageId,
        },
      },
    };
    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["guard-blocked", "chosen-silence", failedEventId, "headway"],
    });
    const turnRunner = {
      run: vi
        .fn()
        .mockResolvedValueOnce(
          createStructuralTurnResult({
            emissionKind: "suppressed",
            suppressionReason: "commitment_violation_after_regenerate",
          }),
        )
        .mockResolvedValueOnce(createStructuralTurnResult({ emissionKind: "suppressed" }))
        .mockResolvedValueOnce(failedTurn)
        .mockResolvedValueOnce(createStructuralTurnResult({ emissionKind: "message" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      budgetWindowMs: 60_000,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      selfDecisionRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    expect((await scheduler.tick()).firedEvents).toBe(4);
    expect(fleetUpdates.map((metadata) => metadata.empty_streak)).toEqual([2, 3, 4, 0]);
    const failedDecision = selfDecisionRepository
      .listRecentAutonomousSelfPrivate({ sinceMs: 0, limit: 4 })
      .find((decision) => decision.sourceEventId === failedEventId);
    expect(failedDecision?.decisionActs).toEqual([
      {
        kind: "outbound_attempt",
        delivery_state: deliveryState,
        record_ids: [agentMessageId, targetSessionId, targetTurnId],
      },
    ]);
    await expect(scheduler.describe()).resolves.toMatchObject({
      fleet_brake: {
        empty_streak: 0,
        window_silent_reasons: {
          total: 3,
          without_detail: 0,
          reasons: [
            { detail: "deliberate-silence: finalizer_no_output", count: 1 },
            { detail: "guard-blocked: commitment_violation_after_regenerate", count: 1 },
            { detail: `outbound-undelivered: ${deliveryState}`, count: 1 },
          ],
        },
      },
    });
  });

  it("enables the default fleet brake for direct scheduler construction", async () => {
    const clock = new ManualClock(2_050_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: DEFAULT_FLEET_BRAKE_OPTIONS.emptyStreakThreshold,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now(),
    });
    const scheduler = new AutonomyScheduler({
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      budgetWindowMs: 60_000,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      wakeRepository: new AutonomyWakesRepository({ db: harness.db, clock }),
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["default-brake-direct-construction"],
          stateTs: () => clock.now() - 2_000,
        }),
      ],
    });

    const result = await scheduler.tick();
    expect(result.events[0]?.status).toBe("fleet_cooldown_skipped");
    await expect(scheduler.describe()).resolves.toMatchObject({
      fleet_brake: { enabled: true },
    });
  });

  it("resets fleet silence on operational headway and on delivered contemplative posts", async () => {
    const clock = new ManualClock(2_100_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 5,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now() - TEST_FLEET_BRAKE.baseCooldownMs,
      bypass_count: 2,
    });
    const operationalScheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "message" })),
      },
      toolDispatcher: dispatcher,
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["operational-headway"],
          stateTs: () => clock.now() - 2_000,
        }),
      ],
    });

    expect((await operationalScheduler.tick()).firedEvents).toBe(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 0, bypass_count: 0 });

    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 20,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now(),
      bypass_count: 2,
    });
    const reflectionScheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi
          .fn()
          .mockResolvedValueOnce(createStructuralTurnResult({ emissionKind: "suppressed" }))
          .mockResolvedValueOnce(
            createStructuralTurnResult({
              emissionKind: "continue_thought",
              undeliveredOutboundState: "transport_failed",
            }),
          )
          .mockResolvedValueOnce(createStructuralTurnResult({ emissionKind: "message" })),
      },
      toolDispatcher: dispatcher,
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["reflection-silent", "reflection-thought", "reflection-message"],
          sourceName: "scheduled_reflection",
          sourceCategory: "contemplative",
        }),
      ],
    });

    const reflection = await reflectionScheduler.tick();
    expect(reflection.firedEvents).toBe(3);
    expect(reflection.fleetCooldownSkipped).toBe(0);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 20, bypass_count: 2 });

    const deliveredScheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(
          createStructuralTurnResult({
            emissionKind: "suppressed",
            deliveredOutbound: true,
          }),
        ),
      },
      toolDispatcher: dispatcher,
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["reflection-delivered"],
          sourceName: "scheduled_reflection",
          sourceCategory: "contemplative",
        }),
      ],
    });

    expect((await deliveredScheduler.tick()).firedEvents).toBe(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 0, bypass_count: 0 });
  });

  it("persists delivered-outbound fleet reset before later bookkeeping fails", async () => {
    const clock = new ManualClock(2_150_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 8,
      streak_anchor_ts: clock.now() - 10_000,
      last_wake_ts: clock.now(),
      error_streak: 2,
      last_error_ts: clock.now() - 1_000,
      bypass_count: 3,
    });
    const dueWatermark = "autonomy:test:persistent:delivered-bookkeeping";
    const originalSet = watermarkRepository.set.bind(watermarkRepository);
    vi.spyOn(watermarkRepository, "set").mockImplementation((processName, sessionId, input) => {
      if (processName === dueWatermark) {
        throw new Error("due-event watermark unavailable");
      }

      return originalSet(processName, sessionId, input);
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(
          createStructuralTurnResult({
            emissionKind: "suppressed",
            deliveredOutbound: true,
          }),
        ),
      },
      toolDispatcher: dispatcher,
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["delivered-bookkeeping"],
          sourceName: "scheduled_reflection",
          sourceCategory: "contemplative",
        }),
      ],
    });

    const result = await scheduler.tick();
    expect(result).toMatchObject({
      firedEvents: 1,
      errorCount: 0,
      bookkeepingErrorCount: 1,
      events: [expect.objectContaining({ status: "bookkeeping_error" })],
    });
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({
      empty_streak: 0,
      error_streak: 0,
      bypass_count: 0,
    });
    expect(wakeRepository.countSince(0, { outcome: "headway" })).toBe(1);
  });

  it("pauses on three infrastructure errors and fairly probes contemplation after production retry spacing", async () => {
    const clock = new ManualClock(2_200_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const turnRunner = {
      run: vi
        .fn()
        .mockRejectedValueOnce(new LLMError("outage-1"))
        .mockRejectedValueOnce(new LLMError("outage-2"))
        .mockRejectedValueOnce(new LLMError("outage-3"))
        .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const operationalSources = (
      ["goal_followup_due", "executive_focus_due", "commitment_revoked"] as const
    ).map((sourceName, index) =>
      createPersistentDueSource({
        watermarkRepository,
        eventIds: [`error-${index + 1}`],
        sourceName,
        sortTs: () => index + 1,
      }),
    );
    const reflectionSource = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["reflection-after-errors"],
      sourceName: "scheduled_reflection",
      sourceCategory: "contemplative",
      sortTs: () => 10,
    });
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 4,
      fleetBrake: {
        ...TEST_FLEET_BRAKE,
        errorBasePauseMs: DEFAULT_FLEET_BRAKE_OPTIONS.errorBasePauseMs,
        errorMaxPauseMs: DEFAULT_FLEET_BRAKE_OPTIONS.errorMaxPauseMs,
      },
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [...operationalSources, reflectionSource],
    });

    const first = await scheduler.tick();
    expect(first.errorCount).toBe(3);
    expect(first.errorCircuitSkipped).toBe(1);
    expect(wakeRepository.countSince(0, { outcome: "error" })).toBe(3);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ error_streak: 3, empty_streak: 0 });

    // The 5-minute production pause is much longer than the 30-second
    // per-event retry, so all three failing events are eligible again.
    clock.advance(DEFAULT_FLEET_BRAKE_OPTIONS.errorBasePauseMs);
    const second = await scheduler.tick();
    expect(second.firedEvents).toBe(1);
    expect(second.events[0]?.sourceName).toBe("scheduled_reflection");
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID))
        .error_streak,
    ).toBe(0);
  });

  it("isolates persistent source-preparation failures from healthy reflection", async () => {
    const clock = new ManualClock(2_250_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );
    const failingSource = (
      name: "goal_followup_due" | "commitment_expiring",
    ): AutonomyWakeSource => ({
      name,
      type: "trigger",
      sourceCategory: "operational",
      scan: vi.fn().mockRejectedValue(new Error(`${name} repository unavailable`)),
      buildTurn: vi.fn(),
    });
    const reflection = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["healthy-reflection"],
      sourceName: "scheduled_reflection",
      sourceCategory: "contemplative",
    });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: dispatcher,
      sources: [
        failingSource("goal_followup_due"),
        failingSource("commitment_expiring"),
        reflection,
      ],
    });

    const first = await scheduler.tick();
    expect(first).toMatchObject({
      firedEvents: 1,
      errorCount: 2,
      sourceErrorCount: 2,
      sourceErrors: [
        {
          sourceName: "goal_followup_due",
          error: expect.stringContaining("goal_followup_due repository unavailable"),
          errorName: "AutonomySourcePreparationError",
        },
        {
          sourceName: "commitment_expiring",
          error: expect.stringContaining("commitment_expiring repository unavailable"),
          errorName: "AutonomySourcePreparationError",
        },
      ],
      errorCircuitSkipped: 0,
    });
    expect(first.events[0]).toMatchObject({
      sourceName: "scheduled_reflection",
      status: "fired",
    });
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID))
        .error_streak,
    ).toBe(0);

    const second = await scheduler.tick();
    expect(second.sourceErrorCount).toBe(0);
    expect(second.sourceErrors ?? []).toEqual([]);
    expect(second.errorCircuitSkipped).toBe(0);
  });

  it("caps freshness bypasses and fails closed when stateTs is missing", async () => {
    const clock = new ManualClock(2_300_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 5,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now(),
    });
    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["fresh-1", "fresh-2", "fresh-3", "fresh-over-cap", "missing-state"],
      stateTs: (eventId) => (eventId === "missing-state" ? undefined : clock.now()),
    });
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const result = await scheduler.tick();
    expect(result.firedEvents).toBe(3);
    expect(result.fleetCooldownSkipped).toBe(2);
    expect(result.events.map((event) => [event.id, event.status])).toEqual([
      ["fresh-1", "fired"],
      ["fresh-2", "fired"],
      ["fresh-3", "fired"],
      ["fresh-over-cap", "fleet_cooldown_skipped"],
      ["missing-state", "fleet_cooldown_skipped"],
    ]);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 8, bypass_count: 3 });
    expect(wakeRepository.countSince(0)).toBe(3);
  });

  it("admits a deadline concern within the current cooldown window without consuming freshness", async () => {
    const clock = new ManualClock(2_400_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 5,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now(),
    });
    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["older-silent-1", "older-silent-2", "older-silent-3", "deadline-concern"],
      stateTs: () => clock.now() - 2_000,
      payload: (eventId) => (eventId === "deadline-concern" ? { target_at: clock.now() + 50 } : {}),
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    const result = await scheduler.tick();
    expect(result.events.map((event) => [event.id, event.status])).toEqual([
      ["older-silent-1", "fleet_cooldown_skipped"],
      ["older-silent-2", "fleet_cooldown_skipped"],
      ["older-silent-3", "fleet_cooldown_skipped"],
      ["deadline-concern", "fired"],
    ]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({ empty_streak: 6, bypass_count: 0 });
    expect(wakeRepository.countSince(0)).toBe(1);
  });

  it("keeps fleet admission skips non-consuming and re-presents the event", async () => {
    const clock = new ManualClock(2_450_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const recordSpy = vi.spyOn(wakeRepository, "record");
    const appendSpies: Array<ReturnType<typeof vi.spyOn>> = [];
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 5,
      streak_anchor_ts: clock.now() - 1_000,
      last_wake_ts: clock.now(),
    });
    const source = createPersistentDueSource({
      watermarkRepository,
      eventIds: ["non-consuming-skip"],
      stateTs: () => clock.now() - 2_000,
    });
    const createWriter = (sessionId: typeof DEFAULT_SESSION_ID) => {
      const writer = new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      appendSpies.push(vi.spyOn(writer, "append"));
      return writer;
    };
    const turnRunner = {
      run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const schedulerOptions = {
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: createWriter,
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({ createStreamWriter: createWriter, clock }),
      sources: [source],
    };
    const scheduler = createScheduler(schedulerOptions);

    expect((await scheduler.tick()).events[0]?.status).toBe("fleet_cooldown_skipped");
    expect(recordSpy).not.toHaveBeenCalled();
    expect(appendSpies[0]).not.toHaveBeenCalled();
    expect(turnRunner.run).not.toHaveBeenCalled();

    const restartedScheduler = createScheduler(schedulerOptions);
    const sameDecision = await restartedScheduler.tick();
    expect(sameDecision.events[0]?.status).toBe("fleet_cooldown_skipped");
    expect(recordSpy).not.toHaveBeenCalled();
    expect(appendSpies[1]).not.toHaveBeenCalled();

    clock.advance(TEST_FLEET_BRAKE.baseCooldownMs);
    const admitted = await restartedScheduler.tick();
    expect(admitted.firedEvents).toBe(1);
    expect(recordSpy).toHaveBeenCalledTimes(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(wakeRepository.countSince(0, { outcome: "silent" })).toBe(1);
  });

  it("restores pre-governor admission when the fleet-brake flag is disabled", async () => {
    const clock = new ManualClock(2_500_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    setFleetBrakeState(watermarkRepository, clock, {
      empty_streak: 20,
      streak_anchor_ts: clock.now(),
      last_wake_ts: clock.now(),
      error_streak: 10,
      last_error_ts: clock.now(),
      bypass_count: 3,
    });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: {
        ...TEST_FLEET_BRAKE,
        enabled: false,
      },
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["rollback-admission"],
        }),
      ],
    });

    const result = await scheduler.tick();

    expect(result.firedEvents).toBe(1);
    expect(result.fleetCooldownSkipped).toBe(0);
    expect(result.errorCircuitSkipped).toBe(0);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({
      empty_streak: 20,
      error_streak: 10,
      bypass_count: 3,
    });
  });

  it("drains delayed fleet error notifications on graceful stop after the tick completes", async () => {
    const clock = new ManualClock(2_600_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    watermarkRepository.set(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID, {
      lastTs: clock.now(),
      lastEntryId: "malformed-fleet-state",
      metadata: { empty_streak: "invalid" },
    });
    let finishReport!: () => void;
    const report = new Promise<void>((resolve) => {
      finishReport = resolve;
    });
    const onError = vi.fn(async () => await report);
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter,
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
      sources: [
        createPersistentDueSource({ watermarkRepository, eventIds: ["delayed-fleet-error"] }),
      ],
    });
    scheduler.setObserver({ onError });
    let stopped = false;
    let stopping: Promise<void> | undefined;
    try {
      await scheduler.tick();
      expect(onError).toHaveBeenCalledOnce();
      stopping = scheduler.stop().then(() => {
        stopped = true;
      });
      await new Promise<void>((resolve) => setImmediate(resolve));
      expect(stopped).toBe(false);
      finishReport();
      await stopping;
      expect(stopped).toBe(true);
    } finally {
      finishReport();
      await (stopping ?? scheduler.stop());
    }
  });

  it("drains an independent fleet report after the active tick rejects", async () => {
    const clock = new ManualClock(2_600_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    watermarkRepository.set(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID, {
      lastTs: clock.now(),
      lastEntryId: "malformed-fleet-state",
      metadata: { empty_streak: "invalid" },
    });
    let finishReport!: () => void;
    const report = new Promise<void>((resolve) => {
      finishReport = resolve;
    });
    let failAppend!: (error: Error) => void;
    const append = new Promise<never>((_resolve, reject) => {
      failAppend = reject;
    });
    const onError = vi.fn(async () => await report);
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) => {
      const writer = new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      vi.spyOn(writer, "append").mockImplementation(async () => await append);
      return writer;
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter,
      watermarkRepository,
      turnOrchestrator: { run: vi.fn() },
      toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
      sources: [
        createPersistentDueSource({ watermarkRepository, eventIds: ["failed-wake-append"] }),
      ],
    });
    scheduler.setObserver({ onError });
    const failure = new Error("wake append failed");
    const tick = scheduler.tick().catch((error: unknown) => error);
    await vi.waitFor(() => expect(onError).toHaveBeenCalledOnce());
    let stopped = false;
    const stopping = scheduler
      .stop()
      .catch((error: unknown) => error)
      .finally(() => {
        stopped = true;
      });
    try {
      failAppend(failure);
      expect(await tick).toBe(failure);
      await new Promise<void>((resolve) => setImmediate(resolve));
      expect(stopped).toBe(false);
      finishReport();
      expect(await stopping).toMatchObject({ errors: [failure] });
    } finally {
      finishReport();
      failAppend(failure);
      await stopping;
    }
  });

  it("reports malformed fleet metadata once and self-heals on bookkeeping", async () => {
    const clock = new ManualClock(2_600_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    watermarkRepository.set(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID, {
      lastTs: clock.now(),
      lastEntryId: "malformed-fleet-state",
      metadata: {
        empty_streak: "invalid",
      },
    });
    const onError = vi.fn();
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [
        createPersistentDueSource({
          watermarkRepository,
          eventIds: ["self-heal-fleet"],
        }),
      ],
    });
    scheduler.setObserver({ onError });

    expect((await scheduler.tick()).firedEvents).toBe(1);
    expect(onError).toHaveBeenCalledTimes(1);
    expect(
      readFleetBrakeMetadata(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)),
    ).toMatchObject({
      empty_streak: 1,
      error_streak: 0,
      bypass_count: 0,
    });
  });

  it("is inert when autonomy is disabled", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const setIntervalFn = vi.fn<typeof setInterval>();
    const scheduler = createScheduler({
      db: harness.db,
      enabled: false,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });

    scheduler.start();
    expect(setIntervalFn).not.toHaveBeenCalled();
    await expect(scheduler.tick()).resolves.toMatchObject({
      status: "disabled",
      firedEvents: 0,
    });
  });

  it("describes sources and budget with null-outcome wakes stamped in flight", async () => {
    const clock = new ManualClock(950_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const wakeRepository = new AutonomyWakesRepository({
      db: harness.db,
      clock,
    });
    const headwayWake = wakeRepository.record({
      trigger_name: "scheduled_wake",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
      source_category: "contemplative",
    });
    wakeRepository.recordOutcome(headwayWake.id, "headway", "emitted message");
    clock.set(980_000);
    const silentWake = wakeRepository.record({
      trigger_name: "scheduled_wake",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
      source_category: "contemplative",
    });
    wakeRepository.recordOutcome(silentWake.id, "silent");
    const errorWake = wakeRepository.record({
      trigger_name: "commitment_revoked",
      condition_name: "commitment_revoked",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "condition",
      source_category: "operational",
    });
    wakeRepository.recordOutcome(errorWake.id, "error");
    const busyWake = wakeRepository.record({
      trigger_name: "commitment_revoked",
      condition_name: "commitment_revoked",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "condition",
      source_category: "operational",
    });
    wakeRepository.recordOutcome(busyWake.id, "busy");
    const nullOutcomeWake = wakeRepository.record({
      trigger_name: "commitment_revoked",
      condition_name: "commitment_revoked",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "condition",
      source_category: "operational",
    });
    expect(nullOutcomeWake.outcome).toBeNull();
    clock.set(1_000_000);
    const setIntervalFn = vi.fn((callback: () => void) => {
      void callback;
      return 1 as unknown as ReturnType<typeof setInterval>;
    });
    const clearIntervalFn = vi.fn<typeof clearInterval>();
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 5_000,
      maxWakesPerWindow: 6,
      budgetWindowMs: 60_000,
      reservedContemplativeWakesPerWindow: 2,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [
        {
          name: "scheduled_wake",
          type: "trigger",
          sourceCategory: "contemplative",
          scan: vi.fn(async () => []),
          nextDueAt: vi.fn(async () => clock.now() + 30_000),
          buildTurn() {
            return {
              audience: "self",
              stakes: "low",
              userMessage: "Wake",
            };
          },
        },
        {
          name: "commitment_revoked",
          type: "condition",
          sourceCategory: "operational",
          scan: vi.fn(async () => []),
          buildTurn() {
            return {
              audience: "self",
              stakes: "low",
              userMessage: "Condition",
            };
          },
        },
      ],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn,
    });

    await expect(scheduler.describe()).resolves.toMatchObject({
      enabled: true,
      interval_ms: 5_000,
      next_tick_at: null,
      budget: {
        max_wakes_per_window: 6,
        window_ms: 60_000,
        used_in_current_window: 5,
        reserved_contemplative_wakes_per_window: 2,
        contemplative_used_in_current_window: 2,
        wakes_in_current_window_by_trigger: [
          {
            trigger_name: "scheduled_wake",
            wake_count: 2,
            in_flight: 0,
            in_flight_started_at: [],
            outcome_counts: {
              headway: 1,
              silent: 1,
              error: 0,
              busy: 0,
              interrupted: 0,
              not_run: 0,
            },
          },
          {
            trigger_name: "commitment_revoked",
            wake_count: 3,
            in_flight: 1,
            // The fire stamp of the row counted by in_flight. Nothing ever
            // writes an outcome for a row whose bookkeeping threw, so the count
            // alone cannot tell a permanent orphan from a healthy transient --
            // only a stamp that repeats across two reads can.
            in_flight_started_at: [980_000],
            outcome_counts: {
              headway: 0,
              silent: 0,
              error: 1,
              busy: 1,
              interrupted: 0,
              not_run: 0,
            },
          },
        ],
        next_budget_slot_frees_at: 1_010_001,
      },
      sources: expect.arrayContaining([
        {
          name: "scheduled_wake",
          type: "trigger",
          category: "contemplative",
          enabled: true,
          next_due_at: 1_030_000,
          runtime_holds: [],
        },
        {
          name: "scheduled_reflection",
          type: "trigger",
          category: "contemplative",
          enabled: false,
          next_due_at: null,
          runtime_holds: [],
        },
        {
          name: "commitment_revoked",
          type: "condition",
          category: "operational",
          enabled: true,
          runtime_holds: [],
        },
      ]),
      fleet_brake: {
        window_headway_reasons: {
          total: 1,
          without_detail: 0,
          reasons: [{ detail: "emitted message", count: 1 }],
        },
      },
    });

    const condition = (await scheduler.describe()).sources.find(
      (source) => source.name === "commitment_revoked",
    );
    expect(condition).not.toHaveProperty("next_due_at");

    scheduler.start();
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: 1_005_000,
    });
    await scheduler.stop();
  });

  it("reports the first millisecond after the inclusive budget window as the next slot", async () => {
    const clock = new ManualClock(1_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const wakeRepository = new AutonomyWakesRepository({
      db: harness.db,
      clock,
    });
    wakeRepository.record({
      trigger_name: "scheduled_wake",
      session_id: DEFAULT_SESSION_ID,
      wake_source_type: "trigger",
      source_category: "contemplative",
    });
    const scheduler = createScheduler({
      db: harness.db,
      wakeRepository,
      enabled: true,
      intervalMs: 5_000,
      maxWakesPerWindow: 6,
      budgetWindowMs: 60_000,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [],
      setIntervalFn: vi.fn() as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });

    clock.set(61_000);
    await expect(scheduler.describe()).resolves.toMatchObject({
      budget: {
        used_in_current_window: 1,
        next_budget_slot_frees_at: 61_001,
      },
    });

    clock.set(61_001);
    await expect(scheduler.describe()).resolves.toMatchObject({
      budget: {
        used_in_current_window: 0,
        wakes_in_current_window_by_trigger: [],
        next_budget_slot_frees_at: null,
      },
    });
  });

  it("keeps next_tick_at null while stopped and resets stale tick anchors on start", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const setIntervalFn = vi.fn((callback: () => void) => {
      void callback;
      return 1 as unknown as ReturnType<typeof setInterval>;
    });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 5_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });

    await scheduler.tick();
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: null,
    });

    clock.advance(20_000);
    scheduler.start();
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: 1_025_000,
    });
  });

  it("clears running tick anchors across stop/start", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const setIntervalFn = vi.fn((callback: () => void) => {
      void callback;
      return 1 as unknown as ReturnType<typeof setInterval>;
    });
    const clearIntervalFn = vi.fn<typeof clearInterval>();
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 5_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn,
    });

    scheduler.start();
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: 1_005_000,
      scheduled_tick_at: 1_005_000,
    });
    await scheduler.tick();
    clock.advance(20_000);
    // The tick came due at 1_005_000 and the read is at 1_020_000: next_tick_at floors to the read
    // and loses the 15s the loop is behind by, scheduled_tick_at keeps it.
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: 1_020_000,
      scheduled_tick_at: 1_005_000,
    });
    await scheduler.stop();
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: null,
      scheduled_tick_at: null,
    });

    clock.advance(10_000);
    scheduler.start();
    await expect(scheduler.describe()).resolves.toMatchObject({
      next_tick_at: 1_035_000,
      scheduled_tick_at: 1_035_000,
    });
  });

  it("holds the scheduled stamp at a running tick's entry and counts the fires it refused once it ends", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const source = createTestDueSource();
    let finishScan!: (events: Awaited<ReturnType<AutonomyWakeSource["scan"]>>) => void;
    source.scan = vi.fn(
      () =>
        new Promise<Awaited<ReturnType<AutonomyWakeSource["scan"]>>>((resolve) => {
          finishScan = resolve;
        }),
    );
    let intervalCallback!: () => void;
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 60_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      turnOrchestrator: { run: vi.fn() },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
      setIntervalFn: ((callback: () => void) => {
        intervalCallback = callback;
        return 1;
      }) as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });

    scheduler.start();
    clock.advance(60_000);
    intervalCallback(); // admitted: the tick enters at 1_060_000 and waits in scan
    await vi.waitFor(() => expect(source.scan).toHaveBeenCalledTimes(1));
    clock.advance(60_000);
    intervalCallback(); // refused at 1_120_000
    clock.advance(60_000);
    intervalCallback(); // refused at 1_180_000
    clock.advance(10_000);
    await expect(scheduler.describe()).resolves.toMatchObject({
      tick_in_flight: true,
      dropped_interval_fires: { since_interval_armed: 2, current_tick: 2 },
      scheduled_tick_at: 1_120_000,
    });

    finishScan([]);
    await vi.waitFor(async () => expect((await scheduler.describe()).tick_in_flight).toBe(false));
    clock.advance(30_000);
    // Read at 1_220_000: the handle last fired at 1_180_000 and fires next at 1_240_000. The
    // tick's entry plus the interval, 1_120_000, would print a loop 100s behind.
    await expect(scheduler.describe()).resolves.toMatchObject({
      tick_in_flight: false,
      dropped_interval_fires: { since_interval_armed: 2, current_tick: null },
      scheduled_tick_at: 1_240_000,
      next_tick_at: 1_240_000,
    });

    clock.advance(30_000);
    intervalCallback(); // admitted at 1_250_000, after the refused fire
    await vi.waitFor(() => expect(source.scan).toHaveBeenCalledTimes(2));
    finishScan([]);
    await vi.waitFor(async () => expect((await scheduler.describe()).tick_in_flight).toBe(false));
    await expect(scheduler.describe()).resolves.toMatchObject({
      scheduled_tick_at: 1_310_000,
    });
    await scheduler.stop();
  });

  it.each(["before", "during"])(
    "keeps a terminal wake when the initial append rejects %s shutdown drain",
    async (failureTiming) => {
      const harness = await createOfflineTestHarness();
      cleanup = harness.cleanup;
      const clock = harness.clock;
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      let failAppend!: (error: Error) => void;
      const pendingAppend = new Promise<never>((_resolve, reject) => {
        failAppend = reject;
      });
      const append = vi.fn(async () => await pendingAppend);
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) => {
        const writer = new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
        vi.spyOn(writer, "append").mockImplementation(append);
        return writer;
      };
      const turnRunner = { run: vi.fn() };
      const options = {
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 1,
        clock,
        createStreamWriter,
        wakeRepository,
        watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
        sources: [createTestDueSource("synthetic-append-drain-race")],
      };
      const scheduler = createScheduler(options);
      const failure = new Error("synthetic append rejection");
      const tick = scheduler.tick();
      const rejected = expect(tick).rejects.toBe(failure);
      await vi.waitFor(() => expect(append).toHaveBeenCalledOnce());
      if (failureTiming === "during") scheduler.closeAdmission();
      failAppend(failure);
      await rejected;
      if (failureTiming === "before") scheduler.closeAdmission();
      expect(wakeRepository.listSince(0, 10)).toMatchObject([
        {
          outcome: failureTiming === "before" ? "error" : "not_run",
          preparation_failed: failureTiming === "before",
          finalizer_rounds: 0,
          stall_retries: 0,
        },
      ]);
      expect(await createScheduler(options).describe()).toMatchObject({
        budget: { used_in_current_window: failureTiming === "before" ? 0 : 1 },
      });
      expect(turnRunner.run).not.toHaveBeenCalled();
      expect(append).toHaveBeenCalledOnce();
    },
  );

  it.each(["completed", "failed"])(
    "abandons a wake whose preparation %s during shutdown drain without charging an error",
    async (preparationOutcome) => {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
      setFleetBrakeState(watermarkRepository, clock, {
        empty_streak: 4,
        streak_anchor_ts: clock.now() - 1_000,
        last_wake_ts: clock.now() - 1_000,
        error_streak: 2,
        last_error_ts: clock.now() - 1_000,
        bypass_count: 1,
      });
      const fleetBefore = watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID);
      const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
      const dispatcher = new ToolDispatcher({ createStreamWriter, clock });
      let finishPreparation!: () => void;
      const preparation = new Promise<void>((resolve) => {
        finishPreparation = resolve;
      });
      const invoke = vi.fn(async () => {
        await preparation;
        if (preparationOutcome === "failed") throw new LLMError("synthetic preparation failure");
        return { episodes: [] };
      });
      dispatcher.register({
        name: "tool.episodic.search",
        description: "Synthetic preparation search",
        allowedOrigins: ["autonomous"],
        writeScope: "read",
        inputSchema: z.object({ query: z.string(), limit: z.number() }),
        outputSchema: z.object({ episodes: z.array(z.unknown()) }),
        invoke,
      });
      const source = createTestDueSource("synthetic-drain-question", "open_question_dormant");
      const [event] = await source.scan();
      source.scan = vi
        .fn()
        .mockResolvedValue([{ ...event!, payload: { question: "Synthetic pending question" } }]);
      source.buildTurn = vi.fn(source.buildTurn);
      source.onFired = vi.fn();
      const turnRunner = { run: vi.fn() };
      const options = {
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 1,
        maxWakesPerWindowBySource: { open_question_dormant: 1 },
        fleetBrake: TEST_FLEET_BRAKE,
        clock,
        createStreamWriter,
        watermarkRepository,
        wakeRepository,
        toolDispatcher: dispatcher,
        turnOrchestrator: turnRunner,
        sources: [source],
      };
      const scheduler = createScheduler(options);
      const onError = vi.fn();
      scheduler.setObserver({ onError });
      const tick = scheduler.tick();
      await vi.waitFor(() => expect(invoke).toHaveBeenCalledOnce());
      expect(wakeRepository.listSince(0, 10)).toMatchObject([{ outcome: null }]);

      scheduler.closeAdmission();
      expect(wakeRepository.listSince(0, 10)).toMatchObject([{ outcome: "not_run" }]);
      scheduler.start(); // A host drain cannot be reopened by starting the timer.
      let drained = false;
      const drain = (async () => {
        await scheduler.stop();
        drained = true;
      })();
      expect(drained).toBe(false);
      finishPreparation();
      expect(await tick).toMatchObject({
        firedEvents: 0,
        errorCount: 0,
        sourceErrorCount: 0,
        bookkeepingErrorCount: 0,
        events: [{ status: "not_run", turnResultId: null }],
      });
      await drain;
      expect(drained).toBe(true);
      expect(source.buildTurn).not.toHaveBeenCalled();
      expect(source.onFired).not.toHaveBeenCalled();
      expect(turnRunner.run).not.toHaveBeenCalled();
      expect(onError).not.toHaveBeenCalled();
      expect(wakeRepository.listSince(0, 10)).toMatchObject([
        {
          outcome: "not_run",
          outcome_detail: "Autonomous turn did not run: shutdown drain began before turn start.",
          finalizer_rounds: 0,
          stall_retries: 0,
          preparation_failed: false,
          turn_provider_failed: false,
        },
      ]);
      expect(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)).toEqual(
        fleetBefore,
      );
      expect(watermarkRepository.get(event!.watermarkProcessName, DEFAULT_SESSION_ID)).toBeNull();
      const entries = new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      }).tail(10);
      // Preparation audit survives; abandonment adds no action/perception/turn entries.
      expect(entries.map((entry) => entry.kind)).toEqual([
        "internal_event",
        "tool_call",
        "tool_result",
      ]);
      expect(await scheduler.tick()).toMatchObject({ status: "disabled", firedEvents: 0 });
      expect(source.scan).toHaveBeenCalledOnce();
      expect(wakeRepository.countSince(0)).toBe(1);

      // The slot stays charged across a new scheduler, exactly like a busy wake.
      const restarted = createScheduler(options);
      expect(await restarted.describe()).toMatchObject({
        budget: { used_in_current_window: 1 },
        fleet_brake: {
          error_streak: 2,
          bypass_count: 1,
          window_outcomes: { not_run: 1, error: 0 },
        },
      });
      expect(await restarted.tick()).toMatchObject({ budgetSkipped: 1, firedEvents: 0 });
      expect(wakeRepository.countSince(0)).toBe(1);
    },
  );

  it("records not_run when the turn-start gate closes during session lock acquisition", async () => {
    const harness = await createOfflineTestHarness();
    cleanup = harness.cleanup;
    const clock = harness.clock;
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const turnRunner = {
      run: vi.fn(async () => {
        scheduler.closeAdmission();
        throw new CognitionError("Borg is shutting down", { code: "BORG_SHUTTING_DOWN" });
      }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      fleetBrake: TEST_FLEET_BRAKE,
      clock,
      createStreamWriter,
      watermarkRepository,
      wakeRepository,
      toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
      turnOrchestrator: turnRunner,
      sources: [createTestDueSource("synthetic-drain-lock")],
    });
    expect(await scheduler.tick()).toMatchObject({
      firedEvents: 0,
      errorCount: 0,
      events: [{ status: "not_run" }],
    });
    expect(wakeRepository.listSince(0, 1)[0]).toMatchObject({
      outcome: "not_run",
      finalizer_rounds: 0,
      stall_retries: 0,
    });
    expect(watermarkRepository.get(FLEET_BRAKE_PROCESS_NAME, DEFAULT_SESSION_ID)).toBeNull();
    expect(
      new StreamReader({ dataDir: harness.tempDir, sessionId: DEFAULT_SESSION_ID })
        .tail(10)
        .map((entry) => entry.kind),
    ).toEqual(["internal_event"]);
    await scheduler.stop();
  });

  it("admits no wake when shutdown drain begins during a source scan", async () => {
    const harness = await createOfflineTestHarness();
    cleanup = harness.cleanup;
    const clock = harness.clock;
    const source = createTestDueSource("synthetic-drain-scan");
    const events = await source.scan();
    let finishScan!: () => void;
    const scan = new Promise<void>((resolve) => {
      finishScan = resolve;
    });
    source.scan = vi.fn(async () => {
      await scan;
      return events;
    });
    const createStreamWriter = (sessionId: typeof DEFAULT_SESSION_ID) =>
      new StreamWriter({ dataDir: harness.tempDir, sessionId, clock });
    const wakeRepository = new AutonomyWakesRepository({ db: harness.db, clock });
    const turnRunner = { run: vi.fn() };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 1,
      clock,
      createStreamWriter,
      watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
      wakeRepository,
      toolDispatcher: new ToolDispatcher({ createStreamWriter, clock }),
      turnOrchestrator: turnRunner,
      sources: [source],
    });
    const tick = scheduler.tick();
    await vi.waitFor(() => expect(source.scan).toHaveBeenCalledOnce());
    scheduler.closeAdmission();
    finishScan();
    expect(await tick).toMatchObject({ firedEvents: 0, events: [] });
    expect(await scheduler.tick()).toMatchObject({ status: "disabled" });
    expect(source.scan).toHaveBeenCalledOnce();
    expect(wakeRepository.countSince(0)).toBe(0);
    expect(turnRunner.run).not.toHaveBeenCalled();
    expect(
      new StreamReader({ dataDir: harness.tempDir, sessionId: DEFAULT_SESSION_ID }).tail(10),
    ).toEqual([]);
    await scheduler.stop();
  });

  it("waits for an active tick to finish during graceful stop", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );

    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });

    let intervalCallback: (() => void) | undefined;
    const setIntervalFn = vi.fn((callback: () => void) => {
      intervalCallback = callback;
      return 1 as unknown as ReturnType<typeof setInterval>;
    });
    const clearIntervalFn = vi.fn<typeof clearInterval>();
    let resolveTurn:
      | ((value: {
          mode: "idle";
          path: "system_1";
          response: string;
          thoughts: [];
          usage: {
            input_tokens: number;
            output_tokens: number;
            stop_reason: "end_turn";
          };
          retrievedEpisodeIds: [];
          referencedEpisodeIds: [];
          intents: [];
          toolCalls: [];
          finalizer_rounds: number;
          stall_retries: number;
          agentMessageId: string;
        }) => void)
      | undefined;
    const turnCompletion = new Promise<{
      mode: "idle";
      path: "system_1";
      response: string;
      thoughts: [];
      usage: {
        input_tokens: number;
        output_tokens: number;
        stop_reason: "end_turn";
      };
      retrievedEpisodeIds: [];
      referencedEpisodeIds: [];
      intents: [];
      toolCalls: [];
      finalizer_rounds: number;
      stall_retries: number;
      agentMessageId: string;
    }>((resolve) => {
      resolveTurn = resolve;
    });
    const turnRunner = {
      run: vi.fn().mockReturnValue(turnCompletion),
    };

    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn,
    });

    scheduler.start();
    intervalCallback?.();
    await vi.waitFor(() => {
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
    });

    let stopped = false;
    const stopPromise = scheduler.stop();
    void stopPromise.then(() => {
      stopped = true;
    });

    await Promise.resolve();
    expect(stopped).toBe(false);

    resolveTurn?.({
      mode: "idle",
      path: "system_1",
      response: "Finished reflective work.",
      thoughts: [],
      usage: {
        input_tokens: 1,
        output_tokens: 1,
        stop_reason: "end_turn",
      },
      retrievedEpisodeIds: [],
      referencedEpisodeIds: [],
      intents: [],
      toolCalls: [],
      finalizer_rounds: 1,
      stall_retries: 0,
      agentMessageId: "strm_stop_wait",
    });

    await stopPromise;
    expect(stopped).toBe(true);
    expect(clearIntervalFn).toHaveBeenCalledTimes(1);
  });

  // The early return that refuses a fire while a tick runs is the one path in
  // the scheduler that writes nothing at all: no wake row, no outcome, no error.
  // So a stretch in which every fire was refused and a stretch in which nothing
  // was due are the same (empty) evidence in the budget and outcome tallies --
  // which is what this asserts alongside the counter, because the counter is
  // only worth having if the surfaces beside it genuinely cannot supply it.
  it("counts interval fires refused while a tick runs, which leave no other trace", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );

    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });

    let intervalCallback: (() => void) | undefined;
    const setIntervalFn = vi.fn((callback: () => void) => {
      intervalCallback = callback;
      return 1 as unknown as ReturnType<typeof setInterval>;
    });
    let resolveTurn: ((value: unknown) => void) | undefined;
    const turnCompletion = new Promise((resolve) => {
      resolveTurn = resolve;
    });
    const turnRunner = {
      run: vi.fn().mockReturnValue(turnCompletion),
    };

    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });

    const observedTicks: TickResult[] = [];
    scheduler.setObserver({
      onTick: (result) => {
        observedTicks.push(result);
      },
    });

    scheduler.start();
    await expect(scheduler.describe()).resolves.toMatchObject({
      interval_ms: 1_000,
      dropped_interval_fires: { since_interval_armed: 0, current_tick: null },
    });

    intervalCallback?.();
    await vi.waitFor(() => {
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
    });

    for (let fire = 0; fire < 3; fire += 1) {
      clock.advance(1_000);
      intervalCallback?.();
    }

    const duringFreeze = await scheduler.describe();
    expect(duringFreeze.tick_in_flight).toBe(true);
    expect(duringFreeze.dropped_interval_fires).toEqual({
      since_interval_armed: 3,
      current_tick: 3,
    });
    // Four fires, one wake: the other three are absent from every count on the
    // page rather than represented in any of them.
    expect(turnRunner.run).toHaveBeenCalledTimes(1);
    expect(duringFreeze.budget.used_in_current_window).toBe(1);
    expect(duringFreeze.fleet_brake.window_outcomes).toEqual({
      headway: 0,
      silent: 0,
      error: 0,
      busy: 0,
      interrupted: 0,
      not_run: 0,
    });

    resolveTurn?.({
      mode: "idle",
      path: "system_1",
      response: "Finished reflective work.",
      thoughts: [],
      usage: {
        input_tokens: 1,
        output_tokens: 1,
        stop_reason: "end_turn",
      },
      retrievedEpisodeIds: [],
      referencedEpisodeIds: [],
      intents: [],
      toolCalls: [],
      finalizer_rounds: 1,
      stall_retries: 0,
      agentMessageId: "strm_dropped_fires",
    });
    await vi.waitFor(async () => {
      expect((await scheduler.describe()).tick_in_flight).toBe(false);
    });

    // The completing tick carries its own overrun out to the observer, which is
    // the only record of it that outlives the process: the page can only show
    // the count to a turn that happens to read while the freeze is still on.
    expect(observedTicks).toHaveLength(1);
    expect(observedTicks[0]?.droppedIntervalFires).toBe(3);

    // The running total survives the tick that earned it; the per-tick count
    // goes null rather than holding a figure that would read as a live cost.
    await expect(scheduler.describe()).resolves.toMatchObject({
      dropped_interval_fires: { since_interval_armed: 3, current_tick: null },
    });

    // The next tick reports its own overrun, not the previous tick's.
    clock.advance(1_000);
    intervalCallback?.();
    await vi.waitFor(() => {
      expect(observedTicks).toHaveLength(2);
    });
    expect(observedTicks[1]?.droppedIntervalFires).toBe(0);

    await scheduler.stop();
    await expect(scheduler.describe()).resolves.toMatchObject({
      dropped_interval_fires: { since_interval_armed: 0, current_tick: null },
    });
  });

  it("waits for a direct tick to finish during graceful stop", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );

    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });

    let resolveTurn:
      | ((value: {
          mode: "idle";
          path: "system_1";
          response: string;
          thoughts: [];
          usage: {
            input_tokens: number;
            output_tokens: number;
            stop_reason: "end_turn";
          };
          retrievedEpisodeIds: [];
          referencedEpisodeIds: [];
          intents: [];
          toolCalls: [];
          finalizer_rounds: number;
          stall_retries: number;
          agentMessageId: string;
        }) => void)
      | undefined;
    const turnCompletion = new Promise<{
      mode: "idle";
      path: "system_1";
      response: string;
      thoughts: [];
      usage: {
        input_tokens: number;
        output_tokens: number;
        stop_reason: "end_turn";
      };
      retrievedEpisodeIds: [];
      referencedEpisodeIds: [];
      intents: [];
      toolCalls: [];
      finalizer_rounds: number;
      stall_retries: number;
      agentMessageId: string;
    }>((resolve) => {
      resolveTurn = resolve;
    });
    const turnRunner = {
      run: vi.fn().mockReturnValue(turnCompletion),
    };

    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const tickPromise = scheduler.tick();
    await vi.waitFor(() => {
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
    });

    let stopped = false;
    const stopPromise = scheduler.stop();
    void stopPromise.then(() => {
      stopped = true;
    });

    await Promise.resolve();
    expect(stopped).toBe(false);

    resolveTurn?.({
      mode: "idle",
      path: "system_1",
      response: "Finished reflective work.",
      thoughts: [],
      usage: {
        input_tokens: 1,
        output_tokens: 1,
        stop_reason: "end_turn",
      },
      retrievedEpisodeIds: [],
      referencedEpisodeIds: [],
      intents: [],
      toolCalls: [],
      finalizer_rounds: 1,
      stall_retries: 0,
      agentMessageId: "strm_direct_stop_wait",
    });

    await Promise.all([tickPromise, stopPromise]);
    expect(stopped).toBe(true);
  });

  it("reports watermark commit failures as bookkeeping errors and retries the source", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      clock,
    });
    dispatcher.register(
      createIdentityEventsListForCognitionTool({
        listEvents: (options) => harness.identityService.listEvents(options),
      }),
    );

    const trigger = createScheduledReflectionTrigger({
      watermarkRepository,
      intervalMs: 10_000,
      clock,
    });
    const turnRunner = {
      run: vi.fn().mockResolvedValue({
        mode: "idle",
        path: "system_1",
        response: "Reflected on recent changes.",
        thoughts: [],
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          stop_reason: "end_turn",
        },
        retrievedEpisodeIds: [],
        referencedEpisodeIds: [],
        intents: [],
        toolCalls: [],
        finalizer_rounds: 1,
        stall_retries: 0,
        agentMessageId: "strm_agent_result",
      }),
    };
    vi.spyOn(watermarkRepository, "set").mockImplementationOnce(() => {
      throw new Error("watermark commit failed");
    });

    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: dispatcher,
      sources: [trigger],
    });

    const firstTick = await scheduler.tick();
    expect(firstTick.firedEvents).toBe(1);
    expect(firstTick.errorCount).toBe(0);
    expect(firstTick.bookkeepingErrorCount).toBe(1);
    expect(firstTick.events[0]).toMatchObject({
      status: "bookkeeping_error",
      turnResultId: "strm_agent_result",
    });
    expect(firstTick.events[0]?.outcomeSummary).toContain("watermark commit failed");
    expect(watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID)).toBeNull();

    const secondTick = await scheduler.tick();
    expect(secondTick.firedEvents).toBe(0);
    expect(secondTick.events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(1);

    clock.advance(30_000);
    const thirdTick = await scheduler.tick();
    expect(thirdTick.firedEvents).toBe(1);
    expect(thirdTick.events[0]?.status).toBe("fired");
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
    expect(
      watermarkRepository.get("autonomy:scheduled-reflection", DEFAULT_SESSION_ID),
    ).toMatchObject({
      lastTs: 1_030_000,
      lastEntryId: expect.any(String),
    });
  });

  it("commits shared source watermarks to the processed event cursor", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const events = [
      {
        id: "event-a",
        sourceName: "goal_followup_due" as const,
        sourceType: "trigger" as const,
        watermarkProcessName: "autonomy:test:shared-cursor",
        sortTs: 100,
        payload: {
          goal_id: "goal_aaaaaaaaaaaaaaaa",
        },
      },
      {
        id: "event-b",
        sourceName: "goal_followup_due" as const,
        sourceType: "trigger" as const,
        watermarkProcessName: "autonomy:test:shared-cursor",
        sortTs: 100,
        payload: {
          goal_id: "goal_bbbbbbbbbbbbbbbb",
        },
      },
    ];
    const turnRunner = {
      run: vi
        .fn()
        .mockResolvedValueOnce({
          mode: "idle",
          path: "system_1",
          response: "Handled event A.",
          thoughts: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_event_a",
        })
        .mockRejectedValueOnce(new Error("event B failed"))
        .mockResolvedValueOnce({
          mode: "idle",
          path: "system_1",
          response: "Handled event B.",
          thoughts: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_event_b",
        }),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [
        {
          name: "goal_followup_due",
          type: "trigger",
          sourceCategory: "operational",
          async scan() {
            const watermark = watermarkRepository.get(
              "autonomy:test:shared-cursor",
              DEFAULT_SESSION_ID,
            );

            return events.filter(
              (event) =>
                watermark === null ||
                event.sortTs > watermark.lastTs ||
                (event.sortTs === watermark.lastTs && event.id > watermark.lastEntryId),
            );
          },
          buildTurn(event) {
            return {
              audience: "self",
              stakes: "low",
              userMessage: `Handle ${event.id}`,
            };
          },
        },
      ],
    });

    const firstTick = await scheduler.tick();
    expect(firstTick.firedEvents).toBe(1);
    expect(firstTick.errorCount).toBe(1);
    expect(
      watermarkRepository.get("autonomy:test:shared-cursor", DEFAULT_SESSION_ID),
    ).toMatchObject({
      lastTs: 100,
      lastEntryId: "event-a",
    });

    clock.advance(30_000);
    const secondTick = await scheduler.tick();
    expect(secondTick.firedEvents).toBe(1);
    expect(secondTick.events[0]).toMatchObject({
      id: "event-b",
      status: "fired",
    });
    expect(
      watermarkRepository.get("autonomy:test:shared-cursor", DEFAULT_SESSION_ID),
    ).toMatchObject({
      lastTs: 100,
      lastEntryId: "event-b",
    });
  });

  it("dispatches mixed trigger and condition sources and records wake metadata", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({
      db: harness.db,
      clock,
    });
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository,
      turnOrchestrator: {
        run: vi.fn().mockResolvedValue({
          mode: "idle",
          path: "system_1",
          response: "Handled the wake.",
          thoughts: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          retrievedEpisodeIds: [],
          referencedEpisodeIds: [],
          intents: [],
          toolCalls: [],
          finalizer_rounds: 1,
          stall_retries: 0,
          agentMessageId: "strm_mixed_sources",
        }),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [
        {
          name: "goal_followup_due",
          type: "trigger",
          sourceCategory: "operational",
          async scan() {
            return [
              {
                id: "goal-1",
                sourceName: "goal_followup_due",
                sourceType: "trigger",
                watermarkProcessName: "autonomy:test:goal",
                sortTs: 1,
                payload: {
                  goal_id: "goal_aaaaaaaaaaaaaaaa",
                },
              },
            ];
          },
          buildTurn() {
            return {
              audience: "self",
              stakes: "low",
              userMessage: "Goal follow-up",
            };
          },
        },
        {
          name: "commitment_revoked",
          type: "condition",
          sourceCategory: "operational",
          async scan() {
            return [
              {
                id: "condition-1",
                sourceName: "commitment_revoked",
                sourceType: "condition",
                watermarkProcessName: "autonomy:test:condition",
                sortTs: 2,
                payload: {
                  commitment_id: "cmt_aaaaaaaaaaaaaaaa",
                },
              },
            ];
          },
          buildTurn() {
            return {
              audience: "self",
              stakes: "low",
              userMessage: "Commitment reflection",
            };
          },
        },
      ],
    });

    const result = await scheduler.tick();
    expect(result.firedEvents).toBe(2);
    expect(result.events.map((event) => event.sourceName)).toEqual([
      "goal_followup_due",
      "commitment_revoked",
    ]);

    const wakeEntries = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    })
      .tail(8)
      .filter((entry) => entry.kind === "internal_event" && typeof entry.content === "object");

    expect(wakeEntries[0]?.content).toMatchObject({
      kind: "autonomous_wake",
      trigger_type: "trigger",
      source_name: "goal_followup_due",
    });
    expect(wakeEntries[2]?.content).toMatchObject({
      kind: "autonomous_wake",
      trigger_type: "condition",
      source_name: "commitment_revoked",
    });
  });

  it.each(["scan", "prepare"])(
    "resets recovered %s failure history after an empty scan",
    async (failureStage) => {
      const initialBackoffMs = failureStage === "prepare" ? 600_000 : 30_000;
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      cleanup = harness.cleanup;
      const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
      const trainOfThoughtRepository = new TrainOfThoughtRepository({ db: harness.db, clock });
      let phase: "error" | "empty" | "due" = "error";
      const source = createTestDueSource("recovered-preparation", "scheduled_wake");
      const [event] = await source.scan();
      source.scan = vi.fn(async () => {
        if (phase === "empty") return [];
        if (phase === "error" && failureStage === "scan") throw new Error("scan failed");
        return [{ ...event!, id: `recovered:${clock.now()}` }];
      });
      vi.spyOn(trainOfThoughtRepository, "get").mockImplementation(() => {
        if (phase === "error" && failureStage === "prepare") throw new Error("prepare failed");
        return null;
      });
      const turnRunner = {
        run: vi.fn().mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
      };
      const scheduler = createScheduler({
        db: harness.db,
        enabled: true,
        intervalMs: 1_000,
        maxWakesPerWindow: 20,
        clock,
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        watermarkRepository,
        trainOfThoughtRepository,
        turnOrchestrator: turnRunner,
        toolDispatcher: new ToolDispatcher({
          createStreamWriter: (sessionId) =>
            new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
          clock,
        }),
        sources: [source],
      });

      expect(await scheduler.tick()).toMatchObject({
        sourceErrorCount: 1,
        sourceErrors: [
          {
            sourceName: "scheduled_wake",
            error: expect.stringContaining(`${failureStage} failed`),
            errorName: "AutonomySourcePreparationError",
          },
        ],
      });
      clock.advance(initialBackoffMs);
      phase = "empty";
      const recovered = await scheduler.tick();
      expect(recovered).toMatchObject({ events: [], sourceErrorCount: 0 });
      expect(recovered.sourceErrors ?? []).toEqual([]);
      expect(source.scan).toHaveBeenCalledTimes(2);

      clock.advance(1_000);
      phase = "error";
      expect((await scheduler.tick()).sourceErrorCount).toBe(1);
      phase = "due";
      clock.advance(initialBackoffMs - 1);
      expect((await scheduler.tick()).events).toEqual([]);
      expect(source.scan).toHaveBeenCalledTimes(3);
      expect(turnRunner.run).not.toHaveBeenCalled();

      clock.advance(1);
      expect((await scheduler.tick()).firedEvents).toBe(1);
      expect(source.scan).toHaveBeenCalledTimes(4);
      expect(turnRunner.run).toHaveBeenCalledTimes(1);
    },
  );

  it("preserves failed-turn escalation across preparation recovery and empty scans", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    cleanup = harness.cleanup;
    const watermarkRepository = new StreamWatermarkRepository({ db: harness.db, clock });
    const trainOfThoughtRepository = new TrainOfThoughtRepository({ db: harness.db, clock });
    const getThought = vi.spyOn(trainOfThoughtRepository, "get");
    let empty = false;
    const source = createTestDueSource("outstanding-failed-turn", "scheduled_wake");
    const [event] = await source.scan();
    source.scan = vi.fn(async () =>
      empty ? [] : [{ ...event!, id: `outstanding:${clock.now()}` }],
    );
    const turnRunner = {
      run: vi
        .fn()
        .mockRejectedValueOnce(new Error("first turn failure"))
        .mockRejectedValueOnce(new Error("second turn failure"))
        .mockResolvedValue(createStructuralTurnResult({ emissionKind: "suppressed" })),
    };
    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 20,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
      watermarkRepository,
      trainOfThoughtRepository,
      turnOrchestrator: turnRunner,
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({ dataDir: harness.tempDir, sessionId, clock }),
        clock,
      }),
      sources: [source],
    });

    expect((await scheduler.tick()).errorCount).toBe(1);
    clock.advance(30_000);
    getThought.mockImplementationOnce(() => {
      throw new Error("temporary preparation failure");
    });
    expect((await scheduler.tick()).sourceErrorCount).toBe(1);

    clock.advance(600_000);
    empty = true;
    expect((await scheduler.tick()).events).toEqual([]);
    expect(source.scan).toHaveBeenCalledTimes(3);
    clock.advance(1_000);
    empty = false;
    expect((await scheduler.tick()).errorCount).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(2);

    clock.advance(30_000);
    expect((await scheduler.tick()).events).toEqual([]);
    expect(turnRunner.run).toHaveBeenCalledTimes(2);
    clock.advance(29_999);
    expect((await scheduler.tick()).events).toEqual([]);
    clock.advance(1);
    expect((await scheduler.tick()).firedEvents).toBe(1);
    expect(turnRunner.run).toHaveBeenCalledTimes(3);
  });

  it("reports source scan errors and retries only after bounded source backoff", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({
      clock,
    });
    cleanup = harness.cleanup;

    let intervalCallback: (() => void) | undefined;
    const setIntervalFn = vi.fn((callback: () => void) => {
      intervalCallback = callback;
      return 1 as unknown as ReturnType<typeof setInterval>;
    });
    const onTick = vi.fn();
    const onError = vi.fn();
    let scanCount = 0;

    const scheduler = createScheduler({
      db: harness.db,
      enabled: true,
      intervalMs: 1_000,
      maxWakesPerWindow: 6,
      clock,
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: harness.tempDir,
          sessionId,
          clock,
        }),
      watermarkRepository: new StreamWatermarkRepository({
        db: harness.db,
        clock,
      }),
      turnOrchestrator: {
        run: vi.fn(),
      },
      toolDispatcher: new ToolDispatcher({
        createStreamWriter: (sessionId) =>
          new StreamWriter({
            dataDir: harness.tempDir,
            sessionId,
            clock,
          }),
        clock,
      }),
      sources: [
        {
          name: "scheduled_reflection",
          type: "trigger",
          sourceCategory: "contemplative",
          scan: vi.fn().mockImplementation(async () => {
            scanCount += 1;

            if (scanCount === 1) {
              throw new Error("scan failed");
            }

            return [];
          }),
          buildTurn: vi.fn(),
        },
      ],
      setIntervalFn: setIntervalFn as unknown as typeof setInterval,
      clearIntervalFn: vi.fn(),
    });
    scheduler.setObserver({
      onTick,
      onError,
    });

    scheduler.start();
    intervalCallback?.();
    await vi.waitFor(() => {
      expect(onError).toHaveBeenCalledTimes(1);
      expect(onTick).toHaveBeenCalledTimes(1);
    });

    intervalCallback?.();
    await vi.waitFor(() => {
      expect(onTick).toHaveBeenCalledTimes(2);
    });
    expect(scanCount).toBe(1);
    expect((await scheduler.describe()).sources).toContainEqual(
      expect.objectContaining({
        name: "scheduled_reflection",
        runtime_holds: [{ kind: "source_retry", until: clock.now() + 30_000 }],
      }),
    );

    clock.advance(30_000);
    expect((await scheduler.describe()).sources).toContainEqual(
      expect.objectContaining({ name: "scheduled_reflection", runtime_holds: [] }),
    );
    intervalCallback?.();
    await vi.waitFor(() => {
      expect(onTick).toHaveBeenCalledTimes(3);
    });
    expect(scanCount).toBe(2);

    await scheduler.stop();
  });
});
