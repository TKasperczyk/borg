import {
  computeExecutiveContextFits,
  expandedExecutiveCandidateGoalIds,
  selectExecutiveFocus,
} from "../../executive/index.js";
import type { ExecutiveFocus, ExecutiveStepsRepository } from "../../executive/index.js";
import type { EmbeddingClient } from "../../embeddings/index.js";
import type {
  AutobiographicalRepository,
  GoalRecord,
  GoalsRepository,
  GrowthMarkersRepository,
  TraitsRepository,
  ValuesRepository,
} from "../../memory/self/index.js";
import {
  buildSelfScoringFeatureSet,
  selectActiveScoringValues,
  toRetrievalScoringFeatures,
  type RetrievalScoringFeatures,
  type SelfScoringFeatureSet,
} from "../../retrieval/scoring-features.js";
import type { MemoryDisclosureLabel } from "../../retrieval/recall-context.js";
import type { Clock } from "../../util/clock.js";
import { goalIdHelpers, type EntityId, type GoalId, type SessionId } from "../../util/ids.js";
import { autonomyTriggerGoalIds, type AutonomyTriggerContext } from "../autonomy-trigger.js";
import {
  memoryDisclosureLabelFromMetadata,
  memoryDisclosurePayloadFields,
} from "../../memory/common/disclosure-serializers.js";
import type { SourceStreamAudienceDisclosureResolver } from "../../memory/common/index.js";
import type { SelfSnapshot } from "../deliberation/deliberator.js";
import type { TurnTracer } from "../../tracing/tracer.js";
import type { PerceptionResult } from "../types.js";
import { listUnfinishedGoalsForCognition as listActiveGoalRecordsForCognition } from "./active-goals.js";
import { PLANNER_GOAL_EXPANSION_LIMIT } from "../deliberation/constants.js";

export type TurnSelfContextOptions = {
  embeddingClient: EmbeddingClient;
  valuesRepository: Pick<ValuesRepository, "list">;
  goalsRepository: Pick<GoalsRepository, "list"> &
    Partial<Pick<GoalsRepository, "reconcileBlocks" | "presentation">>;
  sourceStreamAudienceDisclosureResolver?: SourceStreamAudienceDisclosureResolver;
  traitsRepository: Pick<TraitsRepository, "list">;
  autobiographicalRepository?: Pick<AutobiographicalRepository, "currentPeriod">;
  growthMarkersRepository?: Pick<GrowthMarkersRepository, "list">;
  executiveStepsRepository: Pick<ExecutiveStepsRepository, "topOpenForGoals">;
  clock: Clock;
  tracer: TurnTracer;
  goalFocusThreshold: number;
  goalFollowupLookaheadMs: number;
  goalFollowupStaleMs: number;
};

export type TurnSelfContextInput = {
  turnId: string;
  sessionId?: SessionId;
  cognitionInput: string;
  perception: PerceptionResult;
  autonomyTrigger?: AutonomyTriggerContext | null;
  audienceEntityId: EntityId | null;
};

export type TurnSelfContext = {
  selfSnapshot: SelfSnapshot;
  activeScoringValues: ReturnType<typeof selectActiveScoringValues>;
  selfScoringFeatures: SelfScoringFeatureSet;
  retrievalScoringFeatures: RetrievalScoringFeatures;
  executiveFocus: ExecutiveFocus;
};

function getForcedExecutiveFocusGoalId(
  autonomyTrigger: AutonomyTriggerContext | null | undefined,
): GoalId | null {
  if (autonomyTrigger?.source_name === "executive_focus_due") {
    if (autonomyTrigger.payload.reason !== "step_due") {
      return null;
    }

    const candidate = autonomyTrigger.payload.force_executive_focus_goal_id;

    return typeof candidate === "string" && goalIdHelpers.is(candidate) ? candidate : null;
  }

  if (autonomyTrigger?.source_name !== "goal_followup_due") {
    return null;
  }

  const candidate = autonomyTrigger.payload.selected_goal_id;
  const selectedGoal = autonomyTrigger.payload.selected_goal;

  return typeof candidate === "string" &&
    goalIdHelpers.is(candidate) &&
    isRecord(selectedGoal) &&
    selectedGoal.id === candidate
    ? candidate
    : null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function executiveFocusGoalDisclosureLabelsFromTrigger(
  autonomyTrigger: AutonomyTriggerContext | null | undefined,
): ReadonlyMap<GoalId, MemoryDisclosureLabel> {
  if (
    autonomyTrigger?.source_name !== "executive_focus_due" &&
    autonomyTrigger?.source_name !== "goal_followup_due"
  ) {
    return new Map();
  }

  const selectedGoalId = autonomyTrigger.payload.selected_goal_id;
  const selectedGoalPayload = autonomyTrigger.payload.selected_goal;

  if (typeof selectedGoalId !== "string" || !goalIdHelpers.is(selectedGoalId)) {
    return new Map();
  }

  if (!isRecord(selectedGoalPayload)) {
    return new Map();
  }

  const disclosureLabel = memoryDisclosureLabelFromMetadata(selectedGoalPayload.disclosure_label);

  return disclosureLabel === null ? new Map() : new Map([[selectedGoalId, disclosureLabel]]);
}

function annotateGoalsWithDisclosure(
  goals: readonly GoalRecord[],
  disclosureLabelsByGoalId: ReadonlyMap<GoalId, MemoryDisclosureLabel>,
): SelfSnapshot["goals"] {
  return goals.map((goal) => {
    const disclosureLabel = disclosureLabelsByGoalId.get(goal.id);

    return disclosureLabel === undefined
      ? goal
      : {
          ...goal,
          ...memoryDisclosurePayloadFields(disclosureLabel),
        };
  });
}

function applyForcedExecutiveFocus(
  focus: ExecutiveFocus,
  forcedGoalId: GoalId | null,
): ExecutiveFocus {
  if (forcedGoalId === null) {
    return focus;
  }

  const forcedScore = focus.candidates.find((candidate) => candidate.goal_id === forcedGoalId);

  if (forcedScore === undefined) {
    return focus;
  }

  return {
    ...focus,
    selected_goal: forcedScore.goal,
    selected_score: forcedScore,
  };
}

export class TurnSelfContextBuilder {
  constructor(private readonly options: TurnSelfContextOptions) {}

  async buildSelfSnapshot(_audienceEntityId: EntityId | null): Promise<SelfSnapshot> {
    this.options.goalsRepository.reconcileBlocks?.();
    const rawGoals = listActiveGoalRecordsForCognition(this.options.goalsRepository);
    const goalPresentations = rawGoals.flatMap((goal) =>
      this.options.goalsRepository.presentation === undefined
        ? []
        : [this.options.goalsRepository.presentation.snapshot(goal)],
    );
    const goals =
      this.options.sourceStreamAudienceDisclosureResolver?.resolve({ goals: rawGoals }).goals ??
      rawGoals;
    // Values and traits must remain global, uncapped draws.
    const values = this.options.valuesRepository.list();
    const traits = this.options.traitsRepository.list();
    const currentPeriod = this.options.autobiographicalRepository?.currentPeriod() ?? null;
    const recentGrowthMarkers = this.options.growthMarkersRepository?.list({ limit: 3 }) ?? [];

    return {
      goalPresentations,
      values,
      goals,
      traits,
      currentPeriod,
      recentGrowthMarkers,
    };
  }

  async listActiveGoalsForCognition(_audienceEntityId: EntityId | null): Promise<GoalRecord[]> {
    this.options.goalsRepository.reconcileBlocks?.();
    const goals = listActiveGoalRecordsForCognition(this.options.goalsRepository);
    return this.options.sourceStreamAudienceDisclosureResolver?.resolve({ goals }).goals ?? goals;
  }

  async build(input: TurnSelfContextInput): Promise<TurnSelfContext> {
    const baseSelfSnapshot = await this.buildSelfSnapshot(input.audienceEntityId);
    const disclosureLabelsByGoalId = executiveFocusGoalDisclosureLabelsFromTrigger(
      input.autonomyTrigger,
    );
    const selfSnapshot: SelfSnapshot = {
      ...baseSelfSnapshot,
      goals: annotateGoalsWithDisclosure(baseSelfSnapshot.goals, disclosureLabelsByGoalId),
    };
    const executiveContextText = [
      input.cognitionInput,
      ...input.perception.entities,
      input.autonomyTrigger === null || input.autonomyTrigger === undefined
        ? ""
        : JSON.stringify(input.autonomyTrigger.payload),
    ]
      .join(" ")
      .trim();
    const activeScoringValues = selectActiveScoringValues(selfSnapshot.values);
    let selfScoringFeatures: SelfScoringFeatureSet = {
      goalVectors: [],
      valueVectors: [],
    };
    let contextFitByGoalId: Awaited<ReturnType<typeof computeExecutiveContextFits>> = new Map();

    try {
      selfScoringFeatures = await buildSelfScoringFeatureSet({
        embeddingClient: this.options.embeddingClient,
        maxInputBytes: this.options.embeddingClient.maxInputBytes,
        tracer: this.options.tracer,
        turnId: input.turnId,
        goals: selfSnapshot.goals,
        activeValues: activeScoringValues,
      });
    } catch (error) {
      if (this.options.tracer.enabled) {
        this.options.tracer.emit("retrieval.degraded", {
          turnId: input.turnId,
          ...(input.sessionId !== undefined ? { session_id: input.sessionId } : {}),
          subsystem: "scoring_features",
          reason: error instanceof Error ? error.message : String(error),
        });
      }
    }

    try {
      contextFitByGoalId = await computeExecutiveContextFits({
        embeddingClient: this.options.embeddingClient,
        goalVectors: selfScoringFeatures.goalVectors,
        contextText: executiveContextText,
      });
    } catch (error) {
      if (this.options.tracer.enabled) {
        this.options.tracer.emit("retrieval.degraded", {
          turnId: input.turnId,
          ...(input.sessionId !== undefined ? { session_id: input.sessionId } : {}),
          subsystem: "executive_context_fit",
          reason: error instanceof Error ? error.message : String(error),
        });
      }
    }

    const executiveFocus = applyForcedExecutiveFocus(
      selectExecutiveFocus({
        goals: selfSnapshot.goals,
        cognitionInput: input.cognitionInput,
        perceptionEntities: input.perception.entities,
        autonomyPayload: input.autonomyTrigger?.payload ?? null,
        nowMs: this.options.clock.now(),
        threshold: this.options.goalFocusThreshold,
        deadlineLookaheadMs: this.options.goalFollowupLookaheadMs,
        staleMs: this.options.goalFollowupStaleMs,
        scoreContext: "turn_selection",
        contextFitByGoalId,
      }),
      getForcedExecutiveFocusGoalId(input.autonomyTrigger),
    );
    const retrievalScoringFeatures = toRetrievalScoringFeatures({
      selfFeatures: selfScoringFeatures,
      primaryGoalId: executiveFocus.selected_goal?.id ?? null,
    });
    const selectedGoalId = executiveFocus.selected_goal?.id ?? null;
    const eligibleGoalIds = new Set(selfSnapshot.goals.map((goal) => goal.id));
    // The planner expands every goal the wake names, so their steps are read with the candidates'.
    const wakeGoalIds =
      input.autonomyTrigger === null || input.autonomyTrigger === undefined
        ? []
        : autonomyTriggerGoalIds(input.autonomyTrigger.payload);
    const expandedCandidateGoalIds = [
      ...new Set([
        ...expandedExecutiveCandidateGoalIds({
          candidates: executiveFocus.candidates,
          eligibleGoalIds,
          limit: PLANNER_GOAL_EXPANSION_LIMIT,
          selectedGoalId,
        }),
        ...wakeGoalIds.filter((goalId) => eligibleGoalIds.has(goalId)),
      ]),
    ];
    const topOpenByGoalId = new Map(
      this.options.executiveStepsRepository
        .topOpenForGoals(expandedCandidateGoalIds)
        .map((result) => [result.goal_id, result]),
    );
    const annotateStep = (goalId: GoalId) => {
      const step = topOpenByGoalId.get(goalId)?.step ?? null;
      const disclosureLabel = disclosureLabelsByGoalId.get(goalId);

      return step === null || disclosureLabel === undefined
        ? step
        : {
            ...step,
            ...memoryDisclosurePayloadFields(disclosureLabel),
          };
    };
    const candidateTopOpenSteps = expandedCandidateGoalIds.flatMap((goalId) => {
      const step = annotateStep(goalId);
      return step === null ? [] : [step];
    });
    const omittedCandidateOpenStepCount = expandedCandidateGoalIds.reduce(
      (count, goalId) =>
        count + Math.max(0, (topOpenByGoalId.get(goalId)?.open_step_count ?? 0) - 1),
      0,
    );
    const executiveFocusWithStep: ExecutiveFocus = {
      ...executiveFocus,
      next_step: selectedGoalId === null ? null : annotateStep(selectedGoalId),
      candidate_steps: {
        top_open_steps: candidateTopOpenSteps,
        omitted_open_step_count: omittedCandidateOpenStepCount,
      },
    };

    return {
      selfSnapshot,
      activeScoringValues,
      selfScoringFeatures,
      retrievalScoringFeatures,
      executiveFocus: executiveFocusWithStep,
    };
  }
}
