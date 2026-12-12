import { similarityThresholds, type SimilarityConfigSource } from "../../config/similarity.js";
import type { LLMClient } from "../../llm/index.js";
import {
  effectiveCommitmentCriticalDomain,
  type CommitmentRecord,
} from "../../memory/commitments/index.js";
import type { RecentRegenerationCommitment, WorkingMemory } from "../../memory/working/index.js";
import type { RetrievedEpisode } from "../../retrieval/index.js";
import type { EmbeddingClient } from "../../embeddings/index.js";
import type { SessionAudienceRole, SessionSourceType } from "../../sessions/index.js";
import type { Clock } from "../../util/clock.js";
import type { EntityId, SessionId } from "../../util/ids.js";
import type { AutonomyTriggerContext } from "../autonomy-trigger.js";
import type { CommitmentGuardResult, CommitmentGuardRunner } from "../commitments/guard-runner.js";
import type { DeliberationResult } from "../deliberation/deliberator.js";
import type { ClosureLoopDialogueAct } from "../generation/closure-loop.js";
import type { PendingTurnEmission, UndeliveredDraft } from "../generation/types.js";
import type { TurnPostGenerationGuardRunner } from "../generation/turn-post-generation-guard.js";
import { traceTurnPhase } from "../lifecycle/turn-phase/phase-trace.js";
import { toTraceJsonValue, type TurnTracer } from "../../tracing/tracer.js";
import type { PerceptionResult, TurnOrigin } from "../types.js";
import {
  LLMPendingActionJudge,
  performAction,
  type ActionResult,
  type PendingActionRejection,
} from "./index.js";

export type TurnActionCoordinatorOptions = {
  similarityConfig?: SimilarityConfigSource;
  commitmentGuardRunner: Pick<CommitmentGuardRunner, "run">;
  postGenerationGuardRunner: Pick<TurnPostGenerationGuardRunner, "run">;
  embeddingClient: EmbeddingClient;
  pendingActionJudgeModel: string;
  clock: Clock;
  tracer: TurnTracer;
};

export type RunTurnActionInput = {
  llmClient: LLMClient;
  turnId: string;
  sessionId: SessionId;
  sessionSourceType: SessionSourceType | null;
  sessionAudienceRole: SessionAudienceRole;
  deliberation: DeliberationResult;
  workingMemory: WorkingMemory;
  userMessage: string;
  cognitionInput: string;
  origin?: TurnOrigin;
  autonomyTrigger?: AutonomyTriggerContext | null;
  applicableCommitments: readonly CommitmentRecord[];
  perceptionEntities: PerceptionResult["entities"];
  persistedUserEntry?: Parameters<TurnPostGenerationGuardRunner["run"]>[0]["persistedUserEntry"];
  persistedUserEntries?: Parameters<
    TurnPostGenerationGuardRunner["run"]
  >[0]["persistedUserEntries"];
  retrievedEpisodes: readonly RetrievedEpisode[];
  currentUserClosureKind?: ClosureLoopDialogueAct | null;
  audienceEntityId: EntityId | null;
  knownInternalIdentifiers?: readonly string[];
};

export type TurnActionCoordinatorResult = {
  actionResult: ActionResult;
  actionEmission: PendingTurnEmission;
  deliberation: DeliberationResult;
  regenerationBreadcrumb?: TurnRegenerationBreadcrumb;
};

export type TurnRegenerationBreadcrumb = {
  kind: "commitment_guard_regeneration";
  turnId: string;
  commitments: readonly RecentRegenerationCommitment[];
};

// The regeneration request names the violated commitment ids; the records are
// already in hand as `applicableCommitments`. Resolve them here, at the only
// point where both are in the same scope -- the guard's second pass overwrites
// the check result, and the ids are gone from the turn after that.
function regenerationCommitmentDescriptors(
  commitmentIds: readonly string[],
  commitments: readonly CommitmentRecord[],
): RecentRegenerationCommitment[] {
  const byId = new Map<string, CommitmentRecord>(
    commitments.map((commitment) => [commitment.id, commitment]),
  );
  const seen = new Set<string>();
  const descriptors: RecentRegenerationCommitment[] = [];
  for (const id of commitmentIds) {
    if (seen.has(id)) continue;
    seen.add(id);
    const commitment = byId.get(id);
    if (commitment === undefined) {
      descriptors.push({ id });
      continue;
    }
    const criticalDomain = effectiveCommitmentCriticalDomain(commitment);
    descriptors.push({
      id,
      kind: commitment.kind,
      ...(criticalDomain === null ? {} : { critical_domain: criticalDomain }),
      directive_family: commitment.directive_family,
    });
  }
  return descriptors;
}

function withMessageMetadata<T extends PendingTurnEmission>(
  emission: T,
  source: Extract<PendingTurnEmission, { kind: "message" }>,
): T {
  if (emission.kind !== "message") {
    return emission;
  }

  return {
    ...emission,
    ...(source.reply_target === undefined ? {} : { reply_target: source.reply_target }),
    ...(source.persistence_class === undefined
      ? {}
      : { persistence_class: source.persistence_class }),
    ...(source.discourse_control === undefined
      ? {}
      : { discourse_control: source.discourse_control }),
  } as T;
}

// A guard that suppresses a message withholds text that was ready to send. Keep that text on
// the suppression, as the finalizer's invalid-tool path does, so the stored marker can show
// the entity what it tried to say. The text is the one handed to the guard that suppressed:
// after a regeneration that is the redraft, not the first attempt, and after a commitment
// rewrite it is the rewrite. A suppression that already carries a draft keeps its own.
function withGuardBlockedDraft<T extends PendingTurnEmission>(emission: T, guardedText: string): T {
  if (
    emission.kind !== "suppressed" ||
    emission.undelivered_draft !== undefined ||
    guardedText.length === 0
  ) {
    return emission;
  }

  return {
    ...emission,
    undelivered_draft: { text: guardedText } satisfies UndeliveredDraft,
  };
}

function pendingEmissionFromDeliberation(deliberation: DeliberationResult): PendingTurnEmission {
  return deliberation.emissionRecommendation === "no_output"
    ? {
        kind: "suppressed",
        reason: "s2_planner_no_output",
      }
    : (deliberation.emission ?? {
        kind: "message",
        content: deliberation.response,
      });
}

function suppressUnsupportedRegeneration(result: CommitmentGuardResult): CommitmentGuardResult {
  return {
    ...result,
    emission: {
      kind: "suppressed",
      reason: "commitment_violation",
    },
  };
}

type RegenerationRequest = Extract<
  CommitmentGuardResult["emission"],
  { kind: "requires_regeneration" }
>["regeneration"];

function commitmentKindsForRegeneration(
  commitments: readonly CommitmentRecord[],
  commitmentIds: readonly string[],
): CommitmentRecord["kind"][] {
  const requestedIds = new Set(commitmentIds);

  return [
    ...new Set(
      commitments
        .filter((commitment) => requestedIds.has(commitment.id))
        .map((commitment) => commitment.kind),
    ),
  ];
}

function emitRegenerationFailedTrace(input: {
  tracer: TurnTracer;
  turnId: string;
  sessionId: SessionId;
  reason: "regeneration_not_supported" | "regenerated_non_message_emission";
  regeneration: RegenerationRequest;
  commitments: readonly CommitmentRecord[];
  regeneratedEmissionKind?: PendingTurnEmission["kind"];
  regeneratedEmissionReason?: string;
}): void {
  if (!input.tracer.enabled) {
    return;
  }

  input.tracer.emit("commitment_guard.regeneration_failed", {
    turnId: input.turnId,
    session_id: input.sessionId,
    mode: "enforce",
    verdict: "suppressed",
    reason: input.reason,
    violationCount: input.regeneration.violationCount,
    commitmentIds: input.regeneration.commitmentIds,
    commitmentKinds: commitmentKindsForRegeneration(
      input.commitments,
      input.regeneration.commitmentIds,
    ),
    ...(input.regeneratedEmissionKind === undefined
      ? {}
      : { regeneratedEmissionKind: input.regeneratedEmissionKind }),
    ...(input.regeneratedEmissionReason === undefined
      ? {}
      : { regeneratedEmissionReason: input.regeneratedEmissionReason }),
  });
}

function commitmentEmissionForAction(
  result: CommitmentGuardResult,
):
  | Extract<PendingTurnEmission, { kind: "message" }>
  | Extract<PendingTurnEmission, { kind: "suppressed" }> {
  return result.emission.kind === "requires_regeneration"
    ? {
        kind: "suppressed",
        reason: "commitment_violation",
      }
    : result.emission;
}

export class TurnActionCoordinator {
  constructor(private readonly options: TurnActionCoordinatorOptions) {}

  async run(input: RunTurnActionInput): Promise<TurnActionCoordinatorResult> {
    const deliberationEmission = pendingEmissionFromDeliberation(input.deliberation);
    const pendingActionJudge = new LLMPendingActionJudge({
      llmClient: input.llmClient,
      model: this.options.pendingActionJudgeModel,
    });
    const onPendingActionRejected = (event: PendingActionRejection) => {
      if (!this.options.tracer.enabled) {
        return;
      }

      this.options.tracer.emit("working_memory.degraded", {
        turnId: input.turnId,
        session_id: input.sessionId,
        subsystem: "pending_actions",
        reason: event.reason,
        confidence: event.confidence,
        degraded: event.degraded,
        ...(this.options.tracer.includePayloads
          ? {
              record: toTraceJsonValue(event.record),
            }
          : {}),
      });
    };
    const guarded: {
      deliberation: DeliberationResult;
      actionResult: ActionResult;
      regenerationBreadcrumb?: TurnRegenerationBreadcrumb;
    } =
      deliberationEmission.kind !== "message"
        ? {
            deliberation: input.deliberation,
            actionResult: await performAction({
              response: "",
              emission: deliberationEmission,
              toolCalls: input.deliberation.tool_calls,
              intents: [],
              workingMemory: input.workingMemory,
            }),
          }
        : await this.performGuardedAction({
            ...input,
            deliberationEmission,
            pendingActionJudge,
            onPendingActionRejected,
          });
    const actionResult = guarded.actionResult;
    const actionEmission: PendingTurnEmission = actionResult.emission ?? {
      kind: "message",
      content: actionResult.response,
    };

    return {
      actionResult,
      actionEmission,
      deliberation: guarded.deliberation,
      ...(guarded.regenerationBreadcrumb === undefined
        ? {}
        : { regenerationBreadcrumb: guarded.regenerationBreadcrumb }),
    };
  }

  private async performGuardedAction(
    input: RunTurnActionInput & {
      deliberationEmission: Extract<PendingTurnEmission, { kind: "message" }>;
      pendingActionJudge: LLMPendingActionJudge;
      onPendingActionRejected: (event: PendingActionRejection) => void;
    },
  ): Promise<{
    actionResult: ActionResult;
    deliberation: DeliberationResult;
    regenerationBreadcrumb?: TurnRegenerationBreadcrumb;
  }> {
    const guarded = await traceTurnPhase({
      tracer: this.options.tracer,
      clock: this.options.clock,
      turnId: input.turnId,
      sessionId: input.sessionId,
      phase: "guards",
      sub: "commitment_post_generation",
      run: async () => {
        let currentDeliberation = input.deliberation;
        let currentDeliberationEmission: Extract<PendingTurnEmission, { kind: "message" }> =
          input.deliberationEmission;
        let finalAnswerRegenerated = false;
        let regeneratedForCommitments: readonly RecentRegenerationCommitment[] = [];
        let commitmentCheck = await this.options.commitmentGuardRunner.run({
          llmClient: input.llmClient,
          turnId: input.turnId,
          sessionId: input.sessionId,
          response: currentDeliberation.response,
          userMessage: input.userMessage,
          cognitionInput: input.cognitionInput,
          origin: input.origin,
          autonomyTrigger: input.autonomyTrigger,
          commitments: input.applicableCommitments,
          relevantEntities: input.perceptionEntities,
        });

        if (commitmentCheck.emission.kind === "requires_regeneration") {
          if (currentDeliberation.regenerateFinalResponse === undefined) {
            emitRegenerationFailedTrace({
              tracer: this.options.tracer,
              turnId: input.turnId,
              sessionId: input.sessionId,
              reason: "regeneration_not_supported",
              regeneration: commitmentCheck.emission.regeneration,
              commitments: input.applicableCommitments,
            });
            commitmentCheck = suppressUnsupportedRegeneration(commitmentCheck);
          } else {
            regeneratedForCommitments = regenerationCommitmentDescriptors(
              commitmentCheck.emission.regeneration.commitmentIds,
              input.applicableCommitments,
            );
            currentDeliberation = await currentDeliberation.regenerateFinalResponse({
              additionalPromptSections: [
                {
                  blockId: "borg_commitment_regeneration_instruction",
                  text: commitmentCheck.emission.regeneration.promptSection,
                },
              ],
            });
            const regeneratedEmission = pendingEmissionFromDeliberation(currentDeliberation);

            if (regeneratedEmission.kind !== "message") {
              emitRegenerationFailedTrace({
                tracer: this.options.tracer,
                turnId: input.turnId,
                sessionId: input.sessionId,
                reason: "regenerated_non_message_emission",
                regeneration: commitmentCheck.emission.regeneration,
                commitments: input.applicableCommitments,
                regeneratedEmissionKind: regeneratedEmission.kind,
                ...("reason" in regeneratedEmission
                  ? { regeneratedEmissionReason: regeneratedEmission.reason }
                  : {}),
              });

              return {
                deliberation: currentDeliberation,
                guardedEmission: regeneratedEmission,
                performActionInsideGuard: true,
              };
            }

            currentDeliberationEmission = regeneratedEmission;
            finalAnswerRegenerated = true;
            commitmentCheck = await this.options.commitmentGuardRunner.run({
              llmClient: input.llmClient,
              turnId: input.turnId,
              sessionId: input.sessionId,
              response: currentDeliberation.response,
              userMessage: input.userMessage,
              cognitionInput: input.cognitionInput,
              origin: input.origin,
              autonomyTrigger: input.autonomyTrigger,
              commitments: input.applicableCommitments,
              relevantEntities: input.perceptionEntities,
              regenerationAttempted: true,
            });
          }
        }

        if (commitmentCheck.emission.kind === "requires_regeneration") {
          commitmentCheck = suppressUnsupportedRegeneration(commitmentCheck);
        }

        const rawCommitmentEmission = commitmentEmissionForAction(commitmentCheck);
        const commitmentEmission =
          rawCommitmentEmission.kind === "message"
            ? withMessageMetadata(rawCommitmentEmission, currentDeliberationEmission)
            : withGuardBlockedDraft(rawCommitmentEmission, currentDeliberation.response);
        const guardedEmission =
          commitmentEmission.kind === "suppressed"
            ? commitmentEmission
            : withMessageMetadata(
                withGuardBlockedDraft(
                  await this.options.postGenerationGuardRunner.run({
                    llmClient: input.llmClient,
                    turnId: input.turnId,
                    response: commitmentEmission.content,
                    sessionId: input.sessionId,
                    sessionSourceType: input.sessionSourceType,
                    sessionAudienceRole: input.sessionAudienceRole,
                    persistedUserEntry: input.persistedUserEntry,
                    retrievedEpisodes: input.retrievedEpisodes,
                    activeCommitments: input.applicableCommitments,
                    closureLoop: input.workingMemory.discourse_state?.closure_loop ?? null,
                    closurePressureHistory:
                      input.workingMemory.discourse_state?.closure_pressure_history ?? [],
                    recentSuppressions:
                      input.workingMemory.discourse_state?.recent_suppressions ?? [],
                    currentUserClosureKind: input.currentUserClosureKind,
                    currentTurn: input.workingMemory.turn_counter,
                    audienceEntityId: input.audienceEntityId,
                    knownInternalIdentifiers: input.knownInternalIdentifiers,
                    persistedUserEntries: input.persistedUserEntries,
                  }),
                  commitmentEmission.content,
                ),
                commitmentEmission,
              );

        return {
          deliberation: currentDeliberation,
          guardedEmission,
          performActionInsideGuard: false,
          ...(finalAnswerRegenerated && guardedEmission.kind === "message"
            ? {
                regenerationBreadcrumb: {
                  kind: "commitment_guard_regeneration" as const,
                  turnId: input.turnId,
                  commitments: regeneratedForCommitments,
                },
              }
            : {}),
        };
      },
      completedSub: (result) => `emission=${result.guardedEmission.kind}`,
    });
    const regenerationBreadcrumb =
      "regenerationBreadcrumb" in guarded ? guarded.regenerationBreadcrumb : undefined;

    if (guarded.performActionInsideGuard) {
      return {
        deliberation: guarded.deliberation,
        actionResult: await performAction({
          response: "",
          emission: guarded.guardedEmission,
          toolCalls: guarded.deliberation.tool_calls,
          intents: guarded.deliberation.intents,
          workingMemory: input.workingMemory,
        }),
        ...(regenerationBreadcrumb === undefined ? {} : { regenerationBreadcrumb }),
      };
    }

    return {
      deliberation: guarded.deliberation,
      actionResult: await performAction({
        response: guarded.guardedEmission.kind === "message" ? guarded.guardedEmission.content : "",
        emission: guarded.guardedEmission,
        toolCalls: guarded.deliberation.tool_calls,
        intents: guarded.deliberation.intents,
        workingMemory: input.workingMemory,
        pendingActionJudge: input.pendingActionJudge,
        pendingActionEmbeddingClient: this.options.embeddingClient,
        pendingActionSimilarityThreshold: similarityThresholds(
          this.options.similarityConfig ?? { embedding: this.options.embeddingClient.profile },
        ).pendingActionMerge,
        pendingActionTimestamp: this.options.clock.now(),
        onPendingActionRejected: input.onPendingActionRejected,
      }),
      ...(regenerationBreadcrumb === undefined ? {} : { regenerationBreadcrumb }),
    };
  }
}
