import { z } from "zod";
import { SemanticMutationJournal } from "../../memory/semantic/mutation-journal.js";

import { episodeIdSchema, type Episode } from "../../memory/episodic/index.js";
import { buildParticipantRosterFromRepositories } from "../../cognition/perception/index.js";
import { resolveEpisodeSourceParticipants } from "../../cognition/participants.js";
import {
  SemanticExtractor,
  createUserStreamEntryRelationshipEvidenceTrustValidator,
  semanticEdgeIdSchema,
  semanticEdgeSchema,
  semanticNodeIdSchema,
  semanticNodeSchema,
  type SemanticEdge,
  type SemanticNode,
} from "../../memory/semantic/index.js";
import { type ReviewQueueInsertInput } from "../../memory/review-queue/index.js";
import { StreamReader } from "../../stream/index.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { BudgetExceededError, StorageError } from "../../util/errors.js";

import type { AuditLog, ReverserRegistry } from "../audit-log.js";
import { getBudgetErrorTokens, withBudget } from "../budget.js";
import { extractedEpisodeIds } from "../extracted-episodes.js";
import {
  withEpisodeEvidenceContext,
  type EpisodeWithEvidenceContext,
} from "../../memory/common/episode-evidence.js";
import { offlineProcessError } from "../process-errors.js";
import type {
  OfflineChange,
  OfflineContext,
  OfflineProcess,
  OfflineProcessError,
  OfflineResult,
} from "../types.js";

const semanticExtractorPlanSchema = z.object({
  process: z.literal("semantic-extractor"),
  episode_ids: z.array(episodeIdSchema),
  budget: z.number().int().positive(),
  errors: z
    .array(
      z.object({
        process: z.literal("semantic-extractor"),
        message: z.string(),
        code: z.string().optional(),
      }),
    )
    .default([]),
  tokens_used: z.number().int().nonnegative(),
  budget_exhausted: z.boolean().default(false),
  pending_episode_count: z.number().int().nonnegative().default(0),
  run_capped: z.boolean().default(false),
});

export const semanticExtractorProcessPlanSchema = semanticExtractorPlanSchema;
export type SemanticExtractorProcessPlan = z.infer<typeof semanticExtractorPlanSchema>;

const serializableSemanticNodeSchema = semanticNodeSchema.extend({
  embedding: z.array(z.number().finite()),
});

const semanticExtractorReversalSchema = z.object({
  created_node_ids: z.array(semanticNodeIdSchema),
  updated_nodes: z.array(serializableSemanticNodeSchema),
  created_edge_ids: z.array(semanticEdgeIdSchema),
  updated_edges: z.array(semanticEdgeSchema).default([]),
});

type SemanticExtractorReversal = z.infer<typeof semanticExtractorReversalSchema>;

export type SemanticExtractorProcessOptions = {
  semanticNodeRepository: OfflineContext["semanticNodeRepository"];
  semanticEdgeRepository: OfflineContext["semanticEdgeRepository"];
  registry: ReverserRegistry;
  clock?: Clock;
};

function serializeSemanticNode(node: SemanticNode): z.infer<typeof serializableSemanticNodeSchema> {
  return serializableSemanticNodeSchema.parse({
    ...node,
    embedding: Array.from(node.embedding),
  });
}

function deserializeSemanticNode(
  node: z.infer<typeof serializableSemanticNodeSchema>,
): SemanticNode {
  return semanticNodeSchema.parse({
    ...node,
    embedding: Float32Array.from(node.embedding),
  });
}

function semanticNodeSnapshot(node: SemanticNode): string {
  return JSON.stringify(serializeSemanticNode(node));
}

function buildChange(input: {
  episodeIds: readonly Episode["id"][];
  insertedNodes: number;
  updatedNodes: number;
  skippedNodes: number;
  insertedEdges: number;
  updatedEdges: number;
  skippedEdges: number;
}): OfflineChange {
  return {
    process: "semantic-extractor",
    action: "extract",
    targets: {
      episode_ids: input.episodeIds,
    },
    preview: {
      inserted_nodes: input.insertedNodes,
      updated_nodes: input.updatedNodes,
      skipped_nodes: input.skippedNodes,
      inserted_edges: input.insertedEdges,
      updated_edges: input.updatedEdges,
      skipped_edges: input.skippedEdges,
    },
  };
}

function semanticEdgeSnapshot(edge: SemanticEdge): string {
  return JSON.stringify(semanticEdgeSchema.parse(edge));
}

async function snapshotSemanticNodes(
  ctx: OfflineContext,
  journal: SemanticMutationJournal,
): Promise<Map<SemanticNode["id"], SemanticNode>> {
  const nodes = await ctx.semanticNodeRepository.getMany([...journal.nodes.keys()], {
    includeArchived: true,
  });

  return new Map(
    nodes.filter((node): node is SemanticNode => node !== null).map((node) => [node.id, node]),
  );
}

function snapshotSemanticEdges(
  ctx: OfflineContext,
  journal: SemanticMutationJournal,
): Map<SemanticEdge["id"], SemanticEdge> {
  const edges = [...journal.edges.keys()].map((id) => ctx.semanticEdgeRepository.getEdge(id));

  return new Map(
    edges.filter((edge): edge is SemanticEdge => edge !== null).map((edge) => [edge.id, edge]),
  );
}

async function restoreSemanticSnapshot(input: {
  ctx: OfflineContext;
  journal: SemanticMutationJournal;
}): Promise<void> {
  for (const [edgeId, before] of input.journal.edges) {
    if (before === null) input.ctx.semanticEdgeRepository.delete(edgeId);
  }
  for (const [nodeId, before] of input.journal.nodes) {
    if (before === null) await input.ctx.semanticNodeRepository.delete(nodeId);
    else await input.ctx.semanticNodeRepository.restore(before);
  }
  for (const before of input.journal.edges.values()) {
    if (before !== null) input.ctx.semanticEdgeRepository.restoreEdge(before);
  }
}

function emitSemanticInsertSkipped(
  ctx: OfflineContext,
  input: { kind: "episode"; reason: "episode_archived_post_plan" },
): void {
  if (ctx.tracer?.enabled !== true) {
    return;
  }

  ctx.tracer.emit("semantic_insert.skipped", {
    turnId: ctx.runId,
    kind: input.kind,
    reason: input.reason,
  });
}

const ESTIMATED_INPUT_TOKENS_PER_NARRATIVE_CHAR = 1 / 4;
const ESTIMATED_INPUT_TOKENS_PER_EPISODE_OVERHEAD = 256;

export function repairRemergeVersionIds(auditLog: AuditLog): Set<Episode["id"]> {
  const ids = new Set<Episode["id"]>();

  for (const {
    versionEpisodeId,
    previousCurrentVersionEpisodeId,
    newRawEpisodeIds,
  } of auditLog.listTargets({
    process: "consolidator",
    action: "consolidate",
    reverted: false,
  })) {
    if (
      !Array.isArray(newRawEpisodeIds) ||
      newRawEpisodeIds.length !== 0 ||
      !episodeIdSchema.safeParse(previousCurrentVersionEpisodeId).success
    ) {
      continue;
    }

    const version = episodeIdSchema.safeParse(versionEpisodeId);
    if (version.success) ids.add(version.data);
  }

  return ids;
}

function compareEpisodesOldestFirst(left: Episode, right: Episode): number {
  return (
    left.created_at - right.created_at ||
    left.updated_at - right.updated_at ||
    left.id.localeCompare(right.id)
  );
}

function estimateEpisodeInputTokens(episode: EpisodeWithEvidenceContext): number {
  const narrativeCharLength = Array.from(episode.narrative).length;
  const envelopeCharLength =
    episode.evidence_context === undefined ? 0 : JSON.stringify(episode.evidence_context).length;

  return (
    Math.ceil(
      (narrativeCharLength + envelopeCharLength) * ESTIMATED_INPUT_TOKENS_PER_NARRATIVE_CHAR,
    ) + ESTIMATED_INPUT_TOKENS_PER_EPISODE_OVERHEAD
  );
}

type EpisodeExtractionSelection = {
  episodes: Episode[];
  pendingEpisodeCount: number;
  runCapped: boolean;
};

async function selectEpisodesForExtraction(
  ctx: OfflineContext,
): Promise<EpisodeExtractionSelection> {
  const maxEpisodesPerRun = ctx.config.offline.semanticExtractor.maxEpisodesPerRun;
  const maxInputTokensPerRun = ctx.config.offline.semanticExtractor.maxInputTokensPerRun;
  const processed = await extractedEpisodeIds(ctx);
  const repairVersions = repairRemergeVersionIds(ctx.auditLog);
  const episodes = (
    await withEpisodeEvidenceContext(ctx, await ctx.episodicRepository.listEffectivelyVisible())
  ).sort(compareEpisodesOldestFirst);
  const selected: Episode[] = [];
  let selectedInputTokens = 0;
  let eligibleCount = 0;
  let selectionClosed = false;

  for (const episode of episodes) {
    if (processed.has(episode.id) || repairVersions.has(episode.id)) {
      continue;
    }

    eligibleCount += 1;

    if (selectionClosed) {
      continue;
    }

    const estimatedInputTokens = estimateEpisodeInputTokens(episode);
    const wouldExceedTokenCap =
      selected.length > 0 && selectedInputTokens + estimatedInputTokens > maxInputTokensPerRun;

    if (selected.length >= maxEpisodesPerRun || wouldExceedTokenCap) {
      selectionClosed = true;
      continue;
    }

    selected.push(episode);
    selectedInputTokens += estimatedInputTokens;

    if (selected.length >= maxEpisodesPerRun) {
      selectionClosed = true;
    }
  }

  return {
    episodes: selected,
    pendingEpisodeCount: Math.max(0, eligibleCount - selected.length),
    runCapped: eligibleCount > selected.length,
  };
}

function resultCandidateStats(input: {
  insertedNodes: number;
  updatedNodes: number;
  skippedNodes: number;
  insertedEdges: number;
  updatedEdges: number;
  skippedEdges: number;
}): NonNullable<OfflineResult["candidate_stats"]> {
  const accepted =
    input.insertedNodes + input.updatedNodes + input.insertedEdges + input.updatedEdges;
  const rejected = input.skippedNodes + input.skippedEdges;

  return {
    proposed: accepted + rejected,
    accepted,
    rejected,
  };
}

/*
 * SemanticExtractor is a deliberate direct-write maintenance process. Unlike
 * the reflector, which proposes speculative cross-cluster insight and gates it
 * through review, this process mines grounded concept structure from already
 * accepted episodes. The extracted graph writes are therefore accepted by
 * definition, matching borg.semantic.extract() facade behavior. If semantic
 * extraction should become review-routed later, make that an explicit config
 * option rather than blending the reflector review path into this process.
 */
export class SemanticExtractorProcess implements OfflineProcess<SemanticExtractorProcessPlan> {
  readonly name = "semantic-extractor" as const;
  private readonly clock: Clock;

  constructor(private readonly options: SemanticExtractorProcessOptions) {
    this.clock = options.clock ?? new SystemClock();
    this.options.registry.register(this.name, "extract", async ({ reversal }) => {
      const parsed = semanticExtractorReversalSchema.parse(reversal);

      for (const edgeId of parsed.created_edge_ids) {
        const edge = this.options.semanticEdgeRepository.getEdge(edgeId);
        this.options.semanticEdgeRepository.invalidateEdge(edgeId, {
          at: Math.max(this.clock.now(), edge?.valid_from ?? this.clock.now()),
          by_process: "maintenance",
          reason: "semantic_extractor_audit_reversal",
        });
      }

      for (const previousEdge of parsed.updated_edges) {
        this.options.semanticEdgeRepository.restoreEdge(previousEdge);
      }

      for (const nodeId of parsed.created_node_ids) {
        await this.options.semanticNodeRepository.update(nodeId, {
          archived: true,
        });
      }

      for (const previousNode of parsed.updated_nodes) {
        await this.options.semanticNodeRepository.restore(deserializeSemanticNode(previousNode));
      }
    });
  }

  async plan(
    ctx: OfflineContext,
    opts: { budget?: number } = {},
  ): Promise<SemanticExtractorProcessPlan> {
    const errors: OfflineProcessError[] = [];
    let episodeIds: Episode["id"][] = [];
    let pendingEpisodeCount = 0;
    let runCapped = false;
    const budget = opts.budget ?? ctx.config.offline.semanticExtractor.budget;

    try {
      const selection = await selectEpisodesForExtraction(ctx);
      episodeIds = selection.episodes.map((episode) => episode.id);
      pendingEpisodeCount = selection.pendingEpisodeCount;
      runCapped = selection.runCapped;
    } catch (error) {
      errors.push(offlineProcessError(this.name, error));
    }

    return semanticExtractorPlanSchema.parse({
      process: this.name,
      episode_ids: episodeIds,
      budget,
      errors,
      tokens_used: 0,
      budget_exhausted: false,
      pending_episode_count: pendingEpisodeCount,
      run_capped: runCapped,
    });
  }

  preview(plan: SemanticExtractorProcessPlan): OfflineResult {
    const parsed = semanticExtractorPlanSchema.parse(plan);

    return {
      process: this.name,
      dryRun: true,
      changes:
        parsed.episode_ids.length === 0
          ? []
          : [
              {
                process: this.name,
                action: "extract",
                targets: {
                  episode_ids: parsed.episode_ids,
                },
                preview: {
                  planned_episode_count: parsed.episode_ids.length,
                },
              },
            ],
      tokens_used: parsed.tokens_used,
      errors: parsed.errors,
      budget_exhausted: parsed.budget_exhausted,
      pending_episode_count: parsed.pending_episode_count,
      run_capped: parsed.run_capped,
      candidate_stats: {
        proposed: parsed.episode_ids.length,
        accepted: 0,
        rejected: 0,
      },
    };
  }

  async apply(ctx: OfflineContext, rawPlan: SemanticExtractorProcessPlan): Promise<OfflineResult> {
    const plan = semanticExtractorPlanSchema.parse(rawPlan);
    const errors: OfflineProcessError[] = [...plan.errors];

    if (plan.episode_ids.length === 0 || errors.length > 0) {
      return {
        process: this.name,
        dryRun: false,
        changes: [],
        tokens_used: plan.tokens_used,
        errors,
        budget_exhausted: plan.budget_exhausted,
        pending_episode_count: plan.pending_episode_count,
        run_capped: plan.run_capped,
        candidate_stats: {
          proposed: 0,
          accepted: 0,
          rejected: errors.length,
        },
      };
    }

    const plannedEpisodes = (await ctx.episodicRepository.getMany(plan.episode_ids)).filter(
      (episode): episode is Episode => episode !== null,
    );

    if (plannedEpisodes.length !== plan.episode_ids.length) {
      throw new StorageError("Semantic extractor plan references missing episodes", {
        code: "SEMANTIC_EXTRACTOR_PLAN_INVALID",
      });
    }

    const archivedPostPlanIds: Episode["id"][] = [];
    const episodes: Episode[] = [];

    for (const episode of plannedEpisodes) {
      if (ctx.episodicRepository.getStats(episode.id)?.archived === true) {
        archivedPostPlanIds.push(episode.id);
        emitSemanticInsertSkipped(ctx, {
          kind: "episode",
          reason: "episode_archived_post_plan",
        });
        continue;
      }

      episodes.push(episode);
    }

    if (episodes.length === 0) {
      return {
        process: this.name,
        dryRun: false,
        changes: [],
        tokens_used: plan.tokens_used,
        errors,
        budget_exhausted: plan.budget_exhausted,
        pending_episode_count: plan.pending_episode_count,
        run_capped: plan.run_capped,
        candidate_stats: {
          proposed: archivedPostPlanIds.length,
          accepted: 0,
          rejected: archivedPostPlanIds.length,
        },
      };
    }

    const journal = new SemanticMutationJournal();
    const deferredReviews: ReviewQueueInsertInput[] = [];
    let tokensUsed = plan.tokens_used;
    let budgetExhausted = plan.budget_exhausted;

    try {
      const budgeted = await withBudget(this.name, plan.budget, async ({ wrapClient }) => {
        const selfEntity = ctx.entityRepository.getSelf();
        const sourceParticipants = resolveEpisodeSourceParticipants({
          episodes,
          entryIndex: ctx.entryIndex,
          entityRepository: ctx.entityRepository,
        });
        const extractor = new SemanticExtractor({
          mutationRecorder: journal,
          similarityConfig: ctx.config,
          nodeRepository: ctx.semanticNodeRepository,
          edgeRepository: ctx.semanticEdgeRepository,
          embeddingClient: ctx.embeddingClient,
          episodicRepository: ctx.episodicRepository,
          identityEventRepository: ctx.identityEventRepository,
          llmClient: wrapClient(ctx.llm.extraction),
          model: ctx.config.anthropic.models.extraction,
          participantRoster: buildParticipantRosterFromRepositories({
            activeParticipants: [
              ...(selfEntity === null
                ? []
                : [
                    {
                      entityId: selfEntity.id,
                      displayName: selfEntity.canonical_name,
                      role: "participant" as const,
                    },
                  ]),
              ...sourceParticipants.filter(
                (participant) => participant.entityId !== selfEntity?.id,
              ),
            ],
            entityRepository: ctx.entityRepository,
            relationalSlotRepository: ctx.relationalSlotRepository,
          }),
          selfEntityId: selfEntity?.id ?? null,
          entityRepository: ctx.entityRepository,
          relationshipEvidenceStreamEntryTrust:
            createUserStreamEntryRelationshipEvidenceTrustValidator({
              entryIndex: ctx.entryIndex,
              createStreamReader: (sessionId) =>
                new StreamReader({
                  entityRepository: ctx.entityRepository,
                  dataDir: ctx.config.dataDir,
                  sessionId,
                }),
            }),
          reviewEnqueue: (input) => {
            deferredReviews.push({
              ...input,
              sourceProcess: input.sourceProcess ?? this.name,
              traceTurnId: input.traceTurnId ?? ctx.runId,
            });
          },
          clock: ctx.clock,
          tracer: ctx.tracer,
          traceTurnId: ctx.runId,
        });

        return extractor.extractFromEpisodes(episodes);
      });
      const extraction = budgeted.result;
      tokensUsed = budgeted.tokens_used;
      // Review hooks share this run's recorder. Finish them before taking the
      // touched-row diff so their writes and failures have the same reversal.
      if (ctx.semanticReviewService !== undefined) {
        const reviewNodes = await snapshotSemanticNodes(ctx, journal);
        for (const [nodeId, node] of reviewNodes) {
          if (journal.nodes.get(nodeId) === null)
            ctx.semanticReviewService.queueDuplicateReview(node, {
              sourceProcess: this.name,
              traceTurnId: ctx.runId,
              mutationRecorder: journal,
            });
        }
      }
      const afterNodes = await snapshotSemanticNodes(ctx, journal);
      const afterEdges = snapshotSemanticEdges(ctx, journal);
      const createdNodeIds: SemanticNode["id"][] = [];
      const updatedNodes: Array<z.infer<typeof serializableSemanticNodeSchema>> = [];
      const createdEdgeIds: SemanticEdge["id"][] = [];
      const updatedEdges: SemanticEdge[] = [];

      for (const [nodeId, node] of afterNodes) {
        const before = journal.nodes.get(nodeId);

        if (before == null) {
          createdNodeIds.push(nodeId);
          continue;
        }

        if (semanticNodeSnapshot(before) !== semanticNodeSnapshot(node)) {
          updatedNodes.push(serializeSemanticNode(before));
        }
      }

      for (const [edgeId, edge] of afterEdges) {
        const before = journal.edges.get(edgeId);

        if (before == null) {
          createdEdgeIds.push(edgeId);
          continue;
        }

        if (semanticEdgeSnapshot(before) !== semanticEdgeSnapshot(edge)) {
          updatedEdges.push(before);
        }
      }

      ctx.auditLog.record({
        run_id: ctx.runId,
        process: this.name,
        action: "extract",
        targets: {
          episode_ids: episodes.map((episode) => episode.id),
          created_node_ids: createdNodeIds,
          updated_node_count: updatedNodes.length,
          created_edge_ids: createdEdgeIds,
          updated_edge_count: updatedEdges.length,
        },
        reversal: {
          created_node_ids: createdNodeIds,
          updated_nodes: updatedNodes,
          created_edge_ids: createdEdgeIds,
          updated_edges: updatedEdges,
        } satisfies SemanticExtractorReversal,
      });

      for (const review of deferredReviews) {
        try {
          ctx.reviewQueueRepository.enqueue(review);
        } catch (error) {
          errors.push(offlineProcessError(this.name, error));
        }
      }

      const change = buildChange({
        episodeIds: episodes.map((episode) => episode.id),
        insertedNodes: extraction.insertedNodes,
        updatedNodes: extraction.updatedNodes,
        skippedNodes: extraction.skippedNodes,
        insertedEdges: extraction.insertedEdges,
        updatedEdges: extraction.updatedEdges,
        skippedEdges: extraction.skippedEdges,
      });
      const candidateStats = resultCandidateStats({
        insertedNodes: extraction.insertedNodes,
        updatedNodes: extraction.updatedNodes,
        skippedNodes: extraction.skippedNodes,
        insertedEdges: extraction.insertedEdges,
        updatedEdges: extraction.updatedEdges,
        skippedEdges: extraction.skippedEdges,
      });

      return {
        process: this.name,
        dryRun: false,
        changes: [change],
        tokens_used: tokensUsed,
        errors,
        budget_exhausted: budgetExhausted,
        pending_episode_count: plan.pending_episode_count,
        run_capped: plan.run_capped,
        candidate_stats: {
          proposed: candidateStats.proposed + archivedPostPlanIds.length,
          accepted: candidateStats.accepted,
          rejected: candidateStats.rejected + archivedPostPlanIds.length + errors.length,
        },
      };
    } catch (error) {
      await restoreSemanticSnapshot({
        ctx,
        journal,
      });
      tokensUsed = getBudgetErrorTokens(error);
      budgetExhausted = error instanceof BudgetExceededError;
      errors.push(offlineProcessError(this.name, error));

      return {
        process: this.name,
        dryRun: false,
        changes: [],
        tokens_used: tokensUsed,
        errors,
        budget_exhausted: budgetExhausted,
        pending_episode_count: plan.pending_episode_count,
        run_capped: plan.run_capped,
        candidate_stats: {
          proposed: plan.episode_ids.length,
          accepted: 0,
          rejected: errors.length,
        },
      };
    }
  }

  async run(
    ctx: OfflineContext,
    opts: { dryRun?: boolean; budget?: number; params?: Record<string, unknown> } = {},
  ): Promise<OfflineResult> {
    const plan = await this.plan(ctx, opts);
    return opts.dryRun === true ? this.preview(plan) : this.apply(ctx, plan);
  }
}
