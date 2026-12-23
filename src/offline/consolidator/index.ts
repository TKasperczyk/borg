import { similarityThresholds } from "../../config/similarity.js";
import {
  collectProtectedEpisodeTokenLines,
  consolidationEmbeddingInputSchema,
} from "../../memory/episodic/protected-lines.js";

import { z } from "zod";

import {
  callStructuredTool,
  isStructuredToolCallError,
  type LLMClient,
  type LLMToolDefinition,
  toToolInputSchema,
} from "../../llm/index.js";
import { emotionalArcSchema } from "../../memory/affective/index.js";
import {
  buildConsolidationCoverageHash,
  buildConsolidationEpisodeEmbeddingText,
  consolidationFamilyIdSchema,
  normalizeEpisodeAccess,
  preserveProtectedEpisodeTokenLines,
  episodeIdSchema,
  episodeKindSchema,
  episodeLineageSchema,
  episodeTierSchema,
  type ConsolidationFamilyRecord,
  type ConsolidationMemberInput,
  type ConsolidationMemberRecord,
  type Episode,
  type EpisodeStats,
  type EpisodeStatsPatch,
  type EpisodeTier,
} from "../../memory/episodic/index.js";
import type { EntityRecord } from "../../memory/commitments/index.js";
import { episodeAudienceEntityIdSchema, streamEntryIdSchema } from "../../memory/episodic/types.js";
import { cosineSimilarity } from "../../retrieval/embedding-similarity.js";
import {
  combineMemoryDisclosureLabels,
  memoryDisclosureLabelFromEpisodeAccess,
} from "../../retrieval/index.js";
import {
  createConsolidationFamilyId,
  createEpisodeId,
  type ConsolidationFamilyId,
  type EntityId,
  type EpisodeId,
} from "../../util/ids.js";
import { BudgetExceededError, StorageError } from "../../util/errors.js";
import {
  GENERIC_SELF_ENTITY_VOICE_ANCHOR,
  MEMORY_SOURCE_LANGUAGE_GUIDANCE,
  renderSelfReferenceNoteLines,
  SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE,
} from "../../util/self-memory-voice.js";

import type { ReverserRegistry } from "../audit-log.js";
import { getBudgetErrorTokens, withBudget } from "../budget.js";
import {
  episodeEvidencePromptRow,
  evidencePromptFields,
  EVIDENCE_GUIDANCE,
  renderEvidencePromptLines,
} from "../evidence-labels.js";
import type { EpisodeWithEvidenceContext } from "../../memory/common/episode-evidence.js";
import {
  memoryDisclosureLabelFromMetadata,
  unknownMemoryDisclosureLabel,
  type MemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import { readRecordEvidenceContexts } from "../../memory/common/record-evidence.js";
import { annotationTargetKey, type AnnotationTarget } from "../../memory/identity/annotations.js";
import { offlineProcessError } from "../process-errors.js";
import type {
  OfflineChange,
  OfflineContext,
  OfflineProcess,
  OfflineProcessError,
  OfflineProcessRunOptions,
  OfflineResult,
} from "../types.js";
import { FAIL_CLOSED_CONSOLIDATION_ACCESS, hasMixedPrivateEpisodeAudiences } from "./access.js";

// Thinking shares the output allowance with the structured result.
const CONSOLIDATOR_MAX_OUTPUT_TOKENS = 8_000;
const PLAN_INVALID = "CONSOLIDATOR_PLAN_INVALID";

const mergeResponseSchema = z.object({
  title: z.string().min(1),
  narrative: z.string().min(1),
});
const MERGE_TOOL_NAME = "EmitConsolidation";
export const MERGE_TOOL = {
  name: MERGE_TOOL_NAME,
  description: "Emit the merged episode title and narrative for a redundant cluster.",
  inputSchema: toToolInputSchema(mergeResponseSchema),
} satisfies LLMToolDefinition;

const serializableEpisodeSchema = z.object({
  id: episodeIdSchema,
  title: z.string().min(1),
  narrative: z.string().min(1),
  participants: z.array(z.string().min(1)),
  location: z.string().min(1).nullable(),
  start_time: z.number().finite(),
  end_time: z.number().finite(),
  source_stream_ids: z.array(streamEntryIdSchema).min(1),
  significance: z.number().min(0).max(1),
  tags: z.array(z.string().min(1)),
  confidence: z.number().min(0).max(1),
  lineage: episodeLineageSchema,
  emotional_arc: emotionalArcSchema.nullable(),
  audience_entity_id: episodeAudienceEntityIdSchema.nullable().optional(),
  origin_audience_entity_ids: z.array(episodeAudienceEntityIdSchema).optional(),
  shared: z.boolean().optional(),
  episode_kind: episodeKindSchema.optional(),
  consolidation_family_id: consolidationFamilyIdSchema.nullable().optional(),
  consolidation_coverage_hash: z.string().min(1).nullable().optional(),
  consolidation_embedding_input: consolidationEmbeddingInputSchema.nullable().optional(),
  embedding: z.array(z.number().finite()),
  created_at: z.number().finite(),
  updated_at: z.number().finite(),
});

const consolidatorPlanItemSchema = z
  .object({
    family_id: consolidationFamilyIdSchema,
    previous_current_version_episode_id: episodeIdSchema.nullable(),
    source_episode_ids: z.array(episodeIdSchema).min(1),
    new_raw_episode_ids: z.array(episodeIdSchema),
    coverage_hash: z.string().min(1),
    merged_episode: serializableEpisodeSchema,
    inherited_tier: episodeTierSchema,
    tokens_used: z.number().int().nonnegative().optional(),
  })
  .refine(
    (item) =>
      item.previous_current_version_episode_id !== null || item.new_raw_episode_ids.length > 0,
    "A new consolidation family must add raw episodes",
  );
const remergeFamilyIdsSchema = z.array(consolidationFamilyIdSchema).min(1);

export const consolidatorPlanSchema = z.object({
  process: z.literal("consolidator"),
  items: z.array(consolidatorPlanItemSchema),
  errors: z
    .array(
      z.object({
        process: z.literal("consolidator"),
        message: z.string(),
        code: z.string().optional(),
        target_id: consolidationFamilyIdSchema.optional(),
      }),
    )
    .default([]),
  tokens_used: z.number().int().nonnegative(),
  budget_exhausted: z.boolean().default(false),
});

export type ConsolidatorPlan = z.infer<typeof consolidatorPlanSchema>;

const consolidationReversalSchema = z.object({
  familyId: consolidationFamilyIdSchema,
  versionEpisodeId: episodeIdSchema,
  previousCurrentVersionEpisodeId: episodeIdSchema.nullable(),
  previousCoverageHash: z.string().min(1).nullable(),
  previousPolicyVersion: z.number().int().positive().nullable(),
});

const CONSOLIDATION_POLICY_VERSION = 1;
const TIER_ORDER: Record<EpisodeTier, number> = {
  T1: 1,
  T2: 2,
  T3: 3,
  T4: 4,
};

type MergeSelfEntity = Pick<EntityRecord, "id" | "canonical_name">;
type ConsolidatorConfig = OfflineContext["config"]["offline"]["consolidator"] & {
  similarityThreshold: number;
  maxClusterDiameter: number;
  highSimilarityTemporalBypassThreshold: number;
};

type RawEpisodeWithStats = {
  episode: Episode;
  stats: EpisodeStats;
};

type ActiveFamilyAnchor = {
  family: ConsolidationFamilyRecord;
  currentVersion: Episode;
  rawEpisodes: Episode[];
  rawEpisodeIdSet: ReadonlySet<EpisodeId>;
  hasMixedPrivateAudiences: boolean;
};

type ConsolidationCandidate = {
  familyId: ConsolidationFamilyId;
  previousCurrentVersionEpisodeId: EpisodeId | null;
  previousCurrentVersion: Episode | null;
  rawEpisodes: EpisodeWithEvidenceContext[];
  newRawEpisodes: EpisodeWithEvidenceContext[];
  stats: EpisodeStats[];
  coverageHash: string;
};

function compareTier(left: EpisodeTier, right: EpisodeTier): number {
  return TIER_ORDER[left] - TIER_ORDER[right];
}

function compareStableIds(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function compareEpisodesOldestFirst(left: Episode, right: Episode): number {
  return left.created_at - right.created_at || compareStableIds(left.id, right.id);
}

function compareRawRowsNewestFirst(left: RawEpisodeWithStats, right: RawEpisodeWithStats): number {
  return (
    right.episode.updated_at - left.episode.updated_at ||
    right.episode.created_at - left.episode.created_at ||
    compareStableIds(left.episode.id, right.episode.id)
  );
}

function temporalGapMs(left: Episode, right: Episode): number {
  const leftStart = Math.min(left.start_time, left.end_time);
  const leftEnd = Math.max(left.start_time, left.end_time);
  const rightStart = Math.min(right.start_time, right.end_time);
  const rightEnd = Math.max(right.start_time, right.end_time);

  if (leftStart <= rightEnd && rightStart <= leftEnd) {
    return 0;
  }

  return Math.min(Math.abs(leftStart - rightEnd), Math.abs(rightStart - leftEnd));
}

function passesTemporalSoftGuard(
  left: Episode,
  right: Episode,
  similarity: number,
  config: ConsolidatorConfig,
): boolean {
  const gapMs = temporalGapMs(left, right);

  return (
    gapMs <= config.temporalProximityMs ||
    (similarity >= config.highSimilarityTemporalBypassThreshold &&
      gapMs <= config.highSimilarityTemporalBypassMaxGapMs)
  );
}

function pairCohesion(
  left: Episode,
  right: Episode,
  config: ConsolidatorConfig,
): {
  eligible: boolean;
  similarity: number;
} {
  const similarity = cosineSimilarity(left.embedding, right.embedding);
  const diameter = Math.max(0, 1 - similarity);

  return {
    eligible:
      similarity >= config.similarityThreshold &&
      diameter <= config.maxClusterDiameter &&
      !hasMixedPrivateEpisodeAudiences([left, right]) &&
      passesTemporalSoftGuard(left, right, similarity, config),
    similarity,
  };
}

function maxTier(stats: readonly EpisodeStats[]): EpisodeTier {
  return stats.reduce<EpisodeTier>(
    (best, current) => (compareTier(current.tier, best) > 0 ? current.tier : best),
    "T1",
  );
}

function uniqueStrings(values: readonly string[]): string[] {
  return [...new Set(values.map((value) => value.trim()).filter((value) => value.length > 0))];
}

function uniqueEpisodeIds(ids: readonly EpisodeId[]): EpisodeId[] {
  return [...new Set(ids)];
}

function uniqueEpisodesById(episodes: readonly Episode[]): Episode[] {
  const byId = new Map<EpisodeId, Episode>();

  for (const episode of episodes) {
    byId.set(episode.id, episode);
  }

  return [...byId.values()].sort(compareEpisodesOldestFirst);
}

function sourceStreamIdsForEpisodes(episodes: readonly Episode[]): Episode["source_stream_ids"] {
  return uniqueStrings(
    episodes.flatMap((episode) => episode.source_stream_ids),
  ) as Episode["source_stream_ids"];
}

function coverageHashForSourceStreamIds(sourceStreamIds: readonly string[]): string {
  return buildConsolidationCoverageHash([
    ...sourceStreamIds,
    `consolidation_policy_version:${CONSOLIDATION_POLICY_VERSION}`,
  ]);
}

function coverageHashForEpisodes(episodes: readonly Episode[]): string {
  return coverageHashForSourceStreamIds(sourceStreamIdsForEpisodes(episodes));
}

function sameEpisodeIdSet(left: readonly EpisodeId[], right: readonly EpisodeId[]): boolean {
  const leftSet = new Set(left);
  const rightSet = new Set(right);

  return leftSet.size === rightSet.size && [...leftSet].every((id) => rightSet.has(id));
}

function privateRawAudience(rawLabels: readonly MemoryDisclosureLabel[]) {
  return rawLabels.find((label) => label.disclosureClass !== "public")?.originAudienceEntityIds;
}

function namesOutsideAudience(
  label: MemoryDisclosureLabel,
  audience: readonly EntityId[] | undefined,
): boolean {
  return (
    audience !== undefined &&
    [...label.originAudienceEntityIds, ...label.privateToEntityIds].some(
      (id) => !audience.includes(id),
    )
  );
}

function episodeAccessFromCombinedDisclosureLabel(
  label: MemoryDisclosureLabel,
): Pick<Episode, "audience_entity_id" | "origin_audience_entity_ids" | "shared"> {
  return normalizeEpisodeAccess({
    origin_audience_entity_ids: [...label.originAudienceEntityIds],
    shared: label.disclosureClass === "public",
  });
}

function remergeStats(previous: EpisodeStats): EpisodeStatsPatch {
  return {
    retrieval_count: previous.retrieval_count,
    use_count: previous.use_count,
    last_retrieved: previous.last_retrieved,
    win_rate: previous.win_rate,
    tier: previous.tier,
    promoted_at: previous.promoted_at,
    promoted_from: previous.promoted_from,
    last_decayed_at: previous.last_decayed_at,
    heat_multiplier: previous.heat_multiplier,
    valence_mean: previous.valence_mean,
  };
}

function invalidMergeResponse(error: unknown): unknown {
  if (isStructuredToolCallError(error, "missing_tool_call")) {
    return new StorageError(`Consolidator did not emit tool ${MERGE_TOOL_NAME}`, {
      code: "CONSOLIDATOR_INVALID",
    });
  }

  if (
    isStructuredToolCallError(error, "invalid_payload") ||
    isStructuredToolCallError(error, "llm_failed")
  ) {
    return error.cause ?? error;
  }

  return error;
}

function parseMergeResponse(input: unknown) {
  return mergeResponseSchema.parse(input);
}

function buildMergePrompt(
  candidate: Pick<ConsolidationCandidate, "previousCurrentVersion" | "rawEpisodes">,
  selfEntity: MergeSelfEntity | null,
  familyCorrections: readonly Record<string, unknown>[] = [],
  selfReferenceNote?: string,
): string {
  const selfEntityGuidance =
    selfEntity === null
      ? GENERIC_SELF_ENTITY_VOICE_ANCHOR
      : `I am ${selfEntity.canonical_name} (${selfEntity.id}); content grounded in my own agent-authored source messages is self-owned. I use first person only for my own actions, statements, and decisions; I keep every other participant named and world facts in third person.`;
  const evidenceRow = (episode: EpisodeWithEvidenceContext) =>
    episodeEvidencePromptRow(episode, {
      participants: episode.participants,
      location: episode.location,
      start_time: episode.start_time,
      end_time: episode.end_time,
      tags: episode.tags,
      source_stream_ids: episode.source_stream_ids,
    });
  const previousVersion = candidate.previousCurrentVersion;
  const isRemerge = previousVersion !== null;
  const previousContext = isRemerge
    ? [
        "Previous current consolidation context:",
        evidenceRow(previousVersion),
        "I use the previous consolidation as context only. The new version lineage and coverage remain grounded in raw leaf episodes.",
      ]
    : [];

  return renderEvidencePromptLines(
    [
      "I merge the redundant raw episodes into one grounded consolidation version for my autobiographical memory.",
      `I emit my result by calling the ${MERGE_TOOL_NAME} tool exactly once.`,
      isRemerge
        ? "I preserve the distinct facts and events from every raw episode in this family, including earlier members marked lifecycle=inactive. I combine repeated accounts of the same event and use as much space as needed for coverage."
        : "I preserve facts from all raw inputs. I keep the narrative to 2-5 sentences.",
      "Any complete raw narrative line containing an OUTCOME fp= or decision= token, or beginning with ticket=<X> action=<Y> or action=teams_card, is an opaque dedup record. I copy that complete line verbatim; I never paraphrase, extend, normalize, or omit it.",
      selfEntityGuidance,
      ...renderSelfReferenceNoteLines(selfReferenceNote),
      "I treat first-person references inside another participant's message as referring to that participant. When I retell what they said about themselves, I name that participant and preserve who did or experienced what. I preserve the subject of every source statement when merging episodes.",
      "When a raw episode gives my own private reasoning for a choice of mine, such as why I chose not to reply to a message, everything I take from that reasoning, including a plan or a decision it contains, stays marked in the merged narrative as private reasoning that was never sent or said to anyone, as the raw episode marks it. I never restate it as a plain event, a plain reason or something I said.",
      `${SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE} I apply this to the merged narrative. I keep the title topic-neutral and scannable rather than first-person narration.`,
      MEMORY_SOURCE_LANGUAGE_GUIDANCE,
      EVIDENCE_GUIDANCE,
      ...previousContext,
      ...(familyCorrections.length === 0
        ? []
        : [
            "Family corrections:",
            "I apply these corrections to the whole family, including the raw evidence. Where raw evidence repeats a claim that a correction says is wrong, I state what the correction says stands and do not repeat the corrected wording as fact. For an unaudited correction of my own (author=borg), I also state the disputed claim once when it is available, attributing it to the record or earlier correction that made it, so my correction can still be checked.",
            ...familyCorrections,
          ]),
      isRemerge ? "Raw family evidence:" : "New raw evidence:",
      ...candidate.rawEpisodes.map(evidenceRow),
    ],
    undefined,
    { requireCompleteAnnotations: familyCorrections.length > 0 },
  );
}

function buildCompleteLinkClusters(
  rows: readonly RawEpisodeWithStats[],
  config: ConsolidatorConfig,
): Array<{
  rows: RawEpisodeWithStats[];
}> {
  const sorted = [...rows].sort(compareRawRowsNewestFirst);
  const consumed = new Set<EpisodeId>();
  const clusters: Array<{ rows: RawEpisodeWithStats[] }> = [];

  for (const seed of sorted) {
    if (consumed.has(seed.episode.id)) {
      continue;
    }

    const candidates = sorted
      .filter(
        (candidate) =>
          candidate.episode.id !== seed.episode.id && !consumed.has(candidate.episode.id),
      )
      .map((candidate) => ({
        candidate,
        cohesion: pairCohesion(seed.episode, candidate.episode, config),
      }))
      .filter((candidate) => candidate.cohesion.eligible)
      .sort(
        (left, right) =>
          right.cohesion.similarity - left.cohesion.similarity ||
          compareRawRowsNewestFirst(left.candidate, right.candidate),
      );
    const cluster = [seed];

    for (const { candidate } of candidates) {
      if (cluster.length >= config.maxFamilyRawMembers) {
        break;
      }

      if (
        cluster.every((member) => pairCohesion(member.episode, candidate.episode, config).eligible)
      ) {
        cluster.push(candidate);
      }
    }

    if (cluster.length < config.minClusterSize) {
      continue;
    }

    for (const member of cluster) {
      consumed.add(member.episode.id);
    }

    clusters.push({
      rows: [...cluster].sort((left, right) =>
        compareEpisodesOldestFirst(left.episode, right.episode),
      ),
    });
  }

  return clusters.sort(
    (left, right) =>
      right.rows.length - left.rows.length ||
      (right.rows[0]?.episode.updated_at ?? 0) - (left.rows[0]?.episode.updated_at ?? 0) ||
      compareStableIds(left.rows[0]?.episode.id ?? "", right.rows[0]?.episode.id ?? ""),
  );
}

function familyCoversRawEpisodeIds(
  family: ActiveFamilyAnchor,
  rawEpisodeIds: readonly EpisodeId[],
): boolean {
  return (
    family.family.policy_version === CONSOLIDATION_POLICY_VERSION &&
    rawEpisodeIds.every((episodeId) => family.rawEpisodeIdSet.has(episodeId))
  );
}

function findCoveringFamily(
  families: readonly ActiveFamilyAnchor[],
  rawEpisodeIds: readonly EpisodeId[],
): ActiveFamilyAnchor | undefined {
  const uniqueRawEpisodeIds = uniqueEpisodeIds(rawEpisodeIds);
  return families.find((family) => familyCoversRawEpisodeIds(family, uniqueRawEpisodeIds));
}

function attachmentCohesionAgainstRawMembers(
  episode: Episode,
  family: ActiveFamilyAnchor,
  config: ConsolidatorConfig,
): number | null {
  if (
    family.hasMixedPrivateAudiences ||
    family.rawEpisodeIdSet.has(episode.id) ||
    family.rawEpisodes.length === 0 ||
    family.rawEpisodes.length >= config.maxFamilyRawMembers
  ) {
    return null;
  }

  let weakestSimilarity = Number.POSITIVE_INFINITY;

  for (const rawMember of family.rawEpisodes) {
    const cohesion = pairCohesion(episode, rawMember, config);

    if (!cohesion.eligible) {
      return null;
    }

    weakestSimilarity = Math.min(weakestSimilarity, cohesion.similarity);
  }

  return Number.isFinite(weakestSimilarity) ? weakestSimilarity : null;
}

function attachmentAnchorsForRow(
  row: RawEpisodeWithStats,
  families: readonly ActiveFamilyAnchor[],
  config: ConsolidatorConfig,
): ActiveFamilyAnchor[] {
  return families
    .map((family) => ({
      family,
      similarity: attachmentCohesionAgainstRawMembers(row.episode, family, config),
    }))
    .filter(
      (candidate): candidate is { family: ActiveFamilyAnchor; similarity: number } =>
        candidate.similarity !== null,
    )
    .sort(
      (left, right) =>
        right.similarity - left.similarity ||
        right.family.family.updated_at - left.family.family.updated_at ||
        compareStableIds(left.family.family.family_id, right.family.family.family_id),
    )
    .map((candidate) => candidate.family);
}

function attachmentGroupAcceptsRow(
  group: {
    anchor: ActiveFamilyAnchor;
    rows: RawEpisodeWithStats[];
  },
  row: RawEpisodeWithStats,
  config: ConsolidatorConfig,
): boolean {
  if (group.anchor.rawEpisodes.length + group.rows.length >= config.maxFamilyRawMembers) {
    return false;
  }

  return group.rows.every((member) => pairCohesion(member.episode, row.episode, config).eligible);
}

async function loadActiveFamilyAnchors(
  ctx: OfflineContext,
  familyIds?: readonly ConsolidationFamilyId[],
): Promise<ActiveFamilyAnchor[]> {
  const families =
    familyIds === undefined
      ? ctx.episodicRepository.listConsolidationFamilies()
      : familyIds.flatMap((id) => ctx.episodicRepository.getConsolidationFamily(id) ?? []);

  if (families.length === 0) {
    return [];
  }

  const members =
    familyIds === undefined
      ? ctx.episodicRepository.listConsolidationMembers()
      : families.flatMap(({ family_id }) =>
          ctx.episodicRepository.listConsolidationMembers(family_id),
        );
  const membersByFamilyId = new Map<ConsolidationFamilyId, ConsolidationMemberRecord[]>();

  for (const member of members) {
    const list = membersByFamilyId.get(member.family_id) ?? [];
    list.push(member);
    membersByFamilyId.set(member.family_id, list);
  }

  const currentVersions = await ctx.episodicRepository.getMany(
    families.map((family) => family.current_version_episode_id),
  );
  const currentVersionById = new Map(currentVersions.map((episode) => [episode.id, episode]));
  const rawEpisodeIds = uniqueEpisodeIds(members.map((member) => member.raw_episode_id));
  const rawEpisodes = await ctx.episodicRepository.getMany(rawEpisodeIds);
  const rawEpisodeById = new Map(rawEpisodes.map((episode) => [episode.id, episode]));
  const anchors: ActiveFamilyAnchor[] = [];

  for (const family of families) {
    const currentVersion = currentVersionById.get(family.current_version_episode_id);

    if (
      currentVersion === undefined ||
      currentVersion.episode_kind !== "consolidation_version" ||
      currentVersion.consolidation_family_id !== family.family_id ||
      !ctx.episodicRepository.isEpisodeEffectivelyVisible(currentVersion.id)
    ) {
      continue;
    }

    const familyMembers = membersByFamilyId.get(family.family_id) ?? [];
    const familyRawEpisodeIds = uniqueEpisodeIds(
      familyMembers.map((member) => member.raw_episode_id),
    );
    const familyRawEpisodes = familyRawEpisodeIds
      .map((episodeId) => rawEpisodeById.get(episodeId))
      .filter((episode): episode is Episode => episode !== undefined)
      .sort(compareEpisodesOldestFirst);

    if (familyRawEpisodes.length !== familyRawEpisodeIds.length) {
      continue;
    }

    anchors.push({
      family,
      currentVersion,
      rawEpisodes: familyRawEpisodes,
      rawEpisodeIdSet: new Set(familyRawEpisodeIds),
      hasMixedPrivateAudiences: hasMixedPrivateEpisodeAudiences(familyRawEpisodes),
    });
  }

  return anchors;
}

function buildFamilyCandidate(
  anchor: ActiveFamilyAnchor,
  newRawEpisodes: Episode[],
  statsById: ReadonlyMap<EpisodeId, EpisodeStats>,
): ConsolidationCandidate | null {
  const rawEpisodes = uniqueEpisodesById([...anchor.rawEpisodes, ...newRawEpisodes]);
  const stats = rawEpisodes
    .map((episode) => statsById.get(episode.id))
    .filter((statsItem): statsItem is EpisodeStats => statsItem !== undefined);

  if (stats.length !== rawEpisodes.length) {
    return null;
  }

  return {
    familyId: anchor.family.family_id,
    previousCurrentVersionEpisodeId: anchor.currentVersion.id,
    previousCurrentVersion: anchor.currentVersion,
    rawEpisodes,
    newRawEpisodes,
    stats,
    coverageHash: coverageHashForEpisodes(rawEpisodes),
  };
}

async function collectRemergeCandidates(
  ctx: OfflineContext,
  familyIds: readonly ConsolidationFamilyId[],
  statsById: ReadonlyMap<EpisodeId, EpisodeStats>,
): Promise<ConsolidationCandidate[]> {
  const ids = [...new Set(familyIds)];
  const anchors = await loadActiveFamilyAnchors(ctx, ids);
  const anchorsById = new Map(anchors.map((anchor) => [anchor.family.family_id, anchor]));

  return ids.map((id) => {
    const anchor = anchorsById.get(id);
    const candidate = anchor === undefined ? null : buildFamilyCandidate(anchor, [], statsById);
    if (
      candidate === null ||
      candidate.rawEpisodes.length === 0 ||
      candidate.rawEpisodes.some((episode) => (episode.episode_kind ?? "raw") !== "raw")
    ) {
      throw new StorageError(
        `Consolidation family ${id} has no active version or complete raw membership`,
        {
          code: PLAN_INVALID,
        },
      );
    }

    return candidate;
  });
}

async function collectConsolidationCandidates(
  ctx: OfflineContext,
  statsById: ReadonlyMap<EpisodeId, EpisodeStats>,
): Promise<ConsolidationCandidate[]> {
  const thresholds = similarityThresholds(ctx.config);
  const config: ConsolidatorConfig = {
    ...ctx.config.offline.consolidator,
    similarityThreshold: thresholds.consolidationSimilarity,
    maxClusterDiameter: thresholds.consolidationDiameter,
    highSimilarityTemporalBypassThreshold: thresholds.consolidationTemporalBypass,
  };
  const activeFamilies = await loadActiveFamilyAnchors(ctx);
  const visibleRawRows = (await ctx.episodicRepository.listEffectivelyVisible())
    .filter((episode) => (episode.episode_kind ?? "raw") === "raw")
    .map((episode) => {
      const stats = statsById.get(episode.id);
      return stats === undefined ? null : { episode, stats };
    })
    .filter((row): row is RawEpisodeWithStats => row !== null)
    .sort(compareRawRowsNewestFirst);
  const attachedIds = new Set<EpisodeId>();
  const attachmentsByFamilyId = new Map<
    ConsolidationFamilyId,
    {
      anchor: ActiveFamilyAnchor;
      rows: RawEpisodeWithStats[];
    }
  >();

  for (const row of visibleRawRows) {
    for (const anchor of attachmentAnchorsForRow(row, activeFamilies, config)) {
      const group = attachmentsByFamilyId.get(anchor.family.family_id) ?? {
        anchor,
        rows: [],
      };

      if (!attachmentGroupAcceptsRow(group, row, config)) {
        continue;
      }

      group.rows.push(row);
      attachmentsByFamilyId.set(anchor.family.family_id, group);
      attachedIds.add(row.episode.id);
      break;
    }
  }

  const candidates: ConsolidationCandidate[] = [];

  for (const { anchor, rows } of attachmentsByFamilyId.values()) {
    const newRawEpisodes = rows.map((row) => row.episode).sort(compareEpisodesOldestFirst);
    const candidate = buildFamilyCandidate(anchor, newRawEpisodes, statsById);
    if (candidate !== null) candidates.push(candidate);
  }

  const clusterRows = visibleRawRows.filter((row) => !attachedIds.has(row.episode.id));

  for (const cluster of buildCompleteLinkClusters(clusterRows, config)) {
    const rawEpisodes = cluster.rows.map((row) => row.episode).sort(compareEpisodesOldestFirst);

    candidates.push({
      familyId: createConsolidationFamilyId(),
      previousCurrentVersionEpisodeId: null,
      previousCurrentVersion: null,
      rawEpisodes,
      newRawEpisodes: rawEpisodes,
      stats: cluster.rows.map((row) => row.stats),
      coverageHash: coverageHashForEpisodes(rawEpisodes),
    });
  }

  return candidates
    .filter(
      (candidate) =>
        findCoveringFamily(
          activeFamilies,
          candidate.rawEpisodes.map((episode) => episode.id),
        ) === undefined,
    )
    .sort(
      (left, right) =>
        Number(left.previousCurrentVersionEpisodeId === null) -
          Number(right.previousCurrentVersionEpisodeId === null) ||
        right.newRawEpisodes.length - left.newRawEpisodes.length ||
        (right.newRawEpisodes[0]?.updated_at ?? 0) - (left.newRawEpisodes[0]?.updated_at ?? 0) ||
        compareStableIds(
          left.newRawEpisodes[0]?.id ?? left.familyId,
          right.newRawEpisodes[0]?.id ?? right.familyId,
        ),
    )
    .slice(0, config.maxClustersPerRun);
}

async function readConsolidationEvidence(
  ctx: OfflineContext,
  rawEpisodes: readonly Episode[],
  previous: Episode | null,
) {
  const promptEpisodes = [...rawEpisodes, ...(previous === null ? [] : [previous])];
  const promptEpisodesById = new Map(promptEpisodes.map((episode) => [episode.id, episode]));
  const relatedIds =
    previous === null
      ? []
      : (ctx.episodicRepository.getConsolidationFamilySourceIds([previous.id]).get(previous.id) ??
        []);
  const targets = uniqueEpisodeIds([...promptEpisodesById.keys(), ...relatedIds]).map(
    (record_id) => ({ record_type: "episode" as const, record_id }),
  );
  const contexts = await readRecordEvidenceContexts(ctx, targets, {
    includeFamilyCorrections: false,
    wholeTextOnly: previous !== null,
    readLoadedText: (target) => promptEpisodesById.get(target.record_id as EpisodeId)?.narrative,
  });
  const evidenceContext = (target: AnnotationTarget) => contexts.get(annotationTargetKey(target));
  const correctionLabels: MemoryDisclosureLabel[] = [];
  if (previous !== null) {
    const annotatedPredecessors = targets
      .filter(
        (target) =>
          !promptEpisodesById.has(target.record_id) && evidenceContext(target)?.annotations?.length,
      )
      .map((target) => target.record_id);
    for (const origin of await ctx.episodicRepository.getMany(annotatedPredecessors)) {
      promptEpisodesById.set(origin.id, origin);
    }
  }
  const familyCorrections = targets.flatMap((target) => {
    const { lifecycle: _lifecycle, ...corrections } = evidenceContext(target) ?? {};
    for (const annotation of corrections.annotations ?? []) {
      const label = memoryDisclosureLabelFromMetadata(annotation.disclosure_label);
      if (label !== null) correctionLabels.push(label);
    }
    if (previous === null || Object.keys(corrections).length === 0) return [];
    const origin = promptEpisodesById.get(target.record_id);
    const originLabel =
      origin === undefined
        ? unknownMemoryDisclosureLabel()
        : memoryDisclosureLabelFromEpisodeAccess(origin);
    correctionLabels.push(originLabel);
    return [{ target, corrections, originLabel }];
  });
  return { evidenceContext, correctionLabels, familyCorrections };
}

async function buildMergedEpisode(
  ctx: OfflineContext,
  llmClient: LLMClient,
  candidate: ConsolidationCandidate,
): Promise<{ episode: Episode; inheritedTier: EpisodeTier }> {
  const selfEntity = ctx.entityRepository.getSelf();
  const previous = candidate.previousCurrentVersion;
  const { evidenceContext, correctionLabels, familyCorrections } = await readConsolidationEvidence(
    ctx,
    candidate.rawEpisodes,
    previous,
  );
  const withEvidence = (episode: Episode): EpisodeWithEvidenceContext => {
    const context = evidenceContext({ record_type: "episode", record_id: episode.id });
    const evidence_context =
      previous === null
        ? context
        : context?.lifecycle === undefined
          ? undefined
          : { lifecycle: context.lifecycle };
    return { ...episode, evidence_context };
  };
  const promptCandidate = {
    rawEpisodes: candidate.rawEpisodes.map(withEvidence),
    previousCurrentVersion: previous === null ? null : withEvidence(previous),
  };
  let merged: z.infer<typeof mergeResponseSchema>;

  try {
    merged = (
      await callStructuredTool({
        llmClient,
        request: {
          model: ctx.config.anthropic.models.background,
          system: `I merge overlapping autobiographical episodes in my own memory. ${
            familyCorrections.length === 0
              ? "I keep only grounded facts from the raw inputs."
              : "I ground the merge in the raw inputs and apply the family corrections to them."
          }`,
          messages: [
            {
              role: "user",
              content: buildMergePrompt(
                promptCandidate,
                selfEntity,
                familyCorrections.map(({ target, corrections, originLabel }) => ({
                  original_record: target,
                  ...evidencePromptFields(corrections),
                  ...memoryDisclosurePayloadFields(originLabel),
                })),
                ctx.config.selfReferenceNote,
              ),
            },
          ],
          tools: [MERGE_TOOL],
          tool_choice: { type: "tool", name: MERGE_TOOL_NAME },
          max_tokens: CONSOLIDATOR_MAX_OUTPUT_TOKENS,
          budget: "offline-consolidator",
        },
        toolName: MERGE_TOOL_NAME,
        parse: parseMergeResponse,
      })
    ).parsed;
  } catch (error) {
    throw invalidMergeResponse(error);
  }

  const rawEpisodes = [...candidate.rawEpisodes].sort(compareEpisodesOldestFirst);
  const participants = uniqueStrings(rawEpisodes.flatMap((episode) => episode.participants));
  const sourceStreamIds = sourceStreamIdsForEpisodes(rawEpisodes);
  const tags = uniqueStrings(rawEpisodes.flatMap((episode) => episode.tags));
  const startTime = Math.min(...rawEpisodes.map((episode) => episode.start_time));
  const endTime = Math.max(...rawEpisodes.map((episode) => episode.end_time));
  const significance = Math.max(...rawEpisodes.map((episode) => episode.significance));
  const confidence = Math.min(...rawEpisodes.map((episode) => episode.confidence));
  const locationValues = uniqueStrings(
    rawEpisodes.flatMap((episode) => (episode.location === null ? [] : [episode.location])),
  );
  const nowMs = ctx.clock.now();
  const protectedNarrative = preserveProtectedEpisodeTokenLines(
    merged.narrative,
    rawEpisodes.map((episode) => episode.narrative),
  );
  const embedding = await ctx.embeddingClient.embed(
    buildConsolidationEpisodeEmbeddingText({
      title: merged.title,
      synthesizedNarrative: merged.narrative,
      protectedSourceTexts: rawEpisodes.map((episode) => episode.narrative),
      tags,
      participants,
    }),
  );
  const rawLabels = rawEpisodes.map(memoryDisclosureLabelFromEpisodeAccess);
  const combinedLabel = combineMemoryDisclosureLabels([...rawLabels, ...correctionLabels]);
  const access =
    hasMixedPrivateEpisodeAudiences(rawEpisodes) ||
    namesOutsideAudience(combinedLabel, privateRawAudience(rawLabels))
      ? FAIL_CLOSED_CONSOLIDATION_ACCESS
      : episodeAccessFromCombinedDisclosureLabel(combinedLabel);
  const rawEpisodeIds = rawEpisodes.map((episode) => episode.id);

  return {
    episode: normalizeEpisodeAccess({
      id: createEpisodeId(),
      title: merged.title.trim(),
      narrative: protectedNarrative,
      participants,
      location: locationValues.length === 1 ? (locationValues[0] ?? null) : null,
      start_time: startTime,
      end_time: endTime,
      source_stream_ids: sourceStreamIds,
      significance,
      tags,
      confidence,
      lineage: {
        derived_from: rawEpisodeIds,
        supersedes: rawEpisodeIds,
      },
      emotional_arc:
        rawEpisodes.find((episode) => episode.emotional_arc !== null)?.emotional_arc ?? null,
      audience_entity_id: access.audience_entity_id,
      origin_audience_entity_ids: access.origin_audience_entity_ids,
      shared: access.shared,
      episode_kind: "consolidation_version",
      consolidation_family_id: candidate.familyId,
      consolidation_coverage_hash: candidate.coverageHash,
      consolidation_embedding_input: {
        synthesized_narrative: merged.narrative,
        protected_source_lines: collectProtectedEpisodeTokenLines(
          rawEpisodes.map((episode) => episode.narrative),
        ),
      },
      embedding,
      created_at: nowMs,
      updated_at: nowMs,
    }),
    inheritedTier: maxTier(candidate.stats),
  };
}

function serializeEpisode(episode: Episode) {
  return serializableEpisodeSchema.parse({
    ...episode,
    embedding: Array.from(episode.embedding),
  });
}

function deserializeEpisode(episode: z.infer<typeof serializableEpisodeSchema>): Episode {
  return {
    ...episode,
    embedding: Float32Array.from(episode.embedding),
  };
}

function buildChange(item: ConsolidatorPlan["items"][number]): OfflineChange {
  return {
    process: "consolidator",
    action: "consolidate",
    targets: {
      family_id: item.family_id,
      new_version_episode_id: item.merged_episode.id,
      previous_current_version_episode_id: item.previous_current_version_episode_id,
      source_ids: item.source_episode_ids,
      new_raw_episode_ids: item.new_raw_episode_ids,
      coverage_hash: item.coverage_hash,
    },
    preview: {
      title: item.merged_episode.title,
      narrative: item.merged_episode.narrative,
      family_id: item.family_id,
      source_ids: item.source_episode_ids,
      new_raw_episode_ids: item.new_raw_episode_ids,
      ...(item.tokens_used === undefined ? {} : { tokens_used: item.tokens_used }),
    },
  };
}

function staleRemergeError(
  familyId: ConsolidationFamilyId,
  detail = "current version changed since planning",
): OfflineProcessError {
  return {
    process: "consolidator",
    code: "CONSOLIDATION_FAMILY_STALE",
    target_id: familyId,
    message: `Consolidation family ${familyId}: ${detail}`,
  };
}

function assertPlanItemMatchesSources(
  item: ConsolidatorPlan["items"][number],
  rawEpisodes: readonly Episode[],
): void {
  const rawEpisodeIds = rawEpisodes.map((episode) => episode.id);

  if (!sameEpisodeIdSet(item.source_episode_ids, rawEpisodeIds)) {
    throw new StorageError("Consolidator plan references missing raw episodes", {
      code: PLAN_INVALID,
    });
  }

  if (rawEpisodes.some((episode) => (episode.episode_kind ?? "raw") !== "raw")) {
    throw new StorageError("Consolidator plan source ids must be raw episodes", {
      code: PLAN_INVALID,
    });
  }

  if (item.coverage_hash !== coverageHashForEpisodes(rawEpisodes)) {
    throw new StorageError("Consolidator plan coverage hash is stale", {
      code: PLAN_INVALID,
    });
  }

  if (!sameEpisodeIdSet(item.source_episode_ids, item.merged_episode.lineage.derived_from)) {
    throw new StorageError("Consolidator version lineage must reference raw leaf episodes", {
      code: PLAN_INVALID,
    });
  }

  if (
    item.merged_episode.episode_kind !== "consolidation_version" ||
    item.merged_episode.consolidation_family_id !== item.family_id ||
    item.merged_episode.consolidation_coverage_hash !== item.coverage_hash
  ) {
    throw new StorageError("Consolidator plan version metadata is invalid", {
      code: PLAN_INVALID,
    });
  }
}

export type ConsolidatorProcessOptions = {
  episodicRepository: OfflineContext["episodicRepository"];
  registry: ReverserRegistry;
};

export class ConsolidatorProcess implements OfflineProcess {
  readonly name = "consolidator" as const;

  constructor(private readonly options: ConsolidatorProcessOptions) {
    this.options.registry.register(this.name, "consolidate", async ({ reversal }) => {
      const parsed = consolidationReversalSchema.safeParse(reversal);

      if (parsed.success) {
        await this.options.episodicRepository.revertConsolidationVersion({
          familyId: parsed.data.familyId,
          versionEpisodeId: parsed.data.versionEpisodeId,
          previousCurrentVersionEpisodeId: parsed.data.previousCurrentVersionEpisodeId,
          previousCoverageHash: parsed.data.previousCoverageHash,
          previousPolicyVersion: parsed.data.previousPolicyVersion,
        });
        return;
      }

      const legacy = reversal as Partial<{ newEpisodeId: string }>;

      if (typeof legacy.newEpisodeId === "string") {
        await this.options.episodicRepository.delete(legacy.newEpisodeId as EpisodeId);
      }
    });
  }

  async plan(ctx: OfflineContext, opts: OfflineProcessRunOptions = {}): Promise<ConsolidatorPlan> {
    const errors: OfflineProcessError[] = [];
    const items: ConsolidatorPlan["items"] = [];
    const budget = opts.budget ?? ctx.config.offline.consolidator.budget;
    const statsById = new Map(
      ctx.episodicRepository.listStats().map((stats) => [stats.episode_id, stats] as const),
    );
    const remergeFamilyIds = opts.params?.remergeFamilyIds;
    const candidates =
      remergeFamilyIds === undefined
        ? await collectConsolidationCandidates(ctx, statsById)
        : await collectRemergeCandidates(
            ctx,
            remergeFamilyIdsSchema.parse(remergeFamilyIds),
            statsById,
          );
    let tokensUsed = 0;
    let budgetExhausted = false;

    try {
      const budgeted = await withBudget(this.name, budget, async ({ wrapClient, tracker }) => {
        const llmClient = wrapClient(ctx.llm.background);

        for (const candidate of candidates) {
          const tokensBefore = tracker.getTokensUsed(this.name);
          try {
            const merged = await buildMergedEpisode(ctx, llmClient, candidate);
            const previous = candidate.previousCurrentVersionEpisodeId;
            const previousStats =
              previous !== null && candidate.newRawEpisodes.length === 0
                ? statsById.get(previous)
                : undefined;
            items.push({
              family_id: candidate.familyId,
              previous_current_version_episode_id: candidate.previousCurrentVersionEpisodeId,
              source_episode_ids: candidate.rawEpisodes.map((episode) => episode.id),
              new_raw_episode_ids: candidate.newRawEpisodes.map((episode) => episode.id),
              coverage_hash: candidate.coverageHash,
              merged_episode: serializeEpisode(merged.episode),
              inherited_tier: previousStats?.tier ?? merged.inheritedTier,
              tokens_used: tracker.getTokensUsed(this.name) - tokensBefore,
            });
          } catch (error) {
            if (error instanceof BudgetExceededError) {
              throw error;
            }

            errors.push(
              offlineProcessError(this.name, error, {
                code: error instanceof StorageError ? error.code : undefined,
                includeErrorCode: false,
                target_id: candidate.familyId,
              }),
            );
          }
        }
      });

      tokensUsed = budgeted.tokens_used;
    } catch (error) {
      tokensUsed = getBudgetErrorTokens(error);
      budgetExhausted = error instanceof BudgetExceededError;
      errors.push(offlineProcessError(this.name, error));
    }

    return consolidatorPlanSchema.parse({
      process: this.name,
      items,
      errors,
      tokens_used: tokensUsed,
      budget_exhausted: budgetExhausted,
    });
  }

  preview(plan: ConsolidatorPlan): OfflineResult {
    const parsed = consolidatorPlanSchema.parse(plan);

    return {
      process: this.name,
      dryRun: true,
      changes: parsed.items.map((item) => buildChange(item)),
      tokens_used: parsed.tokens_used,
      errors: parsed.errors,
      budget_exhausted: parsed.budget_exhausted,
    };
  }

  async apply(ctx: OfflineContext, rawPlan: ConsolidatorPlan): Promise<OfflineResult> {
    const plan = consolidatorPlanSchema.parse(rawPlan);
    const changes: OfflineChange[] = [];
    const errors: OfflineProcessError[] = [...plan.errors];

    for (const item of plan.items) {
      const { family_id: familyId, previous_current_version_episode_id: previousVersionId } = item;
      const isRemerge = previousVersionId !== null && item.new_raw_episode_ids.length === 0;
      const family = ctx.episodicRepository.getConsolidationFamily(familyId);
      if ((family?.current_version_episode_id ?? null) !== previousVersionId) {
        if (isRemerge) errors.push(staleRemergeError(familyId));
        continue;
      }

      const existingMemberRawIds =
        previousVersionId === null
          ? []
          : ctx.episodicRepository
              .listConsolidationMembers(familyId)
              .map((member) => member.raw_episode_id);
      if (isRemerge && !sameEpisodeIdSet(item.source_episode_ids, existingMemberRawIds)) {
        errors.push(staleRemergeError(familyId, "membership changed since planning"));
        continue;
      }

      const rawEpisodes = await ctx.episodicRepository.getMany(
        uniqueEpisodeIds(item.source_episode_ids),
      );
      try {
        assertPlanItemMatchesSources(item, rawEpisodes);
      } catch (error) {
        if (!isRemerge || !(error instanceof StorageError) || error.code !== PLAN_INVALID)
          throw error;
        errors.push(offlineProcessError(this.name, error, { target_id: familyId }));
        continue;
      }

      const newRawEpisodeIds = uniqueEpisodeIds(item.new_raw_episode_ids);
      const newRawEpisodes = rawEpisodes.filter((episode) => newRawEpisodeIds.includes(episode.id));
      if (newRawEpisodes.length !== newRawEpisodeIds.length) {
        throw new StorageError("Consolidator plan references missing new raw episodes", {
          code: PLAN_INVALID,
        });
      }
      const expectedNewRawEpisodeIds = uniqueEpisodeIds(item.source_episode_ids).filter(
        (episodeId) => !existingMemberRawIds.includes(episodeId),
      );

      if (
        !existingMemberRawIds.every((episodeId) => item.source_episode_ids.includes(episodeId)) ||
        !sameEpisodeIdSet(newRawEpisodeIds, expectedNewRawEpisodeIds)
      ) {
        throw new StorageError(
          "Consolidator plan new raw episode ids must equal source ids minus existing family members",
          {
            code: PLAN_INVALID,
          },
        );
      }

      const hasMixedPrivateAudiences = hasMixedPrivateEpisodeAudiences(rawEpisodes);
      if (!isRemerge && hasMixedPrivateAudiences) {
        errors.push({
          process: this.name,
          code: PLAN_INVALID,
          target_id: familyId,
          message: `Consolidation family ${familyId}: plan would group different private audiences`,
        });
        continue;
      }

      if (
        newRawEpisodeIds.some(
          (episodeId) => !ctx.episodicRepository.isEpisodeEffectivelyVisible(episodeId),
        )
      ) {
        continue;
      }

      const previousVersion =
        previousVersionId === null ? null : await ctx.episodicRepository.get(previousVersionId);
      const previousStats = isRemerge ? ctx.episodicRepository.getStats(previousVersionId) : null;
      if (
        isRemerge &&
        (previousVersion === null || previousStats === null || previousStats.archived)
      ) {
        errors.push(
          staleRemergeError(familyId, "its active version or statistics are no longer available"),
        );
        continue;
      }
      if (
        !isRemerge &&
        findCoveringFamily(await loadActiveFamilyAnchors(ctx), item.source_episode_ids) !==
          undefined
      ) {
        continue;
      }

      const previousCoverageHash = family?.coverage_hash ?? null;
      const previousPolicyVersion = family?.policy_version ?? null;

      const mergedEpisode = deserializeEpisode(item.merged_episode);
      const audience = privateRawAudience(rawEpisodes.map(memoryDisclosureLabelFromEpisodeAccess));
      let failClosed =
        hasMixedPrivateAudiences ||
        namesOutsideAudience(memoryDisclosureLabelFromEpisodeAccess(mergedEpisode), audience);
      if (!failClosed && audience !== undefined) {
        // Legacy plan rows store origins only. Recheck correction labels for private-to IDs.
        const { correctionLabels } = await readConsolidationEvidence(
          ctx,
          rawEpisodes,
          previousVersion,
        );
        failClosed = correctionLabels.some((label) => namesOutsideAudience(label, audience));
      }
      if (failClosed) Object.assign(mergedEpisode, FAIL_CLOSED_CONSOLIDATION_ACCESS);
      const members: ConsolidationMemberInput[] = newRawEpisodes.map((episode) => ({
        raw_episode_id: episode.id,
        source_stream_ids: episode.source_stream_ids,
        added_by_version_episode_id: mergedEpisode.id,
      }));
      let createdVersion = false;

      try {
        if (isRemerge) {
          const writtenAt = ctx.clock.now();
          mergedEpisode.created_at = writtenAt;
          mergedEpisode.updated_at = writtenAt;
        }
        await ctx.episodicRepository.createEpisode(mergedEpisode);
        createdVersion = true;
        ctx.episodicRepository.updateStats(
          mergedEpisode.id,
          previousStats === null
            ? {
                tier: item.inherited_tier,
                promoted_at: ctx.clock.now(),
                promoted_from: "consolidator",
              }
            : remergeStats(previousStats),
        );

        if (previousVersionId === null) {
          ctx.episodicRepository.createConsolidationFamily({
            familyId,
            currentVersionEpisodeId: mergedEpisode.id,
            coverageHash: item.coverage_hash,
            policyVersion: CONSOLIDATION_POLICY_VERSION,
            members,
          });
        } else {
          ctx.episodicRepository.extendConsolidationFamily({
            familyId,
            expectedCurrentVersionEpisodeId: previousVersionId,
            nextVersionEpisodeId: mergedEpisode.id,
            coverageHash: item.coverage_hash,
            policyVersion: CONSOLIDATION_POLICY_VERSION,
            members,
          });
        }
      } catch (error) {
        if (createdVersion) {
          await ctx.episodicRepository.delete(mergedEpisode.id);
        }

        if (error instanceof StorageError && error.code === "CONSOLIDATION_FAMILY_STALE") {
          if (isRemerge) errors.push(staleRemergeError(familyId));
          continue;
        }

        throw error;
      }

      ctx.auditLog.record({
        run_id: ctx.runId,
        process: this.name,
        action: "consolidate",
        targets: {
          familyId,
          versionEpisodeId: mergedEpisode.id,
          previousCurrentVersionEpisodeId: previousVersionId,
          sourceIds: item.source_episode_ids,
          newRawEpisodeIds: item.new_raw_episode_ids,
          coverageHash: item.coverage_hash,
          previousCoverageHash,
          previousPolicyVersion,
        },
        reversal: {
          familyId,
          versionEpisodeId: mergedEpisode.id,
          previousCurrentVersionEpisodeId: previousVersionId,
          previousCoverageHash,
          previousPolicyVersion,
        },
      });
      changes.push(buildChange(item));
    }

    return {
      process: this.name,
      dryRun: false,
      changes,
      tokens_used: plan.tokens_used,
      errors,
      budget_exhausted: plan.budget_exhausted,
    };
  }

  async run(ctx: OfflineContext, opts: OfflineProcessRunOptions): Promise<OfflineResult> {
    const plan = await this.plan(ctx, opts);
    return opts.dryRun === true ? this.preview(plan) : this.apply(ctx, plan);
  }
}
