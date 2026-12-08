import {
  evidencePromptText,
  renderEvidencePromptLines,
} from "../../memory/common/evidence-prompt.js";
import { recordEvidenceContext } from "../../memory/common/record-evidence.js";
import type { EpisodeEvidenceContext } from "../../memory/common/episode-evidence.js";
import { renderFrameAnomalyAnnotations } from "../../stream/frame-anomaly.js";
import { z } from "zod";

import {
  misattributionEpisodePatchSchema,
  semanticNodeMisattributionPatchSchema,
} from "../../memory/review-queue/review-handlers/misattribution.js";
import { identityInconsistencyReviewRefsSchema } from "../../memory/review-queue/review-handlers/identity-inconsistency.js";
import { temporalDriftReviewRefsSchema } from "../../memory/review-queue/review-handlers/temporal-drift.js";

import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import { entityIdSchema } from "../../memory/commitments/index.js";
import {
  combineMemoryDisclosureLabels,
  memoryDisclosureLabelFromEpisodeAccess,
  unknownMemoryDisclosureLabel,
  type MemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import {
  episodeIdSchema,
  normalizeEpisodeAccess,
  type Episode,
} from "../../memory/episodic/index.js";
import {
  semanticEdgeIdSchema,
  type SemanticEdge,
  type SemanticNode,
} from "../../memory/semantic/index.js";
import { reviewKindSchema } from "../../memory/review-queue/index.js";
import { streamEntryIdSchema, type StreamEntry } from "../../stream/index.js";
import { dedupePreservingOrder } from "../../util/collections.js";
import type { EntityId, EpisodeId, StreamEntryId } from "../../util/ids.js";
import { isoInstantEpochMsSchema } from "../../util/iso-instant.js";
import { valueAppearsIn } from "../../util/text-presence.js";
import type { OfflineContext } from "../types.js";

export type OverseerSourceGroundingContext = Pick<
  OfflineContext,
  "entityRepository" | "episodicRepository" | "retrievalPipeline"
>;

export const overseerFlagKindSchema = z.enum([
  reviewKindSchema.enum.misattribution,
  reviewKindSchema.enum.temporal_drift,
  reviewKindSchema.enum.identity_inconsistency,
]);

export const sourceAssessmentSchema = z.enum([
  "supports_flag",
  "contradicts_flag",
  "provenance_insufficient",
]);

export const overseerFlagPayloadSchema = z.object({
  kind: overseerFlagKindSchema,
  reason: z.string().min(1),
  confidence: z.number().min(0).max(1),
  patch: z.record(z.string(), z.unknown()).optional(),
  corrected_start_time: z.number().finite().optional(),
  corrected_end_time: z.number().finite().optional(),
  patch_description: z.string().min(1).optional(),
  repair_target_type: z
    .enum(["trait", "value", "commitment", "goal", "autobiographical_period"])
    .optional(),
  repair_target_id: z.string().min(1).optional(),
  repair_op: z.enum(["reinforce", "contradict", "patch"]).optional(),
  evidence_episode_ids: z.array(z.string().min(1)).optional(),
  suggested_valid_to: z.number().finite().optional(),
  by_edge_id: semanticEdgeIdSchema.optional(),
  source_assessment: sourceAssessmentSchema.optional(),
  cited_stream_ids: z.array(streamEntryIdSchema).optional(),
  quoted_span: z.string().min(1).optional(),
  provenance_note: z.string().min(1).optional(),
});

export type OverseerFlagPayload = z.infer<typeof overseerFlagPayloadSchema>;

// The schema the MODEL fills. It differs from the persisted/audit payload above
// in one way: every time value is an ISO-8601 date-time string on the wire and
// is parsed to epoch milliseconds here, so the plan, the review refs and every
// handler keep numeric time untouched. Asking the model to type a 13-digit
// epoch-millisecond integer is what truncated EmitOverseerFlags in prod
// (2026-09-13): the model started the number and never found its end.
const overseerToolFlagSchema = overseerFlagPayloadSchema.extend({
  corrected_start_time: isoInstantEpochMsSchema(
    "Corrected episode start as an ISO-8601 date-time with zone offset.",
  ).optional(),
  corrected_end_time: isoInstantEpochMsSchema(
    "Corrected episode end as an ISO-8601 date-time with zone offset.",
  ).optional(),
  suggested_valid_to: isoInstantEpochMsSchema(
    "When the edge stopped holding, as an ISO-8601 date-time with zone offset.",
  ).optional(),
});

export type OverseerTargetType = OverseerSourceTarget["type"];

// Each target type is offered exactly the repair fields its review refs can
// take (see the strict per-target refs schemas in review-handlers). Offering an
// episode-only or edge-only field to another target invited the model to spend
// its output on a value the plan would drop anyway -- the truncated prod calls
// were all semantic_node targets filling suggested_valid_to.
const overseerToolFlagSchemaByTarget = {
  episode: overseerToolFlagSchema.omit({ suggested_valid_to: true, by_edge_id: true }),
  semantic_node: overseerToolFlagSchema.omit({
    suggested_valid_to: true,
    by_edge_id: true,
    corrected_start_time: true,
    corrected_end_time: true,
  }),
  // An edge repair is a closure suggestion (suggested_valid_to / by_edge_id)
  // for both temporal drift and identity inconsistency; it has no misattribution
  // shape (the plan rejects the kind unconditionally), no patch, and the strict
  // edge refs take no patch_description or identity repair-target fields.
  semantic_edge: overseerToolFlagSchema
    .omit({
      patch: true,
      patch_description: true,
      corrected_start_time: true,
      corrected_end_time: true,
      quoted_span: true,
      cited_stream_ids: true,
      source_assessment: true,
      provenance_note: true,
      repair_target_type: true,
      repair_target_id: true,
      repair_op: true,
      evidence_episode_ids: true,
    })
    .extend({
      kind: z.enum([
        reviewKindSchema.enum.temporal_drift,
        reviewKindSchema.enum.identity_inconsistency,
      ]),
    }),
} as const satisfies Record<OverseerTargetType, z.ZodType<OverseerFlagPayload, unknown>>;

export function overseerToolFlagSchemaForTarget(
  targetType: OverseerTargetType,
): z.ZodType<OverseerFlagPayload, unknown> {
  return overseerToolFlagSchemaByTarget[targetType];
}

export const overseerAudienceMetadataSchema = z
  .object({
    entity_id: entityIdSchema,
    display_name: z.string().min(1),
    source_episode_ids: z.array(episodeIdSchema),
  })
  .strict();

export type OverseerAudienceMetadata = z.infer<typeof overseerAudienceMetadataSchema>;

export const overseerFlagAuditPayloadSchema = overseerFlagPayloadSchema
  .extend({
    flag_kind: overseerFlagKindSchema,
    audience_entities: z.array(overseerAudienceMetadataSchema),
    source_episode_ids: z.array(episodeIdSchema).optional(),
    source_stream_ids: z.array(streamEntryIdSchema).optional(),
  })
  .strict()
  .superRefine((payload, ctx) => {
    if (payload.flag_kind !== payload.kind) {
      ctx.addIssue({
        code: "custom",
        message: "flag_kind must match kind",
      });
    }
  });

export type OverseerFlagAuditPayload = z.infer<typeof overseerFlagAuditPayloadSchema>;

export const suppressedFlagReasonSchema = z.enum([
  "PROVENANCE-INSUFFICIENT",
  "INVALID-CITATION",
  "SOURCE-CONTRADICTS",
  "AUDIENCE-NAME-GROUNDED",
  "PATCH-NOT-APPLICABLE",
  "REPAIR-NOT-RESOLVABLE",
]);

export const suppressedOverseerFlagSchema = z.object({
  flag: overseerFlagPayloadSchema,
  reason: suppressedFlagReasonSchema,
  cited_ids: z.array(streamEntryIdSchema),
});

export type SuppressedOverseerFlag = z.infer<typeof suppressedOverseerFlagSchema>;

export type OverseerSourceTarget =
  | {
      type: "episode";
      id: Episode["id"];
      content: Episode;
    }
  | {
      type: "semantic_node";
      id: SemanticNode["id"];
      content: SemanticNode;
    }
  | {
      type: "semantic_edge";
      id: SemanticEdge["id"];
      content: SemanticEdge;
    };

export type OverseerResolvedSourceEntry = {
  source_episode_ids: EpisodeId[];
  entry: StreamEntry;
};

export type OverseerSourceEpisode = {
  id: EpisodeId;
  audience_entity_id: EntityId | null;
  origin_audience_entity_ids: EntityId[];
  shared: boolean;
};

export type OverseerSourceBundle = {
  target_type: OverseerSourceTarget["type"];
  target_id: OverseerSourceTarget["id"];
  source_episode_ids: EpisodeId[];
  source_stream_ids: StreamEntryId[];
  source_episodes: OverseerSourceEpisode[];
  audience_entities: OverseerAudienceMetadata[];
  entries: OverseerResolvedSourceEntry[];
  missing_episode_ids: EpisodeId[];
  missing_stream_ids: StreamEntryId[];
};

function suppressFlag(
  flag: OverseerFlagPayload,
  reason: z.infer<typeof suppressedFlagReasonSchema>,
  citedIds: readonly z.infer<typeof streamEntryIdSchema>[],
): SuppressedOverseerFlag {
  return {
    flag,
    reason,
    cited_ids: [...citedIds],
  };
}

function gateAudienceNameGrounding(
  flag: OverseerFlagPayload,
  sourceBundle: OverseerSourceBundle,
): SuppressedOverseerFlag | null {
  if (flag.quoted_span === undefined) {
    return null;
  }

  for (const audience of sourceBundle.audience_entities) {
    if (
      audience.source_episode_ids.length > 0 &&
      valueAppearsIn(flag.quoted_span, audience.display_name)
    ) {
      return suppressFlag(flag, "AUDIENCE-NAME-GROUNDED", flag.cited_stream_ids ?? []);
    }
  }

  return null;
}

// A well-grounded flag can still be unrepairable: the model invents domain-shaped
// patch keys ({business_owner: ...}) that no target accepts. Refs are validated at
// RESOLVE time, so such a flag enters the queue and then throws unrecognized_keys
// on every resolver pass forever -- a throwing apply leaves the item queued and
// only the needs_manual path counts attempts. Gating here keeps the unrepairable
// flag out of the queue instead of wedging the resolver with it. Validation uses
// the resolver's own schemas so the two cannot drift.
function gatePatchApplicability(
  flag: OverseerFlagPayload,
  targetType: MisattributionTargetType,
): SuppressedOverseerFlag | null {
  // No patch at all is just as unresolvable as a wrong-shaped one: both refs
  // schemas REQUIRE a non-empty patch, so a patch-less flag would fail the same
  // resolve-time parse on accept.
  if (flag.patch === undefined) {
    return suppressFlag(flag, "PATCH-NOT-APPLICABLE", flag.cited_stream_ids ?? []);
  }

  const schema =
    targetType === "episode"
      ? misattributionEpisodePatchSchema
      : semanticNodeMisattributionPatchSchema;

  return schema.safeParse(flag.patch).success
    ? null
    : suppressFlag(flag, "PATCH-NOT-APPLICABLE", flag.cited_stream_ids ?? []);
}

// A temporal_drift or identity_inconsistency flag is only worth queueing if the
// refs the plan would build from it satisfy the resolver's own schema for that
// kind: a semantic_node drift needs a patch_description, an episode drift needs
// a corrected time or a patch_description, and an identity repair needs a named
// identity record with an operation and payload that record type takes. Prod
// 2026-09-14 lost two node flags at enqueue ("expected string, received
// undefined") because the model flagged drift without saying what to change;
// 2026-12-08 lost two identity flags the same way ("Invalid input"). Gating
// here, with the same schema the queue applies, keeps that flag out of the
// apply-error path and counts it as rejected instead.
const REPAIR_REFS_SCHEMA_BY_KIND = {
  temporal_drift: temporalDriftReviewRefsSchema,
  identity_inconsistency: identityInconsistencyReviewRefsSchema,
} as const;

export function gateRepairResolvable(
  flag: OverseerFlagPayload,
  kind: keyof typeof REPAIR_REFS_SCHEMA_BY_KIND,
  refs: Record<string, unknown>,
): SuppressedOverseerFlag | null {
  return REPAIR_REFS_SCHEMA_BY_KIND[kind].safeParse(refs).success
    ? null
    : suppressFlag(flag, "REPAIR-NOT-RESOLVABLE", flag.cited_stream_ids ?? []);
}

// Target types a misattribution repair can actually be applied to. semantic_edge
// misattribution is rejected separately at the call site.
export type MisattributionTargetType = "episode" | "semantic_node";

export function gateMisattributionFlag(
  flag: OverseerFlagPayload,
  sourceBundle: OverseerSourceBundle,
  targetType: MisattributionTargetType,
): SuppressedOverseerFlag | null {
  const patchSuppression = gatePatchApplicability(flag, targetType);

  if (patchSuppression !== null) {
    return patchSuppression;
  }

  const audienceNameSuppression = gateAudienceNameGrounding(flag, sourceBundle);

  if (audienceNameSuppression !== null) {
    return audienceNameSuppression;
  }

  const citedIds = flag.cited_stream_ids ?? [];

  if (citedIds.length === 0) {
    return suppressFlag(flag, "PROVENANCE-INSUFFICIENT", citedIds);
  }

  const validSourceIds = new Set(sourceBundle.entries.map((source) => source.entry.id));
  const invalidCitations = citedIds.filter((streamId) => !validSourceIds.has(streamId));

  if (invalidCitations.length > 0) {
    return suppressFlag(flag, "INVALID-CITATION", citedIds);
  }

  if (flag.source_assessment === "contradicts_flag") {
    return suppressFlag(flag, "SOURCE-CONTRADICTS", citedIds);
  }

  if (
    flag.source_assessment === undefined ||
    flag.source_assessment === "provenance_insufficient"
  ) {
    return suppressFlag(flag, "PROVENANCE-INSUFFICIENT", citedIds);
  }

  return null;
}

export function buildOverseerFlagAuditPayload(
  flag: OverseerFlagPayload,
  sourceBundle: OverseerSourceBundle,
): OverseerFlagAuditPayload {
  return overseerFlagAuditPayloadSchema.parse({
    ...flag,
    flag_kind: flag.kind,
    audience_entities: sourceBundle.audience_entities,
    source_episode_ids: sourceBundle.source_episode_ids,
    source_stream_ids: sourceBundle.source_stream_ids,
  });
}

function uniqueEpisodeIds(ids: readonly EpisodeId[]): EpisodeId[] {
  return dedupePreservingOrder(ids);
}

function uniqueStreamIds(ids: readonly StreamEntryId[]): StreamEntryId[] {
  return dedupePreservingOrder(ids);
}

function appendStreamSources(
  streamSources: Map<string, EpisodeId[]>,
  episodeId: EpisodeId,
  streamIds: readonly StreamEntryId[],
): void {
  for (const streamId of streamIds) {
    const existing = streamSources.get(streamId);

    if (existing === undefined) {
      streamSources.set(streamId, [episodeId]);
      continue;
    }

    existing.push(episodeId);
  }
}

function sourceEpisodeMetadata(episodes: readonly Episode[]): OverseerSourceEpisode[] {
  return episodes.map((episode) => {
    const access = normalizeEpisodeAccess(episode);

    return {
      id: episode.id,
      audience_entity_id: access.audience_entity_id,
      origin_audience_entity_ids: access.origin_audience_entity_ids,
      shared: access.shared,
    };
  });
}

function audienceMetadataForEpisodes(
  episodes: readonly Episode[],
  ctx: OverseerSourceGroundingContext,
): OverseerAudienceMetadata[] {
  const byEntityId = new Map<string, OverseerAudienceMetadata>();

  for (const episode of episodes) {
    for (const audienceEntityId of normalizeEpisodeAccess(episode).origin_audience_entity_ids) {
      const entity = ctx.entityRepository.get(audienceEntityId);
      const displayName = entity?.canonical_name.trim() ?? "";

      if (displayName.length === 0) {
        continue;
      }

      const existing = byEntityId.get(audienceEntityId);

      if (existing === undefined) {
        byEntityId.set(audienceEntityId, {
          entity_id: audienceEntityId,
          display_name: displayName,
          source_episode_ids: [episode.id],
        });
        continue;
      }

      existing.source_episode_ids.push(episode.id);
    }
  }

  return [...byEntityId.values()].map((metadata) => ({
    ...metadata,
    source_episode_ids: uniqueEpisodeIds(metadata.source_episode_ids),
  }));
}

async function sourceEpisodesForTarget(
  target: OverseerSourceTarget,
  ctx: OverseerSourceGroundingContext,
): Promise<{
  episodes: Episode[];
  sourceEpisodeIds: EpisodeId[];
  missingEpisodeIds: EpisodeId[];
}> {
  if (target.type === "episode") {
    return {
      episodes: [target.content],
      sourceEpisodeIds: [target.content.id],
      missingEpisodeIds: [],
    };
  }

  const sourceEpisodeIds = uniqueEpisodeIds(
    target.type === "semantic_node"
      ? target.content.source_episode_ids
      : target.content.evidence_episode_ids,
  );
  const episodes = await ctx.episodicRepository.getMany(sourceEpisodeIds);
  const foundEpisodeIds = new Set(episodes.map((episode) => episode.id));
  const missingEpisodeIds = sourceEpisodeIds.filter((episodeId) => !foundEpisodeIds.has(episodeId));

  return {
    episodes,
    sourceEpisodeIds,
    missingEpisodeIds,
  };
}

export async function resolveTargetSourceBundle(
  target: OverseerSourceTarget,
  ctx: OverseerSourceGroundingContext,
): Promise<OverseerSourceBundle> {
  const sourceEpisodes = await sourceEpisodesForTarget(target, ctx);
  const streamSources = new Map<string, EpisodeId[]>();
  const streamIds = uniqueStreamIds(
    sourceEpisodes.episodes.flatMap((episode) => {
      appendStreamSources(streamSources, episode.id, episode.source_stream_ids);
      return episode.source_stream_ids;
    }),
  );
  const resolvedEntries = await ctx.retrievalPipeline.resolveSourceEntries(streamIds);
  const entries = streamIds.flatMap((streamId) => {
    const entry = resolvedEntries.get(streamId);

    if (entry === undefined) {
      return [];
    }

    return [
      {
        source_episode_ids: uniqueEpisodeIds(streamSources.get(streamId) ?? []),
        entry,
      },
    ];
  });

  return {
    target_type: target.type,
    target_id: target.id,
    source_episode_ids: sourceEpisodes.sourceEpisodeIds,
    source_stream_ids: streamIds,
    source_episodes: sourceEpisodeMetadata(sourceEpisodes.episodes),
    audience_entities: audienceMetadataForEpisodes(sourceEpisodes.episodes, ctx),
    entries,
    missing_episode_ids: sourceEpisodes.missingEpisodeIds,
    missing_stream_ids: streamIds.filter((streamId) => !resolvedEntries.has(streamId)),
  };
}

function entryContent(entry: StreamEntry): string {
  return [
    renderFrameAnomalyAnnotations(entry.frame_anomalies),
    typeof entry.content === "string"
      ? entry.content
      : (JSON.stringify(entry.content) ?? String(entry.content)),
  ]
    .filter(Boolean)
    .join("\n");
}

function formatIdList(ids: readonly string[]): string {
  return ids.length === 0 ? "none" : ids.join(", ");
}

function sourceEpisodeLabels(
  sourceEpisodes: readonly OverseerSourceEpisode[],
): ReadonlyMap<EpisodeId, MemoryDisclosureLabel> {
  return new Map(
    sourceEpisodes.map((episode) => [episode.id, memoryDisclosureLabelFromEpisodeAccess(episode)]),
  );
}

function sourceEntryDisclosureLabel(
  source: OverseerResolvedSourceEntry,
  labelsByEpisodeId: ReadonlyMap<EpisodeId, MemoryDisclosureLabel>,
): MemoryDisclosureLabel {
  if (source.source_episode_ids.length === 0) {
    return unknownMemoryDisclosureLabel();
  }

  return combineMemoryDisclosureLabels(
    source.source_episode_ids.map(
      (episodeId) => labelsByEpisodeId.get(episodeId) ?? unknownMemoryDisclosureLabel(),
    ),
  );
}

export function sourceBundlePromptParts(
  bundle: OverseerSourceBundle,
  contexts?: ReadonlyMap<string, EpisodeEvidenceContext>,
): unknown[] {
  const lines: unknown[] = [
    "Target source grounding:",
    `target_type: ${bundle.target_type}`,
    `target_id: ${bundle.target_id}`,
    `source_episode_ids: ${formatIdList(bundle.source_episode_ids)}`,
    `source_stream_ids: ${formatIdList(bundle.source_stream_ids)}`,
  ];

  if (bundle.source_episodes.length === 0) {
    lines.push("Source episode audience tags: none");
  } else {
    lines.push("Source episode audience tags:");

    for (const episode of bundle.source_episodes) {
      lines.push(
        evidencePromptText(
          `EPISODE episode_id=${episode.id} audience_entity_id=${episode.audience_entity_id ?? "none"} origin_audience_entity_ids=${formatIdList(episode.origin_audience_entity_ids)} shared=${String(episode.shared)}`,
          // An episode target already carries this context on its full record above.
          bundle.target_type === "episode" && bundle.target_id === episode.id
            ? undefined
            : recordEvidenceContext(contexts, { record_type: "episode", record_id: episode.id }),
        ),
      );
    }
  }

  if (bundle.audience_entities.length === 0) {
    lines.push("Audience entity metadata: none");
  } else {
    lines.push("Audience entity metadata:");

    for (const audience of bundle.audience_entities) {
      lines.push(
        `AUDIENCE entity_id=${audience.entity_id} display_name=${JSON.stringify(audience.display_name)} source_episode_ids=${formatIdList(audience.source_episode_ids)}`,
      );
    }
  }

  if (bundle.missing_episode_ids.length > 0) {
    lines.push(
      `PROVENANCE-INSUFFICIENT missing source_episode_ids: ${formatIdList(bundle.missing_episode_ids)}`,
    );
  }

  if (bundle.missing_stream_ids.length > 0) {
    lines.push(
      `PROVENANCE-INSUFFICIENT missing source_stream_ids: ${formatIdList(bundle.missing_stream_ids)}`,
    );
  }

  if (bundle.entries.length === 0) {
    lines.push("Resolved source entries: none");
    return lines;
  }

  lines.push("Resolved source entries:");
  const labelsByEpisodeId = sourceEpisodeLabels(bundle.source_episodes);

  for (const [index, source] of bundle.entries.entries()) {
    const disclosureFields = memoryDisclosurePayloadFields(
      sourceEntryDisclosureLabel(source, labelsByEpisodeId),
    );

    lines.push(
      [
        `SOURCE[${index}] source_episode_ids=${formatIdList(source.source_episode_ids)} session_id=${source.entry.session_id} timestamp=${source.entry.timestamp} timestamp_iso=${new Date(source.entry.timestamp).toISOString()} stream_id=${source.entry.id} kind=${source.entry.kind} disclosure=${JSON.stringify(disclosureFields.disclosure)} disclosure_label=${JSON.stringify(disclosureFields.disclosure_label)}`,
        entryContent(source.entry),
      ].join("\n"),
    );
  }

  return lines;
}

export function renderSourceBundleForPrompt(bundle: OverseerSourceBundle): string {
  return renderEvidencePromptLines(sourceBundlePromptParts(bundle));
}
