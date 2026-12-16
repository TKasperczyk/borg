import { z } from "zod";
import type { EpisodeId, SemanticNodeId } from "../../util/ids.js";
import type { TurnTracer } from "../../tracing/tracer.js";
import {
  annotationTargetKey,
  recordCorrectionTargetSchema,
  type AnnotationTarget,
} from "../identity/annotations.js";
import {
  memoryDisclosureLabelFromEpisodeAccess,
  memoryDisclosureLabelMetadataSchema,
  type MemoryDisclosureLabel,
} from "./disclosure-label.js";
import {
  renderSelectedAnnotations,
  selectAnnotationPromptRows,
  type AnnotationPromptOptions,
} from "./annotation-projection.js";
import type { EpisodeEvidenceReader } from "./episode-evidence.js";
import type { SemanticNodeRepository } from "../semantic/repository.js";
import {
  INHERITED_CORRECTION_GUIDANCE,
  MAX_EVIDENCE_ANNOTATIONS_PER_RECORD,
  renderEvidencePromptJson,
  type AnnotationPromptFields,
  type EpisodeEvidenceContext,
} from "./evidence-prompt.js";

export type RecordEvidenceReader = Pick<EpisodeEvidenceReader, "identityEventRepository"> & {
  episodicRepository?: Pick<EpisodeEvidenceReader["episodicRepository"], "getLifecycleMany"> &
    Partial<
      Pick<
        EpisodeEvidenceReader["episodicRepository"],
        "getMany" | "getConsolidationFamilySourceIds"
      >
    >;
  semanticNodeRepository?: Pick<SemanticNodeRepository, "getMany">;
  tracer?: TurnTracer;
};

export const RECORD_ANNOTATION_GUIDANCE =
  "Annotations are audited corrections attached to a record after it was written.";
export const recordEvidenceShape = {
  lifecycle: z.enum(["archived", "inactive", "unknown"]).optional(),
  annotations: z
    .array(
      z.object({
        text: z.string(),
        written_at: z.string().optional(),
        authority: z.string().nullable(),
        author: z.literal("borg").optional(),
        seq: z.number().int().positive().optional(),
        targets_correction_seq: z.number().int().positive().optional(),
        original_record: recordCorrectionTargetSchema.optional(),
        attached_to: recordCorrectionTargetSchema.optional(),
        target_ids: z.array(z.string()).optional(),
        target_changed: z.boolean().nullable().optional(),
        quoted_span_present: z.boolean().nullable().optional(),
        disclosure: z.string().optional(),
        disclosure_label: memoryDisclosureLabelMetadataSchema.optional(),
      }),
    )
    .optional(),
  annotations_omitted: z.number().int().nonnegative().optional(),
  self_correction_count: z.number().int().positive().optional(),
  inherited_correction_guidance: z.literal(INHERITED_CORRECTION_GUIDANCE).optional(),
};

/** Tool schemas validate the fully bounded model-facing object, never the internal marker. */
export function renderRecordEvidenceObject<T extends Record<string, unknown>>(
  payload: T,
): Omit<T, "evidence_guidance"> & { evidence_guidance?: string } {
  return JSON.parse(
    renderEvidencePromptJson(payload, { compact: true, guidance: RECORD_ANNOTATION_GUIDANCE }),
  );
}

type RecordEvidenceOptions = AnnotationPromptOptions & {
  readLoadedText?: (target: AnnotationTarget) => string | undefined;
  includeFamilyCorrections?: boolean;
};

/** Source events retain their exact targets. Family links only extend the current version's read. */
export async function readRecordAnnotationContexts(
  reader: RecordEvidenceReader | undefined,
  targets: readonly AnnotationTarget[],
  options: RecordEvidenceOptions = {},
): Promise<Map<string, AnnotationPromptFields>> {
  if (reader === undefined || targets.length === 0) return new Map();
  const familySources =
    options.includeFamilyCorrections === false
      ? undefined
      : reader.episodicRepository?.getConsolidationFamilySourceIds?.(
          targets
            .filter((target) => target.record_type === "episode")
            .map((target) => target.record_id as EpisodeId),
        );
  const episodeTarget = (record_id: EpisodeId): AnnotationTarget => ({
    record_type: "episode",
    record_id,
  });
  const sources = [...(familySources?.values() ?? [])].flat().map(episodeTarget);
  const byTarget = new Map(
    reader.identityEventRepository
      .listAnnotationsForTargets([...targets, ...sources])
      .map((target) => [annotationTargetKey(target), target.annotations]),
  );
  const requested = new Map(targets.map((target) => [annotationTargetKey(target), target]));
  const selections = [...requested].map(([key, target]) => {
    const exact = byTarget.get(key) ?? [];
    const own = selectAnnotationPromptRows(exact, options);
    const seen = new Set(exact.map((annotation) => annotation.stream_entry_id));
    const inherited = (
      target.record_type === "episode"
        ? (familySources?.get(target.record_id as EpisodeId) ?? [])
        : []
    )
      .map(episodeTarget)
      .flatMap((origin) =>
        (byTarget.get(annotationTargetKey(origin)) ?? []).flatMap((annotation) => {
          if (seen.has(annotation.stream_entry_id)) return [];
          seen.add(annotation.stream_entry_id);
          return [{ ...annotation, original_record: origin }];
        }),
      );
    if (inherited.length === 0) return { target, selection: own };
    inherited.sort((a, b) => (b.written_at ?? 0) - (a.written_at ?? 0));
    const inheritedSelection = selectAnnotationPromptRows(inherited, {
      ...options,
      maxAnnotations:
        (options.maxAnnotations ?? MAX_EVIDENCE_ANNOTATIONS_PER_RECORD) - own.selected.length,
    });
    return {
      target,
      selection: {
        ...own,
        selected: [...own.selected, ...inheritedSelection.selected],
        totalCount: own.totalCount + inheritedSelection.totalCount,
        selfCorrectionCount: own.selfCorrectionCount + inheritedSelection.selfCorrectionCount,
      },
    };
  });
  const texts = new Map<string, string>();
  const episodeLabels = new Map<string, MemoryDisclosureLabel>();
  const episodeIds = new Set<EpisodeId>();
  const nodeIds = new Set<SemanticNodeId>();
  for (const { selection } of selections) {
    for (const row of selection.selected) {
      if (row.self_correction === undefined) {
        if (row.original_record !== undefined)
          episodeIds.add(row.original_record.record_id as EpisodeId);
        continue;
      }
      const source = row.self_correction.original_record;
      const loaded = options.readLoadedText?.(source);
      if (loaded !== undefined) texts.set(annotationTargetKey(source), loaded);
      else if (source.record_type === "episode") episodeIds.add(source.record_id as EpisodeId);
      else if (source.record_type === "semantic_node")
        nodeIds.add(source.record_id as SemanticNodeId);
    }
  }
  if (episodeIds.size > 0 || nodeIds.size > 0) {
    const [episodeRows, nodeRows] = await Promise.allSettled([
      (async () =>
        episodeIds.size === 0
          ? []
          : (reader.episodicRepository?.getMany?.([...episodeIds]) ?? []))(),
      (async () =>
        nodeIds.size === 0
          ? []
          : (reader.semanticNodeRepository?.getMany([...nodeIds], { includeArchived: true }) ??
            []))(),
    ]);
    for (const episode of episodeRows.status === "fulfilled" ? episodeRows.value : []) {
      const key = annotationTargetKey(episodeTarget(episode.id));
      if (!texts.has(key)) texts.set(key, episode.narrative);
      episodeLabels.set(episode.id, memoryDisclosureLabelFromEpisodeAccess(episode));
    }
    for (const node of nodeRows.status === "fulfilled" ? nodeRows.value : []) {
      if (node !== null)
        texts.set(
          annotationTargetKey({ record_type: "semantic_node", record_id: node.id }),
          node.description,
        );
    }
    if (
      reader.tracer?.enabled === true &&
      (episodeRows.status === "rejected" || nodeRows.status === "rejected")
    ) {
      reader.tracer.emit("memory.annotations.body_lookup_failed", {
        turnId: "memory-annotation-read",
        counts_by_reason: {
          ...(episodeRows.status === "rejected" ? { episode: episodeIds.size } : {}),
          ...(nodeRows.status === "rejected" ? { semantic_node: nodeIds.size } : {}),
        },
      });
    }
  }
  return new Map(
    selections.flatMap(({ target, selection }) => {
      const key = annotationTargetKey(target);
      const annotations = renderSelectedAnnotations(
        selection,
        (row) => texts.get(annotationTargetKey(row.self_correction?.original_record ?? target)),
        (source) => episodeLabels.get(source.record_id),
        target.record_type === "episode" && familySources?.has(target.record_id as EpisodeId)
          ? target
          : undefined,
      );
      return Object.keys(annotations).length === 0 ? [] : [[key, annotations]];
    }),
  );
}

export async function readRecordEvidenceContexts(
  reader: RecordEvidenceReader | undefined,
  targets: readonly AnnotationTarget[],
  options: RecordEvidenceOptions = {},
): Promise<Map<string, EpisodeEvidenceContext>> {
  if (reader === undefined || targets.length === 0) return new Map();
  const lifecycle = reader.episodicRepository?.getLifecycleMany(
    targets
      .filter((target) => target.record_type === "episode")
      .map((target) => target.record_id as EpisodeId),
  );
  const annotations = await readRecordAnnotationContexts(reader, targets, options);
  return new Map(
    targets.flatMap((target) => {
      const key = annotationTargetKey(target);
      const status =
        target.record_type === "episode"
          ? lifecycle?.get(target.record_id as EpisodeId)
          : undefined;
      const context: EpisodeEvidenceContext = {
        ...(status === undefined || status === "active" ? {} : { lifecycle: status }),
        ...annotations.get(key),
      };
      return Object.keys(context).length === 0 ? [] : [[key, context]];
    }),
  );
}

export function recordEvidenceContext(
  contexts: ReadonlyMap<string, EpisodeEvidenceContext> | undefined,
  target: AnnotationTarget | undefined,
): EpisodeEvidenceContext | undefined {
  return target === undefined ? undefined : contexts?.get(annotationTargetKey(target));
}
