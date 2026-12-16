import type { Episode } from "../episodic/types.js";
import type { EpisodicRepository } from "../episodic/repository.js";
import type { IdentityEventRepository } from "../identity/repository.js";
import { annotationTargetKey } from "../identity/annotations.js";
import { annotationPromptFields, excerpt } from "./annotation-projection.js";
import { readRecordAnnotationContexts } from "./record-evidence.js";
import { memoryDisclosurePayloadFields } from "./disclosure-serializers.js";
import { memoryDisclosureLabelFromEpisodeAccess } from "./disclosure-label.js";

import {
  MAX_EVIDENCE_LINEAGE_EPISODES,
  MAX_EVIDENCE_LINEAGE_EXCERPT_CHARS,
  evidencePromptFields,
  type AnnotationPromptFields,
  type EpisodeEvidenceContext,
} from "./evidence-prompt.js";
export * from "./evidence-prompt.js";
export { annotationPromptFields, type AnnotationPromptOptions } from "./annotation-projection.js";

export type EpisodeWithEvidenceContext = Episode & { evidence_context?: EpisodeEvidenceContext };
export type EpisodeEvidenceReader = {
  episodicRepository: Pick<EpisodicRepository, "getLifecycleMany" | "getMany"> &
    Partial<Pick<EpisodicRepository, "getConsolidationFamilySourceIds">>;
  identityEventRepository: Pick<IdentityEventRepository, "listAnnotationsForTargets">;
};

export function withSemanticNodeEvidenceContext<T extends { id: string; description?: string }>(
  reader: Pick<EpisodeEvidenceReader, "identityEventRepository">,
  nodes: readonly T[],
): Array<T & { evidence_context?: AnnotationPromptFields }> {
  const results = reader.identityEventRepository.listAnnotationsForTargets(
    nodes.map((node) => ({ record_type: "semantic_node", record_id: node.id })),
  );
  const annotations = new Map(results.map((target) => [target.record_id, target.annotations]));
  return nodes.map((node) => {
    const context = annotationPromptFields(annotations.get(node.id) ?? [], {
      currentText: node.description,
    });
    return Object.keys(context).length === 0 ? node : { ...node, evidence_context: context };
  });
}

function lineagePromptRow(
  episode: EpisodeWithEvidenceContext,
): Record<string, unknown> & AnnotationPromptFields {
  return {
    id: episode.id,
    kind: episode.episode_kind ?? "raw",
    span: { start_time: episode.start_time, end_time: episode.end_time },
    excerpt: excerpt(episode.narrative, MAX_EVIDENCE_LINEAGE_EXCERPT_CHARS),
    ...(episode.narrative.length > MAX_EVIDENCE_LINEAGE_EXCERPT_CHARS
      ? { excerpt_truncated: true }
      : {}),
    ...episode.evidence_context,
    ...memoryDisclosurePayloadFields(memoryDisclosureLabelFromEpisodeAccess(episode)),
  };
}

/** Read-only projection. A current family version also shows corrections from its structural sources. */
export async function withEpisodeEvidenceContext(
  reader: EpisodeEvidenceReader,
  episodes: readonly Episode[],
  options: { includeVisibleLineage?: boolean } = {},
): Promise<EpisodeWithEvidenceContext[]> {
  const lineageIds =
    options.includeVisibleLineage === true
      ? episodes
          .filter((episode) => episode.episode_kind === "consolidation_version")
          .flatMap((episode) => episode.lineage.derived_from)
      : [];
  const lifecycle = reader.episodicRepository.getLifecycleMany([
    ...episodes.map((episode) => episode.id),
    ...lineageIds,
  ]);
  const visibleLineageById = new Map(
    episodes.map((episode) => [
      episode.id,
      options.includeVisibleLineage === true &&
      episode.episode_kind === "consolidation_version" &&
      lifecycle.get(episode.id) === "archived"
        ? [...new Set(episode.lineage.derived_from)].filter((id) => lifecycle.get(id) === "active")
        : [],
    ]),
  );
  const selectedLineageIds = [
    ...new Set(
      [...visibleLineageById.values()].flatMap((ids) =>
        ids.slice(0, MAX_EVIDENCE_LINEAGE_EPISODES),
      ),
    ),
  ];
  const lineage =
    selectedLineageIds.length === 0
      ? []
      : await reader.episodicRepository.getMany(selectedLineageIds);
  const byId = new Map([...episodes, ...lineage].map((episode) => [episode.id, episode]));
  const annotations = await readRecordAnnotationContexts(
    reader,
    [...byId.keys()].map((record_id) => ({ record_type: "episode", record_id })),
    { readLoadedText: (target) => byId.get(target.record_id as Episode["id"])?.narrative },
  );
  const decorate = (episode: Episode): EpisodeWithEvidenceContext => {
    const status = lifecycle.get(episode.id) ?? "unknown";
    const context: EpisodeEvidenceContext = {
      ...(status === "active" ? {} : { lifecycle: status }),
      ...annotations.get(annotationTargetKey({ record_type: "episode", record_id: episode.id })),
    };
    return Object.keys(context).length === 0 ? episode : { ...episode, evidence_context: context };
  };
  const lineageById = new Map(lineage.map((episode) => [episode.id, decorate(episode)]));
  return episodes.map((episode) => {
    const decorated = decorate(episode);
    const ids = visibleLineageById.get(episode.id) ?? [];
    if (ids.length > 0) {
      const rows = ids.slice(0, MAX_EVIDENCE_LINEAGE_EPISODES).flatMap((id) => {
        const source = lineageById.get(id);
        return source === undefined ? [] : [lineagePromptRow(source)];
      });
      decorated.evidence_context = {
        ...decorated.evidence_context!,
        visible_lineage: rows,
        ...(ids.length > rows.length ? { lineage_omitted: ids.length - rows.length } : {}),
      };
    }
    return decorated;
  });
}

export function episodeEvidencePromptRow(
  episode: EpisodeWithEvidenceContext,
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    id: episode.id,
    title: episode.title,
    narrative: episode.narrative,
    ...extra,
    ...evidencePromptFields(episode.evidence_context),
    ...memoryDisclosurePayloadFields(memoryDisclosureLabelFromEpisodeAccess(episode)),
  };
}
