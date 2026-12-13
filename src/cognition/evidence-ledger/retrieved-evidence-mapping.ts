import {
  memoryDisclosureInternalUseNote,
  memoryDisclosureLabelMetadata,
  unknownMemoryDisclosureLabel,
  type EvidenceItem,
} from "../../retrieval/index.js";
import { openQuestionReviewFields } from "../../memory/self/open-question-review.js";
import {
  isSemanticEvidenceItem,
  renderEvidenceItemDisclosureLabel,
} from "../evidence-item-disclosure.js";
import {
  combineScopes,
  scopeFromEpisodeIds,
  scopeFromStreamIds,
  type ScopeResolver,
} from "./scope-resolver.js";
import type { EvidenceLedgerSessionScope, EvidenceLedgerSourceType } from "./types.js";
import { occurredAtStateMetadata } from "./entry-metadata.js";

export function rawStreamSourceType(scope: EvidenceLedgerSessionScope): EvidenceLedgerSourceType {
  if (scope === "current_session") {
    return "current_session_stream";
  }

  if (scope === "prior_session") {
    return "prior_session_stream";
  }

  return "system_metadata";
}

export function evidenceItemSourceType(
  item: EvidenceItem,
  scope: EvidenceLedgerSessionScope,
): EvidenceLedgerSourceType {
  if (item.provenance?.attachmentId !== undefined || item.source === "image_perception") {
    return "image_attachment";
  }

  if (item.provenance?.streamIds !== undefined && item.provenance.streamIds.length > 0) {
    return rawStreamSourceType(scope);
  }

  if (item.provenance?.episodeId !== undefined || item.source === "episode") {
    return "episode";
  }

  if (item.provenance?.nodeId !== undefined || item.source === "semantic_node") {
    return "semantic_node";
  }

  if (item.provenance?.edgeId !== undefined || item.source === "semantic_edge") {
    return "semantic_edge";
  }

  if (item.provenance?.commitmentId !== undefined || item.source === "commitment") {
    return "commitment";
  }

  return "system_metadata";
}

export function evidenceItemScope(
  item: EvidenceItem,
  resolver: ScopeResolver,
): EvidenceLedgerSessionScope {
  return combineScopes([
    scopeFromStreamIds(item.provenance?.streamIds, resolver),
    scopeFromEpisodeIds(
      [
        ...(item.provenance?.episodeId === undefined ? [] : [item.provenance.episodeId]),
        ...(item.source_episode_ids ?? []),
      ],
      resolver,
    ),
  ]);
}

export function evidenceItemState(item: EvidenceItem): string {
  const parts = [
    `score=${item.score.toFixed(2)}`,
    `intent=${item.recallIntentId}`,
    item.matchedTerms.length === 0 ? null : `terms=${item.matchedTerms.join(", ")}`,
    item.source_episode_ids === undefined || item.source_episode_ids.length === 0
      ? null
      : `sources=${item.source_episode_ids.slice(0, 3).join(", ")}`,
    item.partial_source_visibility === true ? "partial_sources=true" : null,
    item.source_visibility_fraction === undefined
      ? null
      : `visible_fraction=${item.source_visibility_fraction.toFixed(2)}`,
    item.imageUnavailableReason === undefined
      ? null
      : `image_unavailable=${item.imageUnavailableReason}`,
    renderEvidenceItemDisclosureLabel(item),
  ].filter((part): part is string => part !== null);

  return parts.join(" ");
}

function evidenceItemDisclosureNote(item: EvidenceItem): string {
  return memoryDisclosureInternalUseNote(
    isSemanticEvidenceItem(item) ? "semantic_source" : "memory",
  );
}

// The instant a row holding one stream entry's text, or one episode, prints as occurred_at. Rows
// the item carries neither for (a join of entries, a semantic record, a commitment) stay undated.
export function evidenceItemOccurredAtMs(item: EvidenceItem): number | undefined {
  return item.streamEntryAtMs ?? item.episodeEndAtMs;
}

export function evidenceItemProvenanceMetadata(
  item: EvidenceItem,
  nowMs: number | undefined,
): Record<string, unknown> | undefined {
  const provenance = item.provenance;
  const disclosureLabel = item.disclosureLabel ?? unknownMemoryDisclosureLabel();
  const occurredAt = occurredAtStateMetadata(evidenceItemOccurredAtMs(item), nowMs);

  if (provenance === undefined) {
    return {
      ...openQuestionReviewFields(item),
      ...occurredAt,
      disclosure_label: memoryDisclosureLabelMetadata(disclosureLabel),
      disclosure_note: evidenceItemDisclosureNote(item),
    };
  }

  return {
    ...openQuestionReviewFields(item),
    ...(provenance.episodeId === undefined ? {} : { episode_id: provenance.episodeId }),
    ...(provenance.parentEpisodeId === undefined
      ? {}
      : { parent_episode_id: provenance.parentEpisodeId }),
    ...(provenance.nodeId === undefined ? {} : { node_id: provenance.nodeId }),
    ...(provenance.edgeId === undefined ? {} : { edge_id: provenance.edgeId }),
    ...(provenance.commitmentId === undefined ? {} : { commitment_id: provenance.commitmentId }),
    ...(provenance.openQuestionId === undefined
      ? {}
      : { open_question_id: provenance.openQuestionId }),
    ...(provenance.imagePerceptionId === undefined
      ? {}
      : { image_perception_id: provenance.imagePerceptionId }),
    ...(provenance.attachmentId === undefined ? {} : { attachment_id: provenance.attachmentId }),
    ...(item.citationType === undefined ? {} : { citation_type: item.citationType }),
    ...(provenance.streamIds === undefined || provenance.streamIds.length === 0
      ? {}
      : { stream_ids: provenance.streamIds }),
    ...occurredAt,
    disclosure_label: memoryDisclosureLabelMetadata(disclosureLabel),
    ...(disclosureLabel.disclosureClass === "public"
      ? {}
      : { disclosure_note: evidenceItemDisclosureNote(item) }),
  };
}
