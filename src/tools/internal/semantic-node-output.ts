import { z } from "zod";
import {
  memoryDisclosureLabelMetadata,
  memoryDisclosureLabelMetadataSchema,
  type MemoryDisclosureLabel,
  unknownMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { evidencePromptFields } from "../../memory/common/evidence-prompt.js";
import {
  readRecordEvidenceContexts,
  recordEvidenceContext,
  recordEvidenceShape,
  type RecordEvidenceReader,
} from "../../memory/common/record-evidence.js";
import { semanticNodeSchema, type SemanticNode } from "../../memory/semantic/index.js";
import { epochMsToIso } from "../../util/iso-instant.js";

const isoTimestampSchema = z.string().nullable();

export const semanticNodeOutputSchema = semanticNodeSchema.omit({ embedding: true }).extend({
  created_at_iso: isoTimestampSchema,
  updated_at_iso: isoTimestampSchema,
  last_verified_at_iso: isoTimestampSchema,
  superseded_at_iso: isoTimestampSchema,
  annotations: recordEvidenceShape.annotations,
  annotations_omitted: recordEvidenceShape.annotations_omitted,
  self_correction_count: recordEvidenceShape.self_correction_count,
  partial_source_visibility: z.boolean().optional(),
  source_visibility_fraction: z.number().min(0).max(1).optional(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
});

export type SemanticToolNode = SemanticNode & {
  partial_source_visibility?: boolean;
  source_visibility_fraction?: number;
  disclosureLabel?: MemoryDisclosureLabel;
};

export async function renderSemanticNodes(
  nodes: readonly SemanticToolNode[],
  reader: RecordEvidenceReader | undefined,
): Promise<z.infer<typeof semanticNodeOutputSchema>[]> {
  const records = nodes.map((node) => ({
    node,
    target: { record_type: "semantic_node" as const, record_id: node.id },
  }));
  const contexts = await readRecordEvidenceContexts(
    reader,
    records.map(({ target }) => target),
    {
      readLoadedText: ({ record_id }) => nodes.find(({ id }) => id === record_id)?.description,
    },
  );

  return records.map(({ node, target }) => ({
    id: node.id,
    kind: node.kind,
    label: node.label,
    description: node.description,
    domain: node.domain,
    aliases: node.aliases,
    observation_metadata: node.observation_metadata,
    confidence: node.confidence,
    source_episode_ids: node.source_episode_ids,
    created_at: node.created_at,
    created_at_iso: epochMsToIso(node.created_at),
    updated_at: node.updated_at,
    updated_at_iso: epochMsToIso(node.updated_at),
    last_verified_at: node.last_verified_at,
    last_verified_at_iso: epochMsToIso(node.last_verified_at),
    archived: node.archived,
    superseded_by: node.superseded_by,
    status: node.status,
    // superseded_by only carries a node id; corrections also land as edge or
    // stream-entry refs, so a read without it reports the status without the
    // handle that would resolve what did it.
    corrected_by: node.corrected_by,
    superseded_at: node.superseded_at,
    superseded_at_iso: epochMsToIso(node.superseded_at),
    ...(node.partial_source_visibility === undefined
      ? {}
      : { partial_source_visibility: node.partial_source_visibility }),
    ...(node.source_visibility_fraction === undefined
      ? {}
      : { source_visibility_fraction: node.source_visibility_fraction }),
    disclosure_label: memoryDisclosureLabelMetadata(
      node.disclosureLabel ?? unknownMemoryDisclosureLabel(),
    ),
    ...evidencePromptFields(recordEvidenceContext(contexts, target)),
  }));
}
