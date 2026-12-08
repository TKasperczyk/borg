import { z } from "zod";
import {
  renderRecordEvidenceObject,
  type RecordEvidenceReader,
} from "../../memory/common/record-evidence.js";
import { EVIDENCE_GUIDANCE } from "../../memory/common/evidence-prompt.js";

import {
  semanticEdgeSchema,
  semanticNodeIdSchema,
  semanticRelationSchema,
  semanticWalkDirectionSchema,
  type SemanticWalkOptions,
  type SemanticWalkStep,
} from "../../memory/semantic/index.js";
import { memoryDisclosureLabelMetadataSchema } from "../../memory/common/disclosure-label.js";
import {
  memoryDisclosureLabelMetadata,
  type MemoryDisclosureLabel,
  unknownMemoryDisclosureLabel,
} from "../../retrieval/index.js";
import type { ToolDefinition, ToolInvocationContext } from "../dispatcher.js";
import {
  renderSemanticNodes,
  semanticNodeOutputSchema,
  type SemanticToolNode,
} from "./semantic-node-output.js";

const semanticWalkInputSchema = z.object({
  node_id: semanticNodeIdSchema,
  relation: semanticRelationSchema,
  direction: semanticWalkDirectionSchema
    .optional()
    .describe("Direction relative to node_id. Omit to use the relation's default."),
  depth: z.number().int().positive().max(4).optional(),
  maxNodes: z.number().int().positive().max(32).optional(),
  asOf: z.number().finite().optional(),
});

const semanticWalkEdgeOutputSchema = semanticEdgeSchema.extend({
  disclosure_label: memoryDisclosureLabelMetadataSchema,
});

const semanticWalkOutputSchema = z.object({
  evidence_guidance: z.string().optional(),
  steps: z.array(
    z.object({
      node: semanticNodeOutputSchema,
      edgePath: z.array(semanticWalkEdgeOutputSchema),
    }),
  ),
});

type SemanticWalkEdgeWithDisclosure = SemanticWalkStep["edgePath"][number] & {
  disclosureLabel?: MemoryDisclosureLabel;
};

type SemanticWalkStepWithDisclosure = Omit<SemanticWalkStep, "node" | "edgePath"> & {
  node: SemanticToolNode;
  edgePath: SemanticWalkEdgeWithDisclosure[];
};

function toSemanticWalkEdgeOutput(
  edge: SemanticWalkEdgeWithDisclosure,
): z.infer<typeof semanticWalkEdgeOutputSchema> {
  const { disclosureLabel, ...edgeFields } = edge;

  return {
    ...edgeFields,
    disclosure_label: memoryDisclosureLabelMetadata(
      disclosureLabel ?? unknownMemoryDisclosureLabel(),
    ),
  };
}

export type SemanticWalkToolOptions = {
  recordEvidenceReader?: RecordEvidenceReader;
  walkGraph: (
    fromId: z.infer<typeof semanticWalkInputSchema>["node_id"],
    options?: SemanticWalkOptions,
    context?: ToolInvocationContext,
  ) => Promise<SemanticWalkStepWithDisclosure[]>;
};

export function createSemanticWalkTool(
  options: SemanticWalkToolOptions,
): ToolDefinition<
  z.infer<typeof semanticWalkInputSchema>,
  z.infer<typeof semanticWalkOutputSchema>
> {
  return {
    name: "tool.semantic.walk",
    description:
      "Walk the semantic graph from a node across one relation family. Returns the nodes reached, not the start node; tool.semantic.get reads a node by id.",
    menuSummary: "Walk semantic memory from a known node.",
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    // Vector search over the Lance index; between compactions fragment counts
    // climb into the hundreds and honest queries exceed the 5s dispatcher
    // default (observed live: seven consecutive ~5s timeouts across two days).
    timeoutClass: "search",
    inputSchema: semanticWalkInputSchema,
    recordIdInputs: [{ path: "node_id", kinds: ["semantic_node"] }],
    outputSchema: semanticWalkOutputSchema,
    async invoke(input, context) {
      const steps = await options.walkGraph(
        input.node_id,
        {
          relations: [input.relation],
          direction: input.direction,
          depth: input.depth ?? 2,
          maxNodes: input.maxNodes ?? 16,
          asOf: input.asOf,
        },
        context,
      );

      const nodes = await renderSemanticNodes(
        steps.map(({ node }) => node),
        options.recordEvidenceReader,
      );
      return renderRecordEvidenceObject({
        evidence_guidance: EVIDENCE_GUIDANCE,
        steps: steps.map((step, index) => ({
          node: nodes[index]!,
          edgePath: step.edgePath.map(toSemanticWalkEdgeOutput),
        })),
      });
    },
  };
}
