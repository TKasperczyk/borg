import { z } from "zod";

import { EVIDENCE_GUIDANCE } from "../../memory/common/evidence-prompt.js";
import {
  renderRecordEvidenceObject,
  type RecordEvidenceReader,
} from "../../memory/common/record-evidence.js";
import {
  semanticEdgeCountSchema,
  semanticNodeIdSchema,
  type SemanticEdgeRepository,
} from "../../memory/semantic/index.js";
import type { SemanticNodeId } from "../../util/ids.js";
import type { ToolDefinition } from "../dispatcher.js";
import {
  renderSemanticNodes,
  semanticNodeOutputSchema,
  type SemanticToolNode,
} from "./semantic-node-output.js";

export const SEMANTIC_GET_TOOL_NAME = "tool.semantic.get";
export const SEMANTIC_GET_TOOL_MENU_SUMMARY =
  "Read a semantic node by id, with its status, disclosure label, and edge counts by relation and direction.";

const inputSchema = z.object({ node_id: semanticNodeIdSchema }).strict();
const outputSchema = z.union([
  z.object({ node: z.null() }),
  z.object({
    evidence_guidance: z.string().optional(),
    node: semanticNodeOutputSchema,
    edge_counts: z.array(semanticEdgeCountSchema),
  }),
]);

export function createSemanticGetTool(options: {
  recordEvidenceReader?: RecordEvidenceReader;
  readNode: (id: SemanticNodeId) => Promise<SemanticToolNode | null>;
  semanticEdgeRepository: Pick<SemanticEdgeRepository, "countByRelationAndDirection">;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: SEMANTIC_GET_TOOL_NAME,
    description:
      SEMANTIC_GET_TOOL_MENU_SUMMARY +
      " Includes archived and corrected nodes. Each edge_counts item gives total_count and valid_count at the time of the read. Pass its relation and direction to tool.semantic.walk when available.",
    menuSummary: SEMANTIC_GET_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    timeoutClass: "search",
    inputSchema,
    recordIdInputs: [{ path: "node_id", kinds: ["semantic_node"] }],
    outputSchema,
    async invoke(input) {
      const node = await options.readNode(input.node_id);
      if (node === null) return { node: null };
      const [renderedNode] = await renderSemanticNodes([node], options.recordEvidenceReader);
      return renderRecordEvidenceObject({
        evidence_guidance: EVIDENCE_GUIDANCE,
        node: renderedNode!,
        edge_counts: options.semanticEdgeRepository.countByRelationAndDirection(node.id),
      });
    },
  };
}
