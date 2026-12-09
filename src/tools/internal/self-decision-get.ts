import { z } from "zod";

import {
  memoryDisclosureLabelMetadataSchema,
  selfPrivateMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import {
  selfDecisionEventIdSchema,
  selfDecisionEventSchema,
  type SelfDecisionRepository,
} from "../../memory/self-decisions/index.js";
import type { ToolDefinition } from "../dispatcher.js";

export const SELF_DECISION_GET_TOOL_NAME = "tool.selfDecisions.get";
export const SELF_DECISION_GET_TOOL_MENU_SUMMARY =
  "Read one of my own decisions by id, with its full summary and rationale, source stream IDs, and self-private disclosure label.";

const inputSchema = z.object({ decision_id: selfDecisionEventIdSchema }).strict();
const outputSchema = z.object({
  decision: selfDecisionEventSchema
    .pick({
      id: true,
      session_id: true,
      origin: true,
      trigger_name: true,
      trigger_type: true,
      decision_summary: true,
      decision_rationale: true,
      decision_acts: true,
      decision_acts_derivation: true,
      source_stream_entry_ids: true,
    })
    .extend({
      occurred_at: z.iso.datetime(),
      disclosure: z.string(),
      disclosure_label: memoryDisclosureLabelMetadataSchema,
    })
    .nullable(),
});

export function createSelfDecisionGetTool(options: {
  selfDecisionRepository: Pick<SelfDecisionRepository, "get">;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: SELF_DECISION_GET_TOOL_NAME,
    description:
      SELF_DECISION_GET_TOOL_MENU_SUMMARY +
      " Pass the selfdec_ id from a decision or cross-session row as decision_id. A null rationale means the record has no stored rationale.",
    menuSummary: SELF_DECISION_GET_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [{ path: "decision_id", kinds: ["self_decision"] }],
    outputSchema,
    async invoke(input) {
      const decision = options.selfDecisionRepository.get(input.decision_id);
      if (decision === null) return { decision: null };
      return {
        decision: {
          id: decision.id,
          session_id: decision.session_id,
          origin: decision.origin,
          trigger_name: decision.trigger_name,
          trigger_type: decision.trigger_type,
          decision_summary: decision.decision_summary,
          decision_rationale: decision.decision_rationale,
          decision_acts: decision.decision_acts,
          decision_acts_derivation: decision.decision_acts_derivation,
          source_stream_entry_ids: decision.source_stream_entry_ids,
          occurred_at: new Date(decision.occurred_at).toISOString(),
          ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
        },
      };
    },
  };
}
