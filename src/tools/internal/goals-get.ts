import { z } from "zod";

import type { ExecutiveStepsRepository } from "../../executive/index.js";
import { executiveStepSchema } from "../../executive/types.js";
import {
  memoryDisclosureLabelMetadataSchema,
  type MemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import {
  goalBlockRecordSchema,
  goalBlockStateFields,
  goalIdSchema,
  goalSchema,
  goalSourceStreamEntryIdSchema,
  type GoalRecord,
  type GoalsRepository,
} from "../../memory/self/index.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import { utf16SafePrefixEnd, utf16SafeSuffixStart } from "../../util/utf16-boundary.js";
import type { ToolDefinition } from "../dispatcher.js";

export const GOAL_GET_TOOL_NAME = "tool.goals.get";
export const GOAL_GET_TOOL_MENU_SUMMARY =
  "Read one of my goals by its goal id (i on goal and goal_detail rows, g on next_step rows), in any status, with its full description and terminal condition, block history, next step, disclosure label, and progress notes from the newest part back.";

export const GOAL_PROGRESS_NOTES_PAGE_CHARS = 4_000;

const inputSchema = z
  .object({
    goal_id: goalIdSchema,
    progress_notes_cursor: z.number().int().positive().optional(),
  })
  .strict();
const isoTimeSchema = z.iso.datetime();
const disclosureShape = {
  disclosure: z.string(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
};
const outputSchema = z.object({
  goal: goalSchema
    .pick({
      id: true,
      record_version: true,
      status: true,
      description: true,
      terminal_condition: true,
      priority: true,
      counterparty_entity_id: true,
      owner_entity_id: true,
      audience_entity_id: true,
      block_history: true,
    })
    .extend({
      created_at: isoTimeSchema,
      last_progress_ts: isoTimeSchema.nullable(),
      target_at: isoTimeSchema.nullable(),
      target_assigned_at: isoTimeSchema.nullable(),
      source_stream_entry_ids: z.array(goalSourceStreamEntryIdSchema),
      block: goalBlockRecordSchema.nullable(),
      next_step: executiveStepSchema
        .pick({ id: true, kind: true, status: true, description: true })
        .extend({
          due_at: isoTimeSchema.nullable(),
          last_attempt_ts: isoTimeSchema.nullable(),
          ...disclosureShape,
        })
        .nullable(),
      progress_notes: z.string().max(GOAL_PROGRESS_NOTES_PAGE_CHARS).nullable(),
      progress_notes_total_chars: z.number().int().nonnegative(),
      progress_notes_next_cursor: z.number().int().positive().nullable(),
      ...disclosureShape,
    })
    .nullable(),
});

// Notes are normally appended at the end, so a page ends at the cursor (the end of the text by
// default) and the next page ends where this one starts. Offsets count from the start of the
// text, so they stay valid while entries are appended, though not across a write that replaces it.
function progressNotesPage(notes: string | null, cursor: number | undefined) {
  const text = notes ?? "";
  const end = utf16SafePrefixEnd(text, cursor ?? text.length);
  const start = utf16SafeSuffixStart(text, end - GOAL_PROGRESS_NOTES_PAGE_CHARS);
  return {
    progress_notes: notes === null ? null : text.slice(start, end),
    progress_notes_total_chars: text.length,
    progress_notes_next_cursor: start > 0 ? start : null,
  };
}

export function createGoalsGetTool(options: {
  goalsRepository: Pick<GoalsRepository, "get">;
  executiveStepsRepository: Pick<ExecutiveStepsRepository, "topOpen">;
  disclosureLabelForGoal: (goal: GoalRecord) => MemoryDisclosureLabel;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: GOAL_GET_TOOL_NAME,
    description:
      GOAL_GET_TOOL_MENU_SUMMARY +
      " created_at, last_progress_ts, target_at and target_assigned_at are ISO times. block is the current block or null; block_history holds every block record, the current one included. next_step is the goal's top open step, doing before queued then by due date, or null. Open source_stream_entry_ids with tool.stream.get." +
      ` progress_notes holds up to ${GOAL_PROGRESS_NOTES_PAGE_CHARS} characters of the notes, ending at progress_notes_cursor, or at the end of the text when no cursor is given or the cursor is past it. progress_notes_total_chars gives the full length.` +
      " progress_notes_next_cursor is where the returned part starts; pass it as progress_notes_cursor to read the part before it. It is null when the returned part begins at the start of the text." +
      " A null goal means no goal has that id.",
    menuSummary: GOAL_GET_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [{ path: "goal_id", kinds: ["goal"] }],
    outputSchema,
    async invoke(input) {
      const goal = options.goalsRepository.get(input.goal_id);
      if (goal === null) return { goal: null };
      const disclosureLabel = options.disclosureLabelForGoal(goal);
      const step = options.executiveStepsRepository.topOpen(goal.id);
      const { block, block_history } = goalBlockStateFields(goal);
      return {
        goal: {
          id: goal.id,
          record_version: goal.record_version,
          status: goal.status,
          description: goal.description,
          terminal_condition: goal.terminal_condition,
          priority: goal.priority,
          created_at: new Date(goal.created_at).toISOString(),
          last_progress_ts: epochMsToIso(goal.last_progress_ts),
          target_at: epochMsToIso(goal.target_at),
          target_assigned_at: epochMsToIso(goal.target_assigned_at),
          counterparty_entity_id: goal.counterparty_entity_id ?? null,
          owner_entity_id: goal.owner_entity_id ?? null,
          audience_entity_id: goal.audience_entity_id,
          source_stream_entry_ids: goal.source_stream_entry_ids ?? [],
          block,
          block_history,
          next_step:
            step === null
              ? null
              : {
                  id: step.id,
                  kind: step.kind,
                  status: step.status,
                  description: step.description,
                  due_at: epochMsToIso(step.due_at),
                  last_attempt_ts: epochMsToIso(step.last_attempt_ts),
                  ...memoryDisclosurePayloadFields(disclosureLabel),
                },
          ...progressNotesPage(goal.progress_notes, input.progress_notes_cursor),
          ...memoryDisclosurePayloadFields(disclosureLabel),
        },
      };
    },
  };
}
