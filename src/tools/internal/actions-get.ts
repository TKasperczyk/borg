import { z } from "zod";

import {
  resolveSpeakerDisplayName,
  type SpeakerEntityRepository,
} from "../../cognition/speaker-tags.js";
import {
  ACTION_STATE_METADATA,
  ACTION_STATES,
  actionIdSchema,
  actionRecordSchema,
  actionRecordUpdateSchema,
  actionStateDisposition,
  type ActionRecord,
  type ActionRepository,
  type ActionStateTimestampField,
} from "../../memory/actions/index.js";
import { memoryDisclosureLabelMetadataSchema } from "../../memory/common/disclosure-label.js";
import {
  actionMemoryDisclosureLabel,
  memoryDisclosurePayloadFields,
} from "../../memory/common/disclosure-serializers.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import type { ToolDefinition } from "../dispatcher.js";
import { GOAL_GET_TOOL_NAME } from "./goals-get.js";
import { OPEN_QUESTION_GET_TOOL_NAME } from "./open-questions-get.js";

export const ACTION_GET_TOOL_NAME = "tool.actions.get";
export const ACTION_GET_TOOL_MENU_SUMMARY =
  "Read one action record by its act_ id, in any state, archived included, with its full description, its state and when it entered each state, actor and audience, goal and open question links, source ids, disclosure label, and the updates my action pass recorded on it, in time order.";

// The page shows a record's five newest updates; a read by id shows up to twenty, newest kept.
export const ACTION_GET_UPDATE_LIMIT = 20;

// Every stored instant comes back as stored and with an ISO sibling, so the reader can compare
// either form. The state stamps follow the state table, so a new state brings its stamp along.
type StampKey = "created_at" | "updated_at" | ActionStateTimestampField | "last_referenced_at_ms";
type StampFields = { [K in StampKey]: number | null } & {
  [K in StampKey as `${K}_iso`]: string | null;
};
const STAMP_KEYS: readonly StampKey[] = [
  "created_at",
  "updated_at",
  ...ACTION_STATES.map((state) => ACTION_STATE_METADATA[state].timestamp_field),
  "last_referenced_at_ms",
];

const isoTimeSchema = z.iso.datetime();
const storedStampSchema = z.number().nullable();
const isoStampSchema = isoTimeSchema.nullable();
const stampShape = Object.fromEntries(
  STAMP_KEYS.flatMap((key) => [
    [key, storedStampSchema],
    [`${key}_iso`, isoStampSchema],
  ]),
) as { [K in StampKey]: typeof storedStampSchema } & {
  [K in StampKey as `${K}_iso`]: typeof isoStampSchema;
};

function stampFields(record: ActionRecord): StampFields {
  return Object.fromEntries(
    STAMP_KEYS.flatMap((key) => [
      [key, record[key] ?? null],
      [`${key}_iso`, epochMsToIso(record[key])],
    ]),
  ) as StampFields;
}

const inputSchema = z.object({ action_id: actionIdSchema }).strict();
const disclosureShape = {
  disclosure: z.string(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
};
const updateSchema = actionRecordUpdateSchema
  .pick({
    timestamp: true,
    from_state: true,
    to_state: true,
    text: true,
    turn_id: true,
    source_stream_entry_ids: true,
  })
  .extend({ timestamp_iso: isoTimeSchema, ...disclosureShape });
// Stored fields keep the store's own schemas; keys are listed in output order.
const stored = actionRecordSchema.shape;
const outputSchema = z.object({
  action: z
    .object({
      id: stored.id,
      state: stored.state,
      state_disposition: z.string(),
      description: stored.description,
      actor: stored.actor,
      actor_display_name: z.string().nullable(),
      audience_entity_id: stored.audience_entity_id,
      audience_display_name: z.string().nullable(),
      confidence: stored.confidence,
      goal_id: stored.goal_id,
      goal_link_basis: stored.goal_link_basis,
      open_question_id: stored.open_question_id,
      session_scope: stored.session_scope,
      session_anchor_id: stored.session_anchor_id,
      canonicalized_by_artifact_entry_id: stored.canonicalized_by_artifact_entry_id,
      provenance_episode_ids: stored.provenance_episode_ids,
      provenance_stream_entry_ids: stored.provenance_stream_entry_ids,
      origin_stream_entry_ids: stored.origin_stream_entry_ids,
      ...stampShape,
      ...disclosureShape,
      update_count: z.number().int().nonnegative(),
      updates_omitted: z.number().int().nonnegative(),
      updates: z.array(updateSchema),
    })
    .nullable(),
});

export function createActionsGetTool(options: {
  actionRepository: Pick<ActionRepository, "get" | "readUpdateHistory">;
  entityRepository: SpeakerEntityRepository;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: ACTION_GET_TOOL_NAME,
    description:
      ACTION_GET_TOOL_MENU_SUMMARY +
      " Each stored time comes as epoch milliseconds under the store's own name with an ISO sibling ending in _iso. considering_at through unknown_at are the state times: each is the latest time the record was stamped into that state, null if it never was." +
      " state_disposition says what the state means for the record: open, closed by outcome, closed by choice to decline, or closed without an outcome (expired and archived)." +
      " actor is borg when the action is mine, a participant's entity id, or user for a participant the record did not identify; actor_display_name and audience_display_name are the entities' names, null when there is no entity to name." +
      " goal_link_basis is extractor when my action pass chose goal_id for this record, unlinked when my post-turn reflector wrote the record without a goal, and null when goal_id, if any, was taken from the turn's goal the older way." +
      " session_scope, when set, says the action was meant for the session it was recorded in (current_session) or the one after it (next_session); session_anchor_id is the session it was recorded in." +
      " canonicalized_by_artifact_entry_id is the shared-state entry whose change last wrote this record. last_referenced_at_ms is the last time a turn referred to it." +
      " origin_stream_entry_ids are the stream entries the record was first made from, null where the store did not keep them; provenance_stream_entry_ids also gathers the entries of every later update." +
      ` updates are the rows the store adds when a later turn's action pass or a shared-state change continues this record, oldest first: the state before and after, the wording that write gave (it does not replace the description), the turn id, the stream entries it came from, and the row's own disclosure label. A state change written any other way, such as a completion through the record's lifecycle, expiry or archiving, adds no row, and a record made in its current state has none, so the state times can name states the updates do not. update_count counts every row; updates holds the newest ${ACTION_GET_UPDATE_LIMIT}, and updates_omitted counts the older rows left out.` +
      " disclosure labels the record and its description; each update carries its own." +
      ` Open goal_id with ${GOAL_GET_TOOL_NAME}, open_question_id with ${OPEN_QUESTION_GET_TOOL_NAME}, provenance_episode_ids with tool.episodic.get, and the stream entry ids with tool.stream.get.` +
      " A null action means no action record has that id.",
    menuSummary: ACTION_GET_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [{ path: "action_id", kinds: ["action"] }],
    outputSchema,
    async invoke(input) {
      const record = options.actionRepository.get(input.action_id);
      if (record === null) return { action: null };
      const history = options.actionRepository.readUpdateHistory(
        record.id,
        ACTION_GET_UPDATE_LIMIT,
      );
      return {
        action: {
          id: record.id,
          state: record.state,
          state_disposition: actionStateDisposition(record.state),
          description: record.description,
          actor: record.actor,
          actor_display_name:
            record.actor === "borg" || record.actor === "user"
              ? null
              : resolveSpeakerDisplayName(options.entityRepository, record.actor),
          audience_entity_id: record.audience_entity_id,
          audience_display_name: resolveSpeakerDisplayName(
            options.entityRepository,
            record.audience_entity_id,
          ),
          confidence: record.confidence,
          goal_id: record.goal_id,
          goal_link_basis: record.goal_link_basis ?? null,
          open_question_id: record.open_question_id,
          session_scope: record.session_scope,
          session_anchor_id: record.session_anchor_id,
          canonicalized_by_artifact_entry_id: record.canonicalized_by_artifact_entry_id ?? null,
          provenance_episode_ids: record.provenance_episode_ids,
          provenance_stream_entry_ids: record.provenance_stream_entry_ids,
          origin_stream_entry_ids: record.origin_stream_entry_ids ?? null,
          ...stampFields(record),
          ...memoryDisclosurePayloadFields(actionMemoryDisclosureLabel(record)),
          update_count: history.total,
          updates_omitted: history.total - history.updates.length,
          // The repository reads newest first so the cap keeps the latest rows; shown oldest first.
          updates: [...history.updates].reverse().map((update) => ({
            timestamp: update.timestamp,
            timestamp_iso: new Date(update.timestamp).toISOString(),
            from_state: update.from_state,
            to_state: update.to_state,
            text: update.text,
            turn_id: update.turn_id,
            source_stream_entry_ids: update.source_stream_entry_ids,
            ...memoryDisclosurePayloadFields(update.disclosure_label),
          })),
        },
      };
    },
  };
}
