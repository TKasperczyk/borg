import { z } from "zod";

import {
  memoryDisclosureLabelMetadataSchema,
  unknownMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import {
  memoryDisclosurePayloadFields,
  openQuestionMemoryDisclosureLabel,
} from "../../memory/common/disclosure-serializers.js";
import type { OfflineProcessName } from "../../contracts/offline-process.js";
import { provenanceSchema } from "../../memory/common/provenance.js";
import type { IdentityService } from "../../memory/identity/index.js";
import {
  OPEN_QUESTION_REFUSAL_STATE_KEY,
  OPEN_QUESTION_REFUSAL_STATE_NOTE,
  openQuestionRefusalState,
} from "../../memory/self/open-question-refusal.js";
import {
  openQuestionReviewFields,
  openQuestionReviewSchema,
} from "../../memory/self/open-question-review.js";
import {
  formatResolutionCorrections,
  resolutionCorrectionPresentationSchema,
} from "../../memory/self/resolution-corrections.js";
import {
  openQuestionIdSchema,
  openQuestionSchema,
  type OpenQuestion,
  type OpenQuestionsRepository,
} from "../../memory/self/index.js";
import { annotateEpochFields, epochMsToIso } from "../../util/iso-instant.js";
import type { ToolDefinition } from "../dispatcher.js";
import { GOAL_GET_TOOL_NAME } from "./goals-get.js";
import { SEMANTIC_GET_TOOL_NAME } from "./semantic-get.js";

export const OPEN_QUESTION_GET_TOOL_NAME = "tool.openQuestions.get";
export const OPEN_QUESTION_GET_TOOL_MENU_SUMMARY =
  "Read one of my open questions by its oq_ id, in any status, with its full text, its full resolution note and every correction to it, how it was resolved or abandoned, its related record ids, its review and refusal state, and disclosure labels.";

const inputSchema = z.object({ open_question_id: openQuestionIdSchema }).strict();
const isoTimeSchema = z.iso.datetime();
const disclosureShape = {
  disclosure: z.string(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
};
const refusalStateSchema = openQuestionSchema
  .pick({
    consecutive_refusals: true,
    last_rumination_attempt_outcome: true,
    last_rumination_attempt_at: true,
    refusal_backoff_until: true,
  })
  .extend({
    last_rumination_attempt_at_iso: isoTimeSchema.optional(),
    refusal_backoff_until_iso: isoTimeSchema.optional(),
  });
// Stored fields keep the store's own schemas; keys are listed in output order, so each label sits
// beside the text it labels.
const stored = openQuestionSchema.shape;
const outputSchema = z.object({
  open_question: z
    .object({
      id: stored.id,
      record_version: stored.record_version,
      status: stored.status,
      source: stored.source,
      urgency: stored.urgency,
      question: stored.question,
      review: openQuestionReviewSchema.optional(),
      goal_id: stored.goal_id,
      audience_entity_id: stored.audience_entity_id,
      related_episode_ids: stored.related_episode_ids,
      related_semantic_node_ids: stored.related_semantic_node_ids,
      provenance: stored.provenance,
      created_at: isoTimeSchema,
      last_touched: isoTimeSchema,
      resolved_at: isoTimeSchema.nullable(),
      resolution_version: stored.resolution_version,
      resolution_note: stored.resolution_note,
      resolution_disclosure: z.string().nullable(),
      resolution_disclosure_label: memoryDisclosureLabelMetadataSchema.nullable(),
      resolution_evidence_episode_ids: stored.resolution_evidence_episode_ids,
      resolution_evidence_stream_entry_ids: stored.resolution_evidence_stream_entry_ids,
      ...resolutionCorrectionPresentationSchema.shape,
      resolved_by_artifact_entry_id: stored.resolved_by_artifact_entry_id,
      abandoned_at: isoTimeSchema.nullable(),
      abandoned_reason: stored.abandoned_reason,
      merged_into: openQuestionIdSchema.nullable(),
      closing_event: z
        .object({
          identity_event_id: z.number().int().positive(),
          action: z.string(),
          occurred_at: isoTimeSchema,
          provenance: provenanceSchema,
          review_item_id: z.number().int().positive().nullable(),
        })
        .nullable(),
      unresolved_rumination_ticks: stored.unresolved_rumination_ticks,
      last_ruminated_at: isoTimeSchema.nullable(),
      recorded_rumination_notes: z.number().int().nonnegative(),
      [OPEN_QUESTION_REFUSAL_STATE_KEY]: refusalStateSchema.optional(),
      ...disclosureShape,
    })
    .nullable(),
});

// Until commit d37aabc5 the store saved a resolution by tool.openQuestions.resolve with the
// reflector's default process, which reads back with no process key, and that commit left the
// older rows as they were. The live service ran the fix from this instant on.
export const OPEN_QUESTION_RESOLVE_WRITER_RECORDED_SINCE = "2026-10-11T18:36Z";

// The offline step that closes the question of a contradiction review it settled.
const REVIEW_RESOLVER_PROCESS = "review-resolver" satisfies OfflineProcessName;

// The stamp each closed status writes, so the write behind it is found by its own recorded values.
const CLOSING_STAMP_KEYS = {
  resolved: "resolved_at",
  abandoned: "abandoned_at",
} as const satisfies Partial<Record<OpenQuestion["status"], keyof OpenQuestion>>;

export function createOpenQuestionsGetTool(options: {
  openQuestionsRepository: Pick<
    OpenQuestionsRepository,
    "get" | "countRuminations" | "mergeTombstonePrimaryId"
  >;
  identityService: Pick<IdentityService, "findStatusTransition">;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  const closingEvent = (question: OpenQuestion) => {
    if (question.status === "open") return null;
    const stampKey = CLOSING_STAMP_KEYS[question.status];
    const stamp = question[stampKey];
    if (stamp === null) return null;
    const event = options.identityService.findStatusTransition({
      recordType: "open_question",
      recordId: question.id,
      status: question.status,
      stampKey,
      stamp,
    });
    return event === null
      ? null
      : {
          identity_event_id: event.id,
          action: event.action,
          occurred_at: new Date(event.ts).toISOString(),
          provenance: event.provenance,
          review_item_id: event.review_item_id,
        };
  };

  return {
    name: OPEN_QUESTION_GET_TOOL_NAME,
    description:
      OPEN_QUESTION_GET_TOOL_MENU_SUMMARY +
      " created_at, last_touched, resolved_at, abandoned_at and last_ruminated_at are ISO times. provenance is how the question was opened, null when the row recorded none." +
      " disclosure labels the record as a whole: on a question whose note has corrections it combines the question's, the note's and the corrections' labels. resolution_disclosure labels the resolution note alone." +
      " The resolution fields hold a value only on a resolved question: resolution_note is the closing note as written; resolution_corrections are the dated corrections appended to it, newest first, each with the span it corrects, its evidence, its writer's path and turn kind, and its own disclosure label, and they and resolution_correction_count are absent when there are none." +
      " closing_event is the logged identity event whose write moved the question into its current resolved or abandoned status, with the writing process in its provenance; it is null on an open question and when that write logged no event." +
      ` A provenance whose process is tool.openQuestions.resolve is my own call to that tool. An online_reflector provenance with no process is my post-turn reflector for writes from ${OPEN_QUESTION_RESOLVE_WRITER_RECORDED_SINCE} on; before that it is either the reflector or my own tool.openQuestions.resolve call, which the store did not then tell apart.` +
      ` An offline provenance whose process is ${REVIEW_RESOLVER_PROCESS} is my offline review step closing the question that a contradiction review opened, once that review is settled as keep_both or dismiss; review_item_id names the review, and the action reads correction_apply, the name the log gives a write made through a review item.` +
      " merged_into names the question this one was merged into as a duplicate; the merge moved its rumination notes there." +
      " The write that resolves a question zeroes unresolved_rumination_ticks and nulls last_ruminated_at, so on a resolved question they describe that write, not whether my offline pass ever worked the question." +
      ` recorded_rumination_notes counts the rumination notes the store holds for this id, which outlive that write; read them with tool.openQuestions.ruminations by this id. Open related_episode_ids and resolution_evidence_episode_ids with tool.episodic.get, resolution_evidence_stream_entry_ids with tool.stream.get, related_semantic_node_ids with ${SEMANTIC_GET_TOOL_NAME}, and goal_id with ${GOAL_GET_TOOL_NAME}.` +
      ` review and ${OPEN_QUESTION_REFUSAL_STATE_KEY} are the objects my dormant-question wake shows for a question, and ${OPEN_QUESTION_REFUSAL_STATE_KEY} is present only while the row holds refusal state. ${OPEN_QUESTION_REFUSAL_STATE_NOTE}` +
      " A null open_question means no question has that id.",
    menuSummary: OPEN_QUESTION_GET_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [{ path: "open_question_id", kinds: ["open_question"] }],
    outputSchema,
    async invoke(input) {
      const question = options.openQuestionsRepository.get(input.open_question_id);
      if (question === null) return { open_question: null };
      const resolutionLabel =
        question.status === "resolved"
          ? memoryDisclosurePayloadFields(
              question.resolution_disclosure_label ?? unknownMemoryDisclosureLabel(),
            )
          : null;
      return {
        open_question: {
          id: question.id,
          record_version: question.record_version,
          status: question.status,
          source: question.source,
          urgency: question.urgency,
          question: question.question,
          ...openQuestionReviewFields(question),
          goal_id: question.goal_id,
          audience_entity_id: question.audience_entity_id,
          related_episode_ids: question.related_episode_ids,
          related_semantic_node_ids: question.related_semantic_node_ids,
          provenance: question.provenance,
          created_at: new Date(question.created_at).toISOString(),
          last_touched: new Date(question.last_touched).toISOString(),
          resolved_at: epochMsToIso(question.resolved_at),
          resolution_version: question.resolution_version ?? null,
          resolution_note: question.resolution_note,
          resolution_disclosure: resolutionLabel?.disclosure ?? null,
          resolution_disclosure_label: resolutionLabel?.disclosure_label ?? null,
          resolution_evidence_episode_ids: question.resolution_evidence_episode_ids,
          resolution_evidence_stream_entry_ids: question.resolution_evidence_stream_entry_ids,
          ...formatResolutionCorrections({
            resolution_corrections: question.resolution_corrections,
          }),
          resolved_by_artifact_entry_id: question.resolved_by_artifact_entry_id ?? null,
          abandoned_at: epochMsToIso(question.abandoned_at),
          abandoned_reason: question.abandoned_reason,
          merged_into: options.openQuestionsRepository.mergeTombstonePrimaryId(question.id),
          closing_event: closingEvent(question),
          unresolved_rumination_ticks: question.unresolved_rumination_ticks,
          last_ruminated_at: epochMsToIso(question.last_ruminated_at),
          recorded_rumination_notes: options.openQuestionsRepository.countRuminations(question.id),
          // The wake's own object, with the ISO siblings the wake adds to its stored stamps.
          ...(annotateEpochFields(openQuestionRefusalState(question)) as {
            [OPEN_QUESTION_REFUSAL_STATE_KEY]?: z.infer<typeof refusalStateSchema>;
          }),
          ...memoryDisclosurePayloadFields(openQuestionMemoryDisclosureLabel(question)),
        },
      };
    },
  };
}
