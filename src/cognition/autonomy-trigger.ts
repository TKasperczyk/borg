import type { ExecutiveGoalScoreBasis } from "../executive/index.js";
import { IDENTITY_EVENT_COGNITION_CHANGE_EXCERPT_MAX_CHARS } from "../memory/identity/index.js";
import { headTailTextExcerpt } from "../util/text-excerpt.js";
import {
  OPEN_QUESTION_REFUSAL_STATE_KEY,
  OPEN_QUESTION_REFUSAL_STATE_NOTE,
} from "../memory/self/open-question-refusal.js";
import { epochMsToIso } from "../util/iso-instant.js";
import { isPlainRecord } from "../util/guards.js";
import { goalIdHelpers, type GoalId } from "../util/ids.js";
import {
  EVIDENCE_GUIDANCE,
  evidencePromptFields,
  renderEvidencePromptJson,
  type EpisodeEvidenceContext,
} from "../memory/common/evidence-prompt.js";
import { RECORD_ANNOTATION_GUIDANCE } from "../memory/common/record-evidence.js";
import {
  formatResolutionCorrections,
  resolutionCorrectionPresentationSchema,
} from "../memory/self/resolution-corrections.js";

/** Exact handles on the primary and retained secondary wake rows; no text matching. */
export function autonomyTriggerGoalIds(payload: Record<string, unknown>): GoalId[] {
  return [
    ...new Set(
      [
        payload,
        ...(Array.isArray(payload.secondary_due_goals) ? payload.secondary_due_goals : []),
      ].flatMap((row) => {
        if (row === null || typeof row !== "object") return [];
        const id = row.selected_goal_id ?? row.goal_id;
        return typeof id === "string" && goalIdHelpers.is(id) ? [id as GoalId] : [];
      }),
    ),
  ];
}

/** Presentation ownership follows each batch row, not every source coalesced into a wake. */
export function executivePresentationGoalIds(
  context: AutonomyTriggerContext | null | undefined,
): Set<GoalId> {
  if (context == null) return new Set();
  const { secondary_due_goals, ...primary } = context.payload;
  const rows = [
    { ...primary, source_name: context.source_name },
    ...(Array.isArray(secondary_due_goals) ? secondary_due_goals : []),
  ];
  return new Set(
    rows.flatMap((row) => {
      if (row === null || typeof row !== "object" || row.source_name !== "executive_focus_due")
        return [];
      return autonomyTriggerGoalIds(row);
    }),
  );
}

export const AUTONOMY_TRIGGER_CONTEXT_MAX_CHARS = 32_000;

export type AutonomyTriggerContext = {
  source_name: string;
  source_type: "trigger" | "condition";
  event_id: string;
  sort_ts: number;
  payload: Record<string, unknown>;
  presentation?: {
    score_basis?: ExecutiveGoalScoreBasis;
  };
};

// sort_ts is rendered as a calendar instant below; every other epoch in a
// trigger payload reaches the model as a bare 13-digit integer, which no amount
// of reasoning turns into a date without in-head arithmetic. f5e54b6 moved the
// write side to calendar dates for exactly this reason -- this is the read side
// of the same argument. Key on the schema's own `_at`/`_ts` naming convention,
// never on the value's magnitude, and add a sibling instead of replacing: the
// raw field stays authoritative and a misnamed non-timestamp costs one ignorable
// key rather than a corrupted one.
function annotateEpochFields(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(annotateEpochFields);
  }

  if (value === null || typeof value !== "object") {
    return value;
  }

  const source = value as Record<string, unknown>;
  const annotated: Record<string, unknown> = {};

  for (const [key, entry] of Object.entries(source)) {
    annotated[key] = annotateEpochFields(entry);

    // A deadline is an instant like the others: without the sibling it reaches the page as a bare
    // thirteen-digit number beside stamps that are spelled out.
    if (!key.endsWith("_at") && !key.endsWith("_ts") && !key.endsWith("_until")) {
      continue;
    }

    const siblingKey = `${key}_iso`;
    const iso = epochMsToIso(entry);

    if (iso !== null && !(siblingKey in source)) {
      annotated[siblingKey] = iso;
    }
  }

  return annotated;
}

// The identity-event log records writes that went through the audited identity
// service; several repository writers bump a record's record_version without
// appending an event (the ruminator's own tick and urgency bookkeeping is the
// routine one). So the newest event for a record reports its values with the
// same confidence whether or not the record was written afterwards -- it
// degrades to stale, not to absent, and nothing on the event marks which. Key on
// the payload key, never on what the events say, and render for an empty array
// too: absence is exactly where the reading is most tempting.
//
// The list is also fetched as the newest ten globally, and the stream it draws
// from is bursty: the curator's trait-decay sweep appends one event per stale
// trait at a single timestamp, tens at a time, several times a day, and batch
// repairs do the same. A ten-row window over a stream that arrives in bursts of
// that size is nearly always a slice of one burst, so it reads as a survey of
// recent identity activity while being a fragment of a single write. Do not fix
// that by filtering event kinds out of the draw -- what is written is what
// happened, and hiding routine writes would make the window lie in the other
// direction. Say what the window is instead; the note below does.
const RECENT_IDENTITY_EVENTS_DOMAIN_NOTE =
  "note on recent_identity_events: this is the log of writes that went through my audited identity path, not every write a record received. Several writers change a record and bump its record_version without appending an event here, so the newest event for a record is not a witness to that record's current state: it reports its own values with the same confidence whether or not something wrote the record afterwards, degrading to stale rather than to absent, and no field on the event says which it is. Each event carries the record_version that write produced, so that number against the record's current version elsewhere is the only check available from here. The list is also the most recent events globally rather than per record, so a record's absence from it is not evidence that the record did not change. This stream arrives in bursts rather than one write at a time: a maintenance sweep or a repair pass appends one event per record it touched, tens of them under a single timestamp, and the routine sweeps far outnumber the writes I would narrate. So these are the newest events, not a sample of recent identity activity, and they are usually a slice of one burst whose own size is not shown here. Equal timestamps across them mean I am looking at one write, not at a period of time.";

function carriesRecentIdentityEvents(payload: Record<string, unknown>): boolean {
  return Array.isArray(payload.recent_identity_events);
}

function carriesTruncatedIdentityEventChange(payload: Record<string, unknown>): boolean {
  if (!Array.isArray(payload.recent_identity_events)) {
    return false;
  }

  return payload.recent_identity_events.some((event) => {
    if (event === null || typeof event !== "object" || Array.isArray(event)) {
      return false;
    }

    const change = (event as Record<string, unknown>).change;
    return (
      change !== null &&
      typeof change === "object" &&
      !Array.isArray(change) &&
      (change as Record<string, unknown>).excerpt_exact === false
    );
  });
}

function autonomyTriggerExcerptNotice(
  maxChars: number,
  source: Record<string, unknown>,
  wholeTextChars?: number,
): string {
  const wholeTexts =
    wholeTextChars === undefined
      ? []
      : [
          presentedQuestionRows(source).some(isQuestionWithText)
            ? "each open question this wake presents gets its text back with everything on its row but its related episodes"
            : null,
          isCarriedThought(source.prior_self_thought)
            ? "prior_self_thought comes back as its whole record"
            : null,
        ].filter((part) => part !== null);
  return (
    `excerpt_notice: borg_autonomy_trigger content is mechanically bounded to ${maxChars} chars; ` +
    `each recent identity event's old-to-new change excerpt is bounded to ${IDENTITY_EVENT_COGNITION_CHANGE_EXCERPT_MAX_CHARS} chars. ` +
    (wholeTexts.length === 0
      ? ""
      : `That bound is fitted first. Then, even where the fit omitted it, ${wholeTexts.join(", and ")}; each text kept whole this way is bounded to ${wholeTextChars} chars on its own, so this block can run past ${maxChars} chars. `) +
    "Head+tail excerpts are not summaries, and omitted characters remain available in the source records."
  );
}

// Disclosure labels stay whole at every depth. So does an open question's id, the handle any
// action on it takes, and its own text: it is the subject of the wake that carries it, and the
// ruminations reader returns question text only beside a note, so for a question with no notes
// an excerpt here can leave it unread. The evidence attached to the question absorbs the cut
// instead.
function keepsWhole(
  record: Record<string, unknown>,
  key: string,
  keepQuestionText: boolean,
): boolean {
  return (
    key === "disclosure" ||
    key === "disclosure_label" ||
    key === "annotations" ||
    key === "annotations_omitted" ||
    key === "self_correction_count" ||
    key === "lifecycle" ||
    (key === "review" && typeof record.open_question_id === "string") ||
    (key === OPEN_QUESTION_REFUSAL_STATE_KEY && typeof record.open_question_id === "string") ||
    (key === "open_question_id" && typeof record.open_question_id === "string") ||
    (keepQuestionText && key === "question" && typeof record.open_question_id === "string")
  );
}

function isPresentedQuestion(value: unknown): value is Record<string, unknown> & {
  related_episodes: unknown[];
} {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    typeof (value as Record<string, unknown>).open_question_id === "string" &&
    Array.isArray((value as Record<string, unknown>).related_episodes)
  );
}

function relatedEpisodeCount(payload: Record<string, unknown>): number {
  return presentedQuestionRows(payload)
    .filter(isPresentedQuestion)
    .reduce((total, question) => total + question.related_episodes.length, 0);
}

// The ids a resolution can cite as evidence: each related episode's own id, its source stream
// entries and its citations.
function relatedEpisodeHandleChars(payload: Record<string, unknown>): number {
  const handles = presentedQuestionRows(payload)
    .filter(isPresentedQuestion)
    .flatMap((question) => question.related_episodes)
    .flatMap((episode) => {
      if (episode === null || typeof episode !== "object" || Array.isArray(episode)) {
        return [];
      }
      const record = episode as Record<string, unknown>;
      const citations = Array.isArray(record.citation_chain) ? record.citation_chain : [];
      return [
        record.id,
        ...(Array.isArray(record.source_stream_ids) ? record.source_stream_ids : []),
        ...citations.map((citation) =>
          citation !== null && typeof citation === "object"
            ? (citation as Record<string, unknown>).id
            : undefined,
        ),
      ];
    });
  return handles.reduce<number>(
    (longest, handle) => (typeof handle === "string" ? Math.max(longest, handle.length) : longest),
    0,
  );
}

// Removes `count` related episodes whole from the end of the payload: the last presented
// question's lowest-ranked episode first, the primary question's last.
function omitTrailingRelatedEpisodes(
  payload: Record<string, unknown>,
  count: number,
): Record<string, unknown> {
  let remaining = count;
  const trim = (question: unknown): unknown => {
    if (remaining === 0 || !isPresentedQuestion(question)) {
      return question;
    }
    const kept = Math.max(0, question.related_episodes.length - remaining);
    remaining -= question.related_episodes.length - kept;
    return { ...question, related_episodes: question.related_episodes.slice(0, kept) };
  };
  const additional = payload.additional_questions;
  return trim(
    Array.isArray(additional)
      ? { ...payload, additional_questions: [...additional].reverse().map(trim).reverse() }
      : payload,
  ) as Record<string, unknown>;
}

// A question's text leaves together with the labels that cover it, the episodes attached to it,
// and what describes it beside the text (its review and its refusal state); its id and scalar
// fields stay. On a page that puts texts back after the fit, all of these but the episodes come
// back with the text, so a row is either read whole or held by its id alone.
const QUESTION_FIELDS_THAT_LEAVE_WITH_ITS_TEXT = new Set<string>([
  "question",
  "disclosure",
  "disclosure_label",
  "related_episodes",
  "review",
  OPEN_QUESTION_REFUSAL_STATE_KEY,
]);

function questionIdOnly(question: unknown): unknown {
  if (!isPlainRecord(question) || typeof question.open_question_id !== "string") {
    return question;
  }
  return Object.fromEntries(
    Object.entries(question).filter(([key]) => !QUESTION_FIELDS_THAT_LEAVE_WITH_ITS_TEXT.has(key)),
  );
}

// Fields the bounding left out: top-level fields, and the fields of each additional question that
// is still on the page.
function omittedPayloadFieldCount(
  source: Record<string, unknown>,
  payload: Record<string, unknown>,
): number {
  const missing = (from: unknown, kept: unknown) =>
    isPlainRecord(from) && isPlainRecord(kept)
      ? Object.keys(from).filter((key) => !(key in kept)).length
      : 0;
  const sourceQuestions = source.additional_questions;
  const keptQuestions = payload.additional_questions;
  return (
    missing(source, payload) +
    (Array.isArray(sourceQuestions) && Array.isArray(keptQuestions)
      ? sourceQuestions.reduce<number>(
          (total, question, index) => total + missing(question, keptQuestions[index]),
          0,
        )
      : 0)
  );
}

function inKeyOrderOf(
  reference: Record<string, unknown>,
  record: Record<string, unknown>,
): Record<string, unknown> {
  return Object.fromEntries(
    [
      ...Object.keys(reference).filter((key) => key in record),
      ...Object.keys(record).filter((key) => !(key in reference)),
    ].map((key) => [key, record[key]]),
  );
}

// What a question row carries back with its text: everything that leaves with the text except the
// evidence attached to it, and the id the row kept.
const QUESTION_FIELDS_THAT_RETURN_WITH_ITS_TEXT = [
  "open_question_id",
  ...[...QUESTION_FIELDS_THAT_LEAVE_WITH_ITS_TEXT].filter((key) => key !== "related_episodes"),
];

function presentedQuestionRows(payload: Record<string, unknown>): unknown[] {
  return [
    payload,
    ...(Array.isArray(payload.additional_questions) ? payload.additional_questions : []),
  ];
}

function isQuestionWithText(
  row: unknown,
): row is Record<string, unknown> & { open_question_id: string; question: string } {
  return (
    isPlainRecord(row) &&
    typeof row.open_question_id === "string" &&
    typeof row.question === "string"
  );
}

function isCarriedThought(value: unknown): value is Record<string, unknown> & { text: string } {
  return isPlainRecord(value) && typeof value.text === "string";
}

// The texts a wake is about, put back after the fit on a page that keeps them whole up to their
// own cap: each presented question's text with its id, labels, review and refusal state, and the
// carried thought as its whole record. The fit priced them like any other field, so putting them back displaces nothing
// the fit kept; a question or the thought that the fit omitted comes back too.
function presentWholeTexts(
  fitted: Record<string, unknown>,
  source: Record<string, unknown>,
  maxChars: number,
): Record<string, unknown> {
  const question = (row: unknown, sourceRow: unknown): unknown => {
    if (!isQuestionWithText(sourceRow)) {
      return row;
    }
    const restored: Record<string, unknown> = isPlainRecord(row) ? { ...row } : {};
    for (const key of QUESTION_FIELDS_THAT_RETURN_WITH_ITS_TEXT) {
      if (key in sourceRow) restored[key] = sourceRow[key];
    }
    restored.question = excerptPayloadText(sourceRow.question, maxChars, true);
    return inKeyOrderOf(sourceRow, restored);
  };
  const sourceQuestions = source.additional_questions;
  const fittedQuestions = fitted.additional_questions;
  const additionalQuestions = Array.isArray(sourceQuestions)
    ? sourceQuestions.flatMap((row, index) => {
        const kept = question(
          Array.isArray(fittedQuestions) ? fittedQuestions[index] : undefined,
          row,
        );
        return kept === undefined ? [] : [kept];
      })
    : [];
  const thought = source.prior_self_thought;
  return inKeyOrderOf(source, {
    ...(question(fitted, source) as Record<string, unknown>),
    ...(Array.isArray(fittedQuestions) || additionalQuestions.length > 0
      ? { additional_questions: additionalQuestions }
      : {}),
    ...(isCarriedThought(thought)
      ? {
          prior_self_thought: {
            ...thought,
            text: excerptPayloadText(thought.text, maxChars, true),
          },
        }
      : {}),
  });
}

function excerptPayloadText(value: unknown, maxChars: number, keepQuestionText: boolean): unknown {
  if (typeof value === "string") {
    const marker = "[ELIDED]";
    if (value.length <= Math.max(marker.length, maxChars)) {
      return value;
    }
    const excerpt = headTailTextExcerpt(value, Math.max(0, maxChars - marker.length));
    return `${excerpt.head}${marker}${excerpt.tail}`;
  }

  if (Array.isArray(value)) {
    return value.map((entry) => excerptPayloadText(entry, maxChars, keepQuestionText));
  }

  if (value === null || typeof value !== "object") {
    return value;
  }

  const record = value as Record<string, unknown>;
  return Object.fromEntries(
    Object.entries(record).map(([key, entry]) => [
      key,
      keepsWhole(record, key, keepQuestionText)
        ? entry
        : excerptPayloadText(entry, maxChars, keepQuestionText),
    ]),
  );
}

function excerptIdentityEvent(event: unknown, maxChars: number): unknown {
  if (event === null || typeof event !== "object" || Array.isArray(event)) {
    return event;
  }
  let row = event as Record<string, unknown>;
  const snapshots = row.resolution_correction_snapshots;
  if (snapshots !== null && typeof snapshots === "object" && !Array.isArray(snapshots)) {
    row = {
      ...row,
      resolution_correction_snapshots: Object.fromEntries(
        Object.entries(snapshots).map(([key, value]) => [
          key,
          formatResolutionCorrections(resolutionCorrectionPresentationSchema.parse(value), {
            maxChars,
          }),
        ]),
      ),
    };
  }
  const change = row.change;
  if (change === null || typeof change !== "object" || Array.isArray(change)) {
    return event;
  }
  const source = change as Record<string, unknown>;
  if (typeof source.excerpt_head !== "string") {
    return event;
  }
  const text =
    source.excerpt_head + (typeof source.excerpt_tail === "string" ? source.excerpt_tail : "");
  const excerpt = headTailTextExcerpt(text, maxChars);
  if (excerpt.exact) {
    return row;
  }
  return {
    ...row,
    change: {
      ...source,
      excerpt_head: excerpt.head,
      excerpt_tail: excerpt.tail,
      excerpt_exact: false,
      excerpt_chars: excerpt.renderedChars,
    },
  };
}

function boundAutonomyTriggerContext(
  context: AutonomyTriggerContext,
  maxChars: number,
  wholeTextMaxChars: number | undefined,
): RenderedAutonomyTriggerContext {
  const originalQuestions = presentedQuestionRows(context.payload);
  // Compare retained structured fields with their source values; never inspect serialized text.
  const presentation = (
    payload: Record<string, unknown>,
    text: string,
  ): RenderedAutonomyTriggerContext => ({
    text,
    boundChars: maxChars,
    shownGoalIds: autonomyTriggerGoalIds(payload),
    shownOpenQuestionIds: presentedQuestionRows(payload).flatMap((row) =>
      isQuestionWithText(row) &&
      originalQuestions.some(
        (original) =>
          isQuestionWithText(original) &&
          original.open_question_id === row.open_question_id &&
          original.question === row.question,
      )
        ? [row.open_question_id]
        : [],
    ),
  });
  const rendered = presentation(context.payload, renderAutonomyTriggerContext(context));
  const nestedExcerptWasTruncated = carriesTruncatedIdentityEventChange(context.payload);
  if (!nestedExcerptWasTruncated && rendered.text.length <= maxChars) {
    return rendered;
  }

  const events = context.payload.recent_identity_events;
  let eventCount = Array.isArray(events) ? events.length : 0;
  let omittedRelatedEpisodes = 0;
  let keepQuestionText = true;
  const retainedPayload = { ...context.payload };
  // The fit renders without wholeTextChars; the texts kept whole come back only in the final render.
  const render = (
    stringBudget: number,
    wholeTextChars?: number,
  ): RenderedAutonomyTriggerContext => {
    const source = omitTrailingRelatedEpisodes(retainedPayload, omittedRelatedEpisodes);
    const fitted = Object.fromEntries(
      Object.entries(source).map(([key, value]) => [
        key,
        key === "recent_identity_events" && Array.isArray(events)
          ? events.slice(0, eventCount).map((event) => excerptIdentityEvent(event, stringBudget))
          : keepsWhole(source, key, keepQuestionText)
            ? value
            : excerptPayloadText(value, stringBudget, keepQuestionText),
      ]),
    );
    const payload =
      wholeTextChars === undefined
        ? fitted
        : presentWholeTexts(fitted, context.payload, wholeTextChars);
    // Where every such text already fit, nothing came back and the page stays as the fit left it.
    const putBack = payload !== fitted && JSON.stringify(payload) !== JSON.stringify(fitted);
    const omittedPayloadFields = omittedPayloadFieldCount(context.payload, payload);
    const notice = [
      autonomyTriggerExcerptNotice(maxChars, context.payload, putBack ? wholeTextChars : undefined),
      Array.isArray(events)
        ? `recent_identity_events_omitted: ${events.length - eventCount}.`
        : null,
      omittedRelatedEpisodes > 0 ? `related_episodes_omitted: ${omittedRelatedEpisodes}.` : null,
      omittedPayloadFields > 0 ? `payload_fields_omitted: ${omittedPayloadFields}.` : null,
    ]
      .filter((part) => part !== null)
      .join(" ");
    // A caller may still crop this block head+tail where the fit could not reach the bound (the
    // planner does, past boundChars). Keep the bounding and omission notice on the first line so
    // that crop retains it.
    return presentation(
      payload,
      `${notice}\n${renderAutonomyTriggerContext({ ...context, payload })}`,
    );
  };

  const uncut = render(Number.POSITIVE_INFINITY);
  if (uncut.text.length <= maxChars) {
    return uncut;
  }

  // Reserve every selected event's metadata before spending any room on text.
  // If metadata alone exceeds the cap, exclude an explicitly counted suffix.
  let bounded = render(0);
  if (bounded.text.length > maxChars) {
    // The questions' related episodes leave whole, from the end, while that can still let the
    // question text fit beside the labels and structure that stay whole. Question text that
    // cannot is excerpted before any whole field is dropped.
    omittedRelatedEpisodes = relatedEpisodeCount(retainedPayload);
    if (render(0).text.length <= maxChars) {
      omittedRelatedEpisodes = 0;
      while (bounded.text.length > maxChars) {
        omittedRelatedEpisodes += 1;
        bounded = render(0);
      }
    } else {
      omittedRelatedEpisodes = 0;
      keepQuestionText = false;
      bounded = render(0);
    }
  }
  // Preserve whole questions where possible: related episodes leave before any question field. They leave together:
  // episodes that only fit at a zero text budget would leave every excerpt, the questions'
  // included, almost empty.
  if (bounded.text.length > maxChars && relatedEpisodeCount(retainedPayload) > 0) {
    omittedRelatedEpisodes = relatedEpisodeCount(retainedPayload);
    bounded = render(0);
  }
  while (bounded.text.length > maxChars && eventCount > 0) {
    eventCount -= 1;
    bounded = render(0);
  }
  // Other payloads can also contain more structure than the cap permits (for
  // example, a large array). Omit whole trailing fields, never serialized bytes.
  const otherFields = Object.keys(retainedPayload).filter(
    (key) => key !== "recent_identity_events",
  );
  while (bounded.text.length > maxChars && otherFields.length > 0) {
    const field = otherFields.pop()!;
    const additional = retainedPayload[field];
    if (field === "additional_questions" && Array.isArray(additional)) {
      // Whole labels can outgrow a small cap, and a question that leaves this field whole leaves
      // the page with no trace of having been presented. So the additional questions keep their
      // ids: from the last, each gives up its text, labels and episodes while that can still let
      // the rest fit.
      const questions = [...additional];
      for (let index = questions.length - 1; index >= 0; index -= 1) {
        if (bounded.text.length <= maxChars) break;
        questions[index] = questionIdOnly(questions[index]);
        retainedPayload.additional_questions = [...questions];
        bounded = render(0);
      }
      if (bounded.text.length <= maxChars) continue;
    }
    delete retainedPayload[field];
    bounded = render(0);
  }
  // An episode whose ids are excerpted cannot be cited, so episodes leave whole, from the end,
  // while that can still let the shared budget reach their longest id.
  const handleChars = relatedEpisodeHandleChars(retainedPayload);
  if (handleChars > 0 && render(handleChars).text.length > maxChars) {
    const omittedBefore = omittedRelatedEpisodes;
    omittedRelatedEpisodes = relatedEpisodeCount(retainedPayload);
    if (render(handleChars).text.length <= maxChars) {
      omittedRelatedEpisodes = omittedBefore;
      while (render(handleChars).text.length > maxChars) {
        omittedRelatedEpisodes += 1;
      }
    } else {
      omittedRelatedEpisodes = omittedBefore;
    }
  }

  // Price the final serialization, including JSON escapes, calendar siblings,
  // domain notes, and the notice. Short values use only the room they need.
  let low = 0;
  let high = maxChars;
  let fittedBudget = 0;
  while (low <= high) {
    const candidateBudget = Math.floor((low + high) / 2);
    const candidate = render(candidateBudget);
    if (candidate.text.length <= maxChars) {
      bounded = candidate;
      fittedBudget = candidateBudget;
      low = candidateBudget + 1;
    } else {
      high = candidateBudget - 1;
    }
  }
  if (wholeTextMaxChars === undefined) {
    return bounded;
  }
  // Everything the fit kept stays as it was; the texts kept whole add to it, and the bound a later
  // crop may hold this block to grows by exactly what they added.
  const whole = render(fittedBudget, wholeTextMaxChars);
  return {
    ...whole,
    boundChars: maxChars + Math.max(0, whole.text.length - bounded.text.length),
  };
}

// Each presented question keeps its own dormancy latch and disclosure label.
const OPEN_QUESTION_DORMANCY_DOMAIN_NOTE =
  "note on this dormant-question wake: up to three questions share this wake. Each last_touched is that question's dormancy anchor, never a count of how often it has already woken me. Completion latches only questions whose id and text were shown whole on a finalizer page at that stamp and updates its rumination count and time; a failure leaves the pair unlatched and can return. A latched question cannot wake me a second time until a later write moves last_touched. Rumination stamps include offline passes and completed dormant-question wakes; null means neither has been recorded.";

function carriesOpenQuestionDormancy(payload: Record<string, unknown>): boolean {
  return typeof payload.open_question_id === "string" && typeof payload.last_touched === "number";
}

// Keyed on the payload key, like the notes above: any presented question that carries refusal
// state gets its fields explained, once for the wake. The bounding can remove that state from a
// row, and this reads the payload as it will be rendered, so the note leaves with it.
function carriesOpenQuestionRefusalState(payload: Record<string, unknown>): boolean {
  return presentedQuestionRows(payload).some((question) => {
    if (question === null || typeof question !== "object") return false;
    const row = question as Record<string, unknown>;
    const state = row[OPEN_QUESTION_REFUSAL_STATE_KEY];

    // The count is the field the note defines, so its presence is what earns the note: an empty
    // object or an array under the key explains nothing and gets nothing explained.
    return (
      typeof row.open_question_id === "string" &&
      state !== null &&
      typeof state === "object" &&
      !Array.isArray(state) &&
      typeof (state as Record<string, unknown>).consecutive_refusals === "number"
    );
  });
}

function deferredWakeEvidence(payload: Record<string, unknown>): Record<string, unknown> {
  return {
    ...payload,
    ...(Array.isArray(payload.related_episodes)
      ? {
          related_episodes: payload.related_episodes.map((episode) => {
            if (episode === null || typeof episode !== "object") return episode;
            const {
              annotations,
              annotations_omitted,
              self_correction_count,
              lifecycle,
              ...record
            } = episode;
            const envelope: EpisodeEvidenceContext = {
              ...(annotations === undefined ? {} : { annotations }),
              ...(annotations_omitted === undefined ? {} : { annotations_omitted }),
              ...(self_correction_count === undefined ? {} : { self_correction_count }),
              ...(lifecycle === undefined ? {} : { lifecycle }),
            };
            return { ...record, ...evidencePromptFields(envelope) };
          }),
        }
      : {}),
    ...(Array.isArray(payload.additional_questions)
      ? {
          additional_questions: payload.additional_questions.map((question) =>
            question !== null && typeof question === "object"
              ? deferredWakeEvidence(question)
              : question,
          ),
        }
      : {}),
  };
}

function renderAutonomyTriggerContext(context: AutonomyTriggerContext): string {
  const secondaryDueGoals = context.payload.secondary_due_goals;
  const hasGoalBatch = Array.isArray(secondaryDueGoals) && secondaryDueGoals.length > 0;
  const { secondary_due_goals: _secondaryDueGoals, ...primaryPayload } = context.payload;
  const packet = JSON.parse(
    renderEvidencePromptJson(
      {
        evidence_guidance: EVIDENCE_GUIDANCE,
        payload: annotateEpochFields(
          deferredWakeEvidence(hasGoalBatch ? primaryPayload : context.payload),
        ),
        ...(hasGoalBatch ? { secondary_due_goals: annotateEpochFields(secondaryDueGoals) } : {}),
      },
      { guidance: RECORD_ANNOTATION_GUIDANCE },
    ),
  );
  const payload = JSON.stringify(packet.payload, null, 2) ?? "{}";
  const sortTs = Number.isFinite(context.sort_ts)
    ? new Date(context.sort_ts).toISOString()
    : String(context.sort_ts);

  return [
    "Autonomous wake context:",
    `source_name: ${context.source_name}`,
    `source_type: ${context.source_type}`,
    `event_id: ${context.event_id}`,
    `sort_ts: ${sortTs}`,
    packet.evidence_guidance ?? null,
    hasGoalBatch ? "primary_focus_payload:" : "payload:",
    payload,
    carriesRecentIdentityEvents(context.payload) ? RECENT_IDENTITY_EVENTS_DOMAIN_NOTE : null,
    carriesOpenQuestionDormancy(context.payload) ? OPEN_QUESTION_DORMANCY_DOMAIN_NOTE : null,
    carriesOpenQuestionRefusalState(context.payload)
      ? `note on consecutive_refusals: ${OPEN_QUESTION_REFUSAL_STATE_NOTE}`
      : null,
    hasGoalBatch ? "secondary_due_goals:" : null,
    hasGoalBatch ? (JSON.stringify(packet.secondary_due_goals, null, 2) ?? "[]") : null,
  ]
    .filter((line): line is string => line !== null)
    .join("\n");
}

export function formatAutonomyTriggerContext(
  context: AutonomyTriggerContext,
  maxChars = AUTONOMY_TRIGGER_CONTEXT_MAX_CHARS,
): string {
  return renderAutonomyTriggerPresentation(context, maxChars).text;
}

export type RenderedAutonomyTriggerContext = {
  text: string;
  // maxChars, plus whatever the texts kept whole added after the fit.
  boundChars: number;
  shownOpenQuestionIds: string[];
  shownGoalIds?: GoalId[];
};

// wholeTextMaxChars: the payload is fitted to maxChars as without it, and then each presented
// question's text and the carried thought are put back whole, each excerpted only past this cap.
export function renderAutonomyTriggerPresentation(
  context: AutonomyTriggerContext,
  maxChars = AUTONOMY_TRIGGER_CONTEXT_MAX_CHARS,
  wholeTextMaxChars?: number,
): RenderedAutonomyTriggerContext {
  return boundAutonomyTriggerContext(context, maxChars, wholeTextMaxChars);
}
