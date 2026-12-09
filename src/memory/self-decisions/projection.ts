import { formatRelativeAge } from "../../util/relative-time.js";
import type { SelfDecisionEventId, StreamEntryId } from "../../util/ids.js";
import type { SelfDecisionProjectionSourceEvent, SelfDecisionRepository } from "./repository.js";
import {
  OUTBOUND_POST_DELIVERY_UNKNOWN,
  OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD,
  SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
  type SelfDecisionAct,
  type SelfDecisionActsDerivation,
  type SelfDecisionTriggerType,
} from "./types.js";

export const DEFAULT_SELF_DECISION_INTROSPECTION_RECENCY_WINDOW_MS = 3 * 24 * 60 * 60_000;
export const DEFAULT_SELF_DECISION_INTROSPECTION_CAP = 8;
export const UNRECORDED_SELF_DECISION_ACTS = "unrecorded";
const IDS_UNRECOVERED = "ids_unrecovered";
export const SELF_DECISION_LABEL_SCOPE_FRAMING = `decision_acts lists OK write calls and outbound attempts with their delivery states. A write call can return a no-op or a review outcome. unrecorded marks older emission-only rows. none means the wake had no acts of these kinds. ${SELF_DECISION_ACTS_DERIVED_FROM_STREAM} marks an older row whose acts were rebuilt afterwards from the tool calls and results its wake left in the stream. ${OUTBOUND_POST_DELIVERY_UNKNOWN} marks a post whose result has no delivery outcome: it was attempted, and whether it arrived is unknown. "from ${OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD}" marks a state read from that older result field because the result has no delivery outcome. ${IDS_UNRECOVERED} marks a write whose stored result lacked the fields its ids come from.`;

export type SelfDecisionIntrospectionRow = {
  id: SelfDecisionEventId;
  occurredAt: number;
  decisionOutcomeReference: string;
  relativeAge: string;
  triggerName: string;
  triggerType: SelfDecisionTriggerType;
  decisionSummary: string;
  decisionRationale: string | null;
  decisionActs?: readonly SelfDecisionAct[];
  decisionActsDerivation?: SelfDecisionActsDerivation;
  sourceStreamEntryIds: readonly StreamEntryId[];
  text: string;
};

export type SelfDecisionIntrospectionProjectionInput = {
  repository: Pick<SelfDecisionRepository, "listRecentAutonomousSelfPrivate">;
  nowMs: number;
  recencyWindowMs?: number;
  cap?: number;
};

function promptSafeTriggerName(value: string): string {
  const normalized = value.replaceAll("\n", " ").replaceAll("\r", " ").replaceAll("\t", " ").trim();

  return normalized.length === 0 ? "autonomous_wake" : normalized.slice(0, 120).trimEnd();
}

function rowText(event: SelfDecisionProjectionSourceEvent, relativeAge: string): string {
  const decisionText =
    event.decisionRationale === null
      ? event.decisionSummary
      : `${event.decisionSummary} because ${event.decisionRationale}`;

  return `Autonomous ${event.triggerType} ${promptSafeTriggerName(event.triggerName)} completed ${relativeAge}: ${decisionText}`;
}

export function formatSelfDecisionActs(
  row: Pick<SelfDecisionProjectionSourceEvent, "decisionActs" | "decisionActsDerivation">,
): string {
  const acts = row.decisionActs;
  if (acts === undefined) return UNRECORDED_SELF_DECISION_ACTS;
  const rendered = acts.length === 0 ? "none" : formatActs(acts);

  return row.decisionActsDerivation === undefined
    ? rendered
    : `${row.decisionActsDerivation}: ${rendered}`;
}

function formatActs(acts: readonly SelfDecisionAct[]): string {
  return acts
    .map((act) => {
      let label: string;
      switch (act.kind) {
        case "tool_write":
          label =
            act.ids_unrecovered === true ? `${act.tool_name} ${IDS_UNRECOVERED}` : act.tool_name;
          break;
        case "outbound_post":
          label = "delivered outbound post";
          break;
        case "outbound_attempt":
          label =
            act.state_source === undefined
              ? `outbound attempt ${act.delivery_state}`
              : `outbound attempt ${act.delivery_state} from ${act.state_source}`;
          break;
      }
      return act.record_ids.length === 0 ? label : `${label}(${act.record_ids.join(", ")})`;
    })
    .join(" | ");
}

export function selectSelfDecisionIntrospection(
  input: SelfDecisionIntrospectionProjectionInput,
): SelfDecisionIntrospectionRow[] {
  const cap = Math.max(1, Math.floor(input.cap ?? DEFAULT_SELF_DECISION_INTROSPECTION_CAP));
  const recencyWindowMs = Math.max(
    0,
    input.recencyWindowMs ?? DEFAULT_SELF_DECISION_INTROSPECTION_RECENCY_WINDOW_MS,
  );
  const events = input.repository.listRecentAutonomousSelfPrivate({
    sinceMs: input.nowMs - recencyWindowMs,
    limit: cap,
  });

  return events.map((event) => {
    const relativeAge = formatRelativeAge(event.occurredAt, input.nowMs);

    return {
      id: event.id,
      occurredAt: event.occurredAt,
      // The scheduler's source-event id is a machine-generated structural
      // reference. Recurring derivations of the same due outcome therefore
      // share an identity without comparing their natural-language content.
      decisionOutcomeReference: event.sourceEventId,
      relativeAge,
      triggerName: event.triggerName,
      triggerType: event.triggerType,
      decisionSummary: event.decisionSummary,
      decisionRationale: event.decisionRationale,
      ...(event.decisionActs === undefined ? {} : { decisionActs: event.decisionActs }),
      ...(event.decisionActsDerivation === undefined
        ? {}
        : { decisionActsDerivation: event.decisionActsDerivation }),
      sourceStreamEntryIds: event.sourceStreamEntryIds,
      text: rowText(event, relativeAge),
    };
  });
}
