import { transformToolNameForOAuth } from "../../llm/index.js";
import { RESOLUTION_CORRECTION_TOOL_NAME } from "../../memory/self/resolution-corrections.js";
import { RECORD_CORRECTION_TOOL_NAME } from "../../memory/identity/annotations.js";
import type { ToolDefinition, ToolDispatcher } from "../../tools/dispatcher.js";
import {
  ACTION_GET_TOOL_MENU_SUMMARY,
  ACTION_GET_TOOL_NAME,
} from "../../tools/internal/actions-get.js";
import { GOAL_GET_TOOL_MENU_SUMMARY, GOAL_GET_TOOL_NAME } from "../../tools/internal/goals-get.js";
import {
  OBSERVED_EVENT_GET_TOOL_MENU_SUMMARY,
  OBSERVED_EVENT_GET_TOOL_NAME,
} from "../../tools/internal/observed-event-get.js";
import {
  OPEN_QUESTION_GET_TOOL_MENU_SUMMARY,
  OPEN_QUESTION_GET_TOOL_NAME,
} from "../../tools/internal/open-questions-get.js";
import { OUTBOUND_POST_TOOL_NAME } from "../../tools/internal/outbound-post-name.js";
import { OWN_RECORDS_PAGE_END_CLAIM } from "../../tools/internal/own-records-page-end-claim.js";
import { REFLECTION_INTERVAL_TOOL_NAMES } from "../../tools/internal/reflection-interval.js";
import {
  SELF_DECISION_GET_TOOL_MENU_SUMMARY,
  SELF_DECISION_GET_TOOL_NAME,
} from "../../tools/internal/self-decision-get.js";
import {
  SEMANTIC_GET_TOOL_MENU_SUMMARY,
  SEMANTIC_GET_TOOL_NAME,
} from "../../tools/internal/semantic-get.js";
import {
  STREAM_LIST_TOOL_MENU_SUMMARY,
  STREAM_LIST_TOOL_NAME,
} from "../../tools/internal/stream-list.js";
import {
  STREAM_SEARCH_TOOL_MENU_SUMMARY,
  STREAM_SEARCH_TOOL_NAME,
} from "../../tools/internal/stream-search.js";
import { exposesOutboundTool, type TurnOrigin } from "../types.js";

export const LIVE_TURN_READ_FINALIZER_TOOL_NAMES = [
  "tool.ownRecords.list",
  "tool.openQuestions.ruminations",
  "tool.episodic.get",
  "tool.stream.get",
  STREAM_LIST_TOOL_NAME,
  STREAM_SEARCH_TOOL_NAME,
  SEMANTIC_GET_TOOL_NAME,
  OBSERVED_EVENT_GET_TOOL_NAME,
  SELF_DECISION_GET_TOOL_NAME,
  GOAL_GET_TOOL_NAME,
  OPEN_QUESTION_GET_TOOL_NAME,
  ACTION_GET_TOOL_NAME,
] as const;

export const LIVE_TURN_READ_FINALIZER_TOOL_MENU = [
  "<borg_live_turn_read_tools>",
  "Read tools available inside every live turn, including ordinary user turns:",
  "- tool.episodic.get and tool.stream.get: Read the full text of one record by id; use when an excerpt was cut. The record carries origin and disclosure labels.",
  `- ${STREAM_LIST_TOOL_NAME}: ${STREAM_LIST_TOOL_MENU_SUMMARY}`,
  `- ${STREAM_SEARCH_TOOL_NAME}: ${STREAM_SEARCH_TOOL_MENU_SUMMARY}`,
  `- ${SEMANTIC_GET_TOOL_NAME}: ${SEMANTIC_GET_TOOL_MENU_SUMMARY}`,
  `- ${OBSERVED_EVENT_GET_TOOL_NAME}: ${OBSERVED_EVENT_GET_TOOL_MENU_SUMMARY}`,
  `- ${SELF_DECISION_GET_TOOL_NAME}: ${SELF_DECISION_GET_TOOL_MENU_SUMMARY}`,
  `- ${GOAL_GET_TOOL_NAME}: ${GOAL_GET_TOOL_MENU_SUMMARY}`,
  `- ${OPEN_QUESTION_GET_TOOL_NAME}: ${OPEN_QUESTION_GET_TOOL_MENU_SUMMARY}`,
  `- ${ACTION_GET_TOOL_NAME}: ${ACTION_GET_TOOL_MENU_SUMMARY}`,
  `- tool.ownRecords.list: Browse my own durable thoughts, journal, and goal dispositions globally by inclusive origin-time range; the optional session filter applies to thoughts and journal. ${OWN_RECORDS_PAGE_END_CLAIM}`,
  "- tool.openQuestions.ruminations: Browse the rumination notes my offline mind-maintenance wrote against my open questions, by inclusive created-at range and optionally one question id. A note outlives its question, so this reaches ones I later resolved and ones the loop abandoned for me -- which it does only on a pass where it did not ask me, when a question's still-open passes reach the no-traction threshold and no episode created after it cites it; nothing else in my turn carries those notes, and a pass can write none, so an empty range counts notes, not passes.",
  "I may use these at my own initiative when I need to check what I thought or noticed at an earlier time. They read records by id, browse structural time ranges, or find stream records by their text.",
  "</borg_live_turn_read_tools>",
].join("\n");

export const AUTONOMOUS_INTERIOR_FINALIZER_TOOL_NAMES = [
  "tool.journal.append",
  "tool.openQuestions.create",
  "tool.openQuestions.resolve",
  RESOLUTION_CORRECTION_TOOL_NAME,
  RECORD_CORRECTION_TOOL_NAME,
  "tool.openQuestions.ruminations",
  "tool.goals.retire",
  "tool.goals.block",
  "tool.goals.unblock",
  "tool.episodic.recent",
  "tool.episodic.search",
  "tool.episodic.get",
  "tool.stream.get",
  STREAM_LIST_TOOL_NAME,
  SEMANTIC_GET_TOOL_NAME,
  "tool.semantic.walk",
  "tool.promptSurface.changes",
  "tool.scheduledWakes.create",
  "tool.scheduledWakes.list",
  "tool.scheduledWakes.cancel",
] as const;

export type AutonomousFinalizerToolMenuItem = {
  name: string;
  menuSummary: string;
};

function dedupeToolsByWireName(tools: readonly ToolDefinition[]): ToolDefinition[] {
  const seen = new Set<string>();

  return tools.filter((tool) => {
    const wireName = transformToolNameForOAuth(tool.name);

    if (seen.has(wireName)) {
      return false;
    }

    seen.add(wireName);

    return true;
  });
}

export function resolveFinalizerNonTerminalTools(input: {
  dispatcher: ToolDispatcher;
  turnOrigin?: TurnOrigin;
}): ToolDefinition[] {
  const toolOrigin = input.turnOrigin === "autonomous" ? "autonomous" : "deliberator";
  const availableToolsByName = new Map(
    input.dispatcher.listTools(toolOrigin).map((tool) => [tool.name, tool]),
  );
  const outboundTool = exposesOutboundTool(input.turnOrigin)
    ? availableToolsByName.get(OUTBOUND_POST_TOOL_NAME)
    : undefined;
  const liveTurnTools = [
    ...LIVE_TURN_READ_FINALIZER_TOOL_NAMES,
    ...REFLECTION_INTERVAL_TOOL_NAMES,
  ].flatMap((name) => {
    const tool = availableToolsByName.get(name);

    return tool === undefined ? [] : [tool];
  });

  if (input.turnOrigin !== "autonomous") {
    return outboundTool === undefined ? liveTurnTools : [...liveTurnTools, outboundTool];
  }

  const interiorTools = AUTONOMOUS_INTERIOR_FINALIZER_TOOL_NAMES.flatMap((name) => {
    const tool = availableToolsByName.get(name);

    return tool === undefined ? [] : [tool];
  });

  // The two lists overlap by design -- a read tool offered in every live turn is also part of
  // the autonomous interior menu -- and the API rejects a request whose tool names are not
  // unique, taking the whole turn with it. Dedupe on the name the wire will actually see:
  // the OAuth transport folds every non-alphanumeric to `_`, so two distinct source names can
  // still collide there even when they differ here.
  const tools = dedupeToolsByWireName([...liveTurnTools, ...interiorTools]);

  return outboundTool === undefined ? tools : dedupeToolsByWireName([...tools, outboundTool]);
}

export function buildFinalizerToolMenuItems(
  tools: readonly Pick<ToolDefinition, "name" | "description" | "menuSummary">[],
): AutonomousFinalizerToolMenuItem[] {
  return tools.map((tool) => ({
    name: tool.name,
    menuSummary: tool.menuSummary ?? tool.description,
  }));
}
