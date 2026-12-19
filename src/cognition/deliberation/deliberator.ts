import { renderOpenQuestionReview } from "../../memory/self/open-question-review.js";
import { executivePresentationGoalIds } from "../autonomy-trigger.js";
import { recordShownGoalPresentations } from "../turn-execution-metrics.js";
// Thin deliberation orchestrator: selects S1/S2, calls planner/finalizer, and assembles results.
import { computeRetrievalConfidence, type RetrievedEpisode } from "../../retrieval/index.js";
import { withRetrievedRecordEvidence } from "../record-evidence.js";
import type { StreamWriter } from "../../stream/index.js";
import type { ClosingPageSources } from "../persistence/closing-page-sources.js";
import {
  addClosingPageSource,
  collectClosingPageLedgerSources,
  collectClosingPageSharedStateSources,
  emptyClosingPageSourceList,
} from "./closing-page-sources.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { escapeXmlText } from "../../util/prompt-tags.js";
import type { LLMCompleteOptions, LLMContentBlockMessage } from "../../llm/index.js";
import { renderAutonomyTriggerPresentation } from "../autonomy-trigger.js";
import {
  DEFAULT_DELIBERATION_PLAN_MAX_TOKENS,
  DEFAULT_DELIBERATION_RESPONSE_MAX_TOKENS,
  DEFAULT_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET,
  DEFAULT_RETRIEVAL_CONTEXT_TOKEN_BUDGET,
  DEFAULT_SEMANTIC_CONTEXT_BUDGET,
  THINKING_DELIBERATION_MAX_TOKENS,
} from "./constants.js";
import { UNTRUSTED_DATA_PREAMBLE } from "../prompts/base-identity.js";
import type { PromptSurfaceAdditionalSection } from "../prompts/prompt-surface-registry.js";
import {
  buildDialogueMessages,
  toContentBlockMessages,
  withFinalizerImageBudget,
  withCurrentUserContentBlocks,
  withLedgerImageContentBlocks,
  withTrailingUserMessage,
} from "./dialogue.js";
import { traceTurnPhase } from "../lifecycle/turn-phase/phase-trace.js";
import {
  EMIT_ANSWER_FINALIZER_TOOL_NAME,
  EMIT_NO_OUTPUT_FINALIZER_TOOL_NAME,
  EMIT_OBSERVE_FINALIZER_TOOL_NAME,
  EMIT_SELF_REPORT_FINALIZER_TOOL_NAME,
  resolveAvailableEmissionNames,
  resolveAvailableEmissionTools,
  resolveFinalizerSurfaceVariant,
  runFinalizer,
  type EmissionDecision,
  type EmissionToolName,
  type FinalizerResult,
  type RunFinalizerOptions,
} from "./finalizer.js";
import { chooseDeliberationPath } from "./path-selector.js";
import { formatTurnPlanForPrompt } from "./prompt/plan-rendering.js";
import { buildCompactPlannerSystemPrompt } from "./prompt/planner-context.js";
import {
  renderPlanRequestedVerificationNotCompleted,
  renderPlanRequestedVerificationRetrieval,
  summarizeRetrievedEvidence,
} from "./prompt/retrieval.js";
import { COMPACT_FINALIZER_VERIFICATION_RETRIEVAL_BLOCK_ID } from "./prompt/finalizer-context.js";
import { renderTaggedPromptBlock } from "./prompt/sections.js";
import {
  buildBaseSystemPrompt,
  buildCacheableBaseSystemPromptParts,
  type BuildBaseSystemPromptOptions,
} from "./prompt/system-prompt.js";
import {
  runS2Planner,
  type S2PlannerOutcome,
  type S2PlannerRequestSnapshot,
  type S2PlannerResult,
} from "./s2-planner.js";
import {
  anchorPlannerRequest,
  createPlannerCaptureRenderInput,
  type PlannerRequestAnchor,
} from "./planner-context-capture.js";
import { formatTurnPlanForThought, persistDeliberationThoughts } from "./thoughts.js";
import { NOOP_TRACER, toTraceJsonValue, type TurnTracer } from "../../tracing/tracer.js";
import {
  buildCompactPlannerLedgerPrompt,
  truncateTextForCompactPlannerLedger,
} from "../evidence-ledger/index.js";
import { renderEvidenceLedgerPage } from "../evidence-ledger/finalizer-ledger.js";
import { LEDGER_SHARED_STATE_SOURCES } from "../evidence-ledger/types.js";
import type {
  FinalizerInvalidToolDiagnostic,
  FinalizerNoOutputCategory,
  FinalizerNoOutputSemanticCategory,
  FinalizerNoOutputStructuralCategory,
  FinalizerNoOutputStructuralFlag,
  GenerationSuppressionReason,
  PendingTurnEmission,
  UndeliveredDraft,
} from "../generation/types.js";
import { deriveFinalizerNoOutputPrimaryReason } from "../generation/types.js";
import type {
  DeliberationContext,
  DeliberationResult,
  DeliberationUsage,
  DeliberatorOptions,
  FinalizerTransport,
  UnsentClosingStepWriting,
} from "./types.js";
import type { SessionParticipationPolicy } from "../../sessions/index.js";
import { isCreatorInOperatorContext } from "../authority.js";
import { exposesOutboundTool, type TurnOrigin } from "../types.js";
import { mergeDeliberationUsage } from "./usage.js";
import {
  buildFinalizerToolMenuItems,
  resolveFinalizerNonTerminalTools,
} from "./autonomous-finalizer-tools.js";
import { OUTBOUND_POST_TOOL_NAME } from "../../tools/internal/outbound-post-name.js";

export type {
  DeliberationContext,
  DeliberationResult,
  DeliberationUsage,
  DeliberatorOptions,
  FinalizerTransport,
  SelfSnapshot,
  TurnStakes,
} from "./types.js";

function dedupeRetrievedEpisodes(results: readonly RetrievedEpisode[]): RetrievedEpisode[] {
  const seen = new Set<string>();
  const deduped: RetrievedEpisode[] = [];

  for (const result of results) {
    if (seen.has(result.episode.id)) {
      continue;
    }

    seen.add(result.episode.id);
    deduped.push(result);
  }

  return deduped;
}

function renderForcedContradictionOpenQuestionsPrompt(context: DeliberationContext): string | null {
  const routingOverride = context.routingOverride;
  const openQuestions = routingOverride?.openQuestions ?? [];

  if (
    routingOverride?.forceSystem2 !== true ||
    routingOverride.forcedBy !== "open_question_contradiction" ||
    openQuestions.length === 0
  ) {
    return null;
  }

  const contradictionQuestionLines = openQuestions
    .slice(0, 5)
    .map(
      (question, index) =>
        `${index + 1}. ${question.localHandle ?? `contradiction_${index + 1}`} [source=${
          question.source
        }]: ${truncateTextForCompactPlannerLedger(question.question, 75) ?? ""}${renderOpenQuestionReview(question)}`,
    );

  return [
    "Planner routing note: An unresolved contradiction is flagged below. I either reconcile it in my plan, or explicitly name the conflict in the planning output rather than ignoring it.",
    renderTaggedPromptBlock(UNTRUSTED_DATA_PREAMBLE, [
      {
        tag: "borg_unresolved_contradiction_open_questions",
        content: contradictionQuestionLines.join("\n"),
      },
    ]),
  ].join("\n\n");
}

type FinalizerEmission = {
  response: string;
  emitted: boolean;
  emission: PendingTurnEmission;
};

type InvalidToolDecision = Extract<EmissionDecision, { kind: "invalid_tool" }>;
type FinalizerCallOptionsContext = {
  context: DeliberationContext;
  effectiveContext: DeliberationContext;
  baseSystemPromptOptions: BuildBaseSystemPromptOptions;
  initialMessages: RunFinalizerOptions["initialMessages"];
  maxTokens: number;
  reasoningCallOptions: Partial<Pick<RunFinalizerOptions, "thinking" | "effort">>;
  allowedEmissions: readonly EmissionToolName[] | undefined;
  outboundToolAvailable: boolean;
  structuralNoOutputFlags: readonly FinalizerNoOutputStructuralFlag[];
  tracer: TurnTracer;
};
type FinalizerCallVariableOptions = {
  path: RunFinalizerOptions["path"];
  additionalPromptSections?: RunFinalizerOptions["additionalPromptSections"];
} & (
  | { finalizerAttempt: "initial" }
  | {
      finalizerAttempt: "regenerate";
      // The completed tool exchanges of this turn's earlier attempts, in order.
      priorToolExchanges: FinalizerResult["toolExchanges"];
    }
);
type FinalizerTriadResultInput = {
  finalized: FinalizerEmission;
  toolCalls: FinalizerResult["toolCallsMade"];
  usage: DeliberationUsage;
};
type RunFinalizerTriadInput = {
  callContext: FinalizerCallOptionsContext;
  path: RunFinalizerOptions["path"];
  additionalPromptSections: readonly PromptSurfaceAdditionalSection[] | null;
  availableEmissionNames: readonly EmissionToolName[];
  pageSources: Omit<ClosingPageSources, "attempt">;
  priorUsage?: DeliberationUsage;
  buildResult: (input: FinalizerTriadResultInput) => DeliberationResult;
};

const INVALID_TOOL_RETRY_BLOCK_ID = "finalizer_invalid_tool_retry_instruction";
const EMISSION_CONTRACT_REMINDER_TAG = "turn_emission_contract";

// Every finalizer REGENERATE gets the emission contract restated as a trailing message --
// adjacent to the generation point -- carrying the specific invalid-tool corrective when there
// is one. The protocol block states the contract first (finalizer.ts), but every system block
// renders before the whole transcript, so on a long session it sits tens of thousands of
// tokens upstream of where the model generates; the corrective previously rode the system tail
// too, behind the transcript, and went unread (the model repeated the same prose). The
// trailing position is the only one adjacent to generation.
//
// Fires on ANY regenerate, not just the invalid-tool retry: a regenerate is a second-pass
// finalizer and the actual gate on suppression (an ordinary turn is suppressed only if both
// passes fail; a commitment-guard regenerate has no retry net of its own), so every second
// pass is hardened. The initial attempt is carried by the top-of-prompt contract, so ordinary
// turns keep their message shape unchanged.
//
// When earlier attempts' tool exchanges sit between the current turn and this note, one line
// says whose they are and that each result shows what its call did (a call the loop skipped
// did not run, and its result says so); without them the anchor is unchanged.
export function buildEmissionContractRegenerateAnchor(
  availableEmissionNames: readonly EmissionToolName[],
  invalidToolCorrective: string | undefined,
  carriesToolExchanges: boolean,
): string {
  if (availableEmissionNames.length === 0) {
    return "";
  }
  const toolList =
    availableEmissionNames.length === 1
      ? availableEmissionNames[0]!
      : availableEmissionNames.join(" / ");
  return [
    `<${EMISSION_CONTRACT_REMINDER_TAG}>`,
    "(Harness scaffolding, not a message from anyone; the current turn is still the most recent conversation message above.)",
    ...(carriesToolExchanges
      ? [
          "The tool calls and results between that message and this note are mine, made earlier in this same turn; each result shows what its call did.",
        ]
      : []),
    ...(invalidToolCorrective === undefined ? [] : [invalidToolCorrective]),
    `I emit exactly one terminal emission tool now (${toolList}). Any text outside that tool call is never delivered, so my response goes inside the tool -- not in loose prose.`,
    `</${EMISSION_CONTRACT_REMINDER_TAG}>`,
  ].join("\n");
}

// A thinking block is signed against the request that produced it: the system prompt, the
// tools and every message before it. A later attempt can render a different system prompt (a
// guard regeneration always adds its instruction; a retrieval degradation recorded during the
// earlier attempt changes borg_retrieval_status), and a regeneration after a retry drops the
// retry's anchor from in front of the retry's exchanges, so a carried block may no longer
// match its prefix, and the provider can reject the whole request for it. Leaving out every
// thinking block of the carried exchanges is an edit the provider accepts. The calls and
// their results stay, and every carried assistant message keeps its tool_use blocks, so none
// is left empty.
function withoutThinkingBlocks(message: LLMContentBlockMessage): LLMContentBlockMessage {
  return {
    role: message.role,
    content: message.content.filter(
      (block) => block.type !== "thinking" && block.type !== "redacted_thinking",
    ),
  };
}

// A second finalizer attempt continues from what the turn's earlier attempts already did:
// their completed tool exchanges sit between the original messages and the trailing anchor,
// so the attempt sees every read and write instead of starting blind and redoing them. An
// earlier attempt's final response is not replayed (it can hold an unanswered tool_use, or
// nothing but thinking); its prose travels as before, as the invalid-tool retry's undelivered
// draft or the guard instruction's previous draft. The anchor is built here, from the same
// exchanges it describes. With no prior exchanges this is exactly the original messages plus
// the anchor.
export function buildRegenerateFinalizerMessages(input: {
  initialMessages: readonly LLMContentBlockMessage[];
  priorToolExchanges: readonly LLMContentBlockMessage[];
  availableEmissionNames: readonly EmissionToolName[];
  invalidToolCorrective: string | undefined;
}): LLMContentBlockMessage[] {
  return withTrailingUserMessage(
    [...input.initialMessages, ...input.priorToolExchanges.map(withoutThinkingBlocks)],
    buildEmissionContractRegenerateAnchor(
      input.availableEmissionNames,
      input.invalidToolCorrective,
      input.priorToolExchanges.length > 0,
    ),
  );
}

function buildFinalizerCallOptions(
  context: FinalizerCallOptionsContext,
  options: DeliberatorOptions,
  variable: FinalizerCallVariableOptions,
): RunFinalizerOptions {
  // The invalid-tool corrective travels via additionalPromptSections, but its effective place
  // is the trailing message (adjacent to generation), not the system tail (behind the
  // transcript). Partition it out: route its text into the trailing anchor, keep the rest in
  // the system prompt. (It is only present on the invalid-tool retry; a commitment-guard
  // regenerate still gets the generic anchor below.)
  const invalidToolCorrective = variable.additionalPromptSections?.find(
    (section) => section.blockId === INVALID_TOOL_RETRY_BLOCK_ID,
  )?.text;
  const systemSections =
    invalidToolCorrective === undefined
      ? variable.additionalPromptSections
      : variable.additionalPromptSections?.filter(
          (section) => section.blockId !== INVALID_TOOL_RETRY_BLOCK_ID,
        );
  const availableEmissionNames = resolveAvailableEmissionNames(
    context.allowedEmissions,
    context.effectiveContext.turnOrigin,
  );
  // Anchor on every regenerate; initial attempts keep their exact message array.
  const initialMessages =
    variable.finalizerAttempt === "regenerate"
      ? buildRegenerateFinalizerMessages({
          initialMessages: context.initialMessages,
          priorToolExchanges: variable.priorToolExchanges,
          availableEmissionNames,
          invalidToolCorrective,
        })
      : [...context.initialMessages];
  const configuredSurfaceVariant = options.finalizerSurfaceVariant ?? "legacy";
  const resolvedSurfaceVariant = resolveFinalizerSurfaceVariant(
    configuredSurfaceVariant,
    context.effectiveContext.turnOrigin,
  );
  // Verification and earlier finalizer attempts can add degradation notices
  // after planning. Render from the current context at request assembly time.
  const baseSystemPrompt = buildBaseSystemPrompt(
    context.effectiveContext,
    context.baseSystemPromptOptions,
  );
  const cacheableSystemPrompt = buildCacheableBaseSystemPromptParts(
    context.effectiveContext,
    context.baseSystemPromptOptions,
  );

  return {
    llmClient: options.llmClient,
    dispatcher: options.toolDispatcher,
    sessionId: context.context.sessionId,
    audienceEntityId: context.context.audienceEntityId,
    onRetrievalDegraded: (degradation) => {
      (context.effectiveContext.retrievalDegradations ??= []).push(degradation);
    },
    model: options.cognitionModel,
    baseSystemPrompt,
    shownOpenQuestionIds:
      context.effectiveContext.autonomyTriggerPresentation?.shownOpenQuestionIds,
    shownGoalIds: cacheableSystemPrompt.shownGoalIds,
    onPromptPresented: (shownGoalIds) => {
      const shown = new Set(shownGoalIds);
      const presentations = (context.effectiveContext.goalPresentations ?? []).filter((goal) =>
        shown.has(goal.goalId),
      );
      recordShownGoalPresentations(presentations);
      options.goalPresentation?.presented(
        presentations,
        context.context.turnId ?? "autonomous",
        executivePresentationGoalIds(context.effectiveContext.autonomyTrigger),
      );
    },
    cacheableSystemPrompt,
    finalizerDynamicPromptCacheEnabled: options.finalizerDynamicPromptCacheEnabled ?? true,
    finalizerTransport: options.finalizerTransport ?? "unary",
    finalizerSurfaceVariant: configuredSurfaceVariant,
    finalizerContextCapture: options.finalizerContextCapture,
    ...(resolvedSurfaceVariant === "legacy" && options.finalizerContextCapture === undefined
      ? {}
      : {
          compactSurface: {
            context: {
              ...context.effectiveContext,
              nowMs: context.baseSystemPromptOptions.nowMs,
            },
            baseSystemPromptOptions: context.baseSystemPromptOptions,
          },
        }),
    initialMessages,
    userEntryId: context.context.userEntryId,
    maxTokens: context.maxTokens,
    ...(variable.finalizerAttempt === "regenerate" ? {} : context.reasoningCallOptions),
    path: variable.path,
    ...(context.allowedEmissions === undefined
      ? {}
      : { allowedEmissions: context.allowedEmissions }),
    outboundToolAvailable: context.outboundToolAvailable,
    participationPolicy: context.effectiveContext.participationPolicy ?? "active",
    turnOrigin: context.effectiveContext.turnOrigin,
    currentSenderBorgRole: context.effectiveContext.creatorContext?.currentSenderBorgRole ?? null,
    sessionAudienceRole: context.effectiveContext.creatorContext?.sessionAudienceRole,
    ...(systemSections === undefined || systemSections.length === 0
      ? {}
      : { additionalPromptSections: systemSections }),
    structuralNoOutputFlags: context.structuralNoOutputFlags,
    tracer: context.tracer,
    turnId: context.context.turnId,
    finalizerAttempt: variable.finalizerAttempt,
  };
}

function mergeFinalizerTriadUsage(input: {
  priorUsage?: DeliberationUsage;
  initial: FinalizerResult;
  result: FinalizerResult;
}): DeliberationUsage {
  if (input.priorUsage === undefined) {
    return input.result === input.initial
      ? input.initial.usage
      : mergeDeliberationUsage(input.initial.usage, input.result.usage);
  }

  let usage = mergeDeliberationUsage(input.priorUsage, input.initial.usage);

  if (input.result !== input.initial) {
    usage = mergeDeliberationUsage(usage, input.result.usage);
  }

  return usage;
}

function appendFinalizerPromptSections(
  base: readonly PromptSurfaceAdditionalSection[] | null,
  extra: readonly PromptSurfaceAdditionalSection[],
): readonly PromptSurfaceAdditionalSection[] {
  return base === null ? [...extra] : [...base, ...extra];
}

function promptSurfaceAdditionalSection(
  blockId: string,
  text: string | null | undefined,
): PromptSurfaceAdditionalSection | null {
  return text === null || text === undefined ? null : { blockId, text };
}

function compactPromptSurfaceAdditionalSections(
  sections: readonly (PromptSurfaceAdditionalSection | null)[],
): PromptSurfaceAdditionalSection[] {
  return sections.filter((section): section is PromptSurfaceAdditionalSection => section !== null);
}

function attachRegenerator(
  result: DeliberationResult,
  regenerateFinalResponse: NonNullable<DeliberationResult["regenerateFinalResponse"]>,
): DeliberationResult {
  Object.defineProperty(result, "regenerateFinalResponse", {
    value: regenerateFinalResponse,
    enumerable: false,
    configurable: false,
    writable: false,
  });

  return result;
}

function finalizerSuppressionReason(result: FinalizerResult): GenerationSuppressionReason | null {
  switch (result.decision.kind) {
    case "no_output":
      return "finalizer_no_output";
    case "empty":
      return "empty_finalizer";
    case "invalid_tool":
      return "finalizer_failed";
    case "answer":
    case "continue_thought":
    case "observe":
    case "self_report":
      return null;
  }
}

// The text length travels with the diagnostic because it separates an attempt that
// wrote prose from one that never did. It counts only this attempt: when a regenerate
// writes nothing, `buildFinalizerEmission` keeps the initial attempt's draft, so
// text_chars=0 beside an `undelivered_draft` is not a contradiction. Without the count,
// a silence with no draft beside it reads the same whether the draft rolled out of the
// recency window or was never written -- and the reason code cannot tell them apart.
function finalizerInvalidToolDiagnostic(
  decision: InvalidToolDecision,
  attempt: FinalizerInvalidToolDiagnostic["attempt"],
  textChars: number,
): FinalizerInvalidToolDiagnostic {
  return {
    tool_name: decision.toolName,
    reason: decision.reason,
    attempt,
    text_chars: textChars,
  };
}

function invalidToolRetryCause(decision: InvalidToolDecision): string {
  if (decision.toolName === "none") {
    return "I emitted 0 terminal emission tool calls; I need to emit exactly one.";
  }

  if (decision.toolName === "multiple") {
    return `I emitted multiple terminal emission tool calls; ${decision.reason}.`;
  }

  if (decision.reason === "unknown terminal emission tool") {
    return `I called an unknown emission tool ${decision.toolName}.`;
  }

  return `${decision.toolName} input was invalid: ${decision.reason}`;
}

export function buildInvalidToolFinalizerRetryPromptSection(
  decision: InvalidToolDecision,
  availableEmissionNames: readonly EmissionToolName[] = resolveAvailableEmissionNames(undefined),
  previousResponseText?: string,
): string {
  const previousResponseBlock =
    previousResponseText === undefined || previousResponseText.length === 0
      ? []
      : [
          "The previous response was prose outside a valid terminal emission tool call. Its text follows verbatim; any content I still intend to emit belongs inside exactly one terminal emission tool call.",
          "<undelivered_draft>",
          escapeXmlText(previousResponseText),
          "</undelivered_draft>",
        ];

  return [
    "My previous attempt at this turn did not emit a valid final response.",
    invalidToolRetryCause(decision),
    ...previousResponseBlock,
    `I need to emit exactly one of ${availableEmissionNames.join(" / ")} with valid input.`,
  ].join("\n");
}

async function retryInvalidToolFinalizer(input: {
  initial: FinalizerResult;
  availableEmissionNames: readonly EmissionToolName[];
  runRetry: (retryPromptSection: string) => Promise<FinalizerResult>;
}): Promise<{
  result: FinalizerResult;
  invalidToolAfterRegenerate?: FinalizerInvalidToolDiagnostic;
}> {
  if (input.initial.decision.kind !== "invalid_tool") {
    return { result: input.initial };
  }

  const retryPromptSection = buildInvalidToolFinalizerRetryPromptSection(
    input.initial.decision,
    input.availableEmissionNames,
    input.initial.text,
  );
  const retry = await input.runRetry(retryPromptSection);

  return retry.decision.kind === "invalid_tool"
    ? {
        result: retry,
        invalidToolAfterRegenerate: finalizerInvalidToolDiagnostic(
          retry.decision,
          "regenerate",
          retry.text.length,
        ),
      }
    : { result: retry };
}

function structuralNoOutputFlags(
  context: DeliberationContext,
  input: { additionalOpenQuestionsRenderedCount?: number } = {},
): FinalizerNoOutputStructuralFlag[] {
  const flags: FinalizerNoOutputStructuralFlag[] = [];

  if ((context.sharedStateAppliedOperationCount ?? 0) > 0) {
    flags.push("with_state_delta", "current_turn_state_delta");
  }

  const renderedOpenQuestionCount =
    (context.openQuestionsRenderedToFinalizerCount ?? 0) +
    (input.additionalOpenQuestionsRenderedCount ?? 0);

  if (renderedOpenQuestionCount > 0) {
    flags.push("with_open_question", "open_question_rendered");
  }

  return flags;
}

function uniqueNoOutputCategories(
  categories: readonly FinalizerNoOutputCategory[],
): FinalizerNoOutputCategory[] {
  return [...new Set(categories)];
}

function uniqueNoOutputStructuralFlags(
  flags: readonly FinalizerNoOutputStructuralFlag[],
): FinalizerNoOutputStructuralFlag[] {
  return [...new Set(flags)];
}

function legacyStructuralCategoriesFromFlags(
  flags: readonly FinalizerNoOutputStructuralFlag[],
): FinalizerNoOutputStructuralCategory[] {
  const categories: FinalizerNoOutputStructuralCategory[] = [];

  if (flags.includes("with_state_delta")) {
    categories.push("with_state_delta");
  }

  if (flags.includes("with_open_question")) {
    categories.push("with_open_question");
  }

  return categories;
}

function toolReminderWritings(result: FinalizerResult): UnsentClosingStepWriting[] {
  return result.toolReminderDiscardedTexts.map((text) => ({ text, followedBy: "tool_reminder" }));
}

// Which writing the turn keeps elsewhere is known only once its emission is final (a guard can
// still replace or rewrite the reply), so the post-generation phase decides that; here every
// writing that holds text is carried, with the decision of the last closing step.
function unsentClosingStepWritings(
  candidates: readonly UnsentClosingStepWriting[],
  result: FinalizerResult,
): DeliberationResult["unsentClosingStepWritings"] {
  const writings = candidates.filter((writing) => writing.text.length > 0);

  return writings.length === 0 ? undefined : { finalDecision: result.decision.kind, writings };
}

function buildFinalizerEmission(
  result: FinalizerResult,
  structuralFlags: readonly FinalizerNoOutputStructuralFlag[] = [],
  options: {
    invalidToolSuppressionReason?: Extract<
      GenerationSuppressionReason,
      "finalizer_failed" | "invalid_tool_after_regenerate"
    >;
    invalidToolDiagnosticAttempt?: FinalizerInvalidToolDiagnostic["attempt"];
    // The initial attempt's prose, for a regenerate that ended invalid. A regenerate
    // that stops at refusal writes nothing, and keeping only its text would drop the
    // draft the initial attempt did write.
    initialAttemptText?: string;
  } = {},
): FinalizerEmission {
  const suppressionReason =
    result.decision.kind === "invalid_tool"
      ? (options.invalidToolSuppressionReason ?? finalizerSuppressionReason(result))
      : finalizerSuppressionReason(result);

  if (suppressionReason !== null) {
    const draftText =
      result.decision.kind !== "invalid_tool"
        ? ""
        : result.text.length > 0
          ? result.text
          : (options.initialAttemptText ?? "");
    const undeliveredDraft =
      draftText.length > 0 ? ({ text: draftText } satisfies UndeliveredDraft) : undefined;
    const noOutputSemanticCategories =
      result.decision.kind === "no_output" ? result.decision.no_output_categories : undefined;
    const noOutputStructuralFlags =
      noOutputSemanticCategories === undefined
        ? undefined
        : uniqueNoOutputStructuralFlags([
            ...structuralFlags,
            ...(noOutputSemanticCategories.includes("when_borg_addressed")
              ? (["borg_directly_addressed"] as const)
              : []),
          ]);
    const noOutputCategories =
      noOutputSemanticCategories === undefined || noOutputStructuralFlags === undefined
        ? undefined
        : uniqueNoOutputCategories([
            ...noOutputSemanticCategories,
            ...legacyStructuralCategoriesFromFlags(noOutputStructuralFlags),
          ]);
    const primaryNoOutputReason =
      noOutputSemanticCategories === undefined
        ? undefined
        : ((result.decision.kind === "no_output"
            ? result.decision.primary_no_output_reason
            : undefined) ?? deriveFinalizerNoOutputPrimaryReason(noOutputSemanticCategories));

    return {
      response: "",
      emitted: false,
      emission: {
        kind: "suppressed",
        reason: suppressionReason,
        ...(noOutputCategories === undefined ? {} : { no_output_categories: noOutputCategories }),
        ...(primaryNoOutputReason === undefined
          ? {}
          : { primary_no_output_reason: primaryNoOutputReason }),
        ...(noOutputStructuralFlags === undefined
          ? {}
          : { structural_no_output_flags: noOutputStructuralFlags }),
        ...(result.decision.kind === "no_output"
          ? { decision_rationale: result.decision.reason }
          : {}),
        ...(result.decision.kind !== "invalid_tool"
          ? {}
          : {
              finalizer_invalid_tool: finalizerInvalidToolDiagnostic(
                result.decision,
                options.invalidToolDiagnosticAttempt ?? "initial",
                result.text.length,
              ),
            }),
        ...(undeliveredDraft === undefined ? {} : { undelivered_draft: undeliveredDraft }),
      },
    };
  }

  if (result.decision.kind === "self_report") {
    return {
      response: result.decision.text,
      emitted: true,
      emission: {
        kind: "message",
        content: result.decision.text,
        persistence_class: result.decision.persistence_class,
        ...(result.decision.discourse_control === undefined
          ? {}
          : { discourse_control: result.decision.discourse_control }),
      },
    };
  }

  if (result.decision.kind === "observe") {
    return {
      response: "",
      emitted: false,
      emission: {
        kind: "observed",
        reason: result.decision.reason,
      },
    };
  }

  if (result.decision.kind === "continue_thought") {
    return {
      response: "",
      emitted: false,
      emission: {
        kind: "continue_thought",
        text: result.decision.text,
      },
    };
  }

  if (result.decision.kind !== "answer") {
    return {
      response: "",
      emitted: false,
      emission: {
        kind: "suppressed",
        reason: "finalizer_failed",
      },
    };
  }

  return {
    response: result.decision.text,
    emitted: true,
    emission: {
      kind: "message",
      content: result.decision.text,
      ...(result.decision.reply_target === undefined
        ? {}
        : { reply_target: result.decision.reply_target }),
      ...(result.decision.discourse_control === undefined
        ? {}
        : { discourse_control: result.decision.discourse_control }),
    },
  };
}

function cognitionThinkingOption(
  options: DeliberatorOptions,
): LLMCompleteOptions["thinking"] | undefined {
  if (options.cognitionThinking?.enabled !== true) {
    return undefined;
  }

  // Adaptive is the supported mode on Opus 4.6+/Sonnet 4.6 (the only mode on
  // 4.7/4.8). It pairs with `effort` (see cognitionEffortOption) and uses
  // tool_choice:auto at the call sites so the model may think before emitting.
  if (options.cognitionThinking.mode === "adaptive") {
    return { type: "adaptive" };
  }

  return {
    type: "enabled",
    budget_tokens: options.cognitionThinking.budget_tokens,
  };
}

function cognitionEffortOption(
  options: DeliberatorOptions,
): LLMCompleteOptions["effort"] | undefined {
  if (
    options.cognitionThinking?.enabled !== true ||
    options.cognitionThinking.mode !== "adaptive"
  ) {
    return undefined;
  }

  return options.cognitionThinking.effort;
}

function allowedEmissionsForParticipationPolicy(
  policy: SessionParticipationPolicy | undefined,
  turnOrigin: TurnOrigin | undefined,
): readonly EmissionToolName[] | undefined {
  switch (policy ?? "active") {
    case "active":
      return turnOrigin === "autonomous"
        ? undefined
        : [
            EMIT_ANSWER_FINALIZER_TOOL_NAME,
            EMIT_OBSERVE_FINALIZER_TOOL_NAME,
            EMIT_NO_OUTPUT_FINALIZER_TOOL_NAME,
            EMIT_SELF_REPORT_FINALIZER_TOOL_NAME,
          ];
    case "paused":
    case "muted":
      return [EMIT_NO_OUTPUT_FINALIZER_TOOL_NAME];
    case "observing":
      return [EMIT_OBSERVE_FINALIZER_TOOL_NAME, EMIT_NO_OUTPUT_FINALIZER_TOOL_NAME];
  }
}

export class Deliberator {
  private readonly tracer: TurnTracer;
  private readonly clock: Clock;

  constructor(private readonly options: DeliberatorOptions) {
    this.tracer = options.tracer ?? NOOP_TRACER;
    this.clock = options.clock ?? new SystemClock();
  }

  private async runFinalizerPhase(
    turnId: string | undefined,
    options: RunFinalizerOptions,
  ): Promise<FinalizerResult> {
    return traceTurnPhase({
      tracer: this.tracer,
      clock: this.clock,
      turnId: turnId ?? "unknown",
      sessionId: options.sessionId,
      phase: "final",
      sub: options.path,
      run: () => runFinalizer(options),
      completedSub: (result) =>
        `path=${options.path} decision=${result.decision.kind} stop=${result.usage.stop_reason ?? "none"}`,
    });
  }

  private async runFinalizerTriad(input: RunFinalizerTriadInput): Promise<DeliberationResult> {
    const response = await this.runFinalizerPhase(
      input.callContext.context.turnId,
      buildFinalizerCallOptions(input.callContext, this.options, {
        path: input.path,
        ...(input.additionalPromptSections === null
          ? {}
          : { additionalPromptSections: input.additionalPromptSections }),
        finalizerAttempt: "initial",
      }),
    );
    const finalizerRetry = await retryInvalidToolFinalizer({
      initial: response,
      availableEmissionNames: input.availableEmissionNames,
      runRetry: (retryPromptSection) =>
        this.runFinalizerPhase(
          input.callContext.context.turnId,
          buildFinalizerCallOptions(input.callContext, this.options, {
            path: input.path,
            additionalPromptSections: appendFinalizerPromptSections(
              input.additionalPromptSections,
              [
                {
                  blockId: INVALID_TOOL_RETRY_BLOCK_ID,
                  text: retryPromptSection,
                },
              ],
            ),
            finalizerAttempt: "regenerate",
            priorToolExchanges: response.toolExchanges,
          }),
        ),
    });
    const responseForResult = finalizerRetry.result;
    // Replacing an emission does not undo calls already dispatched. Keep each
    // attempt's capture local, but carry every call into the turn's action record.
    let toolCalls = [
      ...response.toolCallsMade,
      ...(responseForResult === response ? [] : responseForResult.toolCallsMade),
    ];
    const toolExchanges = [
      ...response.toolExchanges,
      ...(responseForResult === response ? [] : responseForResult.toolExchanges),
    ];
    let usage =
      input.priorUsage === undefined
        ? undefined
        : mergeFinalizerTriadUsage({
            priorUsage: input.priorUsage,
            initial: response,
            result: responseForResult,
          });
    const finalized = buildFinalizerEmission(
      responseForResult,
      input.callContext.structuralNoOutputFlags,
      {
        ...(finalizerRetry.invalidToolAfterRegenerate === undefined
          ? {}
          : {
              invalidToolSuppressionReason: "invalid_tool_after_regenerate",
              invalidToolDiagnosticAttempt: finalizerRetry.invalidToolAfterRegenerate.attempt,
              initialAttemptText: response.text,
            }),
      },
    );
    usage =
      usage ??
      mergeFinalizerTriadUsage({
        initial: response,
        result: responseForResult,
      });
    const writings = unsentClosingStepWritings(
      [
        ...toolReminderWritings(response),
        ...(responseForResult === response
          ? []
          : [
              { text: response.text, followedBy: "retry_instruction" as const },
              ...toolReminderWritings(responseForResult),
            ]),
      ],
      responseForResult,
    );
    // The ledger and verification block are fixed across this turn's closing attempts.
    // The attempt marker follows the decision selected for persistence.
    const closingPageSources: ClosingPageSources = {
      attempt: responseForResult === response ? "initial" : "invalid_tool_retry",
      ...input.pageSources,
    };
    const result: DeliberationResult = {
      ...input.buildResult({
        finalized,
        toolCalls,
        usage,
      }),
      ...(writings === undefined ? {} : { unsentClosingStepWritings: writings }),
      closingPageSources,
    };

    return attachRegenerator(result, async (regeneration) => {
      const regeneratedResponse = await this.runFinalizerPhase(
        input.callContext.context.turnId,
        buildFinalizerCallOptions(input.callContext, this.options, {
          path: input.path,
          additionalPromptSections: appendFinalizerPromptSections(
            input.additionalPromptSections,
            regeneration.additionalPromptSections,
          ),
          finalizerAttempt: "regenerate",
          priorToolExchanges: toolExchanges,
        }),
      );
      const regeneratedFinalized = buildFinalizerEmission(
        regeneratedResponse,
        input.callContext.structuralNoOutputFlags,
        { invalidToolDiagnosticAttempt: "regenerate" },
      );
      toolCalls = [...toolCalls, ...regeneratedResponse.toolCallsMade];

      return {
        ...result,
        response: regeneratedFinalized.response,
        emitted: regeneratedFinalized.emitted,
        emission: regeneratedFinalized.emission,
        tool_calls: toolCalls,
        usage: mergeDeliberationUsage(result.usage, regeneratedResponse.usage),
        closingPageSources: {
          ...closingPageSources,
          attempt: "commitment_regeneration",
        },
        unsentClosingStepWritings: unsentClosingStepWritings(
          [
            ...(result.unsentClosingStepWritings?.writings ?? []),
            ...toolReminderWritings(regeneratedResponse),
          ],
          regeneratedResponse,
        ),
      };
    });
  }

  async run(
    context: DeliberationContext,
    streamWriter?: StreamWriter,
  ): Promise<DeliberationResult> {
    const records = await withRetrievedRecordEvidence(this.options.recordEvidenceReader, {
      episodes: context.retrievalResult,
      semantic: context.retrievedSemantic,
      evidence: context.retrievedEvidence,
    });
    context = {
      ...context,
      retrievalResult: records.episodes,
      retrievedSemantic: records.semantic,
      retrievedEvidence: records.evidence,
    };
    const stakes = context.options?.stakes ?? "low";
    const cognitionThinkingEnabled = this.options.cognitionThinking?.enabled === true;
    const planningMaxTokens =
      context.options?.maxThinkingTokens ?? DEFAULT_DELIBERATION_PLAN_MAX_TOKENS;
    const semanticContextBudget = Math.max(DEFAULT_SEMANTIC_CONTEXT_BUDGET, planningMaxTokens * 4);
    const retrievalContextBudget = DEFAULT_RETRIEVAL_CONTEXT_TOKEN_BUDGET;
    const planRequestedVerificationMembershipTokenBudget =
      this.options.planRequestedVerificationMembershipTokenBudget ??
      DEFAULT_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET;
    // Adaptive thinking spends output tokens; the per-call budget must hold the
    // thinking AND the emission or the model exhausts max_tokens mid-thought and
    // never emits a tool. Raise the output budget when thinking is on. The context
    // budget above stays keyed to planningMaxTokens (unchanged).
    const responseMaxTokens = cognitionThinkingEnabled
      ? THINKING_DELIBERATION_MAX_TOKENS
      : DEFAULT_DELIBERATION_RESPONSE_MAX_TOKENS;
    const plannerCallMaxTokens = cognitionThinkingEnabled
      ? THINKING_DELIBERATION_MAX_TOKENS
      : planningMaxTokens;
    const systemOneMaxTokens = responseMaxTokens;
    const systemTwoMaxTokens = responseMaxTokens;
    const trace =
      this.tracer.enabled && context.turnId !== undefined
        ? {
            tracer: this.tracer,
            turnId: context.turnId,
            sessionId: context.sessionId,
          }
        : undefined;
    const retrievalConfidence =
      context.retrievalConfidence ??
      computeRetrievalConfidence({
        episodes: context.retrievalResult,
        contradictionPresent: context.contradictionPresent ?? false,
        nowMs: this.clock.now(),
      });
    let effectiveContext: DeliberationContext = {
      ...context,
      retrievalConfidence,
    };
    const decision = chooseDeliberationPath(
      context.perception.mode,
      stakes,
      context.retrievalResult,
      context.contradictionPresent,
      retrievalConfidence,
      trace,
      context.routingOverride,
      {
        routing: context.contradictionRouting ?? null,
        cooldown: context.contradictionRoutingCooldown,
        audienceKey: context.audienceEntityId ?? context.audience ?? context.sessionId,
        currentTurn: context.workingMemory.turn_counter,
        cooldownTurns: context.contradictionRoutingConfig?.cooldownTurns,
        enabled: context.contradictionRoutingConfig?.enabled ?? true,
      },
    );
    effectiveContext = {
      ...effectiveContext,
      autonomyTriggerPresentation:
        effectiveContext.autonomyTrigger == null
          ? undefined
          : renderAutonomyTriggerPresentation(effectiveContext.autonomyTrigger),
      // Capture every candidate generation. Each live renderer reports its
      // actual membership; a digest can show a goal omitted from the trigger.
      goalPresentations:
        effectiveContext.turnOrigin === "autonomous"
          ? (effectiveContext.selfSnapshot.goalPresentations ?? [])
          : [],
      contradictionRoutingTier: decision.contradiction_tier,
      deliberationPath: decision.path,
    };
    const allowedEmissions = allowedEmissionsForParticipationPolicy(
      effectiveContext.participationPolicy,
      effectiveContext.turnOrigin,
    );
    const availableEmissionNames = resolveAvailableEmissionNames(
      allowedEmissions,
      effectiveContext.turnOrigin,
    );
    const manualOutboundAuthorized =
      isCreatorInOperatorContext({
        currentSenderBorgRole: effectiveContext.creatorContext?.currentSenderBorgRole ?? null,
        sessionAudienceRole: effectiveContext.creatorContext?.sessionAudienceRole ?? null,
      }) &&
      (effectiveContext.operatorSessionSnapshot?.sessions.some(
        (session) => session.outbound_targetable,
      ) ??
        false);
    const autonomousOutboundAuthorized =
      effectiveContext.turnOrigin === "autonomous" &&
      (effectiveContext.autonomousOutbound?.targets.length ?? 0) > 0;
    const outboundToolAvailable =
      exposesOutboundTool(effectiveContext.turnOrigin) &&
      (manualOutboundAuthorized || autonomousOutboundAuthorized);
    const availableEmissionTools = resolveAvailableEmissionTools(
      allowedEmissions,
      effectiveContext.turnOrigin,
    );
    const nonTerminalFinalizerTools = resolveFinalizerNonTerminalTools({
      dispatcher: this.options.toolDispatcher,
      turnOrigin: effectiveContext.turnOrigin,
    });
    const availableNonTerminalFinalizerTools = nonTerminalFinalizerTools.filter(
      (tool) => tool.name !== OUTBOUND_POST_TOOL_NAME || outboundToolAvailable,
    );
    effectiveContext = {
      ...effectiveContext,
      ...(effectiveContext.turnOrigin === "autonomous"
        ? {
            autonomousFinalizerToolMenu: buildFinalizerToolMenuItems([
              ...availableEmissionTools,
              ...availableNonTerminalFinalizerTools,
            ]),
          }
        : {}),
    };
    const baseSystemPromptOptions: BuildBaseSystemPromptOptions = {
      retrievalContextBudget,
      semanticContextBudget,
      nowMs: this.clock.now(),
      participationPolicy: effectiveContext.participationPolicy ?? "active",
      ...(this.options.hostCapabilities === undefined
        ? {}
        : { hostCapabilities: this.options.hostCapabilities }),
      ...(this.options.promptBlocks === undefined
        ? {}
        : { promptBlocks: this.options.promptBlocks }),
    };
    const baseSystemPrompt = buildBaseSystemPrompt(effectiveContext, baseSystemPromptOptions);
    const cacheableBaseSystemPrompt = buildCacheableBaseSystemPromptParts(
      effectiveContext,
      baseSystemPromptOptions,
    );
    const dialogueMessages = buildDialogueMessages(context.recencyMessages, context.userMessage);
    const currentUserBlockMessages = withCurrentUserContentBlocks(
      toContentBlockMessages(dialogueMessages),
      context.currentUserContent,
    );
    const finalizerEvidenceLedger = withFinalizerImageBudget(
      currentUserBlockMessages,
      context.evidenceLedger,
      { maxImagesPerLlmCall: this.options.maxImagesPerLlmCall },
    );
    const ledgerPage =
      finalizerEvidenceLedger == null ||
      (finalizerEvidenceLedger === context.evidenceLedger &&
        context.evidenceLedgerPromptSection != null)
        ? {
            text: context.evidenceLedgerPromptSection,
            sharedStateSources: finalizerEvidenceLedger?.[LEDGER_SHARED_STATE_SOURCES],
          }
        : renderEvidenceLedgerPage(finalizerEvidenceLedger, {
            sharedState: this.options.sharedStateRenderOptions,
          });
    const finalizerGroundingPromptSections = compactPromptSurfaceAdditionalSections([
      promptSurfaceAdditionalSection("borg_evidence_ledger", ledgerPage.text),
      promptSurfaceAdditionalSection(
        "borg_session_reentry_continuity",
        context.sessionReentryContinuityPromptSection,
      ),
    ]);
    const sharedStateSources = collectClosingPageSharedStateSources(ledgerPage.sharedStateSources);
    const pageSources = {
      ledger_sections: collectClosingPageLedgerSources(
        ledgerPage.text == null ? null : finalizerEvidenceLedger,
      ),
      ...(sharedStateSources === undefined ? {} : { shared_audience_state: sharedStateSources }),
    };
    const dialogueBlockMessages = withLedgerImageContentBlocks(
      currentUserBlockMessages,
      finalizerEvidenceLedger,
      { maxImagesPerLlmCall: this.options.maxImagesPerLlmCall },
    );
    const thinking = cognitionThinkingOption(this.options);
    const effort = cognitionEffortOption(this.options);
    // Spread into every being-cognition LLM call (finalizer + s2 planner). Thinking
    // and effort travel together; those call sites use tool_choice:auto when
    // thinking is active, since the API rejects thinking under forced tool use.
    const reasoningCallOptions = {
      ...(thinking === undefined ? {} : { thinking }),
      ...(effort === undefined ? {} : { effort }),
    };
    const baseFinalizerCallContext = {
      context,
      effectiveContext: {
        ...effectiveContext,
        evidenceLedger: finalizerEvidenceLedger ?? null,
      },
      baseSystemPromptOptions,
      initialMessages: dialogueBlockMessages,
      reasoningCallOptions,
      allowedEmissions,
      outboundToolAvailable,
      tracer: this.tracer,
    } satisfies Omit<FinalizerCallOptionsContext, "maxTokens" | "structuralNoOutputFlags">;

    if (decision.path === "system_1") {
      const finalizerStructuralFlags = structuralNoOutputFlags(effectiveContext);

      return this.runFinalizerTriad({
        callContext: {
          ...baseFinalizerCallContext,
          maxTokens: systemOneMaxTokens,
          structuralNoOutputFlags: finalizerStructuralFlags,
        },
        path: "system_1",
        additionalPromptSections:
          finalizerGroundingPromptSections.length === 0 ? null : finalizerGroundingPromptSections,
        availableEmissionNames,
        pageSources,
        buildResult: ({ finalized, toolCalls, usage }) => ({
          path: "system_1",
          response: finalized.response,
          emitted: finalized.emitted,
          emission: finalized.emission,
          emissionRecommendation: "emit",
          thoughtStreamEntryIds: [],
          thoughts: [],
          tool_calls: toolCalls,
          usage,
          decision_reason: decision.reason,
          retrievedEpisodes: [...context.retrievalResult],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        }),
      });
    }

    // S2 staged: the planner emits advisory structured context for the fully
    // grounded finalizer. The compact variant gives that internal pass a
    // planning-specific presentation of the already assembled context; the
    // legacy rollback variant retains the prior full-base surface exactly.
    const compactPlannerLedger =
      context.evidenceLedger === undefined || context.evidenceLedger === null
        ? null
        : buildCompactPlannerLedgerPrompt(context.evidenceLedger, {
            sharedState: this.options.sharedStateRenderOptions,
          });
    const forcedContradictionOpenQuestionsPrompt =
      renderForcedContradictionOpenQuestionsPrompt(context);
    const plannerAdditionalPromptSections = compactPromptSurfaceAdditionalSections([
      promptSurfaceAdditionalSection(
        "borg_unresolved_contradiction_open_questions",
        forcedContradictionOpenQuestionsPrompt,
      ),
      promptSurfaceAdditionalSection(
        "borg_compact_planner_ledger",
        compactPlannerLedger?.promptSection,
      ),
      promptSurfaceAdditionalSection(
        "borg_session_reentry_continuity",
        context.sessionReentryContinuityPromptSection,
      ),
    ]);

    if (compactPlannerLedger !== null && this.tracer.enabled && context.turnId !== undefined) {
      this.tracer.emit("deliberation.planner_ledger.completed", {
        turnId: context.turnId,
        session_id: context.sessionId,
        entry_counts: toTraceJsonValue(compactPlannerLedger.traceSummary.entryCountsBySection),
        omitted_entry_counts: toTraceJsonValue(
          compactPlannerLedger.traceSummary.omittedEntryCountsBySection,
        ),
        accounting_omitted_from_page: toTraceJsonValue(
          compactPlannerLedger.traceSummary.accountingOmittedFromPage ?? {},
        ),
        budget_outcome: toTraceJsonValue(compactPlannerLedger.traceSummary.budgetOutcome),
        estimated_tokens_by_section: toTraceJsonValue(
          compactPlannerLedger.traceSummary.estimatedTokensBySection,
        ),
        shared_state_entry_count: compactPlannerLedger.traceSummary.sharedStateEntryCount,
        shared_state_rendered_token_estimate:
          compactPlannerLedger.traceSummary.sharedStateRenderedTokens,
        shared_state_rendered_by_kind: toTraceJsonValue(
          compactPlannerLedger.traceSummary.sharedStateRenderedByKind,
        ),
        total_estimated_tokens: compactPlannerLedger.traceSummary.totalEstimatedTokens,
        target_tokens: compactPlannerLedger.traceSummary.targetTokens,
        hard_cap_tokens: compactPlannerLedger.traceSummary.hardCapTokens,
      });
    }

    const captureSelected = this.options.plannerContextCapture?.shouldCapture() === true;
    const captureTimestamp = captureSelected
      ? this.options.plannerContextCapture?.capturedAt()
      : undefined;
    const plannerSurfaceVariant = this.options.plannerSurfaceVariant ?? "compact";
    // In legacy mode with capture disabled, avoid copying the full assembled
    // context solely for an unused compact-surface render closure.
    const plannerRenderContext =
      plannerSurfaceVariant === "compact" || captureSelected
        ? {
            ...effectiveContext,
            nowMs: baseSystemPromptOptions.nowMs,
          }
        : null;
    const plannerSurface =
      plannerSurfaceVariant === "compact"
        ? {
            variant: "compact" as const,
            ...buildCompactPlannerSystemPrompt({
              context: plannerRenderContext!,
              staticPrefix: cacheableBaseSystemPrompt.staticPrefix,
              compactPlannerLedger,
              additionalPromptSections: plannerAdditionalPromptSections,
            }),
          }
        : ({ variant: "legacy" } as const);
    const captureRenderInput = captureSelected
      ? createPlannerCaptureRenderInput({
          context: plannerRenderContext!,
          legacyBaseSystemPrompt: baseSystemPrompt,
          compactStaticPrefix: cacheableBaseSystemPrompt.staticPrefix,
          compactPlannerLedger,
          additionalPromptSections: plannerAdditionalPromptSections,
          dialogueMessages,
          model: this.options.cognitionModel,
          maxTokens: plannerCallMaxTokens,
          ...(thinking === undefined ? {} : { thinking }),
          ...(effort === undefined ? {} : { effort }),
        })
      : null;
    let livePlannerRequest: PlannerRequestAnchor | undefined;
    let livePlannerOutcome: S2PlannerOutcome | undefined;
    const capturePlannerOutcome = async (liveOutput?: S2PlannerResult): Promise<void> => {
      if (
        captureRenderInput === null ||
        captureTimestamp === undefined ||
        livePlannerOutcome === undefined ||
        this.options.plannerContextCapture === undefined
      ) {
        return;
      }
      await this.options.plannerContextCapture.capture({
        capturedAt: captureTimestamp,
        liveSurfaceVariant: plannerSurface.variant,
        renderInput: captureRenderInput,
        liveOutcome: livePlannerOutcome,
        ...(liveOutput === undefined ? {} : { liveOutput }),
        ...(livePlannerRequest === undefined ? {} : { liveRequest: livePlannerRequest }),
      });
    };
    let planner: S2PlannerResult;
    try {
      planner = await runS2Planner({
        llmClient: this.options.llmClient,
        model: this.options.cognitionModel,
        baseSystemPrompt,
        dialogueMessages,
        selfSnapshot: context.selfSnapshot,
        additionalPromptSections: plannerAdditionalPromptSections,
        maxTokens: plannerCallMaxTokens,
        ...reasoningCallOptions,
        tracer: this.tracer,
        turnId: context.turnId,
        sessionId: context.sessionId,
        turnOrigin: effectiveContext.turnOrigin,
        plannerSurface,
        onPromptPresented: () => {
          const shown = new Set(
            plannerSurface.variant === "compact"
              ? (plannerSurface.shownGoalIds ?? [])
              : cacheableBaseSystemPrompt.shownGoalIds,
          );
          const presentations = (effectiveContext.goalPresentations ?? []).filter((goal) =>
            shown.has(goal.goalId),
          );
          recordShownGoalPresentations(presentations);
          this.options.goalPresentation?.presented(
            presentations,
            context.turnId ?? "autonomous",
            executivePresentationGoalIds(effectiveContext.autonomyTrigger),
          );
        },
        ...(captureSelected
          ? {
              onRequestPrepared: (request: S2PlannerRequestSnapshot) => {
                livePlannerRequest ??= anchorPlannerRequest(request);
              },
              onOutcome: (outcome: S2PlannerOutcome) => {
                livePlannerOutcome = outcome;
              },
            }
          : {}),
      });
    } catch (error) {
      livePlannerOutcome ??= {
        status: "threw",
        attempts: livePlannerRequest?.attempt ?? 0,
        structuralReason: "non_retryable_planner_error",
        error:
          error instanceof Error
            ? { name: error.name, message: error.message }
            : { name: "UnknownThrownValue", message: String(error) },
      };
      await capturePlannerOutcome();
      throw error;
    }
    await capturePlannerOutcome(planner);
    const plan = planner.plan;
    const thoughts = plan === null ? [] : [formatTurnPlanForThought(plan)];
    const persistedThoughtEntries = await persistDeliberationThoughts(streamWriter, thoughts, {
      turnId: context.turnId,
    });
    const thoughtsPersisted = persistedThoughtEntries.length > 0;

    if (this.tracer.enabled && context.turnId !== undefined) {
      const persistedEntry = persistedThoughtEntries[0];

      if (persistedEntry !== undefined) {
        this.tracer.emit("deliberation.plan_persistence.completed", {
          turnId: context.turnId,
          session_id: context.sessionId,
          streamEntryId: persistedEntry.id,
        });
      } else {
        this.tracer.emit("deliberation.plan_persistence.skipped", {
          turnId: context.turnId,
          session_id: context.sessionId,
          reason:
            plan === null
              ? "no_plan_extracted"
              : streamWriter === undefined
                ? "stream_writer_unavailable"
                : "empty_thoughts",
        });
      }
    }

    // Verification steps from the plan drive any secondary retrieval. If the
    // plan didn't surface anything to double-check, we skip the re-retrieve
    // call entirely (Phase D removed the regex-on-scratchpad approach).
    const verificationQuery = plan === null ? "" : plan.verification_steps.join("; ").trim();
    const secondaryRetrieval =
      verificationQuery.length > 0 && context.reRetrieve !== undefined
        ? await withRetrievedRecordEvidence(
            this.options.recordEvidenceReader,
            await context.reRetrieve(verificationQuery, { limit: 3 }),
          )
        : null;
    const secondaryRetrievalReadAtMs = secondaryRetrieval?.retrieval_read_at_ms ?? null;
    const liveFinalizerSurfaceVariant = resolveFinalizerSurfaceVariant(
      this.options.finalizerSurfaceVariant,
      effectiveContext.turnOrigin,
    );
    const verification = {
      ran: secondaryRetrieval !== null,
      shown: emptyClosingPageSourceList(),
      listed: emptyClosingPageSourceList(),
    };

    const shouldRenderAdditionalRetrieval =
      effectiveContext.turnOrigin !== "autonomous" || verificationQuery.length > 0;
    const additionalRetrievalBlock = shouldRenderAdditionalRetrieval
      ? renderTaggedPromptBlock(UNTRUSTED_DATA_PREAMBLE, [
          {
            tag: "borg_additional_retrieval",
            content: summarizeRetrievedEvidence(
              "Additional retrieval",
              {
                evidence: secondaryRetrieval?.evidence ?? [],
                episodes: secondaryRetrieval?.episodes ?? [],
                semantic: secondaryRetrieval?.semantic ?? null,
                openQuestions: secondaryRetrieval?.open_questions ?? [],
              },
              retrievalContextBudget,
              liveFinalizerSurfaceVariant === "legacy"
                ? (source) => addClosingPageSource(verification.shown, source)
                : undefined,
            ),
          },
        ])
      : null;
    const compactVerificationRetrievalBlock =
      verificationQuery.length === 0
        ? null
        : renderTaggedPromptBlock(UNTRUSTED_DATA_PREAMBLE, [
            {
              tag: "borg_additional_retrieval",
              content:
                secondaryRetrieval === null
                  ? renderPlanRequestedVerificationNotCompleted()
                  : renderPlanRequestedVerificationRetrieval(
                      secondaryRetrieval,
                      retrievalContextBudget,
                      planRequestedVerificationMembershipTokenBudget,
                      {
                        rowsTotalReadAtMs: secondaryRetrievalReadAtMs!,
                        currentTimeMs: baseSystemPromptOptions.nowMs ?? secondaryRetrievalReadAtMs!,
                        ...(liveFinalizerSurfaceVariant === "compact"
                          ? {
                              onSource: (source, includePayload) =>
                                addClosingPageSource(
                                  includePayload ? verification.shown : verification.listed,
                                  source,
                                ),
                              onMembershipCarveOutOverflow: (overflow) => {
                                console.error(
                                  "Plan-requested verification membership carve-out exceeds its token budget",
                                  {
                                    session_id: context.sessionId,
                                    turn_id: context.turnId ?? null,
                                    ...overflow,
                                  },
                                );
                              },
                            }
                          : {}),
                      },
                    ),
            },
          ]);
    const planSection = plan === null ? null : formatTurnPlanForPrompt(plan);
    const additionalPromptSections = compactPromptSurfaceAdditionalSections([
      promptSurfaceAdditionalSection("borg_s2_plan", planSection),
      promptSurfaceAdditionalSection("borg_additional_retrieval", additionalRetrievalBlock),
      promptSurfaceAdditionalSection(
        COMPACT_FINALIZER_VERIFICATION_RETRIEVAL_BLOCK_ID,
        compactVerificationRetrievalBlock,
      ),
      ...finalizerGroundingPromptSections,
    ]);
    const finalizerStructuralFlags = structuralNoOutputFlags(effectiveContext, {
      additionalOpenQuestionsRenderedCount: secondaryRetrieval?.open_questions.length ?? 0,
    });

    return this.runFinalizerTriad({
      callContext: {
        ...baseFinalizerCallContext,
        maxTokens: systemTwoMaxTokens,
        structuralNoOutputFlags: finalizerStructuralFlags,
      },
      path: "system_2",
      additionalPromptSections,
      availableEmissionNames,
      pageSources: { ...pageSources, verification_retrieval: verification },
      priorUsage: planner.usage,
      buildResult: ({ finalized, toolCalls, usage }) => {
        return {
          path: "system_2",
          response: finalized.response,
          emitted: finalized.emitted,
          emission: finalized.emission,
          emissionRecommendation: "emit",
          thoughtStreamEntryIds: persistedThoughtEntries.map((entry) => entry.id),
          thoughts,
          tool_calls: toolCalls,
          usage,
          decision_reason: decision.reason,
          retrievedEpisodes: dedupeRetrievedEpisodes([
            ...context.retrievalResult,
            ...(secondaryRetrieval?.episodes ?? []),
          ]),
          referencedEpisodeIds: null,
          intents: plan === null ? [] : [...plan.intents],
          thoughtsPersisted,
        };
      },
    });
  }
}
