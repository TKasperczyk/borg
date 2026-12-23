import { classifyLlmStopReason } from "../../llm/stop-reason.js";
import type {
  LLMClient,
  LLMContentBlock,
  LLMContentBlockMessage,
  LLMConverseOptions,
  LLMConverseResult,
  LLMStreamTextHandler,
  LLMToolDefinition,
  LLMToolUseBlock,
} from "../../llm/index.js";
import { toAnthropicToolDefinitions } from "../../tools/anthropic.js";
import type {
  ToolDefinition,
  ToolDispatchResult,
  ToolDispatcher,
  ToolOrigin,
} from "../../tools/dispatcher.js";
import type { BorgRole } from "../../memory/commitments/index.js";
import type { SessionAudienceRole } from "../../sessions/index.js";
import type { TurnTracer } from "../../tracing/tracer.js";
import type { TurnOrigin } from "../types.js";
import { DEFAULT_DELIBERATION_PLAN_CALL_TIMEOUT_MS } from "../deliberation/constants.js";
import { buildUsageTraceBlock, toTraceJsonValue } from "../../tracing/tracer.js";
import {
  summarizeToolSchemas,
  traceLlmCallRetryHook,
  traceLlmCallError,
  traceLlmToolChoiceTranslationHook,
} from "../../tracing/llm-call-trace.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { LLMError } from "../../util/errors.js";
import type { EntityId, SessionId } from "../../util/ids.js";
import type { JsonValue } from "../../util/json-value.js";
import { serializeJsonValue } from "../../util/json-value.js";

const DEFAULT_MAX_ITERATIONS = 5;
const DEFAULT_MAX_TOOL_CALLS_PER_ITERATION = 5;
const AUTONOMOUS_MAX_ITERATIONS = 8;
const TOOL_ROUNDS_EXHAUSTED = "tool_rounds_exhausted";
const TERMINAL_ONLY_NOTICE =
  "The tool rounds for this step are used up. Only a terminal emission call is accepted in the next response.";
export const AUTONOMOUS_TOOL_LOOP_WALL_CLOCK_BUDGET_MS =
  2 * DEFAULT_DELIBERATION_PLAN_CALL_TIMEOUT_MS;
export const AUTONOMOUS_TOOL_LOOP_TOOL_ROUND_BUDGET_MS =
  AUTONOMOUS_TOOL_LOOP_WALL_CLOCK_BUDGET_MS - DEFAULT_DELIBERATION_PLAN_CALL_TIMEOUT_MS;

export type ToolLoopUsage = {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
  stop_reason: string | null;
};

export type ToolLoopCallRecord = {
  callId: string;
  name: string;
  input: unknown;
  output?: unknown;
  // The dispatcher's error text when ok is false.
  error?: string;
  errorCode?: string;
  ok: boolean;
  skipped?: true;
  durationMs: number;
};

export type ToolLoopResultObservation = {
  ordinal: number;
  iteration: number;
  batchPosition: number;
  callId: string;
  toolName: string;
  rawArguments: unknown;
  disposition:
    | "dispatched"
    | "skipped_unavailable"
    | "skipped_iteration_cap"
    | "skipped_tool_rounds";
  result: { ok: true; output: unknown } | { ok: false; error: string };
  durationMs: number;
};

export type ToolLoopResultObserver = {
  observe(observation: ToolLoopResultObservation): void;
  markIncomplete(error: unknown): void;
};

export type ExecuteToolLoopOptions = {
  llmClient: LLMClient;
  dispatcher: ToolDispatcher;
  sessionId: SessionId;
  model: string;
  systemPrompt?: LLMConverseOptions["system"];
  initialMessages: readonly LLMContentBlockMessage[];
  tools: readonly ToolDefinition[];
  origin: ToolOrigin;
  turnOrigin?: TurnOrigin;
  audienceEntityId?: EntityId | null;
  currentSenderBorgRole?: BorgRole | null;
  sessionAudienceRole?: SessionAudienceRole;
  provenance?: unknown;
  onRetrievalDegraded?: (
    degradation: import("../../retrieval/degradation.js").RetrievalDegradation,
  ) => void;
  budget: string;
  maxTokens?: number;
  timeoutMs?: number;
  temperature?: number;
  thinking?: LLMConverseOptions["thinking"];
  effort?: LLMConverseOptions["effort"];
  suppressRawTextStream?: LLMConverseOptions["suppressRawTextStream"];
  toolChoice?: LLMConverseOptions["tool_choice"];
  maxIterations?: number;
  maxToolCallsPerIteration?: number;
  clock?: Pick<Clock, "now">;
  terminalToolNames?: readonly string[];
  /** Advertised schemas that are structurally unavailable on this turn. */
  unavailableToolNames?: readonly string[];
  stream?: boolean;
  onTextDelta?: LLMStreamTextHandler;
  tracer?: TurnTracer;
  turnId?: string;
  traceLabel?: string;
  /** Exact transport request snapshot, synchronously exposed before each LLM attempt. */
  onRequestPrepared?: (request: LLMConverseOptions, attempt: number) => void;
  onPromptPresented?: () => void;
  /** Best-effort capture hook. Observer failures never alter the live tool loop. */
  toolResultObserver?: ToolLoopResultObserver;
};

export type ToolLoopResult = {
  text: string;
  iterations: number;
  toolCallsMade: ToolLoopCallRecord[];
  /**
   * Each completed exchange pairs an assistant tool-call message with its user
   * result message. A terminal-only response contributes just its skipped calls
   * and their error results.
   */
  toolExchanges: LLMContentBlockMessage[];
  terminalToolCalls: LLMToolUseBlock[];
  stopReason: "text" | "max_iterations" | "terminal_tool";
  usage: ToolLoopUsage;
  /**
   * Texts of responses the client discarded to ask again with a tool reminder, across all
   * iterations, in the order written. Only responses that held text are listed.
   */
  toolReminderDiscardedTexts: string[];
};

export function resolveToolLoopLimits(
  options: Pick<ExecuteToolLoopOptions, "origin" | "maxIterations" | "maxToolCallsPerIteration">,
): { maxIterations: number; maxToolCallsPerIteration: number } {
  return {
    maxIterations:
      options.maxIterations ??
      (options.origin === "autonomous" ? AUTONOMOUS_MAX_ITERATIONS : DEFAULT_MAX_ITERATIONS),
    maxToolCallsPerIteration:
      options.maxToolCallsPerIteration ?? DEFAULT_MAX_TOOL_CALLS_PER_ITERATION,
  };
}

function sumOptional(current: number | undefined, next: number | undefined): number | undefined {
  if (current === undefined && next === undefined) {
    return undefined;
  }

  return (current ?? 0) + (next ?? 0);
}

function aggregateUsage(current: ToolLoopUsage, next: ToolLoopUsage): ToolLoopUsage {
  const cacheCreation = sumOptional(
    current.cache_creation_input_tokens,
    next.cache_creation_input_tokens,
  );
  const cacheRead = sumOptional(current.cache_read_input_tokens, next.cache_read_input_tokens);

  return {
    input_tokens: current.input_tokens + next.input_tokens,
    output_tokens: current.output_tokens + next.output_tokens,
    stop_reason: next.stop_reason,
    ...(cacheCreation === undefined ? {} : { cache_creation_input_tokens: cacheCreation }),
    ...(cacheRead === undefined ? {} : { cache_read_input_tokens: cacheRead }),
  };
}

function cloneMessage(message: LLMContentBlockMessage): LLMContentBlockMessage {
  return {
    role: message.role,
    content: [...message.content],
  };
}

function isToolUseBlock(block: LLMContentBlock): block is LLMToolUseBlock {
  return block.type === "tool_use";
}

function extractText(blocks: readonly LLMContentBlock[]): string {
  return blocks
    .filter((block): block is Extract<LLMContentBlock, { type: "text" }> => block.type === "text")
    .map((block) => block.text)
    .join("");
}

function buildToolResultBlock(
  result: ToolDispatchResult,
): Extract<LLMContentBlock, { type: "tool_result" }> {
  if (result.ok) {
    return {
      type: "tool_result",
      tool_use_id: result.callId,
      content: serializeJsonValue(result.output),
    };
  }

  return {
    type: "tool_result",
    tool_use_id: result.callId,
    content: result.error,
    is_error: true,
  };
}

function toCallRecord(
  block: LLMToolUseBlock,
  result: ToolDispatchResult,
  skipped: boolean,
): ToolLoopCallRecord {
  return {
    callId: result.callId,
    name: result.toolName,
    input: block.input,
    ...(result.ok
      ? { output: result.output }
      : {
          error: result.error,
          ...(result.errorCode === undefined ? {} : { errorCode: result.errorCode }),
        }),
    ok: result.ok,
    ...(skipped ? { skipped: true } : {}),
    durationMs: result.durationMs,
  };
}

function observeToolResult(
  observer: ToolLoopResultObserver | undefined,
  observation: ToolLoopResultObservation,
): void {
  if (observer === undefined) return;
  try {
    observer.observe(observation);
  } catch (error) {
    try {
      observer.markIncomplete(error);
    } catch {
      // Capture is observational. Even a broken failure callback must not
      // reach or alter the live tool loop.
    }
  }
}

async function dispatchToolUseBlock(
  dispatcher: ToolDispatcher,
  options: Pick<
    ExecuteToolLoopOptions,
    | "sessionId"
    | "origin"
    | "turnOrigin"
    | "turnId"
    | "audienceEntityId"
    | "currentSenderBorgRole"
    | "sessionAudienceRole"
    | "provenance"
    | "onRetrievalDegraded"
  >,
  block: LLMToolUseBlock,
): Promise<ToolDispatchResult> {
  try {
    return await dispatcher.dispatch({
      callId: block.id,
      toolName: block.name,
      input: block.input,
      sessionId: options.sessionId,
      turnId: options.turnId,
      origin: options.origin,
      turnOrigin: options.turnOrigin,
      audienceEntityId: options.audienceEntityId,
      currentSenderBorgRole: options.currentSenderBorgRole,
      sessionAudienceRole: options.sessionAudienceRole,
      provenance: options.provenance,
      onRetrievalDegraded: options.onRetrievalDegraded,
    });
  } catch (error) {
    return {
      callId: block.id,
      toolName: block.name,
      ok: false,
      error: error instanceof Error ? `${error.name}: ${error.message}` : String(error),
      durationMs: 0,
    };
  }
}

/**
 * Execute a tool-use conversation loop for a normal turn.
 *
 * Tool calls within a single iteration run sequentially in the exact order
 * the model emitted them. That keeps dispatcher-written `tool_call` /
 * `tool_result` stream entries deterministic, and the returned `tool_result`
 * blocks stay aligned with the model's emission order. `writeScope` on tool
 * definitions remains metadata for future policy work, such as explicit user
 * confirmation before writes; current enforcement is the explicit tool list
 * passed into this loop plus the dispatcher's origin checks.
 */
export async function executeToolLoop(options: ExecuteToolLoopOptions): Promise<ToolLoopResult> {
  const { maxIterations, maxToolCallsPerIteration } = resolveToolLoopLimits(options);
  const wallClock = options.clock ?? new SystemClock();
  const loopStartedAt = wallClock.now();
  const autonomousToolRoundDeadline = loopStartedAt + AUTONOMOUS_TOOL_LOOP_TOOL_ROUND_BUDGET_MS;
  const autonomousLoopDeadline = loopStartedAt + AUTONOMOUS_TOOL_LOOP_WALL_CLOCK_BUDGET_MS;
  const messages = options.initialMessages.map((message) => cloneMessage(message));
  // Regeneration carries completed tool calls and results. The client reminder
  // exchange is needed only for the signed transcript within this loop.
  const toolExchanges: LLMContentBlockMessage[] = [];
  const anthropicTools = toAnthropicToolDefinitions(options.tools);
  const allowedToolNames = new Set(options.tools.map((tool) => tool.name));
  const unavailableToolNames = new Set(options.unavailableToolNames ?? []);
  const isToolAvailable = (name: string): boolean =>
    allowedToolNames.has(name) && !unavailableToolNames.has(name);
  const terminalToolNames = new Set(options.terminalToolNames?.filter(isToolAvailable));
  const hasCallableTerminalTool = terminalToolNames.size > 0;
  const toolCallsMade: ToolLoopCallRecord[] = [];
  const toolReminderDiscardedTexts: string[] = [];
  let iterations = 0;
  const toolsEnabled = anthropicTools.length > 0 && options.toolChoice?.type !== "none";
  let toolRoundsExhausted = false;
  let lastResponseText = "";
  let usage: ToolLoopUsage = {
    input_tokens: 0,
    output_tokens: 0,
    stop_reason: null,
  };
  const traceEnabled = options.tracer?.enabled === true && options.turnId !== undefined;
  const traceLabel = options.traceLabel ?? options.budget;
  const onTransportRetry = traceLlmCallRetryHook({
    tracer: options.tracer,
    turnId: options.turnId,
    sessionId: options.sessionId,
    label: traceLabel,
  });
  const onToolChoiceTranslated = traceLlmToolChoiceTranslationHook({
    tracer: options.tracer,
    turnId: options.turnId,
    sessionId: options.sessionId,
    label: traceLabel,
  });
  const onToolReminderDiscardedText = (text: string): void => {
    toolReminderDiscardedTexts.push(text);
  };
  const finish = (
    text: string,
    stopReason: ToolLoopResult["stopReason"],
    terminalToolCalls: LLMToolUseBlock[] = [],
  ): ToolLoopResult => ({
    text,
    iterations,
    toolCallsMade,
    toolExchanges,
    terminalToolCalls,
    stopReason,
    usage,
    toolReminderDiscardedTexts,
  });

  while (true) {
    let autonomousRequestDeadline: number | null = null;

    if (options.origin === "autonomous") {
      const nowMs = wallClock.now();

      if (nowMs >= autonomousLoopDeadline) {
        return finish(lastResponseText, "max_iterations");
      }

      if (toolsEnabled && nowMs >= autonomousToolRoundDeadline) {
        toolRoundsExhausted = true;
      }

      autonomousRequestDeadline =
        toolsEnabled && !toolRoundsExhausted ? autonomousToolRoundDeadline : autonomousLoopDeadline;
    }

    const iteration = iterations + 1;
    const canRunTools = toolsEnabled && !toolRoundsExhausted;
    const terminalOnly = toolRoundsExhausted && hasCallableTerminalTool;
    if (terminalOnly) {
      const notice = { type: "text", text: TERMINAL_ONLY_NOTICE } as const;
      const lastResult = toolExchanges.at(-1);
      if (lastResult === undefined) {
        messages.push({ role: "user", content: [notice] });
      } else {
        // This is the latest result, after every thinking block we are replaying.
        // Store the same message in the exchange that regeneration will carry.
        const resultWithNotice = { ...lastResult, content: [...lastResult.content, notice] };
        messages[messages.length - 1] = resultWithNotice;
        toolExchanges[toolExchanges.length - 1] = resultWithNotice;
      }
    }

    const callTrace = {
      iteration,
      ...(terminalOnly ? { terminalOnly: true } : {}),
    };
    if (traceEnabled && options.turnId !== undefined) {
      options.tracer?.emit("llm_call.started", {
        turnId: options.turnId,
        session_id: options.sessionId,
        label: traceLabel,
        ...callTrace,
        model: options.model,
        promptCharCount: countConversePromptChars(options.systemPrompt, messages),
        toolSchemas: summarizeToolSchemas(anthropicTools),
        ...(options.tracer.includePayloads
          ? {
              prompt: toTraceJsonValue({
                system: options.systemPrompt ?? null,
                messages,
                tools: anthropicTools,
              }),
            }
          : {}),
      });
    }

    const converseOptions = {
      model: options.model,
      system: options.systemPrompt,
      messages,
      // Replayed thinking is bound to the tool list from its original request.
      ...(anthropicTools.length > 0
        ? {
            tools: anthropicTools,
            tool_choice: canRunTools || terminalOnly ? options.toolChoice : { type: "none" },
          }
        : {}),
      max_tokens: options.maxTokens,
      ...(options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs }),
      ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
      ...(options.thinking === undefined ? {} : { thinking: options.thinking }),
      ...(options.effort === undefined ? {} : { effort: options.effort }),
      ...(options.suppressRawTextStream === undefined
        ? {}
        : { suppressRawTextStream: options.suppressRawTextStream }),
      ...(onTransportRetry === undefined ? {} : { onTransportRetry }),
      ...(onToolChoiceTranslated === undefined ? {} : { onToolChoiceTranslated }),
      onToolReminderDiscardedText,
      ...(autonomousRequestDeadline === null
        ? {}
        : {
            timeoutMs: Math.max(
              1,
              Math.min(
                DEFAULT_DELIBERATION_PLAN_CALL_TIMEOUT_MS,
                Math.floor(autonomousRequestDeadline - wallClock.now()),
              ),
            ),
          }),
      budget: options.budget,
    } satisfies LLMConverseOptions;
    options.onRequestPrepared?.(converseOptions, iteration);
    let response: LLMConverseResult;

    try {
      response =
        options.stream === true && options.llmClient.streamConverse !== undefined
          ? await options.llmClient.streamConverse({
              ...converseOptions,
              ...(options.onTextDelta === undefined ? {} : { onTextDelta: options.onTextDelta }),
            })
          : await options.llmClient.converse(converseOptions);
    } catch (error) {
      traceLlmCallError({
        tracer: options.tracer,
        turnId: options.turnId,
        sessionId: options.sessionId,
        label: traceLabel,
        error,
        extra: callTrace,
      });
      const autonomousBudgetExpired =
        autonomousRequestDeadline !== null &&
        wallClock.now() >= autonomousRequestDeadline &&
        error instanceof LLMError &&
        error.code === "LLM_CALL_TIMED_OUT";

      if (!autonomousBudgetExpired) {
        throw error;
      }

      if (canRunTools) {
        toolRoundsExhausted = true;
        continue;
      }

      return finish(lastResponseText, "max_iterations");
    }
    options.onPromptPresented?.();
    usage = aggregateUsage(usage, response);
    const responseText = extractText(response.messageBlocks);
    lastResponseText = responseText || lastResponseText;

    const toolUseBlocks = response.messageBlocks.filter(isToolUseBlock);
    const terminalToolCalls = toolUseBlocks.filter((block) => terminalToolNames.has(block.name));
    const deferTerminalAcceptance =
      terminalToolCalls.length > 0 && toolUseBlocks.some((block) => !isToolAvailable(block.name));
    const acceptedTerminalCalls =
      (canRunTools || terminalOnly) && !deferTerminalAcceptance ? terminalToolCalls : [];

    if (traceEnabled && options.turnId !== undefined) {
      options.tracer?.emit("llm_call.completed", {
        turnId: options.turnId,
        session_id: options.sessionId,
        label: traceLabel,
        ...callTrace,
        ...(terminalOnly ? { acceptedTerminalToolCalls: acceptedTerminalCalls.length } : {}),
        responseShape: summarizeResponseShape(response.messageBlocks),
        stopReason: response.stop_reason,
        stopReasonClassification:
          response.stop_reason_classification ?? classifyLlmStopReason(response.stop_reason),
        usage: buildUsageTraceBlock(response),
        ...(options.tracer.includePayloads
          ? {
              response: toTraceJsonValue({
                messageBlocks: response.messageBlocks,
              }),
            }
          : {}),
      });
    }

    if (acceptedTerminalCalls.length > 0) {
      return finish(responseText, "terminal_tool", acceptedTerminalCalls);
    }

    if ((!canRunTools && !terminalOnly) || toolUseBlocks.length === 0) {
      return finish(responseText, toolRoundsExhausted ? "max_iterations" : "text");
    }

    const toolResultBlocks: LLMContentBlock[] = [];
    const callsWithinCap = toolUseBlocks.slice(0, maxToolCallsPerIteration).length;

    for (const [index, block] of toolUseBlocks.entries()) {
      const overCallCap = !terminalOnly && index >= callsWithinCap;
      let skip:
        | {
            reason: string;
            disposition: Exclude<ToolLoopResultObservation["disposition"], "dispatched">;
            message: string;
            error?: string;
          }
        | undefined;
      if (deferTerminalAcceptance && terminalToolNames.has(block.name) && !overCallCap) {
        const message =
          "Terminal emission was not accepted because a sibling tool call was unavailable. Handle the tool error, then call exactly one enabled terminal emission tool again.";
        skip = {
          reason: "terminal_deferred_for_unavailable_sibling",
          disposition: "skipped_unavailable",
          message,
          error: message,
        };
      } else if (terminalOnly) {
        skip = {
          reason: TOOL_ROUNDS_EXHAUSTED,
          disposition: "skipped_tool_rounds",
          message: "Skipped because the tool rounds for this step are used up.",
        };
      } else if (!isToolAvailable(block.name)) {
        skip = {
          reason: "tool_not_available_in_context",
          disposition: "skipped_unavailable",
          message: `tool ${block.name} not available in this context`,
        };
      } else if (overCallCap) {
        skip = {
          reason: "max_tool_calls_per_iteration",
          disposition: "skipped_iteration_cap",
          message: `Skipped because this turn allows at most ${maxToolCallsPerIteration} tool calls per iteration.`,
        };
      }

      if (traceEnabled && options.turnId !== undefined) {
        options.tracer?.emit("tool_call.started", {
          turnId: options.turnId,
          session_id: options.sessionId,
          callId: block.id,
          toolName: block.name,
          ...(skip !== undefined && (terminalOnly || overCallCap)
            ? { skipped: true, reason: skip.reason }
            : {}),
        });
      }

      const result =
        skip === undefined
          ? await dispatchToolUseBlock(options.dispatcher, options, block)
          : await options.dispatcher.recordSkippedCall({
              callId: block.id,
              toolName: block.name,
              input: block.input,
              sessionId: options.sessionId,
              turnId: options.turnId,
              origin: options.origin,
              turnOrigin: options.turnOrigin,
              audienceEntityId: options.audienceEntityId,
              currentSenderBorgRole: options.currentSenderBorgRole,
              sessionAudienceRole: options.sessionAudienceRole,
              provenance: options.provenance,
              skipReason: skip.reason,
              ...(skip.error === undefined ? {} : { error: skip.error }),
            });
      toolCallsMade.push(toCallRecord(block, result, skip !== undefined));
      toolResultBlocks.push(
        skip === undefined
          ? buildToolResultBlock(result)
          : { type: "tool_result", tool_use_id: block.id, content: skip.message, is_error: true },
      );
      if (options.toolResultObserver !== undefined) {
        observeToolResult(options.toolResultObserver, {
          ordinal: toolCallsMade.length,
          iteration,
          batchPosition: toolResultBlocks.length,
          callId: result.callId,
          toolName: result.toolName,
          rawArguments: block.input,
          disposition: skip?.disposition ?? "dispatched",
          result: result.ok
            ? { ok: true, output: result.output }
            : { ok: false, error: skip?.message ?? result.error },
          durationMs: result.durationMs,
        });
      }
      if (traceEnabled && options.turnId !== undefined) {
        options.tracer?.emit("tool_call.completed", {
          turnId: options.turnId,
          session_id: options.sessionId,
          callId: result.callId,
          toolName: result.toolName,
          success: result.ok,
          ms: result.durationMs,
        });
      }
    }

    const roundsLeft = maxIterations - iteration;
    if (canRunTools && hasCallableTerminalTool && Number.isFinite(roundsLeft) && roundsLeft > 0) {
      toolResultBlocks.push({
        type: "text",
        text: `Tool round ${iteration} of ${maxIterations} is complete, leaving up to ${roundsLeft} more ${roundsLeft === 1 ? "round" : "rounds"}.`,
      });
    }

    const exchange: LLMContentBlockMessage[] = [
      { role: "assistant", content: terminalOnly ? toolUseBlocks : [...response.messageBlocks] },
      { role: "user", content: toolResultBlocks },
    ];
    toolExchanges.push(...exchange);
    if (terminalOnly) {
      return finish(responseText, "max_iterations");
    }

    messages.push(...(response.toolReminderMessages ?? []), ...exchange);
    iterations = iteration;
    toolRoundsExhausted = iterations >= maxIterations;
  }
}

function countSystemPromptChars(system: LLMConverseOptions["system"]): number {
  if (system === undefined) {
    return 0;
  }

  if (typeof system === "string") {
    return system.length;
  }

  return system.reduce((sum, block) => sum + block.text.length, 0);
}

function countBlockChars(block: LLMContentBlock): number {
  if (block.type === "text") {
    return block.text.length;
  }

  if (block.type === "tool_use") {
    return block.name.length + (JSON.stringify(block.input) ?? "").length;
  }

  if (block.type === "image_ref") {
    return block.attachment_id.length;
  }

  if (block.type === "thinking") {
    return block.thinking.length + block.signature.length;
  }

  if (block.type === "redacted_thinking") {
    return block.data.length;
  }

  const content =
    typeof block.content === "string"
      ? block.content
      : block.content.map((textBlock) => textBlock.text).join("");
  return block.tool_use_id.length + content.length;
}

export function countConversePromptChars(
  system: LLMConverseOptions["system"],
  messages: readonly LLMContentBlockMessage[],
): number {
  return (
    countSystemPromptChars(system) +
    messages.reduce(
      (sum, message) =>
        sum +
        message.role.length +
        message.content.reduce((blockSum, block) => blockSum + countBlockChars(block), 0),
      0,
    )
  );
}

function summarizeResponseShape(blocks: readonly LLMContentBlock[]): JsonValue {
  const textLength = blocks.reduce(
    (sum, block) => (block.type === "text" ? sum + block.text.length : sum),
    0,
  );
  const toolUseBlocks = blocks
    .filter((block): block is LLMToolUseBlock => block.type === "tool_use")
    .map((block) => ({
      id: block.id,
      name: block.name,
    }));

  return {
    textLength,
    toolUseBlocks,
  };
}
