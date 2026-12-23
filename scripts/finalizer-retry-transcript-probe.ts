/*
 * Builds the message list a second finalizer attempt sends after a first attempt that made
 * tool calls, from one traced request of that first attempt, and optionally sends it once.
 *
 * Input: a JSON file holding ONE `llm_call.started` event as the turn tracer writes it with
 * payloads on (BORG_TRACE_PROMPTS=1). Give it the LAST request of a first attempt, so its
 * messages are the original messages followed by completed tool exchanges and any tool reminders.
 * --original-message-count is the number of original messages: the `message_count` of the
 * attempt's `deliberation.finalizer_context.completed` event, or the message count of the
 * attempt's first `llm_call.started`.
 *
 * The list is built by the production function with the production anchor, for an
 * invalid-tool retry after an attempt that emitted no terminal tool call. --dry prints its
 * shape and sends nothing. Without --dry it sends exactly one request through the
 * application's own LLM client, with the options a regenerate attempt sends (no thinking, no
 * effort, the finalizer's tool choice and output cap), and dispatches no tool call. Output
 * never includes message contents, tool inputs or credentials. Those request options mirror
 * what a regenerate attempt sends in runFinalizer and must be re-checked against that code
 * before the probe is reused.
 *
 * Usage:
 *   pnpm exec tsx scripts/finalizer-retry-transcript-probe.ts \
 *     --trace-event <file> --original-message-count <n> --dry
 *   pnpm exec tsx scripts/finalizer-retry-transcript-probe.ts \
 *     --trace-event <file> --original-message-count <n> [--data-dir <dir>]
 */
import { readFileSync } from "node:fs";
import { z } from "zod";

import { createLlmFactory } from "../src/borg/clients.js";
import { loadConfig } from "../src/config/index.js";
import {
  buildInvalidToolFinalizerRetryPromptSection,
  buildRegenerateFinalizerMessages,
} from "../src/cognition/deliberation/deliberator.js";
import {
  DEFAULT_DELIBERATION_RESPONSE_MAX_TOKENS,
  THINKING_DELIBERATION_MAX_TOKENS,
} from "../src/cognition/deliberation/constants.js";
import { resolveAvailableEmissionNames } from "../src/cognition/deliberation/finalizer.js";
import { countConversePromptChars } from "../src/cognition/turn-action/tool-loop.js";
import {
  getLlmErrorStopDetails,
  getLlmErrorStopReason,
  LLM_STREAMING_CALL_TIMEOUT_MS,
  type LLMContentBlock,
  type LLMContentBlockMessage,
  type LLMConverseOptions,
  type LLMConverseResult,
} from "../src/llm/index.js";
import { SystemClock } from "../src/util/clock.js";
import { findInErrorCauseChain } from "../src/util/errors.js";

const USAGE =
  "Usage: tsx scripts/finalizer-retry-transcript-probe.ts --trace-event <file> --original-message-count <n> [--dry] [--data-dir <dir>]";
const PROBE_BUDGET = "finalizer-retry-transcript-probe";
const THINKING_BLOCK_TYPES: ReadonlySet<LLMContentBlock["type"]> = new Set([
  "thinking",
  "redacted_thinking",
]);

class ProbeSetupError extends Error {}

const cacheControlSchema = z
  .object({ type: z.literal("ephemeral"), ttl: z.enum(["5m", "1h"]).optional() })
  .strict();
const textBlockSchema = z.object({ type: z.literal("text"), text: z.string() }).strict();
// Strict schemas: a traced field this probe does not know would be dropped from the rebuilt
// request, so it is refused instead.
const contentBlockSchema = z.discriminatedUnion("type", [
  textBlockSchema,
  z.object({ type: z.literal("image_ref"), attachment_id: z.string() }).strict(),
  z
    .object({ type: z.literal("tool_use"), id: z.string(), name: z.string(), input: z.unknown() })
    .strict(),
  z
    .object({
      type: z.literal("tool_result"),
      tool_use_id: z.string(),
      content: z.union([z.string(), z.array(textBlockSchema)]),
      is_error: z.boolean().optional(),
    })
    .strict(),
  z.object({ type: z.literal("thinking"), thinking: z.string(), signature: z.string() }).strict(),
  z.object({ type: z.literal("redacted_thinking"), data: z.string() }).strict(),
]);
const traceEventSchema = z.object({
  event: z.literal("llm_call.started"),
  model: z.string().min(1),
  prompt: z
    .object({
      system: z.union([
        z.null(),
        z.string(),
        z.array(
          z
            .object({
              type: z.literal("text"),
              text: z.string(),
              cache_control: cacheControlSchema.optional(),
            })
            .strict(),
        ),
      ]),
      messages: z.array(
        z
          .object({ role: z.enum(["user", "assistant"]), content: z.array(contentBlockSchema) })
          .strict(),
      ),
      tools: z.array(
        z
          .object({
            name: z.string(),
            description: z.string().optional(),
            inputSchema: z.object({ type: z.literal("object") }).passthrough(),
            cache_control: cacheControlSchema.optional(),
          })
          .strict(),
      ),
    })
    .strict(),
});
type TracedRequest = z.infer<typeof traceEventSchema>;

type ProbeArgs = {
  traceEventPath: string;
  originalMessageCount: number;
  dry: boolean;
  dataDir?: string;
};

function parseArgs(argv: readonly string[]): ProbeArgs {
  let traceEventPath: string | undefined;
  let originalMessageCount: number | undefined;
  let dataDir: string | undefined;
  let dry = false;
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    const value = argv[index + 1];
    switch (arg) {
      case "--dry":
        dry = true;
        break;
      case "--trace-event":
      case "--original-message-count":
      case "--data-dir":
        if (value === undefined || value.length === 0) {
          throw new ProbeSetupError(`${arg} requires a value\n${USAGE}`);
        }
        index += 1;
        if (arg === "--trace-event") traceEventPath = value;
        else if (arg === "--data-dir") dataDir = value;
        else originalMessageCount = Number(value);
        break;
      default:
        throw new ProbeSetupError(USAGE);
    }
  }
  if (traceEventPath === undefined || originalMessageCount === undefined) {
    throw new ProbeSetupError(USAGE);
  }
  if (!Number.isInteger(originalMessageCount) || originalMessageCount <= 0) {
    throw new ProbeSetupError("--original-message-count must be a positive integer");
  }
  return {
    traceEventPath,
    originalMessageCount,
    dry,
    ...(dataDir === undefined ? {} : { dataDir }),
  };
}

function readTracedRequest(path: string): TracedRequest {
  const parsed = traceEventSchema.safeParse(JSON.parse(readFileSync(path, "utf8")) as unknown);
  if (!parsed.success) {
    // Zod issues name paths and expectations, not the traced values.
    throw new ProbeSetupError(
      `Not a traced llm_call.started event with payloads: ${parsed.error.issues
        .slice(0, 5)
        .map((issue) => `${issue.path.join(".")}: ${issue.message}`)
        .join("; ")}`,
    );
  }
  return parsed.data;
}

// The tool loop may append an assistant response and a text reminder before
// a completed tool exchange. Regeneration carries only the calls and results.
function completedExchanges(messages: readonly LLMContentBlockMessage[]): LLMContentBlockMessage[] {
  const fail = (index: number): never => {
    throw new ProbeSetupError(
      `Message ${index} after the original messages is not part of a completed tool exchange; check --original-message-count.`,
    );
  };
  if (messages.length % 2 !== 0) fail(messages.length - 1);
  const exchanges: LLMContentBlockMessage[] = [];
  for (let index = 0; index < messages.length; index += 2) {
    const call = messages[index]!;
    const results = messages[index + 1]!;
    if (call.role !== "assistant") fail(index);
    if (results.role !== "user") fail(index + 1);
    const callIds = call.content.flatMap((block) => (block.type === "tool_use" ? [block.id] : []));
    if (
      callIds.length === 0 &&
      results.content.length === 1 &&
      results.content[0]?.type === "text" &&
      index + 2 < messages.length
    ) {
      continue;
    }
    if (callIds.length === 0) fail(index);
    const resultBlocks = results.content;
    const matchesCalls = callIds.every((id, offset) => {
      const block = resultBlocks[offset];
      return block?.type === "tool_result" && block.tool_use_id === id;
    });
    if (
      !matchesCalls ||
      resultBlocks.slice(callIds.length).some((block) => block.type !== "text")
    ) {
      fail(index + 1);
    }
    exchanges.push(call, results);
  }
  return exchanges;
}

function countThinkingBlocks(messages: readonly LLMContentBlockMessage[]): number {
  return messages.reduce(
    (count, message) =>
      count + message.content.filter((block) => THINKING_BLOCK_TYPES.has(block.type)).length,
    0,
  );
}

function buildSecondAttemptMessages(
  traced: TracedRequest,
  originalMessageCount: number,
): { original: number; exchanges: LLMContentBlockMessage[]; messages: LLMContentBlockMessage[] } {
  const tracedMessages = traced.prompt.messages as LLMContentBlockMessage[];
  if (originalMessageCount > tracedMessages.length) {
    throw new ProbeSetupError(
      `--original-message-count ${originalMessageCount} exceeds the ${tracedMessages.length} traced messages`,
    );
  }
  const original = tracedMessages.slice(0, originalMessageCount);
  const exchanges = completedExchanges(tracedMessages.slice(originalMessageCount));
  // The active participation policy enables every emission tool the finalizer advertises.
  const tracedToolNames = new Set(traced.prompt.tools.map((tool) => tool.name));
  const availableEmissionNames = resolveAvailableEmissionNames(undefined, "autonomous").filter(
    (name) => tracedToolNames.has(name),
  );
  // The invalid-tool retry after an attempt that ended without a terminal call or prose.
  const corrective = buildInvalidToolFinalizerRetryPromptSection(
    {
      kind: "invalid_tool",
      toolName: "none",
      reason: "expected exactly one emission tool call, got 0",
    },
    availableEmissionNames,
  );
  return {
    original: original.length,
    exchanges,
    messages: buildRegenerateFinalizerMessages({
      initialMessages: original,
      priorToolExchanges: exchanges,
      availableEmissionNames,
      invalidToolCorrective: corrective,
    }),
  };
}

function printShape(
  traced: TracedRequest,
  built: ReturnType<typeof buildSecondAttemptMessages>,
): void {
  const { messages } = built;
  const lines = [
    `messages=${messages.length} (original=${built.original} carried=${built.exchanges.length} anchor=${messages.length - built.original - built.exchanges.length})`,
    `roles=${messages.map((message) => message.role).join(",")}`,
    ...messages.map(
      (message, index) =>
        `  [${index}] ${message.role}: ${message.content.map((block) => block.type).join(",")}`,
    ),
    `thinking_blocks=${countThinkingBlocks(messages)} (the traced exchanges held ${countThinkingBlocks(built.exchanges)})`,
    `total_chars=${countConversePromptChars(traced.prompt.system ?? undefined, messages)} (system plus messages, counted as the trace's promptCharCount)`,
  ];
  console.log(lines.join("\n"));
}

function printResponse(response: LLMConverseResult): void {
  const textChars = response.messageBlocks.reduce(
    (sum, block) => (block.type === "text" ? sum + block.text.length : sum),
    0,
  );
  const toolNames = response.messageBlocks.flatMap((block) =>
    block.type === "tool_use" ? [block.name] : [],
  );
  console.log(
    [
      "result=ok",
      `stop_reason=${response.stop_reason ?? "none"}`,
      `response_blocks=${response.messageBlocks.map((block) => block.type).join(",") || "none"}`,
      `tools_called=${toolNames.join(",") || "none"}`,
      `text_chars=${textChars}`,
      `usage input=${response.input_tokens} output=${response.output_tokens} cache_creation=${response.cache_creation_input_tokens ?? 0} cache_read=${response.cache_read_input_tokens ?? 0}`,
    ].join("\n"),
  );
}

function printError(error: unknown): void {
  const stopReason = getLlmErrorStopReason(error);
  const status = findInErrorCauseChain(
    error,
    (candidate): candidate is { status: number } =>
      typeof candidate === "object" &&
      candidate !== null &&
      typeof (candidate as { status?: unknown }).status === "number",
  )?.status;
  const lines = ["result=error", `status=${status ?? "none"}`];
  if (stopReason.kind === "refusal") {
    // The refusal explanation is provider prose about the request: report its category only.
    lines.push(`stop_reason=refusal category=${getLlmErrorStopDetails(error)?.category ?? "none"}`);
  } else {
    lines.push(`error=${error instanceof Error ? error.message : String(error)}`);
  }
  console.log(lines.join("\n"));
}

async function main(): Promise<void> {
  // The SDK logs request and response bodies when debug logging is on; this probe prints shapes only.
  delete process.env.ANTHROPIC_LOG;
  const args = parseArgs(process.argv.slice(2));
  const traced = readTracedRequest(args.traceEventPath);
  const built = buildSecondAttemptMessages(traced, args.originalMessageCount);
  printShape(traced, built);
  if (args.dry) return;

  if (built.messages.some((message) => message.content.some((b) => b.type === "image_ref"))) {
    throw new ProbeSetupError("The traced request carries images; this probe has no image store.");
  }
  const config = loadConfig({
    env: process.env,
    ...(args.dataDir === undefined ? {} : { dataDir: args.dataDir }),
  });
  const client = createLlmFactory(config, undefined, process.env, new SystemClock())();
  // What a regenerate attempt sends: buildFinalizerCallOptions passes neither thinking nor
  // effort, runFinalizer then asks for "any" (the client translates it for models that cannot
  // force tools), and the deliberator sizes every finalizer call by the thinking setting.
  const request: LLMConverseOptions = {
    model: traced.model,
    ...(traced.prompt.system === null ? {} : { system: traced.prompt.system }),
    messages: built.messages,
    tools: traced.prompt.tools,
    tool_choice: { type: "any" },
    max_tokens: config.generation.cognition.thinking.enabled
      ? THINKING_DELIBERATION_MAX_TOKENS
      : DEFAULT_DELIBERATION_RESPONSE_MAX_TOKENS,
    timeoutMs: LLM_STREAMING_CALL_TIMEOUT_MS,
    suppressRawTextStream: true,
    // Exactly one provider request: no transport retry and no forced-tool reminder retry.
    singleAttempt: true,
    budget: PROBE_BUDGET,
  };
  try {
    const response =
      config.deliberation.finalizerTransport === "streaming" && client.streamConverse !== undefined
        ? await client.streamConverse(request)
        : await client.converse(request);
    printResponse(response);
  } catch (error) {
    printError(error);
    process.exitCode = 1;
  }
}

try {
  await main();
} catch (error) {
  // Other messages can quote their input (a JSON parse error quotes the file), so only the
  // probe's own messages are printed in full.
  const code = (error as { code?: unknown } | null)?.code;
  process.stderr.write(
    `${
      error instanceof ProbeSetupError
        ? error.message
        : `The probe failed before sending a request: ${error instanceof Error ? error.name : typeof error}${typeof code === "string" ? ` (${code})` : ""}`
    }\n`,
  );
  process.exitCode = 1;
}
