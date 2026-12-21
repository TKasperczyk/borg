import { getLlmErrorAttempts, getLlmErrorUsage } from "./usage.js";
import { traceLlmCallRetryHook } from "../tracing/llm-call-trace.js";
import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

import Anthropic from "@anthropic-ai/sdk";
import { afterEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import type { Message, MessageStreamEvent } from "@anthropic-ai/sdk/resources/messages/messages.js";

import { writeJsonFileAtomic } from "../util/atomic-write.js";
import { AuthError, LLMError, describeErrorWithCauses } from "../util/errors.js";
import {
  AnthropicLLMClient,
  CLAUDE_CODE_IDENTITY_BLOCK_TEXT,
  LLMStructuredOutputParseError,
  OAUTH_USER_AGENT,
  callStructuredTool,
  getLlmErrorStopDetails,
  getLlmErrorStopReason,
  createOAuthFetch,
  rejectsSamplingParameters,
  supportsForcedToolUse,
  toStructuredOutputFormat,
  willSendThinkingUnderAutoToolChoice,
  type LLMCompleteOptions,
  type TokenUsageEvent,
} from "./index.js";
import { FakeLLMClient } from "./test-support/fake-client.js";

const OPUS_56_MODEL = "claude-opus-5-6";
const SONNET_56_MODEL = "claude-sonnet-5-6";

function createTempCredentialsPath(tempDirs: string[]): string {
  const tempDir = mkdtempSync(join(tmpdir(), "borg-llm-"));
  tempDirs.push(tempDir);
  return join(tempDir, "credentials.json");
}

// What the SDK throws when a status arrives with an empty body, as a gateway sends it.
function statusOnlyError(status: number): Error {
  return new Anthropic.APIError(status, undefined, undefined, new Headers());
}

const STATUS_RETRY_REQUEST = {
  model: "claude-sonnet-4-5",
  messages: [{ role: "user" as const, content: "hello" }],
  max_tokens: 32,
  budget: "test",
};

// The wait before the fresh attempt after a gateway status has its own tests. The others skip it.
const NO_GATEWAY_RETRY_WAIT = { transportGatewayRetryDelayMs: 0 };

function createMessageBody(overrides: Partial<Message> = {}): Message {
  return {
    id: "msg_1",
    container: null,
    content: [
      {
        type: "text",
        text: "Hello",
        citations: null,
      },
    ],
    model: "claude-sonnet-4-5",
    role: "assistant",
    stop_details: null,
    stop_reason: "end_turn",
    stop_sequence: null,
    type: "message",
    usage: {
      cache_creation: null,
      cache_creation_input_tokens: null,
      cache_read_input_tokens: null,
      input_tokens: 12,
      output_tokens: 7,
      server_tool_use: null,
    },
    ...overrides,
  } as unknown as Message;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json",
    },
  });
}

function messageStream(response: Message, events: readonly MessageStreamEvent[] = []) {
  return {
    async *[Symbol.asyncIterator]() {
      yield* events;
    },
    async finalMessage() {
      return response;
    },
  };
}

function delayedAbortAwareResponse(
  signal: AbortSignal | null | undefined,
  delayMs: number,
  createResponse: () => Response,
): Promise<Response> {
  return new Promise<Response>((resolve, reject) => {
    if (signal?.aborted === true) {
      reject(signal.reason);
      return;
    }

    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve(createResponse());
    }, delayMs);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };

    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function createSseResponse(events: readonly string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(events.join("\n\n")));
      controller.close();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "content-type": "text/event-stream",
    },
  });
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function createChunkedSseResponse(
  chunks: readonly string[],
  options: { close?: boolean; delayMs?: number; onCancel?: (reason: unknown) => void } = {},
): Response {
  const encoder = new TextEncoder();
  let index = 0;

  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (index >= chunks.length) {
        if (options.close !== false) {
          controller.close();
          return;
        }

        await new Promise(() => undefined);
        return;
      }

      if (options.delayMs !== undefined) {
        await delay(options.delayMs);
      }

      controller.enqueue(encoder.encode(chunks[index] ?? ""));
      index += 1;
    },
    cancel(reason) {
      options.onCancel?.(reason);
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "content-type": "text/event-stream",
    },
  });
}

describe("llm", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();

    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop() as string, { recursive: true, force: true });
    }
  });

  describe("model compatibility", () => {
    const lookupReminder = {
      role: "user",
      content: [{ type: "text", text: "Answer only by calling the lookup tool." }],
    };
    const oauthLookupReminder = {
      role: "user",
      content: [{ type: "text", text: "Answer only by calling the Lookup tool." }],
    };
    const anyToolReminder = {
      role: "user",
      content: [{ type: "text", text: "Answer only by calling one of the provided tools." }],
    };
    const tools = [{ name: "lookup", inputSchema: { type: "object" as const } }];
    const thinkingBlock = { type: "thinking" as const, thinking: "", signature: "sig-reasoning" };
    const toolBlock = {
      type: "tool_use" as const,
      id: "toolu_1",
      caller: { type: "direct" as const },
      name: "lookup",
      input: { id: 1 },
    };
    const toolResponse = createMessageBody({
      content: [thinkingBlock, toolBlock],
      stop_reason: "tool_use",
    });
    const noToolResponse = createMessageBody({ content: [thinkingBlock] });

    it.each([
      ["claude-opus-5", true],
      ["claude-opus-5-20261001", true],
      ["claude-opus-5-5-20261001", false],
      ["claude-opus-4-5-20251101", true],
      ["claude-opus-5-5", false],
      [OPUS_56_MODEL, false],
      ["claude-opus-6", false],
      ["claude-opus-4-8", true],
      ["claude-fable-5-1", false],
      ["claude-fable-5", true],
      ["claude-mythos-5-1", false],
      ["claude-mythos-5", true],
      ["claude-sonnet-5", true],
      ["claude-sonnet-5-5", false],
      [SONNET_56_MODEL, false],
      ["claude-sonnet-6", false],
      ["claude-haiku-4-5-20251001", true],
      ["claude-haiku-5-5", true],
      ["unknown", true],
      ["claude-unknown-6", true],
      ["claude-opus-5.4", true],
      ["claude-opus-5.5", false],
      ["claude-opus-5-10", false],
      ["claude-opus-4-10", true],
      ["claude-opus-10", false],
      ["claude-fable-12.0", false],
      ["claude-mythos-6", false],
      ["  CLAUDE-OPUS-5-5  ", false],
      ["claude-opus-5-5-20260923", false],
      ["claude-opus-4-8-20260923", true],
    ])("supportsForcedToolUse(%s) is %s", (model, expected) => {
      expect(supportsForcedToolUse(model)).toBe(expected);
    });

    it("advertises an OAuth client version at least 2.1.280", () => {
      const version = OAUTH_USER_AGENT.match(/^claude-cli\/(\d+)\.(\d+)\.(\d+)\s/)
        ?.slice(1)
        .map(Number);
      expect(version).toHaveLength(3);
      const minimum = [2, 1, 280];
      const difference = version!.findIndex((part, index) => part !== minimum[index]);
      expect(difference === -1 || version![difference]! > minimum[difference]!).toBe(true);
    });

    it.each([OPUS_56_MODEL, SONNET_56_MODEL, "claude-sonnet-5"])(
      "sends none with adaptive thinking and no tool reminder on %s",
      async (model) => {
        const create = vi.fn().mockResolvedValue(noToolResponse);
        const client = new AnthropicLLMClient({ client: { messages: { create } } });
        const onToolChoiceTranslated = vi.fn();
        const thinking = { type: "adaptive" } as const;
        const tool_choice = { type: "none" } as const;
        await client.converse({
          model,
          messages: [],
          tools,
          tool_choice,
          thinking,
          budget: "test",
          onToolChoiceTranslated,
        });
        expect(create).toHaveBeenCalledTimes(1);
        expect(create.mock.lastCall?.[0]).toMatchObject({
          thinking,
          tool_choice,
          tools: [{ name: "lookup", input_schema: tools[0]!.inputSchema }],
        });
        expect(onToolChoiceTranslated).not.toHaveBeenCalled();
      },
    );

    for (const method of ["complete", "converse", "streamComplete", "streamConverse"] as const) {
      it.each([
        { choice: { type: "tool" as const, name: "lookup" }, retry: false },
        { choice: { type: "tool" as const, name: "lookup" }, retry: true },
        { choice: { type: "any" as const }, retry: false },
        { choice: { type: "any" as const }, retry: true },
      ])(`${method} translates $choice.type with retry=$retry`, async ({ choice, retry }) => {
        const log = vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const first = retry ? noToolResponse : toolResponse;
        const create = vi.fn().mockResolvedValueOnce(first).mockResolvedValue(toolResponse);
        const stream = vi
          .fn()
          .mockReturnValueOnce(messageStream(first))
          .mockImplementation(() => messageStream(toolResponse));
        const usageSink = vi.fn();
        const client = new AnthropicLLMClient({
          client: { messages: { create, stream } },
          usageSink,
        });
        const options = {
          model: OPUS_56_MODEL,
          tools,
          tool_choice: choice,
          thinking: { type: "adaptive" },
          effort: "high",
          messages: [{ role: "user", content: "Retrouve cette information." }],
          budget: "compatibility-test",
        } satisfies LLMCompleteOptions;
        const result =
          method === "complete" || method === "streamComplete"
            ? await client[method](options)
            : await client[method]({
                ...options,
                messages: options.messages.map(({ role, content }) => ({
                  role,
                  content: [{ type: "text", text: content }],
                })),
              });
        const send = method === "streamComplete" || method === "streamConverse" ? stream : create;
        expect(send).toHaveBeenCalledTimes(retry ? 2 : 1);
        for (const [request] of send.mock.calls) {
          expect(request).toMatchObject({
            tool_choice: { type: "auto" },
            thinking: { type: "adaptive" },
            output_config: { effort: "high" },
          });
        }
        if (retry) {
          expect(send.mock.calls[1]?.[0].messages).toEqual([
            ...send.mock.calls[0]?.[0].messages,
            { role: "assistant", content: first.content },
            lookupReminder,
          ]);
        }
        expect(options.messages).toHaveLength(1);
        expect(options.tool_choice).toEqual(choice);
        expect(result).toMatchObject({
          input_tokens: retry ? 24 : 12,
          output_tokens: retry ? 14 : 7,
        });
        if ("tool_calls" in result) {
          expect(result.text).toBe("");
          expect(result.tool_calls).toEqual([{ id: "toolu_1", name: "lookup", input: { id: 1 } }]);
        } else {
          expect(result.toolReminderMessages).toEqual(
            retry ? [{ role: "assistant", content: first.content }, lookupReminder] : undefined,
          );
          expect(result.messageBlocks).toEqual([
            thinkingBlock,
            { type: "tool_use", id: "toolu_1", name: "lookup", input: { id: 1 } },
          ]);
        }
        expect(usageSink).toHaveBeenCalledExactlyOnceWith({
          budget: "compatibility-test",
          model: options.model,
          input_tokens: retry ? 24 : 12,
          output_tokens: retry ? 14 : 7,
        });
        expect(log).toHaveBeenCalledExactlyOnceWith("llm_call.tool_choice_translated", {
          label: "compatibility-test",
          model: options.model,
          expected_tool: "lookup",
          retry_fired: retry,
          attempt: retry ? 2 : 1,
          ...(retry ? { first_stop_reason: "end_turn", first_text_chars: 0 } : {}),
        });
      });
    }

    for (const method of ["complete", "converse", "streamComplete", "streamConverse"] as const) {
      it.each([
        {
          name: "nonempty thinking",
          content: [
            { ...thinkingBlock, thinking: "Je consulte les données." },
            { type: "text" as const, text: "Un instant.", citations: null },
          ],
          textChars: 11,
        },
        { name: "empty thinking", content: [thinkingBlock], textChars: 0 },
        {
          name: "redacted thinking",
          content: [{ type: "redacted_thinking" as const, data: "signed-opaque-data" }],
          textChars: 0,
        },
        {
          name: "text only",
          content: [{ type: "text" as const, text: "確認します。", citations: null }],
          textChars: 6,
        },
      ])(`${method} preserves $name before the reminder`, async ({ content, textChars }) => {
        const log = vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const first = createMessageBody({ content });
        const original = structuredClone(first);
        const create = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(toolResponse);
        const stream = vi
          .fn()
          .mockReturnValueOnce(messageStream(first))
          .mockReturnValueOnce(messageStream(toolResponse));
        const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });
        const options = {
          model: OPUS_56_MODEL,
          tools,
          tool_choice: { type: "any" as const },
          messages: [],
          budget: "test",
        };
        await client[method](options);
        const send = method === "complete" || method === "converse" ? create : stream;
        expect(send.mock.calls[1]?.[0].messages).toEqual([
          {
            role: "assistant",
            content: content.map((block) =>
              block.type === "text" ? { type: "text", text: block.text } : block,
            ),
          },
          lookupReminder,
        ]);
        expect(first).toEqual(original);
        // Thinking is not counted; the model reads this text back before the reminder.
        expect(log).toHaveBeenCalledExactlyOnceWith(
          "llm_call.tool_choice_translated",
          expect.objectContaining({ first_stop_reason: "end_turn", first_text_chars: textChars }),
        );
      });
    }

    it.each([false, true])("buffers first-attempt stream output with retry=%s", async (retry) => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const onTextDelta = vi.fn();
      const first = retry ? noToolResponse : toolResponse;
      const stream = vi
        .fn()
        .mockReturnValueOnce({
          async *[Symbol.asyncIterator]() {
            yield {
              type: "content_block_delta",
              index: 0,
              delta: { type: "text_delta", text: "first" },
            };
            expect(onTextDelta).not.toHaveBeenCalled();
          },
          async finalMessage() {
            expect(onTextDelta).not.toHaveBeenCalled();
            return first;
          },
        })
        .mockReturnValueOnce(
          messageStream(toolResponse, [
            { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "retry" } },
          ]),
        );
      const client = new AnthropicLLMClient({ client: { messages: { create: vi.fn(), stream } } });
      await client.streamConverse({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "any" },
        messages: [],
        budget: "test",
        onTextDelta,
        timeoutMs: 4321,
      });
      expect(onTextDelta).toHaveBeenCalledExactlyOnceWith(retry ? "retry" : "first");
      for (const [, request] of stream.mock.calls) expect(request.timeout).toBe(4321);
    });

    it.each([false, true])(
      "discards partial first-stream tool output on unary recovery, reminder=%s",
      async (retry) => {
        vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const onTextDelta = vi.fn();
        const stream = vi
          .fn()
          .mockReturnValueOnce({
            async *[Symbol.asyncIterator]() {
              yield {
                type: "content_block_start",
                index: 0,
                content_block: { ...toolBlock, input: {} },
              };
              yield {
                type: "content_block_delta",
                index: 0,
                delta: { type: "input_json_delta", partial_json: '{"stale":' },
              };
              expect(onTextDelta).not.toHaveBeenCalled();
              throw new LLMError("stalled", { code: "LLM_STREAM_EVENT_STALLED" });
            },
            finalMessage: vi.fn(),
          })
          .mockReturnValueOnce(
            messageStream(toolResponse, [
              { type: "content_block_start", index: 0, content_block: { ...toolBlock, input: {} } },
              {
                type: "content_block_delta",
                index: 0,
                delta: { type: "input_json_delta", partial_json: '{"id":1}' },
              },
            ]),
          );
        const create = vi.fn().mockResolvedValue(retry ? noToolResponse : toolResponse);
        const onTransportRetry = vi.fn();
        const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });
        await client.streamConverse({
          model: OPUS_56_MODEL,
          tools,
          tool_choice: { type: "any" },
          messages: [],
          budget: "test",
          onTextDelta,
          onTransportRetry,
          timeoutMs: 4321,
        });
        expect(onTextDelta.mock.calls).toEqual(retry ? [['{"id":1}']] : []);
        expect(stream).toHaveBeenCalledTimes(retry ? 2 : 1);
        expect(create).toHaveBeenCalledTimes(1);
        expect(onTransportRetry).toHaveBeenCalledTimes(1);
        for (const send of [stream, create]) {
          for (const [, request] of send.mock.calls) expect(request.timeout).toBe(4321);
        }
      },
    );

    it("keeps unary recovery after reminder deltas have escaped", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const onTextDelta = vi.fn();
      const stream = vi
        .fn()
        .mockReturnValueOnce(
          messageStream(noToolResponse, [
            {
              type: "content_block_delta",
              index: 0,
              delta: { type: "text_delta", text: "discarded" },
            },
          ]),
        )
        .mockReturnValueOnce({
          async *[Symbol.asyncIterator]() {
            yield {
              type: "content_block_start",
              index: 0,
              content_block: { ...toolBlock, input: {} },
            };
            yield {
              type: "content_block_delta",
              index: 0,
              delta: { type: "input_json_delta", partial_json: '{"id":' },
            };
            expect(onTextDelta).toHaveBeenCalledExactlyOnceWith('{"id":');
            throw new LLMError("stalled", { code: "LLM_STREAM_EVENT_STALLED" });
          },
          finalMessage: vi.fn(),
        });
      const create = vi.fn().mockResolvedValue(toolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });
      await client.streamConverse({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "any" },
        messages: [],
        budget: "test",
        onTextDelta,
        timeoutMs: 4321,
      });
      expect(onTextDelta).toHaveBeenCalledExactlyOnceWith('{"id":');
      expect(stream).toHaveBeenCalledTimes(2);
      expect(create).toHaveBeenCalledTimes(1);
      expect(create.mock.calls[0]?.[1].timeout).toBe(4321);
    });

    it("forwards the streaming per-call timeout to both attempts when SSE is unavailable", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi
        .fn()
        .mockResolvedValueOnce(noToolResponse)
        .mockResolvedValueOnce(toolResponse);
      const client = new AnthropicLLMClient({
        client: { messages: { create } },
        streamingCallTimeoutMs: 20,
      });
      await client.streamConverse({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "any" },
        messages: [],
        budget: "test",
        timeoutMs: 4321,
      });
      expect(create).toHaveBeenCalledTimes(2);
      for (const [, request] of create.mock.calls) expect(request.timeout).toBe(4321);
    });

    it("retries any-tool requests without inventing a required name for multiple tools", async () => {
      const log = vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi.fn().mockResolvedValueOnce(noToolResponse).mockResolvedValue(toolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await client.complete({
        model: "claude-mythos-5-1",
        tools: [...tools, { ...tools[0]!, name: "other" }],
        tool_choice: { type: "any" },
        messages: [],
        budget: "test",
      });
      expect(create.mock.calls[1]?.[0].messages).toEqual([
        { role: "assistant", content: noToolResponse.content },
        anyToolReminder,
      ]);
      expect(log).toHaveBeenCalledWith("llm_call.tool_choice_translated", {
        label: "test",
        model: "claude-mythos-5-1",
        expected_tool: null,
        retry_fired: true,
        attempt: 2,
        first_stop_reason: "end_turn",
        first_text_chars: 0,
      });
    });

    it("leaves missing-tool failure to the structured caller after exactly one retry", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi.fn().mockResolvedValue(noToolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await expect(
        callStructuredTool({
          llmClient: client,
          request: {
            model: OPUS_56_MODEL,
            tools,
            tool_choice: { type: "tool", name: "lookup" },
            messages: [],
            budget: "test",
          },
          toolName: "lookup",
          parse: (input) => input,
        }),
      ).rejects.toMatchObject({
        code: "LLM_STRUCTURED_TOOL_CALL_FAILED",
        kind: "missing_tool_call",
        usage: { input_tokens: 24, output_tokens: 14 },
      });
      expect(create).toHaveBeenCalledTimes(2);
    });

    it("does not retry or police a response containing a different tool", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi.fn().mockResolvedValue(
        createMessageBody({
          content: [{ ...toolBlock, name: "other" }],
        }),
      );
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await expect(
        client.complete({
          model: OPUS_56_MODEL,
          tools,
          tool_choice: { type: "tool", name: "lookup" },
          messages: [],
          budget: "test",
        }),
      ).resolves.toMatchObject({ tool_calls: [{ name: "other" }] });
      expect(create).toHaveBeenCalledTimes(1);
    });

    it.each(["claude-opus-5", "claude-opus-4-8", "claude-sonnet-5", "custom-model"])(
      "keeps forced choices and no-tool responses unchanged on %s",
      async (model) => {
        const log = vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const create = vi.fn().mockResolvedValue(noToolResponse);
        const client = new AnthropicLLMClient({ client: { messages: { create } } });
        for (const tool_choice of [{ type: "tool", name: "lookup" }, { type: "any" }] as const) {
          await client.complete({ model, tools, tool_choice, messages: [], budget: "test" });
          expect(create.mock.lastCall?.[0].tool_choice).toEqual(tool_choice);
        }
        expect(create).toHaveBeenCalledTimes(2);
        expect(log).not.toHaveBeenCalled();
      },
    );

    it("does not retry an explicit auto choice or a call without tools", async () => {
      const log = vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi.fn().mockResolvedValue(noToolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await client.complete({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "auto" },
        messages: [],
        budget: "test",
      });
      await client.complete({ model: OPUS_56_MODEL, messages: [], budget: "test" });
      expect(create).toHaveBeenCalledTimes(2);
      expect(create.mock.calls[0]?.[0].tool_choice).toEqual({ type: "auto" });
      expect(create.mock.calls[1]?.[0].tool_choice).toBeUndefined();
      expect(log).not.toHaveBeenCalled();
    });

    for (const model of [
      "claude-opus-5-5",
      OPUS_56_MODEL,
      SONNET_56_MODEL,
      "claude-opus-10",
      "claude-fable-5-1",
      "claude-mythos-6",
    ]) {
      it.each([{ type: "disabled" }, { type: "enabled", budget_tokens: 4096 }] as const)(
        `${model} omits $type thinking with both auto and translated choices`,
        async (thinking) => {
          vi.spyOn(console, "warn").mockImplementation(() => undefined);
          const create = vi.fn().mockResolvedValue(toolResponse);
          const client = new AnthropicLLMClient({ client: { messages: { create } } });
          for (const tool_choice of [{ type: "auto" }, { type: "tool", name: "lookup" }] as const) {
            await client.complete({
              model,
              tools,
              tool_choice,
              thinking,
              effort: "high",
              messages: [],
              budget: "test",
            });
          }
          for (const [request] of create.mock.calls) {
            expect(request.thinking).toBeUndefined();
            expect(request.output_config).toEqual({ effort: "high" });
            expect(request.tool_choice).toEqual({ type: "auto" });
          }
          expect(willSendThinkingUnderAutoToolChoice(model, thinking)).toBe(false);
          expect(willSendThinkingUnderAutoToolChoice(model, { type: "adaptive" })).toBe(true);
          expect(willSendThinkingUnderAutoToolChoice(model, undefined)).toBe(false);
        },
      );
    }

    it("retains manual thinking on older non-Opus models and omits it on older Opus", async () => {
      const create = vi.fn().mockResolvedValue(toolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      const thinking = { type: "enabled" as const, budget_tokens: 4096 };
      for (const model of [
        "claude-fable-5",
        "claude-mythos-5",
        "claude-sonnet-5",
        "claude-opus-5",
      ]) {
        await client.complete({ model, thinking, messages: [], budget: "test" });
        const expected = model === "claude-opus-5" ? undefined : thinking;
        expect(create.mock.lastCall?.[0].thinking).toEqual(expected);
        expect(willSendThinkingUnderAutoToolChoice(model, thinking)).toBe(expected !== undefined);
      }
    });

    for (const method of ["complete", "converse", "streamComplete", "streamConverse"] as const) {
      it.each([undefined, "medium", "max"] as const)(
        `${method} keeps effort=%s stable across a tool reminder without explicit thinking`,
        async (effort) => {
          vi.spyOn(console, "warn").mockImplementation(() => undefined);
          const create = vi
            .fn()
            .mockResolvedValueOnce(noToolResponse)
            .mockResolvedValueOnce(toolResponse);
          const stream = vi
            .fn()
            .mockReturnValueOnce(messageStream(noToolResponse))
            .mockReturnValueOnce(messageStream(toolResponse));
          const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });
          await client[method]({
            model: OPUS_56_MODEL,
            tools,
            tool_choice: { type: "any" },
            effort,
            messages: [],
            budget: "test",
          });
          const send = method === "complete" || method === "converse" ? create : stream;
          expect(send).toHaveBeenCalledTimes(2);
          for (const [request] of send.mock.calls) {
            expect(request.thinking).toBeUndefined();
            expect(request.output_config).toEqual({ effort: effort ?? "high" });
          }
        },
      );
    }

    it("defaults omitted effort to high for extractor/background requests", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi.fn().mockResolvedValue(toolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await client.complete({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "any" },
        messages: [],
        budget: "background",
      });
      expect(create.mock.lastCall?.[0].thinking).toBeUndefined();
      expect(create.mock.lastCall?.[0].output_config).toEqual({ effort: "high" });
    });

    it.each([
      ["claude-haiku-4-5-20251001", undefined],
      ["claude-haiku-5-5", undefined],
      ["claude-sonnet-5", undefined],
      ["claude-sonnet-5-5", { effort: "high" }],
      [SONNET_56_MODEL, { effort: "high" }],
      ["claude-opus-5", undefined],
      ["claude-opus-5-5", { effort: "high" }],
      [OPUS_56_MODEL, { effort: "high" }],
    ])(
      "sends the shared effort default only where the omitted default changed: %s",
      async (model, expected) => {
        vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const create = vi.fn().mockResolvedValue(toolResponse);
        const client = new AnthropicLLMClient({ client: { messages: { create } } });
        await client.complete({
          model,
          tools,
          tool_choice: { type: "any" },
          messages: [],
          budget: "background",
        });
        expect(create.mock.lastCall?.[0].output_config).toEqual(expected);
      },
    );

    it("keeps an explicit effort on models that never receive the default", async () => {
      const create = vi.fn().mockResolvedValue(toolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await client.complete({
        model: "claude-sonnet-5",
        tools,
        tool_choice: { type: "any" },
        effort: "medium",
        messages: [],
        budget: "background",
      });
      expect(create.mock.lastCall?.[0].output_config).toEqual({ effort: "medium" });
    });

    it.each([false, true])(
      "translates the unary fallback after a streaming stall with retry=%s",
      async (retry) => {
        vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const stream = vi.fn().mockReturnValue({
          async *[Symbol.asyncIterator]() {
            yield { type: "content_block_start", index: 0, content_block: thinkingBlock };
            throw new LLMError("stalled", { code: "LLM_STREAM_EVENT_STALLED" });
          },
          finalMessage: vi.fn(),
        });
        const create = vi
          .fn()
          .mockResolvedValueOnce(retry ? noToolResponse : toolResponse)
          .mockResolvedValue(toolResponse);
        const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });
        await expect(
          client.streamConverse({
            model: "claude-fable-5-1",
            tools,
            tool_choice: { type: "any" },
            thinking: { type: "enabled", budget_tokens: 4096 },
            messages: [],
            budget: "test",
          }),
        ).resolves.toMatchObject({
          messageBlocks: [thinkingBlock, { type: "tool_use", name: "lookup" }],
        });
        expect(stream).toHaveBeenCalledTimes(retry ? 2 : 1);
        expect(create).toHaveBeenCalledTimes(retry ? 2 : 1);
        for (const send of [stream, create]) {
          expect(send.mock.lastCall?.[0].tool_choice).toEqual({ type: "auto" });
          expect(send.mock.lastCall?.[0].thinking).toBeUndefined();
          expect(send.mock.lastCall?.[0].output_config).toEqual({ effort: "high" });
        }
        if (retry) {
          expect(create.mock.lastCall?.[0].messages).toEqual([
            { role: "assistant", content: noToolResponse.content },
            lookupReminder,
          ]);
        }
      },
    );

    it("accounts for cache tokens from both compatibility attempts once", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const first = createMessageBody({
        content: [thinkingBlock],
        usage: {
          ...noToolResponse.usage,
          cache_creation_input_tokens: 3,
          cache_read_input_tokens: 10,
        },
      });
      const second = createMessageBody({
        content: toolResponse.content,
        usage: {
          ...toolResponse.usage,
          cache_creation_input_tokens: 7,
          cache_read_input_tokens: 20,
        },
      });
      const create = vi.fn().mockResolvedValueOnce(first).mockResolvedValueOnce(second);
      const usageSink = vi.fn();
      const client = new AnthropicLLMClient({ client: { messages: { create } }, usageSink });
      const result = await client.complete({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "any" },
        messages: [],
        budget: "test",
      });
      const totals = {
        input_tokens: 24,
        output_tokens: 14,
        cache_creation_input_tokens: 10,
        cache_read_input_tokens: 30,
      };
      expect(result).toMatchObject(totals);
      expect(usageSink).toHaveBeenCalledExactlyOnceWith({
        budget: "test",
        model: OPUS_56_MODEL,
        ...totals,
      });
    });

    it.each(["complete", "streamConverse"] as const)(
      "%s keeps the retry within the per-call deadline and accounts for the first response on failure",
      async (method) => {
        vi.useFakeTimers();
        vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const create = vi.fn(
          async (_params: unknown, request?: { signal?: AbortSignal | null }) => {
            await delayedAbortAwareResponse(request?.signal, 75, () =>
              jsonResponse(noToolResponse),
            );
            return noToolResponse;
          },
        );
        const usageSink = vi.fn();
        const client = new AnthropicLLMClient({
          client: { messages: { create } },
          usageSink,
          streamingCallTimeoutMs: 20,
        });
        const rejected = expect(
          client[method]({
            model: OPUS_56_MODEL,
            tools,
            tool_choice: { type: "any" },
            messages: [],
            budget: "test",
            timeoutMs: 100,
          }),
        ).rejects.toMatchObject({ code: "LLM_CALL_TIMED_OUT" });
        await vi.advanceTimersByTimeAsync(100);
        await rejected;
        expect(create).toHaveBeenCalledTimes(2);
        expect(create.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
        expect(create.mock.calls[1]?.[1]?.signal?.aborted).toBe(true);
        expect(usageSink).toHaveBeenCalledExactlyOnceWith({
          budget: "test",
          model: OPUS_56_MODEL,
          input_tokens: 12,
          output_tokens: 7,
        });
      },
    );

    it("applies the one-shot retry when streaming is unavailable", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi.fn().mockResolvedValueOnce(noToolResponse).mockResolvedValue(toolResponse);
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      await client.streamComplete({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "any" },
        messages: [],
        budget: "test",
      });
      expect(create).toHaveBeenCalledTimes(2);
      expect(create.mock.calls[1]?.[0].tool_choice).toEqual({ type: "auto" });
    });

    it("spends the status allowance once per logical call, across the reminder retry", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const create = vi
        .fn()
        .mockRejectedValueOnce(statusOnlyError(502))
        .mockResolvedValueOnce(noToolResponse)
        .mockRejectedValueOnce(statusOnlyError(503));
      const retryEvents: unknown[] = [];
      const client = new AnthropicLLMClient({
        ...NO_GATEWAY_RETRY_WAIT,
        client: { messages: { create } },
      });

      await expect(
        client.streamComplete({
          model: OPUS_56_MODEL,
          tools,
          tool_choice: { type: "any" },
          messages: [],
          budget: "test",
          onTransportRetry: (event) => retryEvents.push(event),
        }),
      ).rejects.toMatchObject({
        message: "Failed to complete Anthropic request: Error: 503 status code (no body)",
      });
      expect(create).toHaveBeenCalledTimes(3);
      expect(retryEvents).toEqual([
        { attempt: 2, kind: "status", status: 502, retry_transport: "unary" },
      ]);
    });

    it("streams tool input after empty thinking blocks without relying on intervening text", async () => {
      const answer = { ...toolBlock, name: "EmitAnswer", input: { text: "Réponse." } };
      const response = createMessageBody({
        content: [thinkingBlock, answer],
        stop_reason: "tool_use",
      });
      const events: MessageStreamEvent[] = [
        { type: "content_block_start", index: 0, content_block: thinkingBlock },
        { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "" } },
        {
          type: "content_block_delta",
          index: 0,
          delta: { type: "signature_delta", signature: "sig-reasoning" },
        },
        { type: "content_block_stop", index: 0 },
        { type: "content_block_start", index: 1, content_block: { ...answer, input: {} } },
        {
          type: "content_block_delta",
          index: 1,
          delta: { type: "input_json_delta", partial_json: '{"text":"Ré' },
        },
        {
          type: "content_block_delta",
          index: 1,
          delta: { type: "input_json_delta", partial_json: 'ponse."}' },
        },
        { type: "content_block_stop", index: 1 },
      ];
      const stream = vi.fn().mockReturnValue(messageStream(response, events));
      const client = new AnthropicLLMClient({ client: { messages: { create: vi.fn(), stream } } });
      const chunks: string[] = [];
      const result = await client.streamConverse({
        model: OPUS_56_MODEL,
        tools: [{ ...tools[0]!, name: "EmitAnswer" }],
        tool_choice: { type: "auto" },
        thinking: { type: "adaptive" },
        effort: "high",
        messages: [],
        budget: "test",
        suppressRawTextStream: true,
        onTextDelta: (text) => chunks.push(text),
      });
      expect(chunks.join("")).toBe("Réponse.");
      expect(result.messageBlocks).toEqual([
        thinkingBlock,
        { type: "tool_use", id: "toolu_1", name: "EmitAnswer", input: { text: "Réponse." } },
      ]);
    });

    it("uses the OAuth wire tool name in the retry reminder and restores the response name", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const fetchMock = vi
        .fn()
        .mockResolvedValueOnce(jsonResponse(noToolResponse))
        .mockResolvedValueOnce(
          jsonResponse(createMessageBody({ content: [{ ...toolBlock, name: "Lookup" }] })),
        );
      vi.stubGlobal("fetch", fetchMock);
      const client = new AnthropicLLMClient({ env: { ANTHROPIC_AUTH_TOKEN: "oauth-token" } });
      const result = await client.complete({
        model: OPUS_56_MODEL,
        tools,
        tool_choice: { type: "tool", name: "lookup" },
        messages: [],
        budget: "test",
      });
      const first = JSON.parse(String(fetchMock.mock.calls[0]?.[1].body));
      const second = JSON.parse(String(fetchMock.mock.calls[1]?.[1].body));
      expect(first.tool_choice).toEqual({ type: "auto" });
      expect(second.tool_choice).toEqual({ type: "auto" });
      expect(second.system).toEqual(first.system);
      expect(second.tools).toEqual(first.tools);
      expect(second.messages).toEqual([
        { role: "assistant", content: noToolResponse.content },
        oauthLookupReminder,
      ]);
      expect(result.tool_calls[0]?.name).toBe("lookup");
    });

    it("keeps the tool reminder one-shot even when OAuth refreshes during the retry", async () => {
      const log = vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const credentialsPath = createTempCredentialsPath(tempDirs);
      writeJsonFileAtomic(credentialsPath, {
        claudeAiOauth: {
          accessToken: "stale-access",
          refreshToken: "refresh-token",
          expiresAt: Date.now() + 3_600_000,
        },
      });
      const requests: Record<string, unknown>[] = [];
      let refreshCalls = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
          if (new URL(String(input)).pathname === "/v1/oauth/token") {
            refreshCalls += 1;
            return jsonResponse({
              access_token: "fresh-access",
              refresh_token: "fresh-refresh",
              expires_in: 3600,
            });
          }
          requests.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
          return requests.length === 2
            ? jsonResponse({ error: { message: "unauthorized" } }, 401)
            : jsonResponse(noToolResponse);
        }),
      );
      const usageSink = vi.fn();
      const client = new AnthropicLLMClient({
        env: { BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath },
        usageSink,
      });
      await expect(
        client.complete({
          model: OPUS_56_MODEL,
          tools,
          tool_choice: { type: "tool", name: "lookup" },
          messages: [{ role: "user", content: "Retrouve cette information." }],
          budget: "test",
        }),
      ).resolves.toMatchObject({ tool_calls: [], input_tokens: 24, output_tokens: 14 });
      expect(refreshCalls).toBe(1);
      expect(requests).toHaveLength(3);
      expect(
        requests.every((request) => (request.tool_choice as { type: string }).type === "auto"),
      ).toBe(true);
      expect(requests[1]?.messages).toEqual([
        { role: "user", content: "Retrouve cette information." },
        { role: "assistant", content: noToolResponse.content },
        oauthLookupReminder,
      ]);
      expect(requests[2]?.messages).toEqual(requests[1]?.messages);
      expect(usageSink).toHaveBeenCalledExactlyOnceWith({
        budget: "test",
        model: OPUS_56_MODEL,
        input_tokens: 24,
        output_tokens: 14,
      });
      expect(log).toHaveBeenCalledExactlyOnceWith("llm_call.tool_choice_translated", {
        label: "test",
        model: OPUS_56_MODEL,
        expected_tool: "lookup",
        retry_fired: true,
        attempt: 2,
        first_stop_reason: "end_turn",
        first_text_chars: 0,
      });
    });
  });

  it("wraps anthropic messages and extracts tool calls", async () => {
    const usageEvents: TokenUsageEvent[] = [];

    const message = createMessageBody({
      content: [
        { type: "text", text: "Hello", citations: null },
        {
          type: "tool_use",
          id: "toolu_1",
          caller: { type: "direct" },
          name: "lookup",
          input: { id: 1 },
        },
      ],
      stop_reason: "tool_use",
    });

    const create = vi.fn().mockResolvedValue(message);
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
      usageSink: async (event) => {
        usageEvents.push(event);
      },
    });

    const result = await client.complete({
      model: "claude-sonnet-4-5",
      system: "be concise",
      messages: [{ role: "user", content: "hello" }],
      tools: [
        {
          name: "lookup",
          inputSchema: {
            type: "object",
            properties: { id: { type: "number" } },
            required: ["id"],
          },
        },
      ],
      max_tokens: 128,
      budget: "test",
    });

    expect(result).toEqual({
      text: "Hello",
      input_tokens: 12,
      output_tokens: 7,
      stop_reason: "tool_use",
      stop_reason_classification: { kind: "tool_use", raw: "tool_use" },
      tool_calls: [
        {
          id: "toolu_1",
          name: "lookup",
          input: { id: 1 },
        },
      ],
    });
    expect(create).toHaveBeenCalledTimes(1);
    expect(usageEvents).toEqual([
      {
        budget: "test",
        model: "claude-sonnet-4-5",
        input_tokens: 12,
        output_tokens: 7,
      },
    ]);
  });

  it("clamps explicit Anthropic output requests to the model ceiling", async () => {
    const create = vi.fn().mockResolvedValue(createMessageBody());
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
    });

    await client.complete({
      model: "claude-opus-4-6",
      messages: [{ role: "user", content: "hello" }],
      max_tokens: 80_000,
      budget: "test",
    });

    expect(create.mock.calls[0]?.[0]).toMatchObject({ max_tokens: 64_000 });
  });

  it.each(["oauth", "api-key"] as const)(
    "sets an explicit SDK client timeout for %s non-streaming max-token requests",
    async (authKind) => {
      let requestBody: Record<string, unknown> | undefined;
      const fetchMock = vi.fn(
        async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
          requestBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
          return jsonResponse(createMessageBody());
        },
      );
      vi.stubGlobal("fetch", fetchMock);
      const client = new AnthropicLLMClient(
        authKind === "oauth"
          ? {
              env: {
                ANTHROPIC_AUTH_TOKEN: "oauth-token",
              },
            }
          : {
              authMode: "api-key",
              apiKey: "api-key",
            },
      );

      await expect(
        client.complete({
          model: "claude-sonnet-4-5",
          messages: [{ role: "user", content: "hello" }],
          max_tokens: 64_000,
          budget: "test",
        }),
      ).resolves.toMatchObject({ text: "Hello" });

      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(requestBody).toMatchObject({ max_tokens: 64_000 });
    },
  );

  it("names the auth cause in the message rather than only in the dropped cause chain", async () => {
    // Callers record the top-level message and drop the cause chain, so an OAuth failure that
    // says only "Failed to complete Anthropic request" is indistinguishable from every other
    // request failure at the only surface that keeps it.
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(JSON.stringify({ error: { error: { message: "invalid x-api-key" } } }), {
            status: 401,
            headers: { "content-type": "application/json" },
          }),
      ),
    );
    const client = new AnthropicLLMClient({ env: { ANTHROPIC_AUTH_TOKEN: "oauth-token" } });

    const failure = await client
      .complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        budget: "test",
      })
      .then(
        () => null,
        (error: unknown) => error,
      );

    expect(failure).toBeInstanceOf(LLMError);
    expect((failure as LLMError).message).toMatch(
      /^Failed to complete Anthropic request: OAuth .+/,
    );
  });

  it("passes structured output config and extracts parsed JSON text", async () => {
    const outputConfig = {
      format: {
        type: "json_schema" as const,
        schema: {
          type: "object",
          properties: {
            ok: { type: "boolean" },
          },
          required: ["ok"],
          additionalProperties: false,
        },
      },
    };
    const create = vi.fn().mockResolvedValue(
      createMessageBody({
        content: [{ type: "text", text: '{"ok":true}', citations: null }],
        stop_reason: "end_turn",
      }),
    );
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
    });

    const result = await client.complete({
      model: "claude-sonnet-4-5",
      messages: [{ role: "user", content: "return ok" }],
      output_config: outputConfig,
      max_tokens: 128,
      budget: "test",
    });

    expect(create.mock.calls[0]?.[0]).toMatchObject({
      output_config: outputConfig,
    });
    expect(create.mock.calls[0]?.[0].output_config.effort).toBeUndefined();
    expect(result).toMatchObject({
      text: '{"ok":true}',
      structured_output: { ok: true },
      stop_reason: "end_turn",
    });
  });

  it("throws a typed structured-output parse error for non-JSON response text", async () => {
    const create = vi.fn().mockResolvedValue(
      createMessageBody({
        content: [{ type: "text", text: "I cannot comply.", citations: null }],
        stop_reason: "end_turn",
      }),
    );
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
    });

    const promise = client.complete({
      model: "claude-sonnet-4-5",
      messages: [{ role: "user", content: "return ok" }],
      output_config: {
        format: {
          type: "json_schema",
          schema: {
            type: "object",
            properties: { ok: { type: "boolean" } },
            required: ["ok"],
            additionalProperties: false,
          },
        },
      },
      max_tokens: 128,
      budget: "test",
    });

    await expect(promise).rejects.toBeInstanceOf(LLMStructuredOutputParseError);
    await expect(promise).rejects.toMatchObject({
      code: "LLM_STRUCTURED_OUTPUT_PARSE_FAILED",
      rawText: "I cannot comply.",
    });

    // Callers keep the top-level message and drop the cause chain, so a reason
    // that lives only on `cause` reaches `autonomy_wakes.outcome_detail` as the
    // bare label -- the same shape that made an earlier wake-failure run
    // undiagnosable from its own record. The reason must be in the message.
    const parseErrorMessage = await promise.then(
      () => "",
      (error: unknown) => (error as Error).message,
    );
    expect(parseErrorMessage).not.toBe("Failed to parse Anthropic structured output");
    expect(parseErrorMessage).toMatch(/^Failed to parse Anthropic structured output: \S/);
  });

  it("preserves discriminator and literal constraints in structured-output schemas", () => {
    const format = toStructuredOutputFormat(
      z
        .object({
          discourse_act: z.enum(["answer", "no_output"]),
          claim: z.discriminatedUnion("kind", [
            z
              .object({
                kind: z.literal("user_fact"),
                confidence: z.enum(["direct", "inferred"]),
              })
              .strict(),
            z
              .object({
                kind: z.literal("interpretation"),
                persistence_allowed: z.literal(false),
              })
              .strict(),
          ]),
        })
        .strict(),
    );
    const serialized = JSON.stringify(format.schema);

    // Structured outputs must enforce value-level constraints at the API layer;
    // this guards against SDK/schema-conversion regressions that turn them into prose.
    expect(serialized).toContain('"enum":["answer","no_output"]');
    expect(serialized).toContain('"const":"user_fact"');
    expect(serialized).toContain('"const":"interpretation"');
    expect(serialized).toContain('"const":false');
  });

  it("keeps PascalCase tool names unchanged through the OAuth fetch wrapper", async () => {
    const fetchMock = vi.fn(
      async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const url = new URL(String(input));
        expect(url.pathname).toBe("/v1/messages");
        expect(url.searchParams.getAll("beta")).toEqual(["true"]);

        const body = JSON.parse(String(init?.body)) as {
          tools: Array<{ name: string }>;
          tool_choice: { name: string };
        };
        expect(body.tools[0]?.name).toBe("EmitEpisodeCandidates");
        expect(body.tool_choice.name).toBe("EmitEpisodeCandidates");

        return jsonResponse(
          createMessageBody({
            content: [
              {
                type: "tool_use",
                id: "toolu_1",
                caller: { type: "direct" },
                name: "EmitEpisodeCandidates",
                input: { id: 1 },
              },
            ],
            stop_reason: "tool_use",
          }),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const oauthFetch = createOAuthFetch();
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [{ name: "EmitEpisodeCandidates" }],
        tool_choice: { type: "tool", name: "EmitEpisodeCandidates" },
      }),
    });

    expect(((await response.json()) as Message).content[0]).toMatchObject({
      type: "tool_use",
      name: "EmitEpisodeCandidates",
    });
  });

  it("restores only protocol tool names on OAuth JSON responses", async () => {
    const wireName = "Lookup";
    const toolInput = { item: { type: "tool_use", name: wireName } };
    const fetchMock = vi.fn(
      async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const url = new URL(String(input));
        expect(url.pathname).toBe("/v1/messages");
        expect(url.searchParams.getAll("beta")).toEqual(["true"]);

        const body = JSON.parse(String(init?.body)) as {
          tools: Array<{ name: string }>;
          tool_choice: { name: string };
        };
        expect(body.tools[0]?.name).toBe(wireName);
        expect(body.tool_choice.name).toBe(wireName);

        return jsonResponse(
          createMessageBody({
            content: [
              {
                type: "tool_use",
                id: "toolu_1",
                caller: { type: "direct" },
                name: wireName,
                input: toolInput,
              },
            ],
            stop_reason: "tool_use",
          }),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const oauthFetch = createOAuthFetch();
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [{ name: "lookup" }],
        tool_choice: { type: "tool", name: "lookup" },
      }),
    });

    expect(((await response.json()) as Message).content[0]).toMatchObject({
      type: "tool_use",
      name: "lookup",
      input: toolInput,
    });
  });

  it("rewrites dotted OAuth tool names on request and restores them on JSON responses", async () => {
    const fetchMock = vi.fn(
      async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const url = new URL(String(input));
        expect(url.pathname).toBe("/v1/messages");
        expect(url.searchParams.getAll("beta")).toEqual(["true"]);

        const body = JSON.parse(String(init?.body)) as {
          tools: Array<{ name: string }>;
          tool_choice: { name: string };
        };
        expect(body.tools[0]?.name).toBe("Tool_episodic_search");
        expect(body.tool_choice.name).toBe("Tool_episodic_search");

        return jsonResponse(
          createMessageBody({
            content: [
              {
                type: "tool_use",
                id: "toolu_1",
                caller: { type: "direct" },
                name: "Tool_episodic_search",
                input: { query: "planning" },
              },
            ],
            stop_reason: "tool_use",
          }),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const oauthFetch = createOAuthFetch();
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [{ name: "tool.episodic.search" }],
        tool_choice: { type: "tool", name: "tool.episodic.search" },
      }),
    });

    expect(((await response.json()) as Message).content[0]).toMatchObject({
      type: "tool_use",
      name: "tool.episodic.search",
    });
  });

  it("rewrites dotted OAuth tool_use names in outbound message history", async () => {
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as {
          messages: Array<{
            role: string;
            content: Array<{ type: string; name?: string }>;
          }>;
        };

        expect(body.messages[1]?.content[0]).toMatchObject({
          type: "tool_use",
          name: "Tool_episodic_search",
        });

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const oauthFetch = createOAuthFetch();
    await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [{ name: "tool.episodic.search" }],
        messages: [
          {
            role: "user",
            content: [{ type: "text", text: "search memory" }],
          },
          {
            role: "assistant",
            content: [
              {
                type: "tool_use",
                id: "toolu_1",
                name: "tool.episodic.search",
                input: { query: "planning" },
              },
            ],
          },
        ],
      }),
    });
  });

  it("rewrites mixed OAuth tool batches per name instead of lowercasing everything", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as {
          tools: Array<{ name: string }>;
          tool_choice: { name: string };
        };

        expect(body.tools.map((tool) => tool.name)).toEqual([
          "EmitEpisodeCandidates",
          "Lookup",
          "mcp__diagnostics",
        ]);
        expect(body.tool_choice.name).toBe("EmitEpisodeCandidates");

        return jsonResponse(
          createMessageBody({
            content: [
              {
                type: "tool_use",
                id: "toolu_1",
                caller: { type: "direct" },
                name: "EmitEpisodeCandidates",
                input: { episode: 1 },
              },
              {
                type: "tool_use",
                id: "toolu_2",
                caller: { type: "direct" },
                name: "Lookup",
                input: { id: 2 },
              },
              {
                type: "tool_use",
                id: "toolu_3",
                caller: { type: "direct" },
                name: "mcp__diagnostics",
                input: { id: 3 },
              },
            ],
            stop_reason: "tool_use",
          }),
        );
      }),
    );

    const oauthFetch = createOAuthFetch();
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [
          { name: "EmitEpisodeCandidates" },
          { name: "lookup" },
          { name: "mcp__diagnostics" },
        ],
        tool_choice: { type: "tool", name: "EmitEpisodeCandidates" },
      }),
    });

    const content = ((await response.json()) as Message).content;
    expect(content[0]).toMatchObject({ type: "tool_use", name: "EmitEpisodeCandidates" });
    expect(content[1]).toMatchObject({ type: "tool_use", name: "lookup" });
    expect(content[2]).toMatchObject({ type: "tool_use", name: "mcp__diagnostics" });
  });

  it("rewrites OAuth tool names inside SSE responses using the per-request transform map", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createSseResponse([
          'data: {"type":"content_block_start","content_block":{"type":"tool_use","id":"toolu_1","name":"EmitEpisodeCandidates","input":{"id":1}}}',
          'data: {"type":"content_block_start","content_block":{"type":"tool_use","id":"toolu_2","name":"Lookup","input":{"id":2}}}',
          "data: [DONE]",
        ]),
      ),
    );

    const oauthFetch = createOAuthFetch();
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [{ name: "EmitEpisodeCandidates" }, { name: "lookup" }],
        tool_choice: { type: "tool", name: "lookup" },
      }),
    });

    const text = await response.text();
    expect(text).toContain('"name":"EmitEpisodeCandidates"');
    expect(text).toContain('"name":"lookup"');
    expect(text).not.toContain('"name":"Lookup"');
  });

  it("fails OAuth SSE consumption when the byte stream stalls", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse(
          [
            'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
            "event: ping\ndata: {}\n\n",
          ],
          { close: false },
        ),
      ),
    );

    const oauthFetch = createOAuthFetch({ sseInactivityTimeoutMs: 20 });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    await expect(response.text()).rejects.toMatchObject({
      code: "LLM_STREAM_STALLED",
      message: "Anthropic SSE stream stalled after 20ms without a chunk",
    });
  });

  it("fails ping-only OAuth SSE streams at the first message-event bound", async () => {
    vi.useFakeTimers();
    const onCancel = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse(
          Array.from({ length: 20 }, (_, index) =>
            index % 2 === 0 ? "event: ping\ndata: {}\n\n" : 'data: {"type":"ping"}\n\n',
          ),
          { close: false, delayMs: 5, onCancel },
        ),
      ),
    );

    const oauthFetch = createOAuthFetch({
      sseInactivityTimeoutMs: 100,
      sseFirstMessageEventTimeoutMs: 30,
      sseMessageEventGapTimeoutMs: 100,
    });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    const textResult = response.text().then(
      (value) => ({ status: "resolved" as const, value }),
      (reason: unknown) => ({ status: "rejected" as const, reason }),
    );

    await vi.advanceTimersByTimeAsync(35);
    const result = await textResult;

    expect(result.status).toBe("rejected");
    expect(result).toMatchObject({
      reason: {
        code: "LLM_STREAM_EVENT_STALLED",
        message: "Anthropic SSE stream stalled for 30ms before the first message event",
      },
    });
    expect(result).not.toMatchObject({
      reason: {
        code: "LLM_STREAM_STALLED",
      },
    });
    expect(onCancel).toHaveBeenCalledWith(
      expect.objectContaining({ code: "LLM_STREAM_EVENT_STALLED" }),
    );
  });

  it("allows OAuth SSE chunks that arrive before the inactivity deadline", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse(
          [
            'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
            "event: ping\ndata: {}\n\n",
            "data: [DONE]\n\n",
          ],
          { close: true, delayMs: 5 },
        ),
      ),
    );

    const oauthFetch = createOAuthFetch({ sseInactivityTimeoutMs: 50 });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    await expect(response.text()).resolves.toBe(
      'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n' +
        "event: ping\ndata: {}\n\n" +
        "data: [DONE]\n\n",
    );
  });

  it("allows ping gaps between message events when they stay within event bounds", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse(
          [
            'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
            "event: ping\ndata: {}\n\n",
            ": keep-alive\n\n",
            'data: {"type":"ping"}\n\n',
            'data: {"type":"content_block_start","content_block":{"type":"tool_use","id":"toolu_1","name":"Lookup","input":{}}}\n\n',
            "data: [DONE]\n\n",
          ],
          { close: true, delayMs: 5 },
        ),
      ),
    );

    const oauthFetch = createOAuthFetch({
      sseInactivityTimeoutMs: 100,
      sseFirstMessageEventTimeoutMs: 30,
      sseMessageEventGapTimeoutMs: 30,
    });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({
        tools: [{ name: "lookup" }],
        tool_choice: { type: "tool", name: "lookup" },
      }),
    });

    const textPromise = response.text();
    await vi.advanceTimersByTimeAsync(40);

    await expect(textPromise).resolves.toBe(
      'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n' +
        "event: ping\ndata: {}\n\n" +
        ": keep-alive\n\n" +
        'data: {"type":"ping"}\n\n' +
        'data: {"type":"content_block_start","content_block":{"type":"tool_use","id":"toolu_1","name":"lookup","input":{}}}\n\n' +
        "data: [DONE]\n\n",
    );
  });

  it("keeps the byte-silence watchdog responsible for fully silent SSE streams", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => createChunkedSseResponse([], { close: false })),
    );

    const oauthFetch = createOAuthFetch({
      sseInactivityTimeoutMs: 20,
      sseFirstMessageEventTimeoutMs: 100,
      sseMessageEventGapTimeoutMs: 100,
    });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    const textResult = response.text().then(
      (value) => ({ status: "resolved" as const, value }),
      (reason: unknown) => ({ status: "rejected" as const, reason }),
    );

    await vi.advanceTimersByTimeAsync(25);
    const result = await textResult;

    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_STREAM_STALLED",
        message: "Anthropic SSE stream stalled after 20ms without a chunk",
      },
    });
  });

  it("fails when the gap between SSE message events exceeds the event bound", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse(
          [
            'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
            "event: ping\ndata: {}\n\n",
            'data: {"type":"ping"}\n\n',
            ": still waiting\n\n",
            "event: ping\ndata: {}\n\n",
          ],
          { close: false, delayMs: 5 },
        ),
      ),
    );

    const oauthFetch = createOAuthFetch({
      sseInactivityTimeoutMs: 100,
      sseFirstMessageEventTimeoutMs: 100,
      sseMessageEventGapTimeoutMs: 17,
    });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    const textResult = response.text().then(
      (value) => ({ status: "resolved" as const, value }),
      (reason: unknown) => ({ status: "rejected" as const, reason }),
    );

    await vi.advanceTimersByTimeAsync(30);
    const result = await textResult;

    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_STREAM_EVENT_STALLED",
        message: "Anthropic SSE stream stalled for 17ms between message events",
      },
    });
  });

  it("clears OAuth SSE inactivity timers after normal completion", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse([
          'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
          "data: [DONE]\n\n",
        ]),
      ),
    );

    const oauthFetch = createOAuthFetch({ sseInactivityTimeoutMs: 20 });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    await expect(response.text()).resolves.toBe(
      'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n' + "data: [DONE]\n\n",
    );
    expect(vi.getTimerCount()).toBe(0);

    await vi.advanceTimersByTimeAsync(25);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("fails typed when an OAuth unary JSON body read stalls", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const stream = new ReadableStream<Uint8Array>({
          async pull() {
            await new Promise(() => undefined);
          },
        });

        return new Response(stream, {
          status: 200,
          headers: {
            "content-type": "application/json",
          },
        });
      }),
    );

    const oauthFetch = createOAuthFetch({ unaryBodyTimeoutMs: 20 });
    const resultPromise = oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    }).then(
      (value) => ({ status: "resolved" as const, value }),
      (reason: unknown) => ({ status: "rejected" as const, reason }),
    );

    await vi.advanceTimersByTimeAsync(25);
    const result = await resultPromise;

    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_CALL_TIMED_OUT",
        message: "Anthropic body-read LLM deadline exceeded after 20ms",
      },
    });
  });

  it("aborts OAuth fetches when response headers never arrive", async () => {
    vi.useFakeTimers();
    let observedSignal: AbortSignal | undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
          await new Promise<Response>((_resolve, reject) => {
            observedSignal = init?.signal ?? undefined;
            init?.signal?.addEventListener("abort", () => reject(init.signal?.reason), {
              once: true,
            });
          }),
      ),
    );

    const oauthFetch = createOAuthFetch({ fetchHeadersTimeoutMs: 20 });
    const resultPromise = oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    }).then(
      (value) => ({ status: "resolved" as const, value }),
      (reason: unknown) => ({ status: "rejected" as const, reason }),
    );

    await vi.advanceTimersByTimeAsync(25);
    const result = await resultPromise;

    expect(observedSignal?.aborted).toBe(true);
    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_CALL_TIMED_OUT",
        message: "Anthropic headers LLM deadline exceeded after 20ms",
      },
    });
  });

  it("does not let the OAuth headers timeout abort a normal slow streaming body", async () => {
    vi.useFakeTimers();
    let observedSignal: AbortSignal | undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        observedSignal = init?.signal ?? undefined;
        return createChunkedSseResponse(
          ['data: {"type":"message_start","message":{"id":"msg_1"}}\n\n', "data: [DONE]\n\n"],
          { close: true, delayMs: 50 },
        );
      }),
    );

    const oauthFetch = createOAuthFetch({
      fetchHeadersTimeoutMs: 20,
      sseInactivityTimeoutMs: 100,
      sseFirstMessageEventTimeoutMs: 100,
      sseMessageEventGapTimeoutMs: 100,
    });
    const response = await oauthFetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] }),
    });

    const textPromise = response.text();
    await vi.advanceTimersByTimeAsync(120);

    await expect(textPromise).resolves.toBe(
      'data: {"type":"message_start","message":{"id":"msg_1"}}\n\n' + "data: [DONE]\n\n",
    );
    expect(observedSignal?.aborted).toBe(false);
  });

  it("lets buffered OAuth complete responses outlive the generic header guard", async () => {
    vi.useFakeTimers();
    let observedSignal: AbortSignal | undefined;
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        observedSignal = init?.signal ?? undefined;
        return await delayedAbortAwareResponse(observedSignal, 50, () =>
          jsonResponse(createMessageBody()),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthFetchHeadersTimeoutMs: 20,
      unaryCallTimeoutMs: 20,
      transportStallMaxRetries: 0,
    });
    let settled = false;
    const resultPromise = client.complete({
      model: "claude-sonnet-4-5",
      messages: [{ role: "user", content: "hello" }],
      max_tokens: 32,
      timeoutMs: 100,
      budget: "test",
    });
    void resultPromise.then(
      () => {
        settled = true;
      },
      () => {
        settled = true;
      },
    );

    await vi.advanceTimersByTimeAsync(25);
    expect(settled).toBe(false);
    expect(observedSignal?.aborted).toBe(false);

    await vi.advanceTimersByTimeAsync(30);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    await expect(resultPromise).resolves.toMatchObject({ text: "Hello" });
  });

  it("aligns buffered OAuth converse headers with the unary call deadline", async () => {
    vi.useFakeTimers();
    let observedSignal: AbortSignal | undefined;
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        observedSignal = init?.signal ?? undefined;
        return await delayedAbortAwareResponse(observedSignal, 50, () =>
          jsonResponse(createMessageBody()),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthFetchHeadersTimeoutMs: 20,
      unaryCallTimeoutMs: 100,
      transportStallMaxRetries: 0,
    });
    const resultPromise = client.converse({
      model: "claude-sonnet-4-5",
      messages: [{ role: "user", content: [{ type: "text", text: "hello" }] }],
      max_tokens: 32,
      budget: "test",
    });

    await vi.advanceTimersByTimeAsync(25);
    expect(observedSignal?.aborted).toBe(false);

    await vi.advanceTimersByTimeAsync(30);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    await expect(resultPromise).resolves.toMatchObject({
      messageBlocks: [{ type: "text", text: "Hello" }],
    });
  });

  it("cancels wedged OAuth unary bodies and surfaces typed through complete", async () => {
    vi.useFakeTimers();
    let cancelReason: unknown;
    const fetchMock = vi.fn(async () => {
      const stream = new ReadableStream<Uint8Array>({
        cancel(reason) {
          cancelReason = reason;
        },
      });

      return new Response(stream, {
        status: 200,
        headers: {
          "content-type": "application/json",
        },
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthUnaryBodyTimeoutMs: 20,
      unaryCallTimeoutMs: 1_000,
      transportStallMaxRetries: 0,
    });
    const resultPromise = client
      .complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      })
      .then(
        (value) => ({ status: "resolved" as const, value }),
        (reason: unknown) => ({ status: "rejected" as const, reason }),
      );

    await vi.advanceTimersByTimeAsync(25);
    const result = await resultPromise;

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(cancelReason).toMatchObject({
      code: "LLM_CALL_TIMED_OUT",
      message: "Anthropic body-read LLM deadline exceeded after 20ms",
    });
    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_CALL_TIMED_OUT",
        message: "Anthropic body-read LLM deadline exceeded after 20ms",
      },
    });
  });

  it("surfaces OAuth header deadlines through streaming without SDK retries", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
        await new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(init.signal?.reason), {
            once: true,
          });
        }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthFetchHeadersTimeoutMs: 20,
      streamingCallTimeoutMs: 1_000,
      transportStallMaxRetries: 0,
    });
    const resultPromise = client
      .streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      })
      .then(
        (value) => ({ status: "resolved" as const, value }),
        (reason: unknown) => ({ status: "rejected" as const, reason }),
      );

    await vi.advanceTimersByTimeAsync(25);
    const result = await resultPromise;

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_CALL_TIMED_OUT",
        message: "Anthropic headers LLM deadline exceeded after 20ms",
      },
    });
  });

  it("retries plain Anthropic connection failures with Borg-owned bounds", async () => {
    const fetchMock = vi.fn(async () => {
      throw new TypeError("fetch failed");
    });
    vi.stubGlobal("fetch", fetchMock);

    const retryEvents: unknown[] = [];
    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
        onTransportRetry: (event) => retryEvents.push(event),
      }),
    ).rejects.toMatchObject({
      code: "LLM_CONNECTION_FAILED",
      message: "Anthropic connection failed after 3 attempts",
    });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(retryEvents).toEqual([
      { attempt: 2, kind: "connection", retry_transport: "unary" },
      { attempt: 3, kind: "connection", retry_transport: "unary" },
    ]);
  });

  it("keeps the network cause under fetch failed inside the bounded failure description", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("fetch failed", {
          cause: new Error("connect ECONNREFUSED 127.0.0.1:443"),
        });
      }),
    );
    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    let caught: unknown;
    try {
      await client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      });
    } catch (error) {
      caught = error;
    }

    expect(describeErrorWithCauses(caught)).toBe(
      "LLMError: Anthropic connection failed after 3 attempts; caused by Error: Connection error.; caused by TypeError: fetch failed; caused by Error: connect ECONNREFUSED 127.0.0.1:443",
    );
  });

  it.each(["complete", "converse", "streamComplete", "streamConverse"] as const)(
    "retries one refusal without details with the unchanged request and summed usage: %s",
    async (method) => {
      const refused = createMessageBody({
        stop_reason: "refusal",
        content: [],
      });
      const success = createMessageBody();
      const streaming = method === "streamComplete" || method === "streamConverse";
      const create = streaming
        ? vi.fn().mockResolvedValue(success)
        : vi.fn().mockResolvedValueOnce(refused).mockResolvedValueOnce(success);
      const stream = vi.fn(() => messageStream(refused));
      const usageSink = vi.fn();
      const emit = vi.fn();
      const client = new AnthropicLLMClient({
        client: { messages: { create, stream } },
        usageSink,
      });
      const request = {
        model: OPUS_56_MODEL,
        messages: [{ role: "user" as const, content: "問い" }],
        budget: "test",
        onTransportRetry: traceLlmCallRetryHook({
          tracer: { enabled: true, includePayloads: false, emit },
          turnId: "turn_test",
          label: "refusal-test",
        }),
      };
      const response =
        method === "complete" || method === "streamComplete"
          ? await client[method](request)
          : await client[method]({
              ...request,
              messages: request.messages.map(({ role, content }) => ({
                role,
                content: [{ type: "text", text: content }],
              })),
            });
      expect(response).toMatchObject({
        stop_reason: "end_turn",
        stop_reason_classification: { kind: "completed", raw: "end_turn" },
        input_tokens: 24,
        output_tokens: 14,
      });
      expect(create).toHaveBeenCalledTimes(streaming ? 1 : 2);
      expect((streaming ? stream : create).mock.calls[0]?.[0]).toEqual(
        create.mock.calls[streaming ? 0 : 1]?.[0],
      );
      expect(emit).toHaveBeenCalledExactlyOnceWith(
        "llm_call.retried",
        expect.objectContaining({
          kind: "refusal",
          code: "LLM_REFUSAL",
          retry_transport: "unary",
          stopReason: "refusal",
          stopReasonClassification: { kind: "refusal", raw: "refusal" },
        }),
      );
      expect(emit.mock.calls[0]?.[1]).not.toHaveProperty("stopDetailsCategory");
      expect(usageSink).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ input_tokens: 24, output_tokens: 14 }),
      );
    },
  );

  it("traces a named policy refusal as a completion from the first request", async () => {
    const category = "test_policy";
    const explanation = "Declined by the provider.";
    const create = vi.fn().mockResolvedValue({
      ...createMessageBody({ stop_reason: "refusal", content: [] }),
      stop_details: { type: "refusal", category, explanation },
    });
    const emit = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create } } });
    await expect(
      callStructuredTool({
        llmClient: client,
        trace: {
          tracer: { enabled: true, includePayloads: true, emit },
          turnId: "turn_test",
          label: "policy-refusal",
        },
        request: STATUS_RETRY_REQUEST,
        toolName: "Emit",
        parse: (input) => input,
      }),
    ).rejects.toMatchObject({ kind: "llm_failed" });
    expect(create).toHaveBeenCalledOnce();
    expect(emit.mock.calls.map(([event]) => event)).toEqual([
      "llm_call.started",
      "llm_call.completed",
    ]);
    expect(emit).toHaveBeenLastCalledWith(
      "llm_call.completed",
      expect.objectContaining({
        stopReason: "refusal",
        stopDetailsCategory: category,
        stopDetailsExplanation: explanation,
      }),
    );
  });

  it("retries an explanation-only refusal and carries each response's own details", async () => {
    const first = { type: "refusal" as const, category: null, explanation: "First." };
    const second = { type: "refusal" as const, category: "bio" as const, explanation: "Second." };
    const create = vi
      .fn()
      .mockResolvedValueOnce(
        createMessageBody({ stop_reason: "refusal", content: [], stop_details: first }),
      )
      .mockResolvedValueOnce(
        createMessageBody({ stop_reason: "refusal", content: [], stop_details: second }),
      );
    const retry = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create } } });
    let error: unknown;
    try {
      await client.complete({
        model: OPUS_56_MODEL,
        messages: [{ role: "user", content: "問い" }],
        budget: "test",
        onTransportRetry: retry,
      });
    } catch (caught) {
      error = caught;
    }

    expect(create).toHaveBeenCalledTimes(2);
    expect(retry).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        kind: "refusal",
        stop_details: { category: first.category, explanation: first.explanation },
      }),
    );
    expect(error).toMatchObject({
      code: "LLM_REFUSAL_EXHAUSTED",
      stopDetails: { category: "bio", explanation: "Second." },
    });
    expect(getLlmErrorStopDetails(new Error("wrapped", { cause: error }))).toEqual({
      category: "bio",
      explanation: "Second.",
    });
  });

  it("says nothing about a refusal's details when the provider sent none", async () => {
    const create = vi
      .fn()
      .mockResolvedValue(createMessageBody({ stop_reason: "refusal", content: [] }));
    const retry = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create } } });
    let error: unknown;
    try {
      await client.complete({
        model: OPUS_56_MODEL,
        messages: [{ role: "user", content: "問い" }],
        budget: "test",
        onTransportRetry: retry,
      });
    } catch (caught) {
      error = caught;
    }

    expect(error).toMatchObject({ code: "LLM_REFUSAL_EXHAUSTED" });
    expect(error).not.toHaveProperty("stopDetails");
    expect(retry).toHaveBeenCalledOnce();
    expect(retry.mock.calls[0]?.[0]).not.toHaveProperty("stop_details");
  });

  it.each(["streamComplete", "streamConverse"] as const)(
    "keeps a streamed refusal's details, which the SDK's final message leaves behind: %s",
    async (method) => {
      const details = {
        type: "refusal" as const,
        category: "cyber" as const,
        explanation: "Streamed.",
      };
      // As the SDK builds it: the final message has the stop reason from the last delta and the
      // stop_details it started with, which is null. Only the delta event carries the details.
      const refused = createMessageBody({
        stop_reason: "refusal",
        content: [],
        stop_details: null,
      });
      const delta = {
        type: "message_delta",
        delta: {
          container: null,
          stop_details: details,
          stop_reason: "refusal",
          stop_sequence: null,
        },
        usage: refused.usage,
      } as unknown as MessageStreamEvent;
      const stream = vi.fn(() => messageStream(refused, [delta]));
      const create = vi.fn().mockResolvedValue(createMessageBody());
      const retry = vi.fn();
      const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });
      const request = {
        model: OPUS_56_MODEL,
        messages: [{ role: "user" as const, content: "問い" }],
        budget: "test",
        onTransportRetry: retry,
      };
      const call =
        method === "streamComplete"
          ? client.streamComplete(request)
          : client.streamConverse({
              ...request,
              messages: request.messages.map(({ role, content }) => ({
                role,
                content: [{ type: "text", text: content }],
              })),
            });

      await expect(call).rejects.toMatchObject({
        stopReason: "refusal",
        stopDetails: { category: details.category, explanation: details.explanation },
      });
      expect(stream).toHaveBeenCalledOnce();
      expect(create).not.toHaveBeenCalled();
      expect(retry).not.toHaveBeenCalled();
    },
  );

  it("takes a streamed refusal's details from the last delta with readable ones and leaves the SDK's message alone", async () => {
    const early = { type: "refusal" as const, category: "bio" as const, explanation: "Early." };
    const late = { type: "refusal" as const, category: "cyber" as const, explanation: "Late." };
    const delta = (stop_details: unknown) =>
      ({
        type: "message_delta",
        delta: { container: null, stop_details, stop_reason: "refusal", stop_sequence: null },
        usage: createMessageBody().usage,
      }) as unknown as MessageStreamEvent;
    // The final message is the SDK's object. Here it is frozen and every field, the stop reason
    // and usage included, sits on its prototype, so a copy made by spreading it would be empty.
    const refused: Message = Object.freeze(
      Object.create(
        createMessageBody({ stop_reason: "refusal", content: [], stop_details: early }),
      ),
    );
    const stream = vi.fn(() =>
      // Two deltas carry details. The ones after them carry a shape that names no field, null,
      // and nothing at all.
      messageStream(refused, [
        delta(early),
        delta(late),
        delta({ type: "refusal" }),
        delta(null),
        delta(undefined),
      ]),
    );
    const create = vi.fn().mockResolvedValue(createMessageBody());
    const retry = vi.fn();
    const usageSink = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create, stream } }, usageSink });

    await expect(
      client.streamComplete({
        model: OPUS_56_MODEL,
        messages: [{ role: "user", content: "問い" }],
        budget: "test",
        onTransportRetry: retry,
      }),
    ).rejects.toMatchObject({
      stopReason: "refusal",
      stopDetails: { category: late.category, explanation: late.explanation },
    });

    expect(create).not.toHaveBeenCalled();
    expect(retry).not.toHaveBeenCalled();
    expect(usageSink).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ input_tokens: 12, output_tokens: 7 }),
    );
    expect(refused.stop_details).toEqual(early);
  });

  it("returns a streamed response that is not a refusal as the SDK built it", async () => {
    // Stray details on a delta of a completed response change nothing, even on a frozen snapshot.
    const completed = Object.freeze(createMessageBody());
    const stream = vi.fn(() =>
      messageStream(completed, [
        {
          type: "message_delta",
          delta: {
            container: null,
            stop_details: { type: "refusal", category: "cyber", explanation: "Stray." },
            stop_reason: "end_turn",
            stop_sequence: null,
          },
          usage: completed.usage,
        } as unknown as MessageStreamEvent,
      ]),
    );
    const create = vi.fn();
    const retry = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create, stream } } });

    await expect(
      client.streamComplete({
        model: OPUS_56_MODEL,
        messages: [{ role: "user", content: "問い" }],
        budget: "test",
        onTransportRetry: retry,
      }),
    ).resolves.toMatchObject({ stop_reason: "end_turn", text: "Hello" });
    expect(create).not.toHaveBeenCalled();
    expect(retry).not.toHaveBeenCalled();
  });

  it.each(["refusal", "end_turn"] as const)(
    "single-attempt mode stops after a %s response with no tool call",
    async (stopReason) => {
      const create = vi.fn().mockResolvedValue(createMessageBody({ stop_reason: stopReason }));
      const onTransportRetry = vi.fn();
      const onToolChoiceTranslated = vi.fn();
      const client = new AnthropicLLMClient({ client: { messages: { create } } });
      const tool = {
        name: "Emit",
        description: "Emit",
        inputSchema: { type: "object" as const, properties: {} },
      };
      const outputStopReason = await client
        .complete({
          ...STATUS_RETRY_REQUEST,
          model: OPUS_56_MODEL,
          tools: [tool],
          tool_choice: { type: "tool", name: tool.name },
          singleAttempt: true,
          onTransportRetry,
          onToolChoiceTranslated,
        })
        .then(
          (result) => result.stop_reason,
          (error) => getLlmErrorStopReason(error).raw,
        );

      expect(outputStopReason).toBe(stopReason);
      expect(create).toHaveBeenCalledOnce();
      expect(create.mock.calls[0]?.[0].tool_choice).toEqual({ type: "auto" });
      expect(onTransportRetry).not.toHaveBeenCalled();
      expect(onToolChoiceTranslated).toHaveBeenCalledWith(
        expect.objectContaining({ retry_fired: false, attempt: 1 }),
      );
    },
  );

  it("single-attempt mode stops after a gateway status", async () => {
    const create = vi.fn().mockRejectedValue(statusOnlyError(503));
    const onTransportRetry = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create } } });
    await expect(
      client.complete({ ...STATUS_RETRY_REQUEST, singleAttempt: true, onTransportRetry }),
    ).rejects.toBeInstanceOf(LLMError);
    expect(create).toHaveBeenCalledOnce();
    expect(onTransportRetry).not.toHaveBeenCalled();
  });

  it("shares one refusal allowance across forced-tool reminder attempts", async () => {
    const create = vi
      .fn()
      .mockResolvedValueOnce(createMessageBody({ stop_reason: "refusal", content: [] }))
      .mockResolvedValueOnce(createMessageBody())
      .mockResolvedValueOnce(createMessageBody({ stop_reason: "refusal", content: [] }));
    const usageSink = vi.fn();
    const retry = vi.fn();
    const translated = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create } }, usageSink });
    const request = {
      model: OPUS_56_MODEL,
      messages: [{ role: "user" as const, content: "問い" }],
      budget: "test",
      tools: [
        {
          name: "Emit",
          description: "Emit",
          inputSchema: { type: "object" as const, properties: {} },
        },
      ],
      tool_choice: { type: "tool" as const, name: "Emit" },
      onTransportRetry: retry,
      onToolChoiceTranslated: translated,
    };
    let error: unknown;
    try {
      await client.complete(request);
    } catch (caught) {
      error = caught;
    }
    expect(error).toMatchObject({
      code: "LLM_REFUSAL_EXHAUSTED",
      stopReason: "refusal",
      stopReasonClassification: { kind: "refusal", raw: "refusal" },
    });
    expect(getLlmErrorUsage(error)).toMatchObject({ input_tokens: 36, output_tokens: 21 });
    expect(getLlmErrorAttempts(error)).toBe(3);
    expect(create).toHaveBeenCalledTimes(3);
    expect(create.mock.calls[0]?.[0]).toEqual(create.mock.calls[1]?.[0]);
    expect(create.mock.calls[2]?.[0].messages).toHaveLength(3);
    expect(retry).toHaveBeenCalledOnce();
    expect(translated).toHaveBeenCalledWith(
      expect.objectContaining({ first_stop_reason: "end_turn", first_text_chars: 5 }),
    );
    expect(usageSink).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ input_tokens: 36, output_tokens: 21 }),
    );
  });

  it("keeps refused-response usage when its retry reaches the original deadline", async () => {
    vi.useFakeTimers();
    const create = vi
      .fn()
      .mockResolvedValueOnce(createMessageBody({ stop_reason: "refusal", content: [] }))
      .mockImplementationOnce(async () => await new Promise(() => {}));
    const usageSink = vi.fn();
    const client = new AnthropicLLMClient({ client: { messages: { create } }, usageSink });
    const call = client.complete({
      model: OPUS_56_MODEL,
      messages: [],
      budget: "test",
      timeoutMs: 50,
    });
    const rejection = expect(call).rejects.toMatchObject({ code: "LLM_CALL_TIMED_OUT" });
    await vi.advanceTimersByTimeAsync(51);
    await rejection;
    expect(create).toHaveBeenCalledTimes(2);
    expect(usageSink).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ input_tokens: 12, output_tokens: 7 }),
    );
    vi.useRealTimers();
  });

  it("retries a unary call once when it dies with a stall-class error", async () => {
    const create = vi
      .fn()
      .mockRejectedValueOnce(
        new LLMError("Anthropic SSE stream stalled for 180000ms between message events", {
          code: "LLM_STREAM_EVENT_STALLED",
        }),
      )
      .mockResolvedValueOnce(createMessageBody());
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create,
          stream: vi.fn(),
        },
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({ text: "Hello" });
    expect(create).toHaveBeenCalledTimes(2);
  });

  it("exhausts stall retries and surfaces the typed stall error", async () => {
    const create = vi.fn(async () => {
      throw new LLMError("Anthropic SSE stream stalled for 180000ms between message events", {
        code: "LLM_STREAM_EVENT_STALLED",
      });
    });
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create,
          stream: vi.fn(),
        },
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toMatchObject({
      code: "LLM_STREAM_EVENT_STALLED",
    });
    expect(create).toHaveBeenCalledTimes(2);
  });

  it("never retries LLM_CONNECTION_FAILED even when its cause chain holds a stall code", async () => {
    const create = vi.fn(async () => {
      throw new LLMError("Anthropic connection failed after 3 attempts", {
        code: "LLM_CONNECTION_FAILED",
        cause: new LLMError("Anthropic SSE stream stalled for 20ms between message events", {
          code: "LLM_STREAM_EVENT_STALLED",
        }),
      });
    });
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create,
          stream: vi.fn(),
        },
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toMatchObject({
      code: "LLM_CONNECTION_FAILED",
    });
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("honors transportStallMaxRetries: 0 with a single attempt", async () => {
    const create = vi.fn(async () => {
      throw new LLMError("Anthropic SSE stream stalled for 180000ms between message events", {
        code: "LLM_STREAM_EVENT_STALLED",
      });
    });
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create,
          stream: vi.fn(),
        },
      },
      transportStallMaxRetries: 0,
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toMatchObject({
      code: "LLM_STREAM_EVENT_STALLED",
    });
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("retries a unary call once when a gateway status arrives in place of a response", async () => {
    const create = vi
      .fn()
      .mockRejectedValueOnce(statusOnlyError(502))
      .mockResolvedValueOnce(createMessageBody());
    const retryEvents: unknown[] = [];
    const client = new AnthropicLLMClient({
      ...NO_GATEWAY_RETRY_WAIT,
      client: { messages: { create, stream: vi.fn() } },
    });

    await expect(
      client.complete({
        ...STATUS_RETRY_REQUEST,
        onTransportRetry: (event) => retryEvents.push(event),
      }),
    ).resolves.toMatchObject({ text: "Hello" });
    expect(create).toHaveBeenCalledTimes(2);
    expect(retryEvents).toEqual([
      { attempt: 2, kind: "status", status: 502, retry_transport: "unary" },
    ]);
  });

  it.each([408, 500, 502, 503, 504, 529])(
    "gives HTTP %s one fresh attempt and then surfaces the failure as before",
    async (status) => {
      const create = vi.fn(async () => {
        throw statusOnlyError(status);
      });
      const client = new AnthropicLLMClient({
        ...NO_GATEWAY_RETRY_WAIT,
        client: { messages: { create, stream: vi.fn() } },
      });

      await expect(client.complete(STATUS_RETRY_REQUEST)).rejects.toMatchObject({
        message: `Failed to complete Anthropic request: Error: ${status} status code (no body)`,
      });
      expect(create).toHaveBeenCalledTimes(2);
    },
  );

  it.each([400, 403, 404, 422, 429])(
    "does not retry HTTP %s, which a second request would not change",
    async (status) => {
      const create = vi.fn(async () => {
        throw statusOnlyError(status);
      });
      const retryEvents: unknown[] = [];
      const client = new AnthropicLLMClient({
        client: { messages: { create, stream: vi.fn() } },
      });

      await expect(
        client.complete({
          ...STATUS_RETRY_REQUEST,
          onTransportRetry: (event) => retryEvents.push(event),
        }),
      ).rejects.toMatchObject({
        message: `Failed to complete Anthropic request: Error: ${status} status code (no body)`,
      });
      expect(create).toHaveBeenCalledTimes(1);
      expect(retryEvents).toEqual([]);
    },
  );

  it("does not retry a gateway status once the caller's signal has aborted", async () => {
    const controller = new AbortController();
    const create = vi.fn(async () => {
      controller.abort();
      throw statusOnlyError(502);
    });
    const client = new AnthropicLLMClient({
      client: { messages: { create, stream: vi.fn() } },
    });

    await expect(
      client.complete({ ...STATUS_RETRY_REQUEST, signal: controller.signal }),
    ).rejects.toBeDefined();
    expect(create).toHaveBeenCalledTimes(1);
  });

  it.each([502, 503, 504])(
    "holds the fresh attempt back while a gateway may be restarting, after HTTP %s",
    async (status) => {
      vi.useFakeTimers();
      const gatewayRetryWaitMs = 5_000;
      const create = vi
        .fn()
        .mockRejectedValueOnce(statusOnlyError(status))
        .mockResolvedValueOnce(createMessageBody());
      const retryEvents: unknown[] = [];
      const client = new AnthropicLLMClient({
        client: { messages: { create, stream: vi.fn() } },
      });

      const completed = client.complete({
        ...STATUS_RETRY_REQUEST,
        onTransportRetry: (event) => retryEvents.push(event),
      });
      await vi.advanceTimersByTimeAsync(gatewayRetryWaitMs - 1);
      expect(create).toHaveBeenCalledTimes(1);
      expect(retryEvents).toEqual([]);

      await vi.advanceTimersByTimeAsync(1);
      await expect(completed).resolves.toMatchObject({ text: "Hello" });
      expect(create).toHaveBeenCalledTimes(2);
      expect(retryEvents).toEqual([
        { attempt: 2, kind: "status", status, retry_transport: "unary" },
      ]);
    },
  );

  it.each([408, 500, 529])(
    "makes the fresh attempt at once after HTTP %s, which is not a gateway's",
    async (status) => {
      vi.useFakeTimers();
      const create = vi
        .fn()
        .mockRejectedValueOnce(statusOnlyError(status))
        .mockResolvedValueOnce(createMessageBody());
      const client = new AnthropicLLMClient({
        client: { messages: { create, stream: vi.fn() } },
      });

      const completed = client.complete(STATUS_RETRY_REQUEST);
      await vi.advanceTimersByTimeAsync(0);

      expect(create).toHaveBeenCalledTimes(2);
      await expect(completed).resolves.toMatchObject({ text: "Hello" });
    },
  );

  it.each(["unary", "streaming"] as const)(
    "waits the configured time before the fresh attempt of a %s call",
    async (transport) => {
      vi.useFakeTimers();
      const waitMs = 250;
      const refusedStream = {
        [Symbol.asyncIterator]: () => ({
          next: async (): Promise<IteratorResult<MessageStreamEvent>> => {
            throw statusOnlyError(503);
          },
        }),
        finalMessage: vi.fn(),
      };
      const create =
        transport === "unary"
          ? vi
              .fn()
              .mockRejectedValueOnce(statusOnlyError(503))
              .mockResolvedValueOnce(createMessageBody())
          : vi.fn(async () => createMessageBody());
      const attemptsBeforeTheWaitEnds = transport === "unary" ? 1 : 0;
      const client = new AnthropicLLMClient({
        transportGatewayRetryDelayMs: waitMs,
        client: {
          messages: { create, stream: vi.fn().mockReturnValueOnce(refusedStream as never) },
        },
      });

      const completed =
        transport === "unary"
          ? client.complete(STATUS_RETRY_REQUEST)
          : client.streamComplete(STATUS_RETRY_REQUEST);
      await vi.advanceTimersByTimeAsync(waitMs - 1);
      expect(create).toHaveBeenCalledTimes(attemptsBeforeTheWaitEnds);

      await vi.advanceTimersByTimeAsync(1);
      await expect(completed).resolves.toMatchObject({ text: "Hello" });
      expect(create).toHaveBeenCalledTimes(attemptsBeforeTheWaitEnds + 1);
    },
  );

  it("makes no fresh attempt when the caller's signal aborts during the wait", async () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const create = vi.fn(async () => {
      throw statusOnlyError(502);
    });
    const retryEvents: unknown[] = [];
    const client = new AnthropicLLMClient({
      client: { messages: { create, stream: vi.fn() } },
    });
    let settled = false;

    const failed = expect(
      client
        .complete({
          ...STATUS_RETRY_REQUEST,
          signal: controller.signal,
          onTransportRetry: (event) => retryEvents.push(event),
        })
        .finally(() => {
          settled = true;
        }),
    ).rejects.toMatchObject({
      message: "Failed to complete Anthropic request: Error: 502 status code (no body)",
    });
    await vi.advanceTimersByTimeAsync(1_000);
    // The call is still in its wait: the abort is what ends it.
    expect(settled).toBe(false);

    controller.abort();
    await failed;
    expect(create).toHaveBeenCalledTimes(1);
    expect(retryEvents).toEqual([]);
  });

  it("retries a streaming call unary when a gateway status arrives before any event", async () => {
    const refusedStream = {
      [Symbol.asyncIterator]: () => ({
        next: async (): Promise<IteratorResult<MessageStreamEvent>> => {
          throw statusOnlyError(502);
        },
      }),
      finalMessage: vi.fn(),
    };
    const streamFactory = vi.fn().mockReturnValueOnce(refusedStream as never);
    const create = vi.fn(async () => createMessageBody());
    const deltas: string[] = [];
    const retryEvents: unknown[] = [];
    const client = new AnthropicLLMClient({
      ...NO_GATEWAY_RETRY_WAIT,
      client: { messages: { create, stream: streamFactory } },
    });

    await expect(
      client.streamComplete({
        ...STATUS_RETRY_REQUEST,
        onTextDelta: (text) => deltas.push(text),
        onTransportRetry: (event) => retryEvents.push(event),
      }),
    ).resolves.toMatchObject({ text: "Hello" });
    expect(streamFactory).toHaveBeenCalledTimes(1);
    expect(create).toHaveBeenCalledTimes(1);
    // The status came before any event, and the retry is unary: nothing is forwarded.
    expect(deltas).toEqual([]);
    expect(retryEvents).toEqual([
      { attempt: 2, kind: "status", status: 502, retry_transport: "unary" },
    ]);
  });

  it.each([
    ["wraps a status error", () => new Error("consumer failed", { cause: statusOnlyError(502) })],
    ["throws a status error itself", () => statusOnlyError(502)],
  ])("does not retry when a delta callback %s", async (_name, thrown) => {
    const stream = {
      async *[Symbol.asyncIterator]() {
        yield {
          type: "content_block_delta",
          index: 0,
          delta: { type: "text_delta", text: "Hel" },
        };
      },
      finalMessage: vi.fn(),
    };
    const create = vi.fn(async () => createMessageBody());
    const client = new AnthropicLLMClient({
      client: { messages: { create, stream: vi.fn().mockReturnValueOnce(stream as never) } },
    });

    await expect(
      client.streamComplete({
        ...STATUS_RETRY_REQUEST,
        onTextDelta: () => {
          throw thrown();
        },
      }),
    ).rejects.toBeDefined();
    expect(create).not.toHaveBeenCalled();
  });

  it("does not retry a status that surfaces after the stream delivered an event", async () => {
    const stream = {
      async *[Symbol.asyncIterator]() {
        yield {
          type: "content_block_delta",
          index: 0,
          delta: { type: "text_delta", text: "Hel" },
        };
        throw statusOnlyError(502);
      },
      finalMessage: vi.fn(),
    };
    const create = vi.fn(async () => createMessageBody());
    const deltas: string[] = [];
    const client = new AnthropicLLMClient({
      client: { messages: { create, stream: vi.fn().mockReturnValueOnce(stream as never) } },
    });

    await expect(
      client.streamComplete({
        ...STATUS_RETRY_REQUEST,
        onTextDelta: (text) => deltas.push(text),
      }),
    ).rejects.toMatchObject({
      message: "Failed to complete Anthropic request: Error: 502 status code (no body)",
    });
    expect(create).not.toHaveBeenCalled();
    expect(deltas).toEqual(["Hel"]);
  });

  it("does not retry when the retry observer throws a status error after a response arrived", async () => {
    const create = vi.fn(async () => createMessageBody({ stop_reason: "refusal" }));
    const client = new AnthropicLLMClient({
      client: { messages: { create, stream: vi.fn() } },
    });

    await expect(
      client.complete({
        ...STATUS_RETRY_REQUEST,
        // The first response is a refusal, which the loop reports to the observer.
        onTransportRetry: (event) => {
          if (event.kind === "refusal") throw statusOnlyError(502);
        },
      }),
    ).rejects.toBeDefined();
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("retries the SDK's own 502 through the real fetch path, unary and streaming", async () => {
    for (const streaming of [false, true]) {
      const requestBodies: string[] = [];
      const fetchMock = vi.fn(
        async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
          requestBodies.push(String(init?.body));
          return requestBodies.length === 1
            ? new Response(null, { status: 502 })
            : jsonResponse(createMessageBody());
        },
      );
      vi.stubGlobal("fetch", fetchMock);
      const retryEvents: unknown[] = [];
      const client = new AnthropicLLMClient({
        ...NO_GATEWAY_RETRY_WAIT,
        env: { ANTHROPIC_AUTH_TOKEN: "oauth-token" },
      });
      const request = {
        ...STATUS_RETRY_REQUEST,
        onTransportRetry: (event: unknown) => retryEvents.push(event),
      };

      await expect(
        streaming ? client.streamComplete(request) : client.complete(request),
      ).resolves.toMatchObject({ text: "Hello" });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(requestBodies[0]?.includes('"stream":true')).toBe(streaming);
      expect(requestBodies[1]).not.toContain('"stream":true');
      expect(retryEvents).toEqual([
        { attempt: 2, kind: "status", status: 502, retry_transport: "unary" },
      ]);
    }
  });

  it("does not retry an error frame that arrives mid-stream, which carries no status", async () => {
    const sse = (event: string, data: unknown) =>
      `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
    const fetchMock = vi.fn(async () =>
      createChunkedSseResponse([
        sse("message_start", {
          type: "message_start",
          message: createMessageBody({ content: [], stop_reason: null }),
        }),
        sse("content_block_start", {
          type: "content_block_start",
          index: 0,
          content_block: { type: "text", text: "", citations: null },
        }),
        sse("content_block_delta", {
          type: "content_block_delta",
          index: 0,
          delta: { type: "text_delta", text: "Hel" },
        }),
        // A provider fault after output began: the frame may quote a status, the error has none.
        sse("error", { type: "error", error: { type: "api_error", message: "502 from upstream" } }),
      ]),
    );
    vi.stubGlobal("fetch", fetchMock);
    const deltas: string[] = [];
    const retryEvents: unknown[] = [];
    const client = new AnthropicLLMClient({ env: { ANTHROPIC_AUTH_TOKEN: "oauth-token" } });

    let caught: unknown;
    try {
      await client.streamComplete({
        ...STATUS_RETRY_REQUEST,
        onTextDelta: (text) => deltas.push(text),
        onTransportRetry: (event) => retryEvents.push(event),
      });
    } catch (error) {
      caught = error;
    }

    expect(caught).toMatchObject({
      message: "Failed to complete Anthropic request: 502 from upstream",
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(deltas.join("")).toBe("Hel");
    expect(retryEvents).toEqual([]);
  });

  it("traces a status retry with the status that caused it", () => {
    const events: Array<{ event: string; payload: Record<string, unknown> }> = [];
    const hook = traceLlmCallRetryHook({
      tracer: {
        enabled: true,
        emit: (event: string, payload: Record<string, unknown>) => events.push({ event, payload }),
      } as never,
      turnId: "turn-status-retry",
      label: "reflector",
    });

    hook?.({ attempt: 2, kind: "status", status: 502, retry_transport: "unary" });

    expect(events).toEqual([
      {
        event: "llm_call.retried",
        payload: {
          turnId: "turn-status-retry",
          label: "reflector",
          attempt: 2,
          kind: "status",
          status: 502,
          retry_transport: "unary",
        },
      },
    ]);
  });

  it("retries a stalled stream non-streaming without duplicating forwarded deltas", async () => {
    const stalledStream = {
      async *[Symbol.asyncIterator]() {
        yield {
          type: "content_block_delta",
          index: 0,
          delta: { type: "text_delta", text: "Hel" },
        };
        throw new LLMError("Anthropic SSE stream stalled for 20ms between message events", {
          code: "LLM_STREAM_EVENT_STALLED",
        });
      },
      finalMessage: vi.fn(),
    };
    const streamFactory = vi.fn().mockReturnValueOnce(stalledStream as never);
    const create = vi.fn(async () => createMessageBody());
    const deltas: string[] = [];
    const retryEvents: unknown[] = [];
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create,
          stream: streamFactory,
        },
      },
    });

    await expect(
      client.streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
        onTextDelta: (text) => deltas.push(text),
        onTransportRetry: (event) => retryEvents.push(event),
      }),
    ).resolves.toMatchObject({ text: "Hello" });

    // The retry goes non-streaming: one stream attempt, one unary attempt, and
    // the stalled attempt's forwarded prefix is never re-emitted.
    expect(streamFactory).toHaveBeenCalledTimes(1);
    expect(create).toHaveBeenCalledTimes(1);
    expect(deltas.join("")).toBe("Hel");
    expect(retryEvents).toEqual([
      {
        attempt: 2,
        kind: "stall",
        code: "LLM_STREAM_EVENT_STALLED",
        retry_transport: "unary",
      },
    ]);
  });

  it("retries a stalled OAuth SSE stream non-streaming through the real fetch path", async () => {
    vi.useFakeTimers();
    const requestBodies: string[] = [];
    const requestSignals: Array<AbortSignal | undefined> = [];
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        requestBodies.push(String(init?.body));
        requestSignals.push(init?.signal ?? undefined);

        if (requestBodies.length === 1) {
          return createChunkedSseResponse(
            [
              `event: message_start\ndata: ${JSON.stringify({
                type: "message_start",
                message: createMessageBody({
                  content: [],
                  stop_reason: null,
                  usage: {
                    cache_creation: null,
                    cache_creation_input_tokens: null,
                    cache_read_input_tokens: null,
                    input_tokens: 12,
                    output_tokens: 0,
                    server_tool_use: null,
                  },
                } as unknown as Partial<Message>),
              })}\n\n`,
              "event: ping\ndata: {}\n\n",
            ],
            { close: false },
          );
        }

        return await delayedAbortAwareResponse(init?.signal, 50, () =>
          jsonResponse(createMessageBody()),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthSseInactivityTimeoutMs: 10,
      oauthFetchHeadersTimeoutMs: 20,
      streamingCallTimeoutMs: 200,
    });

    const resultPromise = client.streamComplete({
      model: "claude-sonnet-4-5",
      messages: [{ role: "user", content: "hello" }],
      max_tokens: 32,
      budget: "test",
    });

    await vi.advanceTimersByTimeAsync(15);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await vi.advanceTimersByTimeAsync(25);
    expect(requestSignals[1]?.aborted).toBe(false);

    await vi.advanceTimersByTimeAsync(30);
    await expect(resultPromise).resolves.toMatchObject({ text: "Hello" });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(requestBodies[0]).toContain('"stream":true');
    expect(requestBodies[1]).not.toContain('"stream":true');
  });

  it("does not burn stall retries after the outer call deadline fires", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
        await new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(init.signal?.reason), {
            once: true,
          });
        }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthFetchHeadersTimeoutMs: 10_000,
      unaryCallTimeoutMs: 20,
    });
    const resultPromise = client
      .complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      })
      .then(
        (value) => ({ status: "resolved" as const, value }),
        (reason: unknown) => ({ status: "rejected" as const, reason }),
      );

    await vi.advanceTimersByTimeAsync(25);
    const result = await resultPromise;

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_CALL_TIMED_OUT",
        message: "Anthropic unary LLM call timed out after 20ms",
      },
    });
  });

  it("surfaces OAuth SSE stalls at top level through the real SDK stream path", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        createChunkedSseResponse(
          [
            `event: message_start\ndata: ${JSON.stringify({
              type: "message_start",
              message: createMessageBody({
                content: [],
                stop_reason: null,
                usage: {
                  cache_creation: null,
                  cache_creation_input_tokens: null,
                  cache_read_input_tokens: null,
                  input_tokens: 12,
                  output_tokens: 0,
                  server_tool_use: null,
                },
              } as unknown as Partial<Message>),
            })}\n\n`,
            "event: ping\ndata: {}\n\n",
          ],
          { close: false },
        ),
      ),
    );
    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
      oauthSseInactivityTimeoutMs: 20,
    });

    let caught: unknown;
    try {
      await client.streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      });
    } catch (error) {
      caught = error;
    }

    expect(caught).toMatchObject({
      code: "LLM_STREAM_STALLED",
      message: "Anthropic SSE stream stalled after 20ms without a chunk",
    });
    expect(caught).toHaveProperty("cause");
  });

  it("preserves Request method, headers, and body in the OAuth fetch wrapper", async () => {
    const requestBody = JSON.stringify({
      messages: [{ role: "user", content: "hello" }],
    });
    const fetchMock = vi.fn(
      async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const url = new URL(String(input));
        const headers = new Headers(init?.headers);

        expect(url.pathname).toBe("/v1/messages");
        expect(url.searchParams.get("beta")).toBe("true");
        expect(init?.method).toBe("POST");
        expect(headers.get("content-type")).toBe("application/json");
        expect(headers.get("x-borg-test")).toBe("preserve-me");
        await expect(new Response(init?.body ?? null).text()).resolves.toBe(requestBody);

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const oauthFetch = createOAuthFetch();
    await expect(
      oauthFetch(
        new Request("https://api.anthropic.com/v1/messages", {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-borg-test": "preserve-me",
          },
          body: requestBody,
        }),
      ),
    ).resolves.toBeInstanceOf(Response);
  });

  it("prefers API key auth when available", async () => {
    const credentialsPath = createTempCredentialsPath(tempDirs);
    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "oauth-access",
        refreshToken: "oauth-refresh",
        expiresAt: Date.now() + 3_600_000,
      },
    });

    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const headers = new Headers(init?.headers);
        const body = JSON.parse(String(init?.body)) as { system: string };

        expect(headers.get("x-api-key")).toBe("sk-test");
        expect(body.system).toBe("be concise");

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_API_KEY: "sk-test",
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });

    const url = new URL(String(fetchMock.mock.calls[0]?.[0]));
    expect(url.searchParams.has("beta")).toBe(false);
  });

  it("builds an OAuth client from env auth token and prepends the identity block", async () => {
    const fetchMock = vi.fn(
      async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const url = new URL(String(input));
        const headers = new Headers(init?.headers);
        const body = JSON.parse(String(init?.body)) as {
          system: Array<{ type: string; text: string }>;
          tools: Array<{ name: string }>;
        };

        expect(url.searchParams.get("beta")).toBe("true");
        expect(headers.get("anthropic-beta")).toContain("claude-code-20250219");
        expect(headers.get("user-agent")).toContain(OAUTH_USER_AGENT);
        expect(body.system[0]?.text).toBe(CLAUDE_CODE_IDENTITY_BLOCK_TEXT);
        expect(body.system[1]?.text).toBe("be concise");
        expect(body.tools[0]?.name).toBe("Lookup");

        return jsonResponse(
          createMessageBody({
            content: [
              { type: "text", text: "Hello", citations: null },
              {
                type: "tool_use",
                id: "toolu_1",
                caller: { type: "direct" },
                name: "Lookup",
                input: { id: 1 },
              },
            ],
            stop_reason: "tool_use",
          }),
        );
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        tools: [
          {
            name: "lookup",
            inputSchema: {
              type: "object",
            },
          },
        ],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      tool_calls: [
        {
          name: "lookup",
        },
      ],
    });
  });

  it("prepends the OAuth identity block without flattening string or block-array system input", async () => {
    const systems: Array<Array<{ type: string; text: string }>> = [];
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as {
          system: Array<{ type: string; text: string }>;
        };

        systems.push(body.system);
        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await client.complete({
      model: "claude-sonnet-4-5",
      system: "be concise",
      messages: [{ role: "user", content: "hello" }],
      max_tokens: 32,
      budget: "test",
    });

    await client.complete({
      model: "claude-sonnet-4-5",
      system: [
        { type: "text", text: "be concise" },
        { type: "text", text: "cite sources" },
      ],
      messages: [{ role: "user", content: "hello again" }],
      max_tokens: 32,
      budget: "test",
    });

    expect(systems).toEqual([
      [
        { type: "text", text: CLAUDE_CODE_IDENTITY_BLOCK_TEXT },
        { type: "text", text: "be concise" },
      ],
      [
        { type: "text", text: CLAUDE_CODE_IDENTITY_BLOCK_TEXT },
        { type: "text", text: "be concise" },
        { type: "text", text: "cite sources" },
      ],
    ]);
  });

  it("omits temperature and thinking for Opus requests in OAuth mode", async () => {
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;

        expect(body.temperature).toBeUndefined();
        expect(body.thinking).toBeUndefined();

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: "claude-opus-4-6",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        tools: [
          {
            name: "EmitEpisodeCandidates",
            inputSchema: {
              type: "object",
            },
          },
        ],
        tool_choice: { type: "tool", name: "EmitEpisodeCandidates" },
        temperature: 0,
        thinking: { type: "disabled" },
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it("treats a newer Opus generation as Opus for temperature and manual thinking", async () => {
    // Regression guard: the Opus family gate must not be pinned to a version
    // digit. Opus 5.5 rejects both `temperature` and manual budget_tokens
    // thinking, so a gate that only matched claude-opus-4* would 400 here.
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;

        expect(body.temperature).toBeUndefined();
        expect(body.thinking).toBeUndefined();

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: OPUS_56_MODEL,
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        temperature: 0,
        thinking: { type: "enabled", budget_tokens: 4_000 },
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it("sends adaptive thinking and effort for Opus with auto tool_choice", async () => {
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;

        // Adaptive thinking flows through on Opus (only manual budget_tokens is
        // omitted there); effort rides in output_config.
        expect(body.thinking).toEqual({ type: "adaptive" });
        expect(body.output_config).toEqual({ effort: "max" });

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: "claude-opus-4-8",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        thinking: { type: "adaptive" },
        effort: "max",
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it("omits thinking but preserves explicit effort when tool_choice forces tool use", async () => {
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;

        // Forced choice omits thinking, but request-level effort must stay stable.
        expect(body.thinking).toBeUndefined();
        expect(body.output_config).toEqual({ effort: "max" });

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: "claude-opus-4-8",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        tools: [{ name: "EmitX", inputSchema: { type: "object" } }],
        tool_choice: { type: "any" },
        thinking: { type: "adaptive" },
        effort: "max",
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it("captures thinking blocks from converse responses so they can round-trip", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse(
        createMessageBody({
          content: [
            {
              type: "thinking",
              thinking: "step-by-step reasoning",
              signature: "sig-abc",
            },
            {
              type: "text",
              text: "done",
              citations: null,
            },
          ],
        } as unknown as Partial<Message>),
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    const result = await client.converse({
      model: "claude-opus-4-8",
      system: "be concise",
      messages: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      thinking: { type: "adaptive" },
      effort: "max",
      max_tokens: 32,
      budget: "test",
    });

    expect(result.messageBlocks).toEqual([
      { type: "thinking", thinking: "step-by-step reasoning", signature: "sig-abc" },
      { type: "text", text: "done" },
    ]);
  });

  it("preserves non-Opus temperature settings", async () => {
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;

        expect(body.temperature).toBe(0.3);
        expect(body.thinking).toEqual({ type: "disabled" });

        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
      },
    });

    await expect(
      client.complete({
        model: "claude-haiku-4-5",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        temperature: 0.3,
        thinking: { type: "disabled" },
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it.each([
    ["claude-haiku-5-5", false],
    ["claude-sonnet-5-5", false],
    [SONNET_56_MODEL, false],
    ["claude-sonnet-6", false],
    ["claude-opus-5-5", false],
    [OPUS_56_MODEL, false],
    ["claude-haiku-4-5-20251001", true],
    ["claude-sonnet-5", true],
    ["custom-model", true],
  ])("sends a caller's temperature to %s: %s", async (model, sent) => {
    const create = vi.fn().mockResolvedValue({
      id: "msg_1",
      content: [{ type: "text", text: "ok", citations: null }],
      model,
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: { input_tokens: 1, output_tokens: 1 },
    });
    const client = new AnthropicLLMClient({ client: { messages: { create } } });
    await client.complete({ model, messages: [], temperature: 0, budget: "test" });
    expect(create.mock.lastCall?.[0].temperature).toBe(sent ? 0 : undefined);
    expect(rejectsSamplingParameters(model)).toBe(!sent);
  });

  it("routes requests through ANTHROPIC_BASE_URL when set", async () => {
    const requestedUrls: string[] = [];
    const fetchMock = vi.fn(async (input: Parameters<typeof fetch>[0]) => {
      const url = input instanceof Request ? input.url : String(input);
      requestedUrls.push(url);
      return jsonResponse(createMessageBody());
    });
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        ANTHROPIC_AUTH_TOKEN: "oauth-token",
        ANTHROPIC_BASE_URL: "https://aiproxy.example.com",
      },
    });

    await client.complete({
      model: "claude-sonnet-4-5",
      system: "be concise",
      messages: [{ role: "user", content: "hello" }],
      max_tokens: 32,
      budget: "test",
    });

    expect(requestedUrls.length).toBeGreaterThan(0);
    for (const url of requestedUrls) {
      expect(url.startsWith("https://aiproxy.example.com")).toBe(true);
    }
  });

  it("builds an OAuth client from the shared credentials file", async () => {
    const credentialsPath = createTempCredentialsPath(tempDirs);
    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "oauth-access",
        refreshToken: "oauth-refresh",
        expiresAt: Date.now() + 3_600_000,
      },
    });

    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        const body = JSON.parse(String(init?.body)) as {
          system: Array<{ type: string; text: string }>;
        };

        expect(body.system[0]?.text).toBe(CLAUDE_CODE_IDENTITY_BLOCK_TEXT);
        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it("picks up a credentials-file account swap without a restart", async () => {
    // A long-lived process resolved auth once at startup and held the previous
    // account's token for its whole lifetime: swapping accounts after
    // exhausting a subscription answers 429, not 401, so the auth-failure
    // refresh path never fires. Observed live on 2026-08-09 -- new credentials
    // were on disk at 09:24 and a wake at 09:28 still failed.
    const credentialsPath = createTempCredentialsPath(tempDirs);
    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "first-account-access",
        refreshToken: "first-account-refresh",
        expiresAt: Date.now() + 3_600_000,
      },
    });

    const seenTokens: string[] = [];
    const fetchMock = vi.fn(
      async (_input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
        seenTokens.push(new Headers(init?.headers).get("authorization") ?? "");
        return jsonResponse(createMessageBody());
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    const client = new AnthropicLLMClient({
      env: {
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });
    const call = async (): Promise<unknown> =>
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      });

    await call();
    // Same credentials: the cached client must be reused, not re-resolved.
    await call();

    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "second-account-access",
        refreshToken: "second-account-refresh",
        expiresAt: Date.now() + 3_600_000,
      },
    });

    await call();

    expect(seenTokens).toEqual([
      "Bearer first-account-access",
      "Bearer first-account-access",
      "Bearer second-account-access",
    ]);
  });

  it("throws an auth error when no credentials are available", async () => {
    const credentialsPath = createTempCredentialsPath(tempDirs);
    const client = new AnthropicLLMClient({
      env: {
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toBeInstanceOf(AuthError);
  });

  it("retries initialization after a transient auth resolution failure", async () => {
    const credentialsPath = createTempCredentialsPath(tempDirs);
    const client = new AnthropicLLMClient({
      env: {
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toBeInstanceOf(AuthError);

    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "oauth-access",
        refreshToken: "oauth-refresh",
        expiresAt: Date.now() + 3_600_000,
      },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse(createMessageBody())),
    );

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello again" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });
  });

  it("retries once after a 401 by refreshing shared OAuth credentials", async () => {
    const credentialsPath = createTempCredentialsPath(tempDirs);
    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "stale-access",
        refreshToken: "refresh-token",
        expiresAt: Date.now() + 3_600_000,
      },
    });

    let messageCalls = 0;
    let refreshCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Parameters<typeof fetch>[0]) => {
        const url = new URL(String(input));

        if (url.pathname === "/v1/oauth/token") {
          refreshCalls += 1;
          return jsonResponse({
            access_token: "fresh-access",
            refresh_token: "fresh-refresh",
            expires_in: 3600,
          });
        }

        if (url.pathname === "/v1/messages") {
          messageCalls += 1;
          if (messageCalls === 1) {
            return new Response(JSON.stringify({ error: { message: "unauthorized" } }), {
              status: 401,
              headers: {
                "content-type": "application/json",
              },
            });
          }

          return jsonResponse(createMessageBody());
        }

        return new Response("unexpected", { status: 500 });
      }),
    );

    const client = new AnthropicLLMClient({
      env: {
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        system: "be concise",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });

    expect(messageCalls).toBe(2);
    expect(refreshCalls).toBe(1);
  });

  it("streams EmitSelfReport text without forwarding raw partial JSON", async () => {
    const stream = {
      async *[Symbol.asyncIterator]() {
        yield {
          type: "content_block_start",
          index: 0,
          content_block: {
            type: "tool_use",
            id: "toolu_self_report",
            name: "EmitSelfReport",
            input: {},
          },
        };
        yield {
          type: "content_block_delta",
          index: 0,
          delta: {
            type: "input_json_delta",
            partial_json: '{"kind":"self_report","text":"I am ',
          },
        };
        yield {
          type: "content_block_delta",
          index: 0,
          delta: {
            type: "input_json_delta",
            partial_json: 'steady","persistence_class":"assistant_self_report"}',
          },
        };
        yield {
          type: "content_block_stop",
          index: 0,
        };
      },
      finalMessage: vi.fn(async () =>
        createMessageBody({
          content: [
            {
              type: "tool_use",
              id: "toolu_self_report",
              caller: { type: "direct" },
              name: "EmitSelfReport",
              input: {
                kind: "self_report",
                text: "I am steady",
                persistence_class: "assistant_self_report",
              },
            },
          ],
          stop_reason: "tool_use",
        }),
      ),
    };
    const create = vi.fn();
    const streamFactory = vi.fn(() => stream as never);
    const deltas: string[] = [];
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create,
          stream: streamFactory,
        },
      },
    });

    await expect(
      client.streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "report" }],
        tools: [
          {
            name: "EmitSelfReport",
            inputSchema: {
              type: "object",
            },
          },
        ],
        tool_choice: { type: "tool", name: "EmitSelfReport" },
        max_tokens: 64,
        budget: "test",
        onTextDelta: (text) => deltas.push(text),
      }),
    ).resolves.toMatchObject({
      stop_reason: "tool_use",
    });

    expect(create).not.toHaveBeenCalled();
    expect(streamFactory).toHaveBeenCalledTimes(1);
    expect(deltas.join("")).toBe("I am steady");
    expect(deltas.join("")).not.toContain("{");
    expect(deltas.join("")).not.toContain("self_report");
  });

  it("surfaces a stalled stream error thrown at the top level as itself", async () => {
    const stalledError = new LLMError("Anthropic SSE stream stalled after 20ms without a chunk", {
      code: "LLM_STREAM_STALLED",
    });
    const stream = {
      async *[Symbol.asyncIterator]() {
        throw stalledError;
      },
      finalMessage: vi.fn(),
    };
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create: vi.fn(),
          stream: vi.fn(() => stream as never),
        },
      },
      transportStallMaxRetries: 0,
    });

    await expect(
      client.streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toBe(stalledError);
  });

  it("lifts event-stalled stream errors through the same retryable transport path", async () => {
    const eventStalledError = new LLMError(
      "Anthropic SSE stream stalled for 30ms before the first message event",
      {
        code: "LLM_STREAM_EVENT_STALLED",
      },
    );
    const stream = {
      async *[Symbol.asyncIterator]() {
        throw new Error("SDK stream wrapper", { cause: eventStalledError });
      },
      finalMessage: vi.fn(),
    };
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create: vi.fn(),
          stream: vi.fn(() => stream as never),
        },
      },
      transportStallMaxRetries: 0,
    });

    await expect(
      client.streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).rejects.toMatchObject({
      code: "LLM_STREAM_EVENT_STALLED",
      cause: {
        cause: {
          code: "LLM_STREAM_EVENT_STALLED",
        },
      },
    });
  });

  it("times out hung streaming SDK calls and aborts the request signal", async () => {
    vi.useFakeTimers();
    let observedSignal: AbortSignal | undefined;
    const stream = {
      async *[Symbol.asyncIterator]() {
        await new Promise(() => undefined);
      },
      finalMessage: vi.fn(),
    };
    const streamFactory = vi.fn((_params: unknown, options?: { signal?: AbortSignal | null }) => {
      observedSignal = options?.signal ?? undefined;
      return stream as never;
    });
    const client = new AnthropicLLMClient({
      client: {
        messages: {
          create: vi.fn(),
          stream: streamFactory,
        },
      },
      streamingCallTimeoutMs: 20,
      oauthSseInactivityTimeoutMs: 1_000,
      oauthSseFirstMessageEventTimeoutMs: 1_000,
      oauthSseMessageEventGapTimeoutMs: 1_000,
    });

    const resultPromise = client
      .streamComplete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      })
      .then(
        (value) => ({ status: "resolved" as const, value }),
        (reason: unknown) => ({ status: "rejected" as const, reason }),
      );

    await vi.advanceTimersByTimeAsync(25);
    const result = await resultPromise;

    expect(observedSignal?.aborted).toBe(true);
    expect(result).toMatchObject({
      status: "rejected",
      reason: {
        code: "LLM_CALL_TIMED_OUT",
        message: "Anthropic streaming LLM call timed out after 20ms",
      },
    });
  });

  it("clears outer deadline timers after fast unary SDK calls", async () => {
    vi.useFakeTimers();
    const create = vi.fn().mockResolvedValue(createMessageBody());
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
      unaryCallTimeoutMs: 20,
    });

    await expect(
      client.complete({
        model: "claude-sonnet-4-5",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        budget: "test",
      }),
    ).resolves.toMatchObject({
      text: "Hello",
    });

    expect(vi.getTimerCount()).toBe(0);
    await vi.advanceTimersByTimeAsync(25);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("supports scripted fake llm responses", async () => {
    const usageSink = vi.fn();
    const client = new FakeLLMClient({
      responses: [
        {
          text: "ok",
          input_tokens: 1,
          output_tokens: 2,
          stop_reason: "end_turn",
          tool_calls: [],
        },
      ],
      usageSink,
    });

    const result = await client.complete({
      model: "fake",
      messages: [{ role: "user", content: "hi" }],
      max_tokens: 8,
      budget: "test",
    });

    expect(result.text).toBe("ok");
    expect(client.requests).toHaveLength(1);
    expect(usageSink).toHaveBeenCalledWith({
      budget: "test",
      model: "fake",
      input_tokens: 1,
      output_tokens: 2,
    });
  });

  it("forwards block-typed converse messages without flattening them", async () => {
    const create = vi.fn().mockResolvedValue(
      createMessageBody({
        content: [
          { type: "text", text: "Checking", citations: null },
          {
            type: "tool_use",
            id: "toolu_1",
            caller: { type: "direct" },
            name: "lookup",
            input: { id: 1 },
          },
        ],
        stop_reason: "tool_use",
      }),
    );
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
    });

    const result = await client.converse({
      model: "claude-sonnet-4-5",
      system: "be concise",
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: "hello" }],
        },
        {
          role: "assistant",
          content: [
            {
              type: "tool_use",
              id: "toolu_prev",
              name: "lookup",
              input: { id: 7 },
            },
          ],
        },
        {
          role: "user",
          content: [
            {
              type: "tool_result",
              tool_use_id: "toolu_prev",
              content: '{"value":7}',
            },
          ],
        },
      ],
      tools: [
        {
          name: "lookup",
          inputSchema: {
            type: "object",
            properties: { id: { type: "number" } },
            required: ["id"],
          },
        },
      ],
      max_tokens: 128,
      budget: "test",
    });

    expect(create).toHaveBeenCalledTimes(1);
    expect(create.mock.calls[0]?.[0]).toMatchObject({
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: "hello" }],
        },
        {
          role: "assistant",
          content: [{ type: "tool_use", id: "toolu_prev", name: "lookup", input: { id: 7 } }],
        },
        {
          role: "user",
          content: [
            {
              type: "tool_result",
              tool_use_id: "toolu_prev",
              content: '{"value":7}',
            },
          ],
        },
      ],
    });
    expect(result).toEqual({
      messageBlocks: [
        { type: "text", text: "Checking" },
        { type: "tool_use", id: "toolu_1", name: "lookup", input: { id: 1 } },
      ],
      input_tokens: 12,
      output_tokens: 7,
      stop_reason: "tool_use",
      stop_reason_classification: { kind: "tool_use", raw: "tool_use" },
    });
  });

  it("translates image_ref blocks to Anthropic base64 image blocks without reordering", async () => {
    const create = vi.fn().mockResolvedValue(
      createMessageBody({
        content: [{ type: "text", text: "seen", citations: null }],
      }),
    );
    const attachmentBytes = Buffer.from("image-bytes");
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
      attachmentResolver: (attachmentId) => {
        expect(attachmentId).toBe("att_aaaaaaaaaaaaaaaa");
        return {
          mediaType: "image/png",
          bytes: attachmentBytes,
        };
      },
    });

    await client.converse({
      model: "claude-sonnet-4-5",
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "describe this" },
            { type: "image_ref", attachment_id: "att_aaaaaaaaaaaaaaaa" as never },
          ],
        },
      ],
      max_tokens: 128,
      budget: "test",
    });

    expect(create.mock.calls[0]?.[0]).toMatchObject({
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "describe this" },
            {
              type: "image",
              source: {
                type: "base64",
                media_type: "image/png",
                data: attachmentBytes.toString("base64"),
              },
            },
          ],
        },
      ],
    });
  });

  it("preserves multi-image label adjacency in Anthropic conversation payloads", async () => {
    const create = vi.fn().mockResolvedValue(
      createMessageBody({
        content: [{ type: "text", text: "seen", citations: null }],
      }),
    );
    const firstAttachmentBytes = Buffer.from("first-image");
    const secondAttachmentBytes = Buffer.from("second-image");
    const client = new AnthropicLLMClient({
      client: {
        messages: { create },
      },
      attachmentResolver: (attachmentId) => {
        if (attachmentId === "att_aaaaaaaaaaaaaaaa") {
          return {
            mediaType: "image/png",
            bytes: firstAttachmentBytes,
          };
        }

        expect(attachmentId).toBe("att_bbbbbbbbbbbbbbbb");
        return {
          mediaType: "image/png",
          bytes: secondAttachmentBytes,
        };
      },
    });

    await client.converse({
      model: "claude-sonnet-4-5",
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "Label A" },
            { type: "image_ref", attachment_id: "att_aaaaaaaaaaaaaaaa" as never },
            { type: "text", text: "Label B" },
            { type: "image_ref", attachment_id: "att_bbbbbbbbbbbbbbbb" as never },
          ],
        },
      ],
      max_tokens: 128,
      budget: "test",
    });

    const content = create.mock.calls[0]?.[0].messages[0]?.content;

    expect(content).toEqual([
      { type: "text", text: "Label A" },
      {
        type: "image",
        source: {
          type: "base64",
          media_type: "image/png",
          data: firstAttachmentBytes.toString("base64"),
        },
      },
      { type: "text", text: "Label B" },
      {
        type: "image",
        source: {
          type: "base64",
          media_type: "image/png",
          data: secondAttachmentBytes.toString("base64"),
        },
      },
    ]);
  });

  it("supports scripted fake llm block conversations", async () => {
    const client = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_1",
            name: "tool.episodic.search",
            input: { query: "planning" },
          },
        ],
        [
          {
            type: "text",
            text: "done",
          },
        ],
      ],
    });

    const first = await client.converse({
      model: "fake",
      messages: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      max_tokens: 8,
      budget: "test",
    });
    const second = await client.converse({
      model: "fake",
      messages: [{ role: "user", content: [{ type: "text", text: "continue" }] }],
      max_tokens: 8,
      budget: "test",
    });

    expect(first).toEqual({
      messageBlocks: [
        {
          type: "tool_use",
          id: "toolu_1",
          name: "tool.episodic.search",
          input: { query: "planning" },
        },
      ],
      input_tokens: 0,
      output_tokens: 0,
      stop_reason: "tool_use",
    });
    expect(second.messageBlocks).toEqual([{ type: "text", text: "done" }]);
    expect(client.converseRequests).toHaveLength(2);
  });
});
