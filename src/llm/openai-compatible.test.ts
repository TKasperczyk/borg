import { afterEach, describe, expect, it, vi } from "vitest";

import {
  OpenAICompatibleLLMClient,
  type OpenAIChatCompletionsClient,
} from "./openai-compatible.js";
import { callStructuredTool, isStructuredToolCallError } from "./structured-tool-call.js";
import type { LLMCompleteOptions, LLMConverseOptions, LLMToolDefinition } from "./index.js";
import { ConfigError, LLMError, LLMToolArgumentsError } from "../util/errors.js";
import { BudgetTracker, wrapLlmClientWithSink } from "../offline/budget.js";
import { getLlmErrorUsage } from "./usage.js";

const OPUS_56_MODEL = "claude-opus-5-6";

type CapturedParams = Record<string, unknown>;

function fakeClient(
  response: unknown,
  capture?: (params: CapturedParams) => void,
): OpenAIChatCompletionsClient {
  return {
    chat: {
      completions: {
        // eslint-disable-next-line @typescript-eslint/require-await
        async create(params) {
          capture?.(params);
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          return response as any;
        },
      },
    },
  };
}

const TOOL: LLMToolDefinition = {
  name: "EmitFacts",
  description: "Emit extracted facts",
  inputSchema: { type: "object", properties: { facts: { type: "array" } }, required: ["facts"] },
};

function completeOptions(overrides: Partial<LLMCompleteOptions> = {}): LLMCompleteOptions {
  return {
    model: "generative-apis/qwen3-235b-a22b-instruct-2507",
    budget: "memory.extract",
    messages: [{ role: "user", content: "remember this" }],
    tools: [TOOL],
    tool_choice: { type: "tool", name: "EmitFacts" },
    ...overrides,
  };
}

function toolCallResponse(args: string, finishReason = "tool_calls") {
  return {
    choices: [
      {
        message: {
          content: null,
          tool_calls: [
            { id: "call_1", type: "function", function: { name: "EmitFacts", arguments: args } },
          ],
        },
        finish_reason: finishReason,
      },
    ],
    usage: { prompt_tokens: 11, completion_tokens: 7 },
  };
}

describe("OpenAICompatibleLLMClient", () => {
  it.each(["refusal", "content_filter", "future_reason"])(
    "preserves an unknown gateway finish reason %s without calling it refusal",
    async (reason) => {
      const client = new OpenAICompatibleLLMClient({
        client: fakeClient(toolCallResponse("{}", reason)),
      });
      const result = await client.complete(completeOptions());
      expect(result.stop_reason_classification).toEqual({ kind: "unknown", raw: reason });
    },
  );

  it.each(["refusal", "content_filter", "length"])(
    "carries raw gateway %s through malformed-tool error wrappers",
    async (reason) => {
      const client = new OpenAICompatibleLLMClient({
        client: fakeClient(toolCallResponse("{", reason)),
      });
      await expect(
        callStructuredTool({
          llmClient: client,
          request: completeOptions(),
          toolName: TOOL.name,
          parse: (input) => input,
        }),
      ).rejects.toMatchObject({
        stopReasonClassification: {
          kind: reason === "length" ? "max_tokens" : "unknown",
          raw: reason,
        },
        cause: expect.objectContaining({
          stopReasonClassification: {
            kind: reason === "length" ? "max_tokens" : "unknown",
            raw: reason,
          },
        }),
      });
    },
  );
  afterEach(() => vi.restoreAllMocks());

  it.each(["complete", "converse"] as const)(
    "accounts malformed %s arguments once through an adapter and wrapper sharing a sink",
    async (method) => {
      const tracker = new BudgetTracker();
      const sink = tracker.createSink("overseer");
      const adapter = new OpenAICompatibleLLMClient({
        client: fakeClient(toolCallResponse('{"facts":', "length")),
        usageSink: sink,
      });
      const wrapped = wrapLlmClientWithSink(adapter, sink);
      const options = completeOptions();
      await expect(
        method === "complete"
          ? wrapped.complete(options)
          : wrapped.converse({
              ...options,
              messages: [{ role: "user", content: [{ type: "text", text: "audit" }] }],
            }),
      ).rejects.toMatchObject({ code: "LLM_TOOL_ARGUMENTS_UNPARSEABLE", stopReason: "max_tokens" });
      expect(tracker.getTokensUsed("overseer")).toBe(18);
    },
  );

  for (const method of ["complete", "converse"] as const) {
    it.each([
      { choice: { type: "any" as const }, retry: false, model: OPUS_56_MODEL },
      { choice: { type: "any" as const }, retry: true, model: OPUS_56_MODEL },
      {
        choice: { type: "tool" as const, name: TOOL.name },
        retry: false,
        model: "claude-fable-5-1",
      },
      {
        choice: { type: "tool" as const, name: TOOL.name },
        retry: true,
        model: "claude-mythos-5-1",
      },
    ])(
      `${method} translates $model $choice.type with retry=$retry`,
      async ({ choice, retry, model }) => {
        const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
        const noTool = {
          choices: [
            {
              message: {
                content: "確認します。",
                reasoning_content: "opaque gateway reasoning",
                tool_calls: null,
              },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 3, completion_tokens: 5 },
        };
        const tool = toolCallResponse('{"facts":["a"]}');
        const create = vi
          .fn()
          .mockResolvedValueOnce(retry ? noTool : tool)
          .mockResolvedValueOnce(tool);
        const usageSink = vi.fn();
        const onToolChoiceTranslated = vi.fn();
        const onToolReminderDiscardedText = vi.fn();
        const client = new OpenAICompatibleLLMClient({
          client: { chat: { completions: { create } } },
          usageSink,
          requestTimeoutMs: 9999,
        });
        const common = completeOptions({
          model,
          tool_choice: choice,
          timeoutMs: 4321,
          onToolChoiceTranslated,
          onToolReminderDiscardedText,
        });
        const result =
          method === "complete"
            ? await client.complete(common)
            : await client.converse({
                ...common,
                messages: [{ role: "user", content: [{ type: "text", text: "remember this" }] }],
              });
        expect(create).toHaveBeenCalledTimes(retry ? 2 : 1);
        for (const [params, request] of create.mock.calls) {
          expect(params.tool_choice).toBe("auto");
          expect(request.timeout).toBe(4321);
        }
        if (retry)
          expect(create.mock.calls[1]?.[0].messages).toEqual([
            { role: "user", content: "remember this" },
            { ...noTool.choices[0]!.message, role: "assistant" },
            { role: "user", content: "Answer only by calling the EmitFacts tool." },
          ]);
        const usage = { input_tokens: retry ? 14 : 11, output_tokens: retry ? 12 : 7 };
        expect(result).toMatchObject(usage);
        expect(usageSink).toHaveBeenCalledExactlyOnceWith({
          budget: common.budget,
          model,
          ...usage,
        });
        const event = {
          label: common.budget,
          model,
          expected_tool: TOOL.name,
          retry_fired: retry,
          attempt: retry ? 2 : 1,
          ...(retry ? { first_stop_reason: "stop", first_text_chars: 6 } : {}),
        };
        expect(onToolChoiceTranslated).toHaveBeenCalledExactlyOnceWith(event);
        expect(warn).toHaveBeenCalledExactlyOnceWith("llm_call.tool_choice_translated", event);
        expect(onToolReminderDiscardedText.mock.calls).toEqual(retry ? [["確認します。"]] : []);
      },
    );
  }

  it("sends none with the original tool list and skips the reminder", async () => {
    const create = vi.fn().mockResolvedValue({
      choices: [{ message: { content: "done" }, finish_reason: "stop" }],
    });
    const client = new OpenAICompatibleLLMClient({ client: { chat: { completions: { create } } } });
    const onToolChoiceTranslated = vi.fn();
    const options: LLMConverseOptions = {
      model: OPUS_56_MODEL,
      messages: [{ role: "user", content: [{ type: "text", text: "finish" }] }],
      tools: [TOOL],
      temperature: 0,
      budget: "test",
      onToolChoiceTranslated,
    };
    await client.converse(options);
    await client.converse({ ...options, tool_choice: { type: "none" } });
    expect(create).toHaveBeenCalledTimes(2);
    expect(create.mock.calls[1]?.[0]).toEqual({
      ...create.mock.calls[0]?.[0],
      tool_choice: "none",
    });
    expect(create.mock.calls[1]?.[0]).not.toHaveProperty("temperature");
    expect(onToolChoiceTranslated).not.toHaveBeenCalled();
  });

  it("leaves gateway missing-tool errors to the structured caller after one unnamed reminder", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const create = vi.fn().mockResolvedValue({
      choices: [{ message: { content: "..." }, finish_reason: "stop" }],
      usage: { prompt_tokens: 2, completion_tokens: 3 },
    });
    const client = new OpenAICompatibleLLMClient({ client: { chat: { completions: { create } } } });
    await expect(
      callStructuredTool({
        llmClient: client,
        request: completeOptions({
          model: OPUS_56_MODEL,
          tool_choice: { type: "any" },
          tools: [TOOL, { ...TOOL, name: "Other" }],
        }),
        toolName: TOOL.name,
        parse: (input) => input,
      }),
    ).rejects.toMatchObject({
      kind: "missing_tool_call",
      usage: { input_tokens: 4, output_tokens: 6 },
    });
    expect(create).toHaveBeenCalledTimes(2);
    expect(create.mock.calls[1]?.[0].messages.at(-1).content).toBe(
      "Answer only by calling one of the provided tools.",
    );
  });

  it("carries completed gateway usage through a failed reminder", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const failure = new LLMError("gateway disconnected");
    const create = vi
      .fn()
      .mockResolvedValueOnce({
        choices: [{ message: { content: "..." }, finish_reason: "stop" }],
        usage: { prompt_tokens: 2, completion_tokens: 3 },
      })
      .mockRejectedValueOnce(failure);
    const client = new OpenAICompatibleLLMClient({ client: { chat: { completions: { create } } } });
    await expect(client.complete(completeOptions({ model: OPUS_56_MODEL }))).rejects.toBe(failure);
    expect(getLlmErrorUsage(failure)).toEqual({ input_tokens: 2, output_tokens: 3 });
    expect(create).toHaveBeenCalledTimes(2);
  });

  it.each(["claude-opus-5-20261001", "claude-sonnet-5", "custom-model"])(
    "preserves gateway forcing on %s",
    async (model) => {
      const create = vi.fn().mockResolvedValue(toolCallResponse("{}"));
      const client = new OpenAICompatibleLLMClient({
        client: { chat: { completions: { create } } },
      });
      await client.complete(completeOptions({ model }));
      expect(create.mock.calls[0]?.[0].tool_choice).toEqual({
        type: "function",
        function: { name: TOOL.name },
      });
      await client.complete(completeOptions({ model, tool_choice: { type: "any" } }));
      expect(create.mock.calls[1]?.[0].tool_choice).toBe("required");
    },
  );

  it("maps a forced tool_choice to OpenAI function-forcing and decodes tool args", async () => {
    let captured: CapturedParams = {};
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse('{"facts":["a","b"]}'), (p) => (captured = p)),
    });

    const result = await client.complete(completeOptions());

    expect(captured.model).toBe("generative-apis/qwen3-235b-a22b-instruct-2507");
    expect(captured.tool_choice).toEqual({ type: "function", function: { name: "EmitFacts" } });
    expect(captured.parallel_tool_calls).toBe(false);
    expect(captured.max_tokens).toBe(16_384);
    expect(captured.max_completion_tokens).toBeUndefined();
    expect(captured.tools).toEqual([
      {
        type: "function",
        function: {
          name: "EmitFacts",
          description: "Emit extracted facts",
          parameters: TOOL.inputSchema,
        },
      },
    ]);

    expect(result.stop_reason).toBe("tool_use");
    expect(result.tool_calls).toEqual([
      { id: "call_1", name: "EmitFacts", input: { facts: ["a", "b"] } },
    ]);
    expect(result.input_tokens).toBe(11);
    expect(result.output_tokens).toBe(7);
  });

  it("flattens a system block array and prepends it as a system message", async () => {
    let captured: CapturedParams = {};
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse("{}"), (p) => (captured = p)),
    });

    await client.complete(
      completeOptions({
        system: [
          { type: "text", text: "line one", cache_control: { type: "ephemeral" } },
          { type: "text", text: "line two" },
        ],
      }),
    );

    const messages = captured.messages as Array<{ role: string; content: string }>;
    expect(messages[0]).toEqual({ role: "system", content: "line one\n\nline two" });
    expect(messages[1]).toEqual({ role: "user", content: "remember this" });
  });

  it("maps {type:'any'} to 'required' and {type:'auto'} to 'auto'", async () => {
    let captured: CapturedParams = {};
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse("{}"), (p) => (captured = p)),
    });

    await client.complete(completeOptions({ tool_choice: { type: "any" } }));
    expect(captured.tool_choice).toBe("required");

    await client.complete(completeOptions({ tool_choice: { type: "auto" } }));
    expect(captured.tool_choice).toBe("auto");
  });

  it("honors the max_completion_tokens field switch for stricter gateways", async () => {
    let captured: CapturedParams = {};
    const client = new OpenAICompatibleLLMClient({
      maxTokensField: "max_completion_tokens",
      client: fakeClient(toolCallResponse("{}"), (p) => (captured = p)),
    });

    await client.complete(completeOptions({ max_tokens: 512 }));
    expect(captured.max_completion_tokens).toBe(512);
    expect(captured.max_tokens).toBeUndefined();
  });

  it("forwards a caller abort signal to the OpenAI-compatible transport", async () => {
    const create = vi.fn(async () => toolCallResponse("{}"));
    const signal = new AbortController().signal;
    const client = new OpenAICompatibleLLMClient({
      client: {
        chat: { completions: { create } },
      } as unknown as OpenAIChatCompletionsClient,
    });

    await client.complete(completeOptions({ signal }));

    expect(create).toHaveBeenCalledWith(expect.any(Object), { signal });
  });

  it("clamps an explicit output request to the selected model's ceiling", async () => {
    let captured: CapturedParams = {};
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse("{}"), (params) => (captured = params)),
    });

    await client.complete(completeOptions({ max_tokens: 20_000 }));

    expect(captured.max_tokens).toBe(16_384);
  });

  it("throws LLMToolArgumentsError on unparseable tool arguments, carrying the stop reason", async () => {
    let calls = 0;
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse("{not json"), () => {
        calls += 1;
      }),
    });

    const direct = await client.complete(completeOptions()).catch((error: unknown) => error);

    expect(direct).toBeInstanceOf(LLMError);
    expect(direct).toBeInstanceOf(LLMToolArgumentsError);
    expect((direct as LLMToolArgumentsError).code).toBe("LLM_TOOL_ARGUMENTS_UNPARSEABLE");
    expect((direct as LLMToolArgumentsError).stopReason).toBe("tool_use");
    expect((direct as LLMToolArgumentsError).message).toContain("stop_reason: tool_use");

    calls = 0;
    const failure = await callStructuredTool({
      llmClient: client,
      request: completeOptions(),
      toolName: "EmitFacts",
      parse: (input) => input,
    }).catch((error: unknown) => error);

    // A malformed (not cut-off) emission is re-issued once before giving up.
    expect(isStructuredToolCallError(failure, "llm_failed")).toBe(true);
    expect(calls).toBe(2);
  });

  it("retries cut tool arguments once and preserves the final response diagnostics", async () => {
    let calls = 0;
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse('{"facts":[', "length"), () => {
        calls += 1;
      }),
    });

    const failure = await callStructuredTool({
      llmClient: client,
      request: completeOptions(),
      toolName: "EmitFacts",
      parse: (input) => input,
    }).catch((error: unknown) => error);

    expect(isStructuredToolCallError(failure, "llm_failed")).toBe(true);
    const cause = (failure as { cause?: LLMToolArgumentsError }).cause as LLMToolArgumentsError;
    expect(cause).toBeInstanceOf(LLMToolArgumentsError);
    expect(cause.stopReason).toBe("max_tokens");
    // The provider billed the cut-off response; its usage and size travel on the error.
    expect(cause.argumentsLength).toBe('{"facts":['.length);
    expect(cause.usage).toEqual({ input_tokens: 11, output_tokens: 7 });
    expect(cause.message).toContain("stop_reason: max_tokens, 10 chars");
    expect((failure as { usage: unknown }).usage).toEqual({ input_tokens: 22, output_tokens: 14 });
    expect(calls).toBe(2);
  });

  it("drives callStructuredTool end-to-end on a well-formed forced tool call", async () => {
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse('{"facts":["x"]}')),
    });

    const { parsed, toolCall } = await callStructuredTool<{ facts: string[] }>({
      llmClient: client,
      request: completeOptions(),
      toolName: "EmitFacts",
      parse: (input) => input as { facts: string[] },
    });

    expect(toolCall.name).toBe("EmitFacts");
    expect(parsed).toEqual({ facts: ["x"] });
  });

  it("maps stop/length finish reasons and reads plain text", async () => {
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient({
        choices: [{ message: { content: "hello", tool_calls: null }, finish_reason: "stop" }],
        usage: { prompt_tokens: 3, completion_tokens: 2 },
      }),
    });

    const result = await client.complete(
      completeOptions({ tools: undefined, tool_choice: undefined }),
    );
    expect(result.text).toBe("hello");
    expect(result.stop_reason).toBe("end_turn");
    expect(result.tool_calls).toEqual([]);
  });

  it("translates converse content blocks (text, tool_use, tool_result) into OpenAI messages", async () => {
    let captured: CapturedParams = {};
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(
        {
          choices: [
            {
              message: {
                content: "done",
                tool_calls: [
                  {
                    id: "c2",
                    type: "function",
                    function: { name: "EmitFacts", arguments: '{"facts":[]}' },
                  },
                ],
              },
              finish_reason: "tool_calls",
            },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1 },
        },
        (p) => (captured = p),
      ),
    });

    const options: LLMConverseOptions = {
      model: "qwen",
      budget: "x",
      messages: [
        { role: "user", content: [{ type: "text", text: "hi" }] },
        {
          role: "assistant",
          content: [
            { type: "text", text: "calling" },
            { type: "tool_use", id: "c1", name: "EmitFacts", input: { facts: [] } },
          ],
        },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "c1", content: "ok" }] },
      ],
    };

    const result = await client.converse(options);

    const messages = captured.messages as Array<Record<string, unknown>>;
    expect(messages).toEqual([
      { role: "user", content: "hi" },
      {
        role: "assistant",
        content: "calling",
        tool_calls: [
          {
            id: "c1",
            type: "function",
            function: { name: "EmitFacts", arguments: '{"facts":[]}' },
          },
        ],
      },
      { role: "tool", tool_call_id: "c1", content: "ok" },
    ]);

    expect(result.messageBlocks).toEqual([
      { type: "text", text: "done" },
      { type: "tool_use", id: "c2", name: "EmitFacts", input: { facts: [] } },
    ]);
  });

  it("carries usage and argument length on unparseable converse tool arguments too", async () => {
    const client = new OpenAICompatibleLLMClient({
      client: fakeClient(toolCallResponse('{"facts":[', "length")),
    });

    const thrown = await client
      .converse({
        model: "qwen",
        budget: "x",
        messages: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      })
      .catch((error: unknown) => error);

    expect(thrown).toBeInstanceOf(LLMToolArgumentsError);
    expect((thrown as LLMToolArgumentsError).stopReason).toBe("max_tokens");
    expect((thrown as LLMToolArgumentsError).argumentsLength).toBe('{"facts":['.length);
    expect((thrown as LLMToolArgumentsError).usage).toEqual({
      input_tokens: 11,
      output_tokens: 7,
    });
  });

  it("rejects image_ref blocks in converse (no attachment resolver)", async () => {
    const client = new OpenAICompatibleLLMClient({ client: fakeClient({ choices: [] }) });

    const options: LLMConverseOptions = {
      model: "qwen",
      budget: "x",
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      messages: [{ role: "user", content: [{ type: "image_ref", attachment_id: "att_1" as any }] }],
    };

    await expect(client.converse(options)).rejects.toBeInstanceOf(LLMError);
  });

  it("requires baseUrl and apiKey when no client is injected", () => {
    expect(() => new OpenAICompatibleLLMClient({ apiKey: "k" })).toThrow(ConfigError);
    expect(() => new OpenAICompatibleLLMClient({ baseUrl: "https://x/v1" })).toThrow(ConfigError);
  });
});
