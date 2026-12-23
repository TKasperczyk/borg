import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

import Anthropic from "@anthropic-ai/sdk";
import { afterEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import { Borg } from "../../borg.js";
import { executiveMigrations, ExecutiveStepsRepository } from "../../executive/index.js";
import { GoalsRepository, selfMigrations } from "../../memory/self/index.js";
import { createTestConfig, TestEmbeddingClient } from "../../offline/test-support.js";
import { composeMigrations, openDatabase } from "../../storage/sqlite/index.js";
import { StreamReader, StreamWriter } from "../../stream/index.js";
import {
  ToolDispatcher,
  createGoalsRetireTool,
  createOpenQuestionsCreateTool,
  type ToolDefinition,
} from "../../tools/index.js";
import { OUTBOUND_POST_TOOL_NAME } from "../../tools/internal/outbound-post-name.js";
import { ManualClock } from "../../util/clock.js";
import { LLMError } from "../../util/errors.js";
import { DEFAULT_SESSION_ID } from "../../util/ids.js";
import {
  AnthropicLLMClient,
  LLMRefusalError,
  type LLMContentBlockMessage,
  type LLMConverseOptions,
  type LLMToolUseBlock,
} from "../../llm/index.js";
import { attachLlmErrorUsage } from "../../llm/usage.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import { FinalizerToolTranscriptCollector } from "../deliberation/finalizer-tool-transcript.js";
import {
  AUTONOMOUS_TOOL_LOOP_TOOL_ROUND_BUDGET_MS,
  AUTONOMOUS_TOOL_LOOP_WALL_CLOCK_BUDGET_MS,
  executeToolLoop,
} from "./tool-loop.js";

const TERMINAL_ONLY_NOTICE =
  "The tool rounds for this step are used up. Only a terminal emission call is accepted in the next response.";
const FIRST_CONVERSATION_ROUND_COUNTER = {
  type: "text",
  text: "Tool round 1 of 5 is complete, leaving up to 4 more rounds.",
};
const TERMINAL_DEFERRED_REASON = "terminal_deferred_for_unavailable_sibling";
const TERMINAL_DEFERRED_MESSAGE =
  "Terminal emission was not accepted because a sibling tool call was unavailable. Handle the tool error, then call exactly one enabled terminal emission tool again.";

function createDispatcher(tempDir: string, clock = new ManualClock(1_000)): ToolDispatcher {
  return new ToolDispatcher({
    clock,
    createStreamWriter: (sessionId) =>
      new StreamWriter({
        dataDir: tempDir,
        sessionId,
        clock,
      }),
  });
}

function baseMessages(text = "hi"): LLMContentBlockMessage[] {
  return [
    {
      role: "user",
      content: [
        {
          type: "text",
          text,
        },
      ],
    },
  ];
}

async function openTestBorg(tempDir: string, llm = new FakeLLMClient()) {
  return Borg.open({
    config: createTestConfig({
      dataDir: tempDir,
      perception: {
        llmEnabled: false,
      },
      embedding: {
        baseUrl: "http://localhost:1234/v1",
        apiKey: "test",
        model: "test-embed",
        dims: 4,
      },
      anthropic: {
        auth: "api-key",
        apiKey: "test",
        models: {
          cognition: "test-cognition",
          background: "test-background",
          extraction: "test-extraction",
        },
      },
    }),
    clock: new ManualClock(1_000_000),
    embeddingDimensions: 4,
    embeddingClient: new TestEmbeddingClient(),
    llmClient: llm,
    liveExtraction: false,
  });
}

describe("executeToolLoop", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop() as string, { recursive: true, force: true });
    }
  });

  it("returns immediately on a text-only response", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const llm = new FakeLLMClient({
      responses: ["done"],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: [],
      origin: "deliberator",
      budget: "test",
    });

    expect(result).toMatchObject({
      text: "done",
      iterations: 0,
      toolCallsMade: [],
      toolExchanges: [],
      stopReason: "text",
    });
    expect(llm.converseRequests[0]?.tools).toBeUndefined();
  });

  it("collects internal search degradation and presents its structural marker to the next finalizer round", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const onRetrievalDegraded = vi.fn();
    const notice = { subsystem: "recall_expansion", reason: "timeout" };
    const tool: ToolDefinition = {
      name: "tool.search",
      description: "test search",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      timeoutClass: "search",
      inputSchema: z.object({}),
      outputSchema: z.object({
        retrieval_status: z.object({ degraded: z.literal(true), subsystems: z.array(z.string()) }),
      }),
      async invoke(_input, context) {
        context.onRetrievalDegraded?.(notice);
        return { retrieval_status: { degraded: true, subsystems: [notice.subsystem] } };
      },
    };
    dispatcher.register(tool);
    const llm = new FakeLLMClient({
      responses: [[{ type: "tool_use", id: "toolu_search", name: tool.name, input: {} }], "done"],
    });
    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      initialMessages: baseMessages(),
      tools: [tool],
      origin: "deliberator",
      budget: "test",
      onRetrievalDegraded,
    });
    expect(result.text).toBe("done");
    expect(onRetrievalDegraded).toHaveBeenCalledExactlyOnceWith(notice);
    expect(JSON.stringify(llm.converseRequests[1]?.messages)).toContain("retrieval_status");
  });

  it("traces and propagates exhausted refusals without another loop retry", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-tool-loop-refusal-"));
    tempDirs.push(tempDir);
    const refusal = new LLMRefusalError();
    attachLlmErrorUsage(refusal, { input_tokens: 12, output_tokens: 6 });
    const llm = new FakeLLMClient();
    const converse = vi.spyOn(llm, "converse").mockRejectedValue(refusal);
    const emit = vi.fn();
    await expect(
      executeToolLoop({
        llmClient: llm,
        dispatcher: createDispatcher(tempDir),
        sessionId: DEFAULT_SESSION_ID,
        model: "fake",
        systemPrompt: "system",
        initialMessages: baseMessages(),
        tools: [],
        origin: "deliberator",
        budget: "test",
        turnId: "turn_refusal",
        tracer: { enabled: true, includePayloads: false, emit },
      }),
    ).rejects.toBe(refusal);
    expect(converse).toHaveBeenCalledOnce();
    expect(emit).toHaveBeenCalledWith(
      "llm_call.completed",
      expect.objectContaining({
        stopReason: "refusal",
        stopReasonClassification: { kind: "refusal", raw: "refusal" },
        usage: { inputTokens: 12, outputTokens: 6 },
      }),
    );
  });

  it("returns immediately when a terminal tool is called", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const terminalTool: ToolDefinition = {
      name: "no_output",
      description: "Terminal suppression signal.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({}).strict(),
      async invoke() {
        throw new Error("terminal tools are not dispatched");
      },
    };
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "text",
            text: "discard me",
          },
          {
            type: "tool_use",
            id: "toolu_terminal",
            name: "no_output",
            input: {},
          },
        ],
      ],
    });

    const emit = vi.fn();
    const result = await executeToolLoop({
      llmClient: llm,
      tracer: { enabled: true, includePayloads: false, emit },
      turnId: "turn-terminal",
      traceLabel: "finalizer",
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: [terminalTool],
      terminalToolNames: ["no_output"],
      origin: "deliberator",
      budget: "test",
    });

    llm.converseRequests[0]?.onToolChoiceTranslated?.({
      label: "test",
      model: "fake",
      expected_tool: "no_output",
      retry_fired: false,
      attempt: 1,
    });
    expect(emit).toHaveBeenCalledWith("llm_call.tool_choice_translated", {
      turnId: "turn-terminal",
      session_id: DEFAULT_SESSION_ID,
      label: "finalizer",
      model: "fake",
      expected_tool: "no_output",
      retry_fired: false,
      attempt: 1,
    });
    expect(result).toMatchObject({
      text: "discard me",
      iterations: 0,
      toolCallsMade: [],
      toolExchanges: [],
      stopReason: "terminal_tool",
    });
    expect(result.terminalToolCalls).toMatchObject([
      {
        id: "toolu_terminal",
        name: "no_output",
        input: {},
      },
    ]);
    expect(llm.converseRequests).toHaveLength(1);
    expect(
      new StreamReader({
        dataDir: tempDir,
        sessionId: DEFAULT_SESSION_ID,
      }).tail(10),
    ).toEqual([]);
  });

  it("round-trips empty thinking before a tool-use round and returns the final text", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    dispatcher.register({
      name: "tool.test.echo",
      description: "Echo test input.",
      allowedOrigins: ["autonomous", "deliberator"],
      writeScope: "read",
      inputSchema: z.object({
        value: z.string().min(1),
      }),
      outputSchema: z.object({
        echoed: z.string().min(1),
      }),
      async invoke(input: { value: string }) {
        return { echoed: input.value };
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        [
          { type: "thinking", thinking: "", signature: "sig-before-tool" },
          {
            type: "tool_use",
            id: "toolu_1",
            name: "tool.test.echo",
            input: { value: "hello" },
          },
        ],
        "final answer",
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      origin: "deliberator",
      budget: "test",
    });

    expect(result).toMatchObject({
      text: "final answer",
      iterations: 1,
      stopReason: "text",
      toolCallsMade: [
        {
          callId: "toolu_1",
          name: "tool.test.echo",
          input: { value: "hello" },
          output: { echoed: "hello" },
          ok: true,
        },
      ],
    });
    const exchanges = [
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "", signature: "sig-before-tool" },
          { type: "tool_use", id: "toolu_1", name: "tool.test.echo", input: { value: "hello" } },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "toolu_1",
            content: '{"echoed":"hello"}',
          },
        ],
      },
    ];
    expect(llm.converseRequests[1]?.messages.slice(-2)).toEqual(exchanges);
    // The completed exchange comes back in full, thinking included; the final text
    // response is not among the exchanges.
    expect(result.toolExchanges).toEqual(exchanges);

    const entries = new StreamReader({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(2);
    expect(entries.map((entry) => entry.kind)).toEqual(["tool_call", "tool_result"]);
  });

  it("aggregates cache token fields across tool-loop iterations", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    dispatcher.register({
      name: "tool.test.echo",
      description: "Echo test input.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({
        value: z.string().min(1),
      }),
      outputSchema: z.object({
        echoed: z.string().min(1),
      }),
      async invoke(input: { value: string }) {
        return { echoed: input.value };
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        {
          messageBlocks: [
            {
              type: "tool_use",
              id: "toolu_1",
              name: "tool.test.echo",
              input: { value: "hello" },
            },
          ],
          input_tokens: 10,
          output_tokens: 2,
          cache_creation_input_tokens: 3,
          cache_read_input_tokens: 5,
          stop_reason: "tool_use",
        },
        {
          messageBlocks: [
            {
              type: "text",
              text: "final answer",
            },
          ],
          input_tokens: 20,
          output_tokens: 4,
          cache_creation_input_tokens: 7,
          cache_read_input_tokens: 11,
          stop_reason: "end_turn",
        },
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      origin: "deliberator",
      budget: "test",
    });

    expect(result.usage).toEqual({
      input_tokens: 30,
      output_tokens: 6,
      cache_creation_input_tokens: 10,
      cache_read_input_tokens: 16,
      stop_reason: "end_turn",
    });
  });

  it("re-transforms prior assistant tool_use names in OAuth transport history", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    dispatcher.register({
      name: "tool.episodic.search",
      description: "Search episodic memory.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({
        query: z.string().min(1),
      }),
      outputSchema: z.object({
        ok: z.literal(true),
      }),
      async invoke() {
        return { ok: true } as const;
      },
    });
    const llm = new FakeLLMClient({
      oauthToolNameTransport: true,
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_oauth",
            name: "tool.episodic.search",
            input: { query: "Marta" },
          },
        ],
        (options: LLMConverseOptions) => {
          const assistantMessage = options.messages.find((message) => message.role === "assistant");

          expect(assistantMessage?.content).toContainEqual({
            type: "tool_use",
            id: "toolu_oauth",
            name: "Tool_episodic_search",
            input: { query: "Marta" },
          });

          return "done";
        },
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      origin: "deliberator",
      budget: "test",
    });

    expect(result.toolCallsMade).toMatchObject([
      {
        name: "tool.episodic.search",
        ok: true,
      },
    ]);
    expect(llm.converseRequests[1]?.messages[1]).toEqual({
      role: "assistant",
      content: [
        {
          type: "tool_use",
          id: "toolu_oauth",
          name: "Tool_episodic_search",
          input: { query: "Marta" },
        },
      ],
    });
  });

  it("executes multiple tool uses sequentially in model order", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const events: string[] = [];

    dispatcher.register({
      name: "tool.test.sequence",
      description: "Records start/end order.",
      allowedOrigins: ["autonomous", "deliberator"],
      writeScope: "read",
      inputSchema: z.object({
        value: z.string().min(1),
      }),
      outputSchema: z.object({
        echoed: z.string().min(1),
      }),
      async invoke(input: { value: string }) {
        events.push(`start:${input.value}`);
        await Promise.resolve();
        events.push(`end:${input.value}`);
        return { echoed: input.value };
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_1",
            name: "tool.test.sequence",
            input: { value: "first" },
          },
          {
            type: "tool_use",
            id: "toolu_2",
            name: "tool.test.sequence",
            input: { value: "second" },
          },
        ],
        "done",
      ],
    });

    const loopPromise = executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      origin: "deliberator",
      budget: "test",
    });

    const result = await loopPromise;
    expect(result).toMatchObject({
      toolCallsMade: [
        {
          callId: "toolu_1",
          name: "tool.test.sequence",
          input: { value: "first" },
          output: { echoed: "first" },
          ok: true,
        },
        {
          callId: "toolu_2",
          name: "tool.test.sequence",
          input: { value: "second" },
          output: { echoed: "second" },
          ok: true,
        },
      ],
    });
    expect(events).toEqual(["start:first", "end:first", "start:second", "end:second"]);

    const entries = new StreamReader({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(4);
    expect(entries.map((entry) => entry.kind)).toEqual([
      "tool_call",
      "tool_result",
      "tool_call",
      "tool_result",
    ]);
    expect(entries[0]?.content).toMatchObject({
      call_id: "toolu_1",
      tool_name: "tool.test.sequence",
    });
    expect(entries[2]?.content).toMatchObject({
      call_id: "toolu_2",
      tool_name: "tool.test.sequence",
    });
  });

  it.each([false, true])(
    "forces a final text-only call with no callable terminal tool (advertised=%s)",
    async (advertised) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const dispatcher = createDispatcher(tempDir);
      const toolName = "tool.test.loop";
      const finalText = "forced final answer";
      dispatcher.register({
        name: toolName,
        description: "Loop helper.",
        allowedOrigins: ["autonomous", "deliberator"],
        writeScope: "read",
        inputSchema: z.object({
          value: z.string().min(1),
        }),
        outputSchema: z.object({
          echoed: z.string().min(1),
        }),
        async invoke(input: { value: string }) {
          return { echoed: input.value };
        },
      });
      const calls = ["one", "two"].map((value, index) => ({
        type: "tool_use" as const,
        id: `toolu_${index + 1}`,
        name: toolName,
        input: { value },
      }));
      const llm = new FakeLLMClient({ responses: [...calls.map((call) => [call]), finalText] });

      const result = await executeToolLoop({
        llmClient: llm,
        dispatcher,
        sessionId: DEFAULT_SESSION_ID,
        model: "fake",
        systemPrompt: "be concise",
        initialMessages: baseMessages(),
        tools: dispatcher.listTools("deliberator"),
        origin: "deliberator",
        budget: "test",
        maxIterations: 2,
        ...(advertised ? { terminalToolNames: [toolName], unavailableToolNames: [toolName] } : {}),
      });

      expect(result).toMatchObject({
        text: finalText,
        iterations: 2,
        stopReason: "max_iterations",
      });
      const finalRequest = llm.converseRequests.at(-1);
      expect(finalRequest?.tools).toEqual(llm.converseRequests[0]?.tools);
      expect(finalRequest?.tool_choice).toEqual({ type: "none" });
      expect(
        finalRequest?.messages
          .slice(1)
          .filter((message) => message.role === "user")
          .map((message) => message.content),
      ).toEqual(
        calls.map((call) => [
          {
            type: "tool_result",
            tool_use_id: call.id,
            ...(advertised
              ? { content: `tool ${toolName} not available in this context`, is_error: true }
              : { content: JSON.stringify({ echoed: call.input.value }) }),
          },
        ]),
      );
    },
  );

  it.each([
    "terminal with an outbound sibling",
    "outbound only",
    "text only",
    "terminal with an unavailable sibling",
  ])("handles %s in the one terminal-only request", async (responseKind) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const invoke = vi.fn(async () => ({}));
    const readTool: ToolDefinition = {
      name: "inspect",
      description: "Inspect test state.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}),
      outputSchema: z.object({}),
      invoke,
    };
    dispatcher.register(readTool);
    const outboundTool = { ...readTool, name: OUTBOUND_POST_TOOL_NAME };
    dispatcher.register(outboundTool);
    const terminalTool = { ...readTool, name: "emit" };
    const thinking = { type: "thinking", thinking: "", signature: "sig-before-exhaustion" };
    const read: LLMToolUseBlock = {
      type: "tool_use",
      id: "toolu_read",
      name: readTool.name,
      input: {},
    };
    const outbound = { ...read, id: "toolu_late_post", name: outboundTool.name };
    const emission = { ...read, id: "toolu_emission", name: terminalTool.name };
    const unavailable = { ...read, id: "toolu_unavailable", name: "unavailable" };
    const textOnly = responseKind === "text only";
    const accepted = responseKind === "terminal with an outbound sibling" ? [emission] : [];
    const otherCalls =
      responseKind === "terminal with an unavailable sibling"
        ? [unavailable, emission]
        : textOnly
          ? []
          : [outbound];
    const skippedCalls = accepted.length === 0 ? otherCalls : [];
    const skipped = skippedCalls.map((call) => {
      const deferred = call === emission;
      const reason = deferred ? TERMINAL_DEFERRED_REASON : "tool_rounds_exhausted";
      const message = deferred
        ? TERMINAL_DEFERRED_MESSAGE
        : "Skipped because the tool rounds for this step are used up.";
      return {
        call,
        reason,
        message,
        error: deferred ? message : reason,
        disposition: deferred ? "skipped_unavailable" : "skipped_tool_rounds",
      };
    });
    const lastText = "End of step.";
    const usage = { input_tokens: 1, output_tokens: 1 };
    const retriesTransport = accepted.length > 0;
    const needsReminder = retriesTransport || textOnly;
    const transientStatus = 529;
    const prose = [
      { ...thinking, signature: "sig-before-reminder" },
      { type: "text", text: "I am ready to close." },
    ];
    const create = vi
      .fn()
      .mockResolvedValueOnce({ content: [thinking, read], stop_reason: "tool_use", usage });
    if (retriesTransport) {
      create.mockRejectedValueOnce(
        new Anthropic.APIError(transientStatus, undefined, undefined, new Headers()),
      );
    }
    if (needsReminder) {
      create.mockResolvedValueOnce({ content: prose, stop_reason: "end_turn", usage });
    }
    create.mockResolvedValueOnce({
      content: [{ type: "text", text: lastText }, ...accepted, ...otherCalls],
      stop_reason: textOnly ? "end_turn" : "tool_use",
      usage,
    });
    const emit = vi.fn();
    const onRequestPrepared = vi.fn();
    const collector = new FinalizerToolTranscriptCollector();

    const result = await executeToolLoop({
      llmClient: new AnthropicLLMClient({ client: { messages: { create } } }),
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "claude-opus-5-6",
      systemPrompt: "Inspect, then close.",
      initialMessages: baseMessages(),
      tools: [readTool, outboundTool, terminalTool],
      toolChoice: { type: "any" },
      terminalToolNames: [terminalTool.name],
      origin: "deliberator",
      budget: "test",
      maxIterations: 1,
      maxToolCallsPerIteration: 1,
      turnId: "turn-exhausted",
      tracer: { enabled: true, includePayloads: false, emit },
      toolResultObserver: collector,
      onRequestPrepared,
    });

    expect(onRequestPrepared).toHaveBeenCalledTimes(2);
    expect(onRequestPrepared).toHaveBeenLastCalledWith(
      expect.objectContaining({ tool_choice: { type: "any" } }),
      2,
    );
    const [first, closing, ...followups] = create.mock.calls.map(([request]) => request);
    const completedRound = [
      { role: "assistant", content: [thinking, read] },
      {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: read.id, content: "{}" },
          { type: "text", text: TERMINAL_ONLY_NOTICE },
        ],
      },
    ];
    expect(closing).toEqual({
      ...first,
      messages: [...first.messages, ...completedRound],
    });
    expect(followups).toEqual([
      ...(retriesTransport ? [closing] : []),
      ...(needsReminder
        ? [
            {
              ...closing,
              messages: [
                ...closing.messages,
                { role: "assistant", content: prose },
                {
                  role: "user",
                  content: [
                    { type: "text", text: "Answer only by calling one of the provided tools." },
                  ],
                },
              ],
            },
          ]
        : []),
    ]);
    expect(invoke).toHaveBeenCalledTimes(1);
    expect(result).toMatchObject({
      text: lastText,
      iterations: 1,
      stopReason: accepted.length > 0 ? "terminal_tool" : "max_iterations",
      terminalToolCalls: accepted,
    });
    expect(result.toolCallsMade[0]).not.toHaveProperty("skipped");
    expect(result.toolCallsMade.slice(1)).toMatchObject(
      skipped.map(({ call, error }) => ({ callId: call.id, ok: false, error, skipped: true })),
    );
    expect(result.toolExchanges).toEqual([
      ...completedRound,
      ...(skipped.length === 0
        ? []
        : [
            { role: "assistant", content: skippedCalls },
            {
              role: "user",
              content: skipped.map(({ call, message }) => ({
                type: "tool_result",
                tool_use_id: call.id,
                content: message,
                is_error: true,
              })),
            },
          ]),
    ]);
    const entries = new StreamReader({ dataDir: tempDir, sessionId: DEFAULT_SESSION_ID }).tail(
      (1 + otherCalls.length) * 2,
    );
    expect(entries.filter((entry) => entry.kind === "tool_call")).toMatchObject([
      { content: { call_id: read.id } },
      ...skipped.map(({ call, reason }) => ({
        content: { call_id: call.id, skipped: true, skip_reason: reason },
      })),
    ]);
    const transcript = collector.finish({
      requestBinding: null,
      expectedEventCount: result.toolCallsMade.length,
      sourceCompleted: true,
    }).transcript;
    expect(transcript.complete).toBe(true);
    expect(transcript.events.slice(1).map((event) => event.disposition)).toEqual(
      skipped.map(({ disposition }) => disposition),
    );
    expect(emit).toHaveBeenCalledWith(
      "llm_call.started",
      expect.objectContaining({ iteration: 2, terminalOnly: true }),
    );
    expect(emit).toHaveBeenCalledWith(
      "llm_call.completed",
      expect.objectContaining({
        iteration: 2,
        terminalOnly: true,
        acceptedTerminalToolCalls: accepted.length,
      }),
    );
  });

  it("replays the tool reminder before continuing a signed tool exchange", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const toolName = "inspect";
    dispatcher.register({
      name: toolName,
      description: "Inspect test state.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}),
      outputSchema: z.object({}),
      async invoke() {
        return {};
      },
    });
    const reminderThinking = { type: "thinking", thinking: "", signature: "sig-reminder" };
    const toolThinking = { ...reminderThinking, signature: "sig-tool" };
    const callId = "toolu_inspect";
    const toolUse = { type: "tool_use", id: callId, name: toolName, input: {} };
    const usage = { input_tokens: 1, output_tokens: 1 };
    const create = vi
      .fn()
      .mockResolvedValueOnce({
        content: [
          reminderThinking,
          { type: "text", text: "One moment.", citations: null },
          { type: "redacted_thinking", data: "opaque" },
        ],
        stop_reason: "end_turn",
        usage,
      })
      .mockResolvedValueOnce({
        content: [toolThinking, toolUse],
        stop_reason: "tool_use",
        usage,
      })
      .mockResolvedValueOnce({
        content: [{ type: "text", text: "done" }],
        stop_reason: "end_turn",
        usage,
      });

    const result = await executeToolLoop({
      llmClient: new AnthropicLLMClient({ client: { messages: { create } } }),
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "claude-opus-5-6",
      systemPrompt: "Inspect once, then answer.",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      toolChoice: { type: "any" },
      thinking: { type: "adaptive" },
      origin: "deliberator",
      budget: "test",
      maxIterations: 1,
    });

    expect(create).toHaveBeenCalledTimes(3);
    const [first, retry, final] = create.mock.calls.map(([params]) => params);
    expect(retry).toEqual({
      ...first,
      messages: [
        ...first.messages,
        {
          role: "assistant",
          content: [
            reminderThinking,
            { type: "text", text: "One moment." },
            { type: "redacted_thinking", data: "opaque" },
          ],
        },
        {
          role: "user",
          content: [{ type: "text", text: "Answer only by calling the inspect tool." }],
        },
      ],
    });
    const exchange = [
      { role: "assistant", content: [toolThinking, toolUse] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: callId, content: "{}" }] },
    ];
    expect(final).toEqual({
      ...retry,
      tool_choice: { type: "none" },
      messages: [...retry.messages, ...exchange],
    });
    expect(result.text).toBe("done");
    expect(result.toolExchanges).toEqual(exchange);
    expect(result.toolReminderDiscardedTexts).toEqual(["One moment."]);
  });

  it("returns an error tool result for unknown tools and lets the model recover", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const advertisedTool: ToolDefinition = {
      name: "tool.test.unknown",
      description: "Advertised but not registered.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({}).strict(),
      async invoke() {
        return {};
      },
    };
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_1",
            name: "tool.test.unknown",
            input: {},
          },
        ],
        "recovered",
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: [advertisedTool],
      origin: "deliberator",
      budget: "test",
    });

    expect(result).toMatchObject({
      text: "recovered",
      toolCallsMade: [
        {
          callId: "toolu_1",
          name: "tool.test.unknown",
          input: {},
          error: "Unknown tool",
          ok: false,
        },
      ],
    });
    expect(result.toolCallsMade[0]).not.toHaveProperty("output");
    expect(llm.converseRequests[1]?.messages.at(-1)).toEqual({
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: "toolu_1",
          content: "Unknown tool",
          is_error: true,
        },
      ],
    });
  });

  it("returns an error tool result when the model requests a tool outside this loop's advertised surface", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    let invoked = false;
    const visibleTool: ToolDefinition = {
      name: "tool.test.visible",
      description: "Exposed to this loop.",
      allowedOrigins: ["autonomous", "deliberator"],
      writeScope: "read",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({
        ok: z.literal(true),
      }),
      async invoke() {
        return { ok: true } as const;
      },
    };
    dispatcher.register(visibleTool);
    dispatcher.register({
      name: "tool.test.hidden",
      description: "Registered but not exposed to this loop.",
      allowedOrigins: ["autonomous", "deliberator"],
      writeScope: "write",
      inputSchema: z.object({
        value: z.string().min(1),
      }),
      outputSchema: z.object({
        echoed: z.string().min(1),
      }),
      async invoke(input: { value: string }) {
        invoked = true;
        return { echoed: input.value };
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_hidden",
            name: "tool.test.hidden",
            input: { value: "secret" },
          },
        ],
        "recovered",
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: [visibleTool],
      origin: "deliberator",
      budget: "test",
    });

    expect(invoked).toBe(false);
    expect(result).toMatchObject({
      text: "recovered",
      toolCallsMade: [
        {
          callId: "toolu_hidden",
          name: "tool.test.hidden",
          input: { value: "secret" },
          ok: false,
          skipped: true,
          durationMs: 0,
        },
      ],
    });
    expect(llm.converseRequests[1]?.messages.at(-1)).toEqual({
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: "toolu_hidden",
          content: "tool tool.test.hidden not available in this context",
          is_error: true,
        },
      ],
    });

    const entries = new StreamReader({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(2);
    expect(entries.map((entry) => entry.kind)).toEqual(["tool_call", "tool_result"]);
    expect(entries[0]?.content).toMatchObject({
      call_id: "toolu_hidden",
      tool_name: "tool.test.hidden",
      skipped: true,
      skip_reason: "tool_not_available_in_context",
    });
    expect(entries[1]?.content).toMatchObject({
      call_id: "toolu_hidden",
      ok: false,
      error: "tool_not_available_in_context",
      duration_ms: 0,
    });
  });

  it("returns an error for an advertised but turn-unavailable terminal tool and allows recovery", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    let blockedInvoked = false;
    const blockedTerminal: ToolDefinition = {
      name: "tool.test.blockedTerminal",
      description: "Origin-static schema disabled by live policy.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({}).strict(),
      async invoke() {
        blockedInvoked = true;
        return {};
      },
    };
    const enabledTerminal: ToolDefinition = {
      ...blockedTerminal,
      name: "tool.test.enabledTerminal",
      async invoke() {
        throw new Error("terminal tools are not dispatched");
      },
    };
    dispatcher.register(blockedTerminal);
    dispatcher.register(enabledTerminal);
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_blocked_terminal",
            name: blockedTerminal.name,
            input: {},
          },
        ],
        [
          {
            type: "tool_use",
            id: "toolu_enabled_terminal",
            name: enabledTerminal.name,
            input: {},
          },
        ],
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: [blockedTerminal, enabledTerminal],
      terminalToolNames: [blockedTerminal.name, enabledTerminal.name],
      unavailableToolNames: [blockedTerminal.name],
      origin: "deliberator",
      budget: "test",
    });

    expect(blockedInvoked).toBe(false);
    expect(llm.converseRequests[0]?.tools?.map((tool) => tool.name)).toEqual([
      blockedTerminal.name,
      enabledTerminal.name,
    ]);
    expect(llm.converseRequests[1]?.messages.at(-1)).toEqual({
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: "toolu_blocked_terminal",
          content: `tool ${blockedTerminal.name} not available in this context`,
          is_error: true,
        },
        FIRST_CONVERSATION_ROUND_COUNTER,
      ],
    });
    expect(result.stopReason).toBe("terminal_tool");
    expect(result.terminalToolCalls.map((call) => call.name)).toEqual([enabledTerminal.name]);
  });

  it("rejects unavailable siblings before accepting an enabled terminal call", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const enabledTerminal: ToolDefinition = {
      name: "tool.test.enabledTerminal",
      description: "Enabled terminal emission.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({}).strict(),
      async invoke() {
        throw new Error("terminal tools are not dispatched");
      },
    };
    const unavailableTerminal: ToolDefinition = {
      ...enabledTerminal,
      name: "tool.test.unavailableTerminal",
    };
    const unavailableOutbound: ToolDefinition = {
      ...enabledTerminal,
      name: "tool.test.unavailableOutbound",
    };
    dispatcher.register(enabledTerminal);
    dispatcher.register(unavailableTerminal);
    dispatcher.register(unavailableOutbound);
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_enabled_too_early",
            name: enabledTerminal.name,
            input: {},
          },
          {
            type: "tool_use",
            id: "toolu_unavailable_terminal",
            name: unavailableTerminal.name,
            input: {},
          },
          {
            type: "tool_use",
            id: "toolu_unavailable_outbound",
            name: unavailableOutbound.name,
            input: {},
          },
        ],
        [
          {
            type: "tool_use",
            id: "toolu_enabled_retry",
            name: enabledTerminal.name,
            input: {},
          },
        ],
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: [enabledTerminal, unavailableTerminal, unavailableOutbound],
      terminalToolNames: [enabledTerminal.name, unavailableTerminal.name],
      unavailableToolNames: [unavailableTerminal.name, unavailableOutbound.name],
      maxToolCallsPerIteration: 1,
      origin: "deliberator",
      budget: "test",
    });

    expect(result.stopReason).toBe("terminal_tool");
    expect(result.terminalToolCalls.map((call) => call.id)).toEqual(["toolu_enabled_retry"]);
    expect(llm.converseRequests).toHaveLength(2);
    expect(llm.converseRequests[1]?.messages.at(-1)).toEqual({
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: "toolu_enabled_too_early",
          content: TERMINAL_DEFERRED_MESSAGE,
          is_error: true,
        },
        {
          type: "tool_result",
          tool_use_id: "toolu_unavailable_terminal",
          content: `tool ${unavailableTerminal.name} not available in this context`,
          is_error: true,
        },
        {
          type: "tool_result",
          tool_use_id: "toolu_unavailable_outbound",
          content: `tool ${unavailableOutbound.name} not available in this context`,
          is_error: true,
        },
        FIRST_CONVERSATION_ROUND_COUNTER,
      ],
    });
    const skippedCalls = new StreamReader({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
    })
      .tail(6)
      .filter((entry) => entry.kind === "tool_call")
      .map((entry) => entry.content);
    expect(skippedCalls).toMatchObject([
      {
        call_id: "toolu_enabled_too_early",
        skipped: true,
        skip_reason: TERMINAL_DEFERRED_REASON,
      },
      {
        call_id: "toolu_unavailable_terminal",
        skipped: true,
        skip_reason: "tool_not_available_in_context",
      },
      {
        call_id: "toolu_unavailable_outbound",
        skipped: true,
        skip_reason: "tool_not_available_in_context",
      },
    ]);
  });

  it("returns an error tool result for invalid tool input and lets the model recover", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    dispatcher.register({
      name: "tool.test.strict",
      description: "Validates input strictly.",
      allowedOrigins: ["autonomous", "deliberator"],
      writeScope: "read",
      inputSchema: z.object({
        value: z.string().min(1),
      }),
      outputSchema: z.object({
        echoed: z.string().min(1),
      }),
      async invoke(input: { value: string }) {
        return { echoed: input.value };
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_1",
            name: "tool.test.strict",
            input: { value: "" },
          },
        ],
        "recovered",
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      origin: "deliberator",
      budget: "test",
    });

    expect(result.toolCallsMade[0]).toMatchObject({
      callId: "toolu_1",
      name: "tool.test.strict",
      input: { value: "" },
      ok: false,
      errorCode: "TOOL_INPUT_INVALID",
    });
    expect(llm.converseRequests[1]?.messages.at(-1)).toEqual({
      role: "user",
      content: [
        expect.objectContaining({
          type: "tool_result",
          tool_use_id: "toolu_1",
          is_error: true,
        }),
      ],
    });
  });

  it("logs synthetic skipped entries for over-cap tool uses", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    let invokeCount = 0;
    dispatcher.register({
      name: "tool.test.capped",
      description: "Only the first tool call should execute.",
      allowedOrigins: ["autonomous", "deliberator"],
      writeScope: "read",
      inputSchema: z.object({
        value: z.string().min(1),
      }),
      outputSchema: z.object({
        echoed: z.string().min(1),
      }),
      async invoke(input: { value: string }) {
        invokeCount += 1;
        return { echoed: input.value };
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_1",
            name: "tool.test.capped",
            input: { value: "first" },
          },
          {
            type: "tool_use",
            id: "toolu_2",
            name: "tool.test.capped",
            input: { value: "second" },
          },
          {
            type: "tool_use",
            id: "toolu_3",
            name: "tool.test.capped",
            input: { value: "third" },
          },
        ],
        "done",
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      systemPrompt: "be concise",
      initialMessages: baseMessages(),
      tools: dispatcher.listTools("deliberator"),
      origin: "deliberator",
      budget: "test",
      maxToolCallsPerIteration: 1,
    });

    expect(invokeCount).toBe(1);
    expect(result.toolCallsMade).toMatchObject([
      {
        callId: "toolu_1",
        name: "tool.test.capped",
        input: { value: "first" },
        output: { echoed: "first" },
        ok: true,
      },
      {
        callId: "toolu_2",
        name: "tool.test.capped",
        input: { value: "second" },
        ok: false,
        skipped: true,
        durationMs: 0,
      },
      {
        callId: "toolu_3",
        name: "tool.test.capped",
        input: { value: "third" },
        ok: false,
        skipped: true,
        durationMs: 0,
      },
    ]);

    const entries = new StreamReader({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(6);
    expect(entries.map((entry) => entry.kind)).toEqual([
      "tool_call",
      "tool_result",
      "tool_call",
      "tool_result",
      "tool_call",
      "tool_result",
    ]);
    expect(entries[0]?.content).toMatchObject({
      call_id: "toolu_1",
      tool_name: "tool.test.capped",
    });
    expect(entries[2]?.content).toMatchObject({
      call_id: "toolu_2",
      tool_name: "tool.test.capped",
      skipped: true,
      skip_reason: "max_tool_calls_per_iteration",
    });
    expect(entries[3]?.content).toMatchObject({
      call_id: "toolu_2",
      ok: false,
      error: "max_tool_calls_per_iteration",
      duration_ms: 0,
    });
    expect(entries[4]?.content).toMatchObject({
      call_id: "toolu_3",
      tool_name: "tool.test.capped",
      skipped: true,
      skip_reason: "max_tool_calls_per_iteration",
    });
    expect(entries[5]?.content).toMatchObject({
      call_id: "toolu_3",
      ok: false,
      error: "max_tool_calls_per_iteration",
      duration_ms: 0,
    });
  });

  it("allows five real goal retirements plus follow-up work across six autonomous tool rounds", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const clock = new ManualClock(1_000);
    const db = openDatabase(":memory:", {
      migrations: composeMigrations(selfMigrations, executiveMigrations),
    });
    const executiveStepsRepository = new ExecutiveStepsRepository({ db, clock });
    const goalsRepository = new GoalsRepository({ db, clock, executiveStepsRepository });
    const goals = Array.from({ length: 5 }, (_, index) =>
      goalsRepository.add({
        description: `Autonomous batch goal ${index + 1}`,
        priority: 10 - index,
        provenance: { kind: "manual" },
      }),
    );
    const dispatcher = createDispatcher(tempDir, clock);
    dispatcher.register(createGoalsRetireTool({ goalsRepository }));
    dispatcher.register({
      name: "tool.test.autonomous-followup",
      description: "Apply journal or step work after the goal retirements.",
      allowedOrigins: ["autonomous"],
      writeScope: "write",
      inputSchema: z.object({ ordinal: z.number().int().positive() }).strict(),
      outputSchema: z.object({ applied: z.number().int().positive() }).strict(),
      async invoke(input: { ordinal: number }) {
        return { applied: input.ordinal };
      },
    });
    const retirementCall = (goal: (typeof goals)[number], ordinal: number) => ({
      type: "tool_use" as const,
      id: `toolu_autonomous_${ordinal}`,
      name: "tool.goals.retire",
      input: {
        goal_id: goal.id,
        disposition: "abandoned",
        reason: "The batched wake verified that this goal is complete.",
      },
    });
    const followupCall = (ordinal: number) => ({
      type: "tool_use" as const,
      id: `toolu_autonomous_${ordinal}`,
      name: "tool.test.autonomous-followup",
      input: { ordinal },
    });
    const llm = new FakeLLMClient({
      responses: [
        goals.map(retirementCall),
        [followupCall(6)],
        [followupCall(7)],
        [followupCall(8)],
        [followupCall(9)],
        [followupCall(10)],
        "finished ten goal-scoped actions",
      ],
    });

    try {
      const result = await executeToolLoop({
        llmClient: llm,
        dispatcher,
        sessionId: DEFAULT_SESSION_ID,
        model: "fake",
        systemPrompt: "Act on every presented goal before finishing.",
        initialMessages: baseMessages(),
        tools: dispatcher.listTools("autonomous"),
        origin: "autonomous",
        budget: "test",
      });

      expect(result).toMatchObject({
        text: "finished ten goal-scoped actions",
        iterations: 6,
        stopReason: "text",
      });
      expect(result.toolCallsMade).toHaveLength(10);
      expect(result.toolCallsMade.every((call) => call.ok)).toBe(true);
      expect(result.toolCallsMade.slice(0, 5).map((call) => call.name)).toEqual(
        Array(5).fill("tool.goals.retire"),
      );
      expect(goals.map((goal) => goalsRepository.get(goal.id)?.status)).toEqual(
        Array(5).fill("abandoned"),
      );
    } finally {
      db.close();
    }
  });

  it.each([
    { origin: "deliberator", limit: 5 },
    { origin: "autonomous", limit: 8 },
  ] as const)("reports each of the $limit tool rounds for $origin", async ({ origin, limit }) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const clock = new ManualClock(2_000);
    const dispatcher = createDispatcher(tempDir, clock);
    const tool: ToolDefinition = {
      name: "tool.test.round-boundary",
      description: "Record a tool round.",
      allowedOrigins: [origin],
      writeScope: "write",
      inputSchema: z.object({ round: z.number().int().positive() }).strict(),
      outputSchema: z.object({ round: z.number().int().positive() }).strict(),
      async invoke(input: { round: number }) {
        return input;
      },
    };
    dispatcher.register(tool);
    const terminalTool = { ...tool, name: "emit" };
    const emission: LLMToolUseBlock = {
      type: "tool_use",
      id: "toolu_emit",
      name: terminalTool.name,
      input: {},
    };
    const llm = new FakeLLMClient({
      responses: [
        ...Array.from({ length: limit }, (_, index) => [
          { type: "thinking" as const, thinking: "", signature: `sig_round_${index + 1}` },
          {
            type: "tool_use" as const,
            id: `toolu_round_${index + 1}`,
            name: tool.name,
            input: { round: index + 1 },
          },
        ]),
        [emission],
      ],
    });
    const initialMessages = baseMessages();
    const preparedMessages: LLMConverseOptions["messages"][] = [];

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      initialMessages,
      tools: [tool, terminalTool],
      terminalToolNames: [terminalTool.name],
      origin,
      budget: "test",
      clock,
      onRequestPrepared: (request) => preparedMessages.push([...request.messages]),
    });

    expect(result).toMatchObject({
      iterations: limit,
      stopReason: "terminal_tool",
      terminalToolCalls: [emission],
    });
    expect(result.toolCallsMade).toHaveLength(limit);
    expect(llm.converseRequests).toHaveLength(limit + 1);
    for (const [index, messages] of preparedMessages.slice(1).entries()) {
      const round = index + 1;
      const left = limit - round;
      const notice =
        left === 0
          ? TERMINAL_ONLY_NOTICE
          : `Tool round ${round} of ${limit} is complete, leaving up to ${left} more ${left === 1 ? "round" : "rounds"}.`;
      expect(messages.at(-1)?.content).toEqual([
        {
          type: "tool_result",
          tool_use_id: `toolu_round_${round}`,
          content: JSON.stringify({ round }),
        },
        { type: "text", text: notice },
      ]);
      expect(messages.slice(0, -2)).toEqual(preparedMessages[index]);
    }
    expect(preparedMessages[limit]?.slice(initialMessages.length)).toEqual(result.toolExchanges);
  });

  it.each(["deliberator", "autonomous"] as const)("caps %s rounds at five", async (origin) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const clock = new ManualClock(3_000);
    const dispatcher = createDispatcher(tempDir, clock);
    const invoked: number[] = [];
    const tool: ToolDefinition = {
      name: "tool.test.five-call-boundary",
      description: "Read one record by its ordinal.",
      allowedOrigins: [origin],
      writeScope: "read",
      inputSchema: z.object({ ordinal: z.number().int().positive() }).strict(),
      outputSchema: z.object({ ordinal: z.number().int().positive() }).strict(),
      async invoke(input: { ordinal: number }) {
        invoked.push(input.ordinal);
        return input;
      },
    };
    dispatcher.register(tool);
    const limit = 5;
    const batch = Array.from({ length: limit + 1 }, (_, index) => ({
      type: "tool_use" as const,
      id: `toolu_call_${index + 1}`,
      name: tool.name,
      input: { ordinal: index + 1 },
    }));
    const llm = new FakeLLMClient({
      responses: [batch, "continued after the capped round"],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      initialMessages: baseMessages(),
      tools: [tool],
      origin,
      budget: "test",
      clock,
    });

    const droppedId = batch[limit]!.id;
    expect(invoked).toEqual(batch.slice(0, limit).map((call) => call.input.ordinal));
    expect(result.toolCallsMade).toHaveLength(batch.length);
    expect(result.toolCallsMade.slice(0, limit).every((call) => call.ok)).toBe(true);
    expect(result.toolCallsMade[limit]).toMatchObject({
      callId: droppedId,
      ok: false,
    });
    expect(llm.converseRequests[1]?.messages.at(-1)?.content).toContainEqual({
      type: "tool_result",
      tool_use_id: droppedId,
      content: `Skipped because this turn allows at most ${limit} tool calls per iteration.`,
      is_error: true,
    });
  });

  it("honors explicit autonomous iteration and per-round call overrides", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const clock = new ManualClock(4_000);
    const dispatcher = createDispatcher(tempDir, clock);
    const invoked: number[] = [];
    const tool: ToolDefinition = {
      name: "tool.test.autonomous-override",
      description: "Record one overridden autonomous action.",
      allowedOrigins: ["autonomous"],
      writeScope: "write",
      inputSchema: z.object({ ordinal: z.number().int().positive() }).strict(),
      outputSchema: z.object({ ordinal: z.number().int().positive() }).strict(),
      async invoke(input: { ordinal: number }) {
        invoked.push(input.ordinal);
        return input;
      },
    };
    dispatcher.register(tool);
    const llm = new FakeLLMClient({
      responses: [
        [
          { type: "tool_use", id: "toolu_override_1", name: tool.name, input: { ordinal: 1 } },
          { type: "tool_use", id: "toolu_override_2", name: tool.name, input: { ordinal: 2 } },
        ],
        "finalized under explicit overrides",
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      initialMessages: baseMessages(),
      tools: [tool],
      origin: "autonomous",
      budget: "test",
      maxIterations: 1,
      maxToolCallsPerIteration: 1,
      clock,
    });

    expect(invoked).toEqual([1]);
    expect(result).toMatchObject({ iterations: 1, stopReason: "max_iterations" });
    expect(result.toolCallsMade).toHaveLength(2);
    expect(result.toolCallsMade[1]?.ok).toBe(false);
    expect(llm.converseRequests[1]?.tools).toEqual(llm.converseRequests[0]?.tools);
    expect(llm.converseRequests[1]?.tool_choice).toEqual({ type: "none" });
  });

  it.each(["between requests", "on request timeout"])(
    "finalizes with a terminal call when the autonomous tool deadline expires %s",
    async (expiry) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const clock = new ManualClock(5_000);
      const dispatcher = createDispatcher(tempDir, clock);
      const tool: ToolDefinition = {
        name: "tool.test.autonomous-wall-clock",
        description: "Record one near-deadline autonomous action.",
        allowedOrigins: ["autonomous"],
        writeScope: "write",
        inputSchema: z.object({ round: z.number().int().positive() }).strict(),
        outputSchema: z.object({ round: z.number().int().positive() }).strict(),
        async invoke(input: { round: number }) {
          return input;
        },
      };
      dispatcher.register(tool);
      const terminalTool = { ...tool, name: "emit", invoke: vi.fn(tool.invoke) };
      const emission = {
        type: "tool_use" as const,
        id: "toolu_emit",
        name: terminalTool.name,
        input: {},
      };
      const toolCall = (round: number) => [
        { type: "thinking" as const, thinking: "", signature: `sig_deadline_${round}` },
        {
          type: "tool_use" as const,
          id: `toolu_deadline_${round}`,
          name: tool.name,
          input: { round },
        },
      ];
      const llm = new FakeLLMClient({
        responses: [
          () => {
            clock.advance(AUTONOMOUS_TOOL_LOOP_TOOL_ROUND_BUDGET_MS - 1);
            return toolCall(1);
          },
          () => {
            clock.advance(1);
            if (expiry === "on request timeout") {
              throw new LLMError("Tool round expired", { code: "LLM_CALL_TIMED_OUT" });
            }
            return toolCall(2);
          },
          [emission],
        ],
      });
      const preparedMessages: LLMConverseOptions["messages"][] = [];

      const result = await executeToolLoop({
        llmClient: llm,
        dispatcher,
        sessionId: DEFAULT_SESSION_ID,
        model: "fake",
        initialMessages: baseMessages(),
        tools: [tool, terminalTool],
        terminalToolNames: [terminalTool.name],
        origin: "autonomous",
        budget: "test",
        clock,
        onRequestPrepared: (request) => preparedMessages.push([...request.messages]),
      });

      const completedRounds = expiry === "on request timeout" ? 1 : 2;
      expect(result).toMatchObject({
        iterations: completedRounds,
        stopReason: "terminal_tool",
        terminalToolCalls: [emission],
      });
      expect(terminalTool.invoke).not.toHaveBeenCalled();
      expect(result.toolCallsMade).toHaveLength(completedRounds);
      expect(llm.converseRequests.map((request) => request.timeoutMs)).toEqual([
        12 * 60_000,
        1,
        12 * 60_000,
      ]);
      expect(llm.converseRequests[0]?.tools).toBeDefined();
      expect(llm.converseRequests[1]?.tools).toBeDefined();
      expect(llm.converseRequests[2]?.tools).toEqual(llm.converseRequests[0]?.tools);
      expect(llm.converseRequests[2]?.tool_choice).toBeUndefined();
      const roundCounters = [
        { type: "text", text: "Tool round 1 of 8 is complete, leaving up to 7 more rounds." },
        { type: "text", text: "Tool round 2 of 8 is complete, leaving up to 6 more rounds." },
      ];
      expect(preparedMessages[1]?.at(-1)?.content.at(-1)).toEqual(roundCounters[0]);
      expect(preparedMessages[2]).toEqual([
        ...(preparedMessages[completedRounds - 1] ?? []),
        { role: "assistant", content: toolCall(completedRounds) },
        {
          role: "user",
          content: [
            {
              type: "tool_result",
              tool_use_id: `toolu_deadline_${completedRounds}`,
              content: JSON.stringify({ round: completedRounds }),
            },
            roundCounters[completedRounds - 1],
            { type: "text", text: TERMINAL_ONLY_NOTICE },
          ],
        },
      ]);
    },
  );

  it("returns completed work instead of throwing when the final wall-clock allowance expires", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const clock = new ManualClock(6_000);
    const dispatcher = createDispatcher(tempDir, clock);
    const tool: ToolDefinition = {
      name: "tool.test.autonomous-hard-deadline",
      description: "Record work completed before the hard deadline.",
      allowedOrigins: ["autonomous"],
      writeScope: "write",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({ applied: z.literal(true) }).strict(),
      async invoke() {
        return { applied: true } as const;
      },
    };
    dispatcher.register(tool);
    const llm = new FakeLLMClient({
      responses: [
        () => {
          clock.advance(AUTONOMOUS_TOOL_LOOP_TOOL_ROUND_BUDGET_MS);
          return [
            { type: "tool_use" as const, id: "toolu_before_deadline", name: tool.name, input: {} },
          ];
        },
        () => {
          clock.advance(
            AUTONOMOUS_TOOL_LOOP_WALL_CLOCK_BUDGET_MS - AUTONOMOUS_TOOL_LOOP_TOOL_ROUND_BUDGET_MS,
          );
          throw new LLMError("Final wall-clock allowance expired", {
            code: "LLM_CALL_TIMED_OUT",
          });
        },
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      initialMessages: baseMessages(),
      tools: [tool],
      origin: "autonomous",
      budget: "test",
      clock,
    });

    expect(result).toMatchObject({
      iterations: 1,
      stopReason: "max_iterations",
    });
    expect(result.toolCallsMade).toHaveLength(1);
    expect(result.toolCallsMade[0]?.ok).toBe(true);
    expect(llm.converseRequests[1]?.tools).toEqual(llm.converseRequests[0]?.tools);
    expect(llm.converseRequests[1]?.tool_choice).toEqual({ type: "none" });
  });

  it("observes every nonterminal result across iterations without treating the terminal call as replayable", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const strictTool: ToolDefinition = {
      name: "tool.test.observed",
      description: "Observed test tool.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({ value: z.string().min(1) }).strict(),
      outputSchema: z.object({ echoed: z.string() }).strict(),
      async invoke(input: { value: string }) {
        return { echoed: input.value };
      },
    };
    const terminalTool: ToolDefinition = {
      name: "EmitAnswer",
      description: "Terminal test tool.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({ text: z.string() }).strict(),
      outputSchema: z.object({}).strict(),
      async invoke() {
        throw new Error("terminal tools are not dispatched");
      },
    };
    dispatcher.register(strictTool);
    const collector = new FinalizerToolTranscriptCollector();
    const llm = new FakeLLMClient({
      responses: [
        [
          {
            type: "tool_use",
            id: "toolu_success",
            name: strictTool.name,
            input: { value: "🌌" },
          },
          {
            type: "tool_use",
            id: "toolu_validation",
            name: strictTool.name,
            input: { value: "" },
          },
          {
            type: "tool_use",
            id: "toolu_cap",
            name: strictTool.name,
            input: { value: "capped" },
          },
        ],
        [
          {
            type: "tool_use",
            id: "toolu_unavailable",
            name: "tool.test.not_advertised",
            input: { value: "unavailable" },
          },
        ],
        [
          {
            type: "tool_use",
            id: "toolu_terminal",
            name: terminalTool.name,
            input: { text: "done" },
          },
        ],
      ],
    });

    const result = await executeToolLoop({
      llmClient: llm,
      dispatcher,
      sessionId: DEFAULT_SESSION_ID,
      model: "fake",
      initialMessages: baseMessages(),
      tools: [strictTool, terminalTool],
      terminalToolNames: [terminalTool.name],
      origin: "deliberator",
      budget: "test",
      maxToolCallsPerIteration: 2,
      toolResultObserver: collector,
    });
    const transcript = collector.finish({
      requestBinding: null,
      expectedEventCount: result.toolCallsMade.length,
      sourceCompleted: true,
    }).transcript;

    expect(result.stopReason).toBe("terminal_tool");
    expect(result.terminalToolCalls.map((call) => call.id)).toEqual(["toolu_terminal"]);
    expect(transcript.complete).toBe(true);
    expect(transcript.events.map((event) => event.disposition)).toEqual([
      "dispatched",
      "dispatched",
      "skipped_iteration_cap",
      "skipped_unavailable",
    ]);
    expect(
      transcript.events.map((event) => [event.ordinal, event.iteration, event.batch_position]),
    ).toEqual([
      [1, 1, 1],
      [2, 1, 2],
      [3, 1, 3],
      [4, 2, 1],
    ]);
    expect(transcript.events[0]).toMatchObject({
      call_id: "toolu_success",
      raw_arguments: { value: "🌌" },
      result: { ok: true, output: { echoed: "🌌" } },
    });
    expect(transcript.events[1]?.result).toMatchObject({ ok: false, error: expect.any(String) });
    expect(transcript.events[2]?.result).toEqual({
      ok: false,
      error: "Skipped because this turn allows at most 2 tool calls per iteration.",
    });
    expect(transcript.events[3]?.result).toEqual({
      ok: false,
      error: "tool tool.test.not_advertised not available in this context",
    });
  });

  it("swallows observer failures and marks the observer incomplete", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const dispatcher = createDispatcher(tempDir);
    const tool: ToolDefinition = {
      name: "tool.test.observer_failure",
      description: "Observer failure test tool.",
      allowedOrigins: ["deliberator"],
      writeScope: "read",
      inputSchema: z.object({}).strict(),
      outputSchema: z.object({ ok: z.literal(true) }).strict(),
      async invoke() {
        return { ok: true } as const;
      },
    };
    dispatcher.register(tool);
    const observer = {
      observe() {
        throw new Error("capture observer failed");
      },
      markIncomplete: vi.fn(() => {
        throw new Error("capture failure marker also failed");
      }),
    };
    const llm = new FakeLLMClient({
      responses: [
        [{ type: "tool_use", id: "toolu_observer", name: tool.name, input: {} }],
        "live loop continued",
      ],
    });

    await expect(
      executeToolLoop({
        llmClient: llm,
        dispatcher,
        sessionId: DEFAULT_SESSION_ID,
        model: "fake",
        initialMessages: baseMessages(),
        tools: [tool],
        origin: "deliberator",
        budget: "test",
        toolResultObserver: observer,
      }),
    ).resolves.toMatchObject({ text: "live loop continued" });
    expect(observer.markIncomplete).toHaveBeenCalledOnce();
  });

  it("allows deliberator-origin write tools and records deliberator open questions", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);
    const dispatcher = createDispatcher(tempDir);

    try {
      dispatcher.register(
        createOpenQuestionsCreateTool({
          createOpenQuestion: (input) => borg.self.openQuestions.add(input),
        }),
      );
      const llm = new FakeLLMClient({
        responses: [
          [
            {
              type: "tool_use",
              id: "toolu_1",
              name: "tool.openQuestions.create",
              input: {
                question: "What should I verify before I answer?",
              },
            },
          ],
          "Logged it.",
        ],
      });

      const result = await executeToolLoop({
        llmClient: llm,
        dispatcher,
        sessionId: DEFAULT_SESSION_ID,
        model: "fake",
        systemPrompt: "be concise",
        initialMessages: baseMessages(),
        tools: dispatcher.listTools("deliberator"),
        origin: "deliberator",
        budget: "test",
      });

      expect(result.text).toBe("Logged it.");
      const openQuestions = borg.self.openQuestions.list({ limit: 10 });
      expect(
        openQuestions.find(
          (question) => question.question === "What should I verify before I answer?",
        ),
      ).toMatchObject({
        source: "deliberator",
      });
    } finally {
      await borg.close();
    }
  });
});
