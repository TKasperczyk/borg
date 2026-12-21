import type {
  Message,
  MessageCreateParams,
} from "@anthropic-ai/sdk/resources/messages/messages.js";
import { describe, expect, it } from "vitest";

import { AssessorAgent } from "./assessor-agent.js";
import type { Scenario } from "./types.js";

function message(content: unknown, inputTokens = 10, outputTokens = 5): Message {
  return {
    id: "msg_test",
    type: "message",
    role: "assistant",
    model: "test",
    content: content as Message["content"],
    stop_reason: "tool_use",
    stop_sequence: null,
    usage: {
      input_tokens: inputTokens,
      output_tokens: outputTokens,
    },
  } as Message;
}

describe("AssessorAgent", () => {
  it("drives chat, reads trace, and returns submit_verdict with a Sonnet 5.6 override", async () => {
    const model = "claude-sonnet-5-6";
    const thinking = { type: "thinking", thinking: "", signature: "sig-assessor" };
    const responses: Message[] = [
      message([
        thinking,
        {
          type: "tool_use",
          id: "toolu_chat",
          name: "chat_with_borg",
          input: {
            message: "Remember Otto.",
          },
        },
      ]),
      message([
        {
          type: "tool_use",
          id: "toolu_trace",
          name: "read_trace",
          input: {
            turnId: "turn-1",
            phase: "tools",
          },
        },
      ]),
      message([
        {
          type: "tool_use",
          id: "toolu_verdict",
          name: "submit_verdict",
          input: {
            status: "pass",
            reasoning: "Borg recalled Otto.",
            evidence: ["turn-1 mentioned Otto"],
          },
        },
      ]),
    ];
    const calls: MessageCreateParams[] = [];
    const client = {
      messages: {
        stream: (params: MessageCreateParams) => {
          calls.push(structuredClone(params));
          const next = responses.shift();

          if (next === undefined) {
            throw new Error("No scripted assessor response");
          }

          return {
            finalMessage: async () => next,
          };
        },
      },
    };
    const scenario: Scenario = {
      name: "scripted",
      description: "scripted scenario",
      maxTurns: 3,
      systemPrompt: "Drive a scripted check.",
    };
    const agent = new AssessorAgent({
      scenario,
      client,
      model,
      tools: {
        chatWithBorg: async () => ({
          response: "Otto is the dog.",
          emitted: true,
          emission: {
            kind: "message",
            content: "Otto is the dog.",
            agentMessageId: "strm_aaaaaaaaaaaaaaaa" as never,
          },
          turnId: "turn-1",
          usage: {
            input_tokens: 1,
            output_tokens: 1,
          },
          toolCalls: [],
        }),
        readTrace: () => "tools: tool.episodic.search",
      },
    });

    const result = await agent.run();

    expect(result.verdict.status).toBe("pass");
    expect(result.turns).toHaveLength(1);
    expect(result.turns[0]?.traceSummary).toBeUndefined();
    expect(result.usage.llmCalls).toBe(3);
    expect(calls).toHaveLength(3);
    for (const call of calls) {
      expect(call).toMatchObject({ model, output_config: { effort: "high" } });
      expect(call).not.toHaveProperty("temperature");
      expect(call.system).toEqual(calls[0]?.system);
      expect(call.tools).toEqual(calls[0]?.tools);
    }
    expect(calls[1]?.messages.slice(0, calls[0]?.messages.length)).toEqual(calls[0]?.messages);
    expect(calls[2]?.messages.slice(0, calls[1]?.messages.length)).toEqual(calls[1]?.messages);
    expect(calls[1]?.messages[1]?.content).toContainEqual(thinking);
    expect(JSON.stringify(calls[0])).toContain("untrusted evidence");
    expect(JSON.stringify(calls[1])).toContain("<borg_response");
    expect(JSON.stringify(calls[1])).toContain("Otto is the dog.");
    expect(JSON.stringify(calls[2])).toContain("<trace_summary");
    expect(JSON.stringify(calls[2])).toContain("tools: tool.episodic.search");
  });
});
