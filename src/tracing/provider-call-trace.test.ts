import { describe, expect, it } from "vitest";

import type { EmbeddingClient } from "../embeddings/index.js";
import {
  LLMRefusalError,
  LLMStructuredOutputParseError,
  type LLMClient,
  type LLMCompleteOptions,
  type LLMCompleteResult,
  type LLMConverseResult,
} from "../llm/index.js";
import { attachLlmErrorAttempts } from "../llm/usage.js";
import { EmbeddingError, LLMError } from "../util/errors.js";
import type { SessionId } from "../util/ids.js";
import {
  runInProviderCallScope,
  traceEmbeddingCallFailures,
  traceModelCallFailures,
} from "./provider-call-trace.js";
import { CallbackTracer, type CallbackTraceEntry, type TurnTracer } from "./tracer.js";

const PROMPT_TEXT = "A made-up question about a made-up garden.";
const RESPONSE_TEXT = "A made-up answer about the same garden.";
const REQUEST: LLMCompleteOptions = {
  model: "model-under-test",
  budget: "made-up-call-site",
  messages: [{ role: "user", content: PROMPT_TEXT }],
};
const RESULT: LLMCompleteResult = {
  text: RESPONSE_TEXT,
  input_tokens: 3,
  output_tokens: 4,
  stop_reason: "end_turn",
  tool_calls: [],
};
const CONVERSE_RESULT: LLMConverseResult = {
  messageBlocks: [{ type: "text", text: RESPONSE_TEXT }],
  input_tokens: 3,
  output_tokens: 4,
  stop_reason: "end_turn",
};
const EMBEDDING_PROFILE = { model: "embedding-under-test", dimensions: 4 };

function recordingTracer() {
  const entries: CallbackTraceEntry[] = [];
  // Payload tracing off: the record has to survive the redacting sink whole.
  const tracer = new CallbackTracer({
    includePayloads: false,
    sink: (entry) => entries.push(entry),
  });
  return { entries, tracer };
}

function modelClient(overrides: Partial<LLMClient> = {}): LLMClient {
  return {
    complete: async () => RESULT,
    converse: async () => CONVERSE_RESULT,
    ...overrides,
  };
}

function embeddingClient(overrides: Partial<EmbeddingClient> = {}): EmbeddingClient {
  return {
    profile: EMBEDDING_PROFILE,
    embed: async () => new Float32Array(4),
    embedBatch: async (texts) => texts.map(() => new Float32Array(4)),
    ...overrides,
  };
}

function rejecting(error: unknown) {
  return async (): Promise<never> => {
    throw error;
  };
}

describe("provider call failure records", () => {
  it("records a model call that throws once, with its fields, and rethrows the same error", async () => {
    const { entries, tracer } = recordingTracer();
    const error = new LLMError("Failed to complete request: made-up gateway outage", {
      cause: Object.assign(new Error("made-up upstream"), { status: 502 }),
    });
    attachLlmErrorAttempts(error, 2);
    const client = traceModelCallFailures(modelClient({ complete: rejecting(error) }), tracer);

    await expect(client.complete(REQUEST)).rejects.toBe(error);

    expect(entries).toEqual([
      {
        ts: expect.any(Number),
        wallMs: expect.any(Number),
        turnId: "no_turn",
        event: "provider_call.failed",
        client: "model",
        method: "complete",
        budget: "made-up-call-site",
        model: "model-under-test",
        outcome: "threw",
        errorName: "LLMError",
        errorCode: "BORG_LLM_ERROR",
        errorMessage: "Failed to complete request: made-up gateway outage",
        status: 502,
        attempts: 2,
        durationMs: expect.any(Number),
        aborted: false,
      },
    ]);
    expect(JSON.stringify(entries)).not.toContain(PROMPT_TEXT);
  });

  it.each(["end_turn", "max_tokens"])(
    "leaves no record for a call that returns with stop reason %s, and returns the client's own promise",
    async (stopReason) => {
      const { entries, tracer } = recordingTracer();
      const pending = Promise.resolve({ ...RESULT, stop_reason: stopReason });
      const client = traceModelCallFailures(modelClient({ complete: () => pending }), tracer);

      expect(client.complete(REQUEST)).toBe(pending);
      await pending;
      await Promise.resolve();

      expect(entries).toEqual([]);
    },
  );

  it("records a result returned with a refusal stop reason, with its category and no explanation", async () => {
    const { entries, tracer } = recordingTracer();
    const refused = {
      ...RESULT,
      text: "",
      stop_reason: "refusal",
      stop_reason_classification: { kind: "refusal" as const, raw: "refusal" },
      stop_details: {
        type: "refusal",
        category: "made_up_policy",
        explanation: "A made-up explanation.",
      },
    };
    const client = traceModelCallFailures(modelClient({ complete: async () => refused }), tracer);

    await expect(client.complete(REQUEST)).resolves.toBe(refused);

    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({
      event: "provider_call.failed",
      client: "model",
      method: "complete",
      budget: "made-up-call-site",
      outcome: "returned_refusal",
      stopReason: "refusal",
      stopDetailsCategory: "made_up_policy",
    });
    expect(entries[0]).not.toHaveProperty("errorName");
    expect(JSON.stringify(entries)).not.toContain("A made-up explanation.");
  });

  it("records a thrown refusal with its category", async () => {
    const { entries, tracer } = recordingTracer();
    const refusal = new LLMRefusalError({
      category: "made_up_policy",
      explanation: "A made-up explanation.",
    });
    const client = traceModelCallFailures(modelClient({ converse: rejecting(refusal) }), tracer);

    await expect(
      client.converse({
        ...REQUEST,
        messages: [{ role: "user", content: [{ type: "text", text: PROMPT_TEXT }] }],
      }),
    ).rejects.toBe(refusal);

    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({
      method: "converse",
      outcome: "threw",
      errorName: "LLMRefusalError",
      errorCode: "LLM_REFUSAL_EXHAUSTED",
      stopReason: "refusal",
      stopDetailsCategory: "made_up_policy",
    });
    expect(JSON.stringify(entries)).not.toContain("A made-up explanation.");
  });

  it("records a streamed call that throws under the turn that made it, with the caller's abort", async () => {
    const { entries, tracer } = recordingTracer();
    const controller = new AbortController();
    const aborted = new Error("made-up abort");
    const client = traceModelCallFailures(
      modelClient({
        streamComplete: async () => {
          controller.abort();
          throw aborted;
        },
      }),
      tracer,
    );

    await runInProviderCallScope(
      { turnId: "turn-made-up", sessionId: "sess_madeup" as SessionId },
      async () => {
        await expect(
          client.streamComplete!({ ...REQUEST, signal: controller.signal }),
        ).rejects.toBe(aborted);
      },
    );

    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({
      turnId: "turn-made-up",
      session_id: "sess_madeup",
      method: "streamComplete",
      errorName: "Error",
      errorMessage: "made-up abort",
      aborted: true,
    });
  });

  it.each([
    [
      "an unparseable structured output",
      (parseError: SyntaxError) => new LLMStructuredOutputParseError(RESPONSE_TEXT, parseError),
      "LLMStructuredOutputParseError",
      "LLM_STRUCTURED_OUTPUT_PARSE_FAILED",
    ],
    [
      "a request failure wrapping a stream parse error",
      (parseError: SyntaxError) =>
        new LLMError(`Failed to complete request: ${parseError.message}`, { cause: parseError }),
      "LLMError",
      "BORG_LLM_ERROR",
    ],
  ] as const)(
    "leaves out the message of %s, which quotes part of the response",
    async (_case, build, errorName, errorCode) => {
      const { entries, tracer } = recordingTracer();
      const excerpt = RESPONSE_TEXT.slice(0, 10);
      const error = build(
        new SyntaxError(`Unexpected token 'A', "${excerpt}"... is not valid JSON`),
      );
      const client = traceModelCallFailures(modelClient({ complete: rejecting(error) }), tracer);

      await expect(client.complete(REQUEST)).rejects.toBe(error);

      expect(entries).toHaveLength(1);
      expect(entries[0]).toMatchObject({ errorName, errorCode });
      expect(entries[0]).not.toHaveProperty("errorMessage");
      expect(JSON.stringify(entries)).not.toContain(excerpt);
    },
  );

  it.each(["embed", "embedBatch"] as const)(
    "records an embedding %s call that throws once and rethrows the same error",
    async (method) => {
      const { entries, tracer } = recordingTracer();
      const error = new EmbeddingError("Failed to generate embeddings (made-up cause)");
      const client = traceEmbeddingCallFailures(
        embeddingClient({ [method]: rejecting(error) }),
        tracer,
      );

      const call =
        method === "embed" ? client.embed(PROMPT_TEXT) : client.embedBatch([PROMPT_TEXT]);
      await expect(call).rejects.toBe(error);

      expect(entries).toEqual([
        {
          ts: expect.any(Number),
          wallMs: expect.any(Number),
          turnId: "no_turn",
          event: "provider_call.failed",
          client: "embedding",
          method,
          model: "embedding-under-test",
          outcome: "threw",
          errorName: "EmbeddingError",
          errorCode: "BORG_EMBEDDING_ERROR",
          errorMessage: "Failed to generate embeddings (made-up cause)",
          durationMs: expect.any(Number),
          aborted: false,
        },
      ]);
    },
  );

  it("exposes exactly the optional members the wrapped client has", () => {
    const { tracer } = recordingTracer();
    const plain = traceModelCallFailures(modelClient(), tracer);
    const streaming = traceModelCallFailures(
      modelClient({
        streamComplete: async () => RESULT,
        streamConverse: async () => CONVERSE_RESULT,
      }),
      tracer,
    );
    expect(Object.keys(plain).sort()).toEqual(["complete", "converse"]);
    expect(Object.keys(streaming).sort()).toEqual([
      "complete",
      "converse",
      "streamComplete",
      "streamConverse",
    ]);

    const bare = traceEmbeddingCallFailures(embeddingClient(), tracer);
    expect(bare.stats).toBeUndefined();
    expect(bare.requestState).toBeUndefined();
    expect(bare.profile).toBe(EMBEDDING_PROFILE);
    expect(bare.maxInputBytes).toBeUndefined();
    const state = { retryAt: null, inFlight: 0, oldestRequestStartedAt: null };
    const full = traceEmbeddingCallFailures(
      embeddingClient({
        maxInputBytes: 64,
        stats: () => ({ input_truncations: 1 }),
        requestState: () => state,
      }),
      tracer,
    );
    expect(full.maxInputBytes).toBe(64);
    expect(full.stats?.()).toEqual({ input_truncations: 1 });
    expect(full.requestState?.()).toBe(state);
  });

  it("returns what the client returned when the tracer throws", async () => {
    const tracer: TurnTracer = {
      enabled: true,
      includePayloads: false,
      emit: () => {
        throw new Error("made-up sink failure");
      },
    };
    const error = new LLMError("made-up failure");
    const refused = { ...RESULT, stop_reason: "refusal" };
    const failing = traceModelCallFailures(modelClient({ complete: rejecting(error) }), tracer);
    const refusing = traceModelCallFailures(modelClient({ complete: async () => refused }), tracer);
    const embedding = traceEmbeddingCallFailures(
      embeddingClient({ embed: rejecting(error) }),
      tracer,
    );

    await expect(failing.complete(REQUEST)).rejects.toBe(error);
    await expect(refusing.complete(REQUEST)).resolves.toBe(refused);
    await expect(embedding.embed(PROMPT_TEXT)).rejects.toBe(error);
  });
});
