// Client factories for Borg's embedding and LLM dependencies.

import type { Config } from "../config/index.js";
import { createCachingEmbeddingClient } from "../embeddings/cache.js";
import { OpenAICompatibleEmbeddingClient, type EmbeddingClient } from "../embeddings/index.js";
import { AnthropicLLMClient, type LLMClient } from "../llm/index.js";
import type { Clock } from "../util/clock.js";
import type { AttachmentService } from "../attachments/index.js";
import { observeTurnLlmClient } from "../cognition/turn-execution-metrics.js";
import { traceModelCallFailures } from "../tracing/provider-call-trace.js";
import { NOOP_TRACER, type TurnTracer } from "../tracing/tracer.js";

export function createEmbeddingClient(config: Config): EmbeddingClient {
  const inner = new OpenAICompatibleEmbeddingClient({
    baseUrl: config.embedding.baseUrl,
    apiKey: config.embedding.apiKey,
    model: config.embedding.model,
    dims: config.embedding.dims,
    maxBatchSize: config.embedding.maxBatchSize,
    maxBatchBytes: config.embedding.maxBatchBytes,
    provider: config.embedding.provider,
    maxInputBytes: config.embedding.maxInputBytes,
    requestTimeoutMs: config.embedding.requestTimeoutMs,
    attemptTimeoutMs: config.embedding.attemptTimeoutMs,
    rateLimitMaxRetries: config.embedding.rateLimitMaxRetries,
    rateLimitBaseDelayMs: config.embedding.rateLimitBaseDelayMs,
  });

  return createCachingEmbeddingClient(inner, {
    model: config.embedding.model,
    dims: config.embedding.dims,
  });
}

export function createLlmFactory(
  config: Config,
  llmClient: LLMClient | undefined,
  env: NodeJS.ProcessEnv | undefined,
  clock: Clock,
  attachmentService?: AttachmentService,
  tracer: TurnTracer = NOOP_TRACER,
): () => LLMClient {
  if (llmClient !== undefined) {
    const observed = observeTurnLlmClient(traceModelCallFailures(llmClient, tracer));
    return () => observed;
  }

  let cached: LLMClient | undefined;
  let traced: LLMClient | undefined;

  return () => {
    cached ??= new AnthropicLLMClient({
      authMode: config.anthropic.auth,
      apiKey: config.anthropic.apiKey,
      env,
      clock,
      oauthSseInactivityTimeoutMs: config.anthropic.oauthSseInactivityTimeoutMs,
      oauthSseFirstMessageEventTimeoutMs: config.anthropic.oauthSseFirstMessageEventTimeoutMs,
      oauthSseMessageEventGapTimeoutMs: config.anthropic.oauthSseMessageEventGapTimeoutMs,
      oauthFetchHeadersTimeoutMs: config.anthropic.oauthFetchHeadersTimeoutMs,
      oauthUnaryBodyTimeoutMs: config.anthropic.oauthUnaryBodyTimeoutMs,
      unaryCallTimeoutMs: config.anthropic.unaryCallTimeoutMs,
      streamingCallTimeoutMs: config.anthropic.streamingCallTimeoutMs,
      transportStallMaxRetries: config.anthropic.transportStallMaxRetries,
      transportGatewayRetryDelayMs: config.anthropic.transportGatewayRetryDelayMs,
      ...(attachmentService === undefined
        ? {}
        : {
            attachmentResolver: (attachmentId) => attachmentService.fetchImageForLlm(attachmentId),
          }),
    });
    traced ??= observeTurnLlmClient(traceModelCallFailures(cached, tracer));
    return traced;
  };
}

export function createLazyLlmClient(factory: () => LLMClient): LLMClient {
  return {
    complete(options) {
      return factory().complete(options);
    },
    converse(options) {
      return factory().converse(options);
    },
  };
}
