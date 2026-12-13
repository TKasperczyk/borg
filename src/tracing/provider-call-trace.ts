import { AsyncLocalStorage } from "node:async_hooks";
import { performance } from "node:perf_hooks";

import type { EmbeddingClient } from "../embeddings/index.js";
import type {
  LLMClient,
  LLMCompleteOptions,
  LLMCompleteResult,
  LLMConverseResult,
} from "../llm/index.js";
import {
  classifyLlmStopReason,
  getLlmErrorStopDetails,
  getLlmErrorStopReason,
  readLlmRefusalStopDetails,
  type LLMRefusalStopDetails,
} from "../llm/stop-reason.js";
import { getLlmErrorAttempts } from "../llm/usage.js";
import { errorCode, findHttpErrorInCauseChain, findInErrorCauseChain } from "../util/errors.js";
import type { SessionId } from "../util/ids.js";
import { utf16SafePrefix } from "../util/utf16-boundary.js";
import type { TurnTraceData, TurnTracer } from "./tracer.js";

// One provider_call.failed event per failed call to a wrapped model or embedding client, written by
// wrappers around the clients every call passes through, so the record does not depend on the call
// site tracing itself. A failure is a call that throws after the client's own retries, or a model call
// that returns a result whose stop reason classifies as a refusal. The event carries no prompt, no
// response and no refusal explanation, so it is written whether or not payload tracing is on. Its
// turnId is the turn or maintenance run that started the call, including work that turn or run leaves
// running after it ends; no_turn means the call was started outside any turn or run.

// The id of a call started outside any turn or maintenance run.
const NO_TURN_ID = "no_turn";
// Provider error messages are short; the bound keeps a malformed one from filling a trace line.
const ERROR_MESSAGE_MAX_CHARS = 500;

type ProviderCallScope = {
  turnId: string;
  sessionId?: SessionId;
};

const providerCallScope = new AsyncLocalStorage<ProviderCallScope>();

/**
 * Records provider calls started inside `run`, and in work it leaves running (timers, pending
 * promises), under this turn or maintenance run, also after `run` settles.
 */
export function runInProviderCallScope<T>(scope: ProviderCallScope, run: () => T): T {
  return providerCallScope.run(scope, run);
}

type ProviderCall = {
  tracer: TurnTracer;
  client: "model" | "embedding";
  method: string;
  model: string | undefined;
  budget?: string;
  signal: AbortSignal | null | undefined;
  startedAt: number;
};

type ProviderCallFailureFields = Omit<TurnTraceData, "turnId" | "session_id">;

function emitProviderCallFailure(call: ProviderCall, fields: ProviderCallFailureFields): void {
  if (call.tracer.enabled !== true) return;
  const scope = providerCallScope.getStore();
  call.tracer.emit("provider_call.failed", {
    turnId: scope?.turnId ?? NO_TURN_ID,
    ...(scope?.sessionId === undefined ? {} : { session_id: scope.sessionId }),
    client: call.client,
    method: call.method,
    ...(call.budget === undefined ? {} : { budget: call.budget }),
    ...(call.model === undefined ? {} : { model: call.model }),
    ...fields,
    durationMs: Math.round(performance.now() - call.startedAt),
    aborted: call.signal?.aborted === true,
  });
}

// Key absent: the provider sent no details. Null: details without a named category.
function refusalCategory(details: LLMRefusalStopDetails | undefined): ProviderCallFailureFields {
  return details === undefined ? {} : { stopDetailsCategory: details.category };
}

function isSyntaxError(candidate: unknown): candidate is SyntaxError {
  return candidate instanceof SyntaxError;
}

function recordThrown(call: ProviderCall, error: unknown): void {
  try {
    const stopReason = getLlmErrorStopReason(error);
    const status = findHttpErrorInCauseChain(error)?.status;
    const code = errorCode(error);
    const attempts = getLlmErrorAttempts(error);
    emitProviderCallFailure(call, {
      outcome: "threw",
      errorName: error instanceof Error ? error.name : typeof error,
      ...(code === undefined ? {} : { errorCode: code }),
      // A SyntaxError's message can quote a few characters of what it parsed: here, the response.
      ...(findInErrorCauseChain(error, isSyntaxError) !== undefined
        ? {}
        : {
            errorMessage: utf16SafePrefix(
              error instanceof Error ? error.message : String(error),
              ERROR_MESSAGE_MAX_CHARS,
            ),
          }),
      ...(status === undefined ? {} : { status }),
      ...(stopReason.raw === null ? {} : { stopReason: stopReason.raw }),
      ...refusalCategory(getLlmErrorStopDetails(error)),
      ...(attempts === undefined ? {} : { attempts }),
    });
  } catch {
    // The record must not change what the caller receives.
  }
}

function recordRefusedResult(
  call: ProviderCall,
  result: LLMCompleteResult | LLMConverseResult,
): void {
  try {
    const stopReason =
      result.stop_reason_classification ?? classifyLlmStopReason(result.stop_reason);
    if (stopReason.kind !== "refusal") return;
    emitProviderCallFailure(call, {
      outcome: "returned_refusal",
      stopReason: stopReason.raw,
      ...refusalCategory(readLlmRefusalStopDetails(result)),
    });
  } catch {
    // The record must not change what the caller receives.
  }
}

// Returns the client's own promise and observes it beside the caller: the caller gets the same value
// or error with no added microtask. The observer handles every rejection, so a promise a caller drops
// is not reported as an unhandled rejection.
function observeProviderCall<R>(
  call: ProviderCall,
  run: () => Promise<R>,
  onResult?: (call: ProviderCall, result: R) => void,
): Promise<R> {
  let pending: Promise<R>;
  try {
    pending = run();
  } catch (error) {
    recordThrown(call, error);
    throw error;
  }
  void Promise.resolve(pending).then(
    (result) => onResult?.(call, result),
    (error: unknown) => recordThrown(call, error),
  );
  return pending;
}

export function traceModelCallFailures(client: LLMClient, tracer: TurnTracer): LLMClient {
  const streamComplete = client.streamComplete?.bind(client);
  const streamConverse = client.streamConverse?.bind(client);
  const modelCall = (
    method: keyof LLMClient,
    options: Pick<LLMCompleteOptions, "model" | "budget" | "signal">,
  ): ProviderCall => ({
    tracer,
    client: "model",
    method,
    model: options.model,
    budget: options.budget,
    signal: options.signal,
    startedAt: performance.now(),
  });

  return {
    complete: (options) =>
      observeProviderCall(
        modelCall("complete", options),
        () => client.complete(options),
        recordRefusedResult,
      ),
    converse: (options) =>
      observeProviderCall(
        modelCall("converse", options),
        () => client.converse(options),
        recordRefusedResult,
      ),
    ...(streamComplete === undefined
      ? {}
      : {
          streamComplete: (options) =>
            observeProviderCall(
              modelCall("streamComplete", options),
              () => streamComplete(options),
              recordRefusedResult,
            ),
        }),
    ...(streamConverse === undefined
      ? {}
      : {
          streamConverse: (options) =>
            observeProviderCall(
              modelCall("streamConverse", options),
              () => streamConverse(options),
              recordRefusedResult,
            ),
        }),
  };
}

export function traceEmbeddingCallFailures(
  client: EmbeddingClient,
  tracer: TurnTracer,
): EmbeddingClient {
  const stats = client.stats?.bind(client);
  const requestState = client.requestState?.bind(client);
  const embeddingCall = (
    method: "embed" | "embedBatch",
    signal: AbortSignal | undefined,
  ): ProviderCall => ({
    tracer,
    client: "embedding",
    method,
    model: client.profile?.model,
    signal,
    startedAt: performance.now(),
  });

  return {
    get profile() {
      return client.profile;
    },
    get maxInputBytes() {
      return client.maxInputBytes;
    },
    ...(stats === undefined ? {} : { stats }),
    ...(requestState === undefined ? {} : { requestState }),
    embed: (...args) =>
      observeProviderCall(embeddingCall("embed", args[1]?.signal), () => client.embed(...args)),
    embedBatch: (...args) =>
      observeProviderCall(embeddingCall("embedBatch", args[1]?.signal), () =>
        client.embedBatch(...args),
      ),
  };
}
