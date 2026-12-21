import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Message } from "@anthropic-ai/sdk/resources/messages/messages.js";

import { DEFAULT_CONFIG } from "../../config/index.js";
import { AnthropicLLMClient, type LLMClient } from "../../llm/index.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import {
  ActionRepository,
  actionMigrations,
  type ActionRecord,
} from "../../memory/actions/index.js";
import { makeActionRecord } from "../../test-support/factories/memory.js";
import { sharedStateMigrations } from "../../memory/shared-state/migrations.js";
import { SharedStateRepository } from "../../memory/shared-state/repository.js";
import type { SharedStateEntryKind } from "../../memory/shared-state/types.js";
import {
  createEpisodeFixture,
  createOfflineTestHarness,
  createSemanticNodeFixture,
  TestEmbeddingClient,
} from "../../offline/test-support.js";
import { selfMigrations } from "../../memory/self/migrations.js";
import { GoalsRepository } from "../../memory/self/goals-repository.js";
import {
  resolveSemanticContextForCognition,
  toRetrievedSemantic,
} from "../../retrieval/semantic-retrieval.js";
import {
  composeMigrations,
  openDatabase,
  type SqliteDatabase,
} from "../../storage/sqlite/index.js";
import { FixedClock } from "../../util/clock.js";
import { LLMToolArgumentsError } from "../../util/errors.js";
import type { JsonValue } from "../../util/json-value.js";
import { estimatePromptTokens } from "../../util/token-estimate.js";
import { unknownMemoryDisclosureLabel } from "../../memory/common/disclosure-label.js";
import {
  createActionId,
  createCommitmentId,
  createEntityId,
  createGoalId,
  createOpenQuestionId,
  createRelationalSlotId,
  createStreamEntryId,
  createSharedStateEntryId,
  type EntityId,
  type StreamEntryId,
} from "../../util/ids.js";
import type { EvidenceLedger, EvidenceLedgerEntry } from "../evidence-ledger/index.js";
import { renderSharedStateArtifact, renderEvidenceLedger } from "../evidence-ledger/index.js";
import { summarizeSemanticContext } from "../deliberation/prompt/retrieval.js";
import { buildSharedStateSystemPrompt } from "../prompts/shared-state.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import type { RelationshipClaim } from "../../memory/common/relationship-claims.js";
import {
  advanceSharedStateCompileSkipAnchor,
  buildSharedStateLedgerPromptContext,
} from "../lifecycle/turn-phase-coordinator.js";
import {
  CompositeTracer,
  type TurnTraceData,
  type TurnTraceEventName,
  type TurnTracer,
} from "../../tracing/tracer.js";
import {
  compileSharedStateArtifact,
  DECISION_ARTIFACT_TOOL_NAME,
  SHARED_STATE_SYSTEM_PROMPT,
  SHARED_STATE_TOOL_NAME,
} from "./compiler.js";
import { buildSharedStateArtifactMessages } from "./compiler-prompt.js";
import {
  MAX_PATCH_OUTPUT_TOKENS,
  SHARED_STATE_PROMPT_WARNING_TOKEN_THRESHOLD,
  SHARED_STATE_TOOL_ENTRY_KINDS,
} from "./constants.js";
import type { SemanticRevisionVerdictCache } from "./reconciliation.js";
import { SHARED_STATE_TOOLS } from "./schema.js";
import { sharedStatePatchSchema } from "./types.js";
import type { SharedStatePromptSummary } from "./summary.js";
import * as sharedStateSummary from "./summary.js";

const OPUS_56_MODEL = "claude-opus-5-6";

const UNKNOWN_MODEL_OUTPUT_TOKEN_CAP = 8_192;
const COMPILER_MODEL_CAP_CASES = [
  { model: "unknown-compiler-model", maxOutputTokens: UNKNOWN_MODEL_OUTPUT_TOKEN_CAP },
  { model: OPUS_56_MODEL, maxOutputTokens: MAX_PATCH_OUTPUT_TOKENS },
] as const;

// Production always requests full active locked exposure. Supply deliberately incomplete
// payloads here to keep exercising the independent ba3ccfa3 refusal guard.
function mockIncompleteCompileView(): void {
  const build = sharedStateSummary.buildSharedStateArtifactPromptSummaryWithExposure;
  vi.spyOn(
    sharedStateSummary,
    "buildSharedStateArtifactPromptSummaryWithExposure",
  ).mockImplementation((artifact, options) =>
    build(artifact, { ...options, fullLockedEntries: false }),
  );
}

let defaultStateKeyCounter = 0;

function relationshipClaim(overrides: Partial<RelationshipClaim> = {}): RelationshipClaim {
  return {
    label_family: "kinship",
    subject_entity_id: null,
    object_entity_id: null,
    object_text: "relación familiar",
    requires_grounding: true,
    evidence_relational_slot_ids: [],
    evidence_stream_entry_ids: [],
    ...overrides,
  };
}

function emitSharedStateArtifactPatchResponse(patch: unknown, toolName = SHARED_STATE_TOOL_NAME) {
  return emitRawSharedStateArtifactPatchResponse(withDefaultStateKeys(patch), toolName);
}

function withDefaultStateKeys(input: unknown): unknown {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    return input;
  }

  const patch = input as { operations?: unknown };

  if (!Array.isArray(patch.operations)) {
    return input;
  }

  return {
    ...patch,
    operations: patch.operations.map((operation) => {
      if (operation === null || typeof operation !== "object" || Array.isArray(operation)) {
        return operation;
      }

      const typedOperation = operation as {
        type?: unknown;
        state_key?: unknown;
        replacement?: unknown;
      };

      if (typedOperation.type === "add" || typedOperation.type === "update") {
        return {
          state_key: `decision.fixture_${defaultStateKeyCounter++}`,
          ...(typedOperation.type === "add" ? { new_key_reason: "test fixture new key" } : {}),
          ...typedOperation,
        };
      }

      if (
        typedOperation.type === "supersede" &&
        typedOperation.replacement !== null &&
        typeof typedOperation.replacement === "object" &&
        !Array.isArray(typedOperation.replacement)
      ) {
        return {
          ...typedOperation,
          replacement: {
            state_key: `decision.fixture_${defaultStateKeyCounter++}`,
            ...(typedOperation.replacement as Record<string, unknown>),
          },
        };
      }

      return operation;
    }),
  };
}

function emitRawSharedStateArtifactPatchResponse(
  input: unknown,
  toolName = SHARED_STATE_TOOL_NAME,
) {
  return {
    text: "",
    input_tokens: 12,
    output_tokens: 8,
    stop_reason: "tool_use",
    tool_calls: [
      {
        id: "toolu_decision_patch",
        name: toolName,
        input,
      },
    ],
  };
}

function emitSemanticRevisionResponse(
  input: {
    verdicts: Array<{
      node_id: string;
      verdict: "supersede" | "contradict" | "keep" | "uncertain";
    }>;
  },
  toolName = "EmitSharedStateSemanticRevision",
) {
  return {
    text: "",
    input_tokens: 7,
    output_tokens: 5,
    stop_reason: "tool_use",
    tool_calls: [
      {
        id: "toolu_shared_state_semantic_revision",
        name: toolName,
        input: {
          verdicts: input.verdicts,
        },
      },
    ],
  };
}

function throwingResponse(): never {
  throw new Error("llm down");
}

function createTraceRecorder(): TurnTracer & {
  events: Array<{ event: TurnTraceEventName; data: TurnTraceData }>;
} {
  const events: Array<{ event: TurnTraceEventName; data: TurnTraceData }> = [];

  return {
    enabled: true,
    includePayloads: true,
    events,
    emit: vi.fn((event: TurnTraceEventName, data: TurnTraceData) => {
      events.push({ event, data });
    }),
  };
}

function expectSingleSuccessfulRepair(
  trace: Pick<ReturnType<typeof createTraceRecorder>, "events">,
  repairKind: "schema_or_output_limit" | "patch_rejection" = "patch_rejection",
): void {
  expect(
    trace.events.filter((event) => event.event === "shared_state.compile.completed"),
  ).toHaveLength(1);
  expect(
    trace.events
      .filter(({ event }) => event.startsWith("shared_state.compile.repair_"))
      .map(({ event, data }) => ({ event, repair_kind: data.repair_kind })),
  ).toEqual([
    { event: "shared_state.compile.repair_attempted", repair_kind: repairKind },
    { event: "shared_state.compile.repair_succeeded", repair_kind: repairKind },
  ]);
}

function ledgerEntry(input: {
  streamEntryId: StreamEntryId;
  streamIndex: number;
  text: string;
  taint?: EvidenceLedgerEntry["taint"];
}): EvidenceLedgerEntry {
  return {
    id: `current_session_stream:${input.streamEntryId}`,
    source_type: "current_session_stream",
    session_scope: "current_session",
    actor: "user",
    trust_rank: 95,
    text: input.text,
    taint: input.taint ?? "none",
    stream_index: input.streamIndex,
  };
}

function evidenceLedger(entries: readonly EvidenceLedgerEntry[]): EvidenceLedger {
  return {
    transcriptIncluded: true,
    transcriptCompacted: false,
    originalTranscriptTokenEstimate: 0,
    compactedTranscriptEntryCount: 0,
    rawPreservedUserTranscriptEntryCount: 0,
    estimatedTokens: 0,
    sections: [
      {
        id: "current_session_transcript",
        label: "2. Current-Session Transcript",
        entries: [...entries],
      },
    ],
  };
}

function canonicalizationCandidate<T extends { id: string; text: string }>(
  candidate: T,
): T & ReturnType<typeof memoryDisclosurePayloadFields> {
  return {
    ...candidate,
    ...memoryDisclosurePayloadFields(unknownMemoryDisclosureLabel()),
  };
}

describe("compileSharedStateArtifact", () => {
  it("keeps pending out of the EmitSharedStatePatch tool schema", () => {
    expect(SHARED_STATE_TOOL_ENTRY_KINDS).toEqual(["locked", "live", "tentative", "invalidated"]);
    expect(
      sharedStatePatchSchema.safeParse({
        operations: [
          {
            type: "add",
            state_key: "decision.awaiting_verification",
            kind: "pending",
            text: "Awaiting external verification.",
            source_stream_entry_ids: [createStreamEntryId()],
          },
        ],
      }).success,
    ).toBe(false);
  });

  it("exposes the operation limit and replacement canonicalizes in both tool schemas", () => {
    for (const tool of SHARED_STATE_TOOLS) {
      expect(tool.inputSchema).toMatchObject({
        properties: {
          operations: {
            maxItems: 40,
            items: {
              oneOf: expect.arrayContaining([
                expect.objectContaining({
                  properties: expect.objectContaining({
                    type: { type: "string", const: "supersede" },
                    replacement: expect.objectContaining({
                      additionalProperties: false,
                      properties: expect.objectContaining({
                        canonicalizes: expect.objectContaining({ type: "object" }),
                      }),
                    }),
                  }),
                }),
              ]),
            },
          },
        },
      });
    }
  });

  let db: SqliteDatabase;
  let repository: SharedStateRepository;
  let clock: FixedClock;
  let audience: EntityId;
  let self: EntityId;
  let alice: EntityId;
  let currentStreamEntryId: StreamEntryId;
  let priorAllowedStreamEntryId: StreamEntryId;

  beforeEach(() => {
    db = openDatabase(":memory:", {
      migrations: composeMigrations(sharedStateMigrations, selfMigrations, actionMigrations),
    });
    clock = new FixedClock(2_000);
    repository = new SharedStateRepository({
      db,
      clock,
    });
    audience = createEntityId();
    self = createEntityId();
    alice = createEntityId();
    currentStreamEntryId = createStreamEntryId();
    priorAllowedStreamEntryId = createStreamEntryId();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    db.close();
  });

  it("labels relational slot context rows in the compiler prompt", () => {
    const subject = createEntityId();
    const source = createStreamEntryId();
    const messages = buildSharedStateArtifactMessages({
      audienceEntityId: audience,
      selfEntityId: self,
      speakerEntityId: subject,
      participants: [{ entityId: audience, displayName: "Audience" }],
      currentUserMessage: "Current turn",
      currentUserStreamEntryId: createStreamEntryId(),
      promptVisibleLedger: "Ledger",
      existingStateKeyRegistry: [],
      previousArtifactSummary: null,
      canonicalizationCandidates: {},
      relationalSlotsContext: [
        {
          id: createRelationalSlotId(),
          subject_entity_id: subject,
          slot_key: "partner.name",
          value: "Sarah",
          state: "established",
          evidence_stream_entry_ids: [source],
          contradicted_by_stream_entry_ids: [],
          alternate_values: [
            {
              value: "Sara",
              evidence_stream_entry_ids: [source],
            },
          ],
        },
      ],
    });
    const prompt = JSON.parse(String(messages[0]?.content ?? "{}")) as {
      relational_slots_context: Array<{
        disclosure?: string;
        disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
      }>;
    };

    expect(prompt.relational_slots_context[0]).toMatchObject({
      disclosure_label: {
        disclosure_class: "relationship_private",
        private_to_entity_ids: [subject],
      },
    });
    expect(prompt.relational_slots_context[0]?.disclosure).toContain(
      "disclosure_class=relationship_private",
    );
  });

  function baseInput(llmClient: LLMClient) {
    return {
      llmClient,
      model: "claude-haiku-test",
      repository,
      audienceEntityId: audience,
      selfEntityId: self,
      speakerEntityId: alice,
      participants: [{ entityId: alice, displayName: "Alice" }],
      currentUserMessage: "Madrid 3, SS 3, Seville 4, Granada 3 is locked.",
      currentUserStreamEntryId: currentStreamEntryId,
      promptVisibleLedger: "Commitments: route order confirmed.",
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId],
      clock,
      turnId: "turn_decision_artifact_test",
    };
  }

  function activeEntries() {
    return (repository.get(audience)?.entries ?? []).filter(
      (entry) => entry.superseded_by_id === null,
    );
  }

  it.each(
    (["pre_answer", "post_response"] as const).flatMap((compilePass) =>
      (["direct", "schema_repair", "patch_repair"] as const).flatMap((path) =>
        (["update", "supersede"] as const).map((type) => ({ compilePass, path, type })),
      ),
    ),
  )(
    "rewrites fully exposed active legacy locked text ($compilePass, $path, $type)",
    async ({ compilePass, path, type }) => {
      const seeded = repository.upsert(
        audience,
        Array.from({ length: 17 }, (_, index) => ({
          type: "add" as const,
          state_key: `decision.legacy_${index}`,
          kind: "locked" as const,
          text: `${index}:規則🧭`.repeat(800),
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        })),
      )!;
      const previous = repository.upsert(
        audience,
        seeded.entries.slice(0, 7).map((entry) => ({
          type: "supersede" as const,
          id: entry.id,
          last_updated_stream_entry_ids: [priorAllowedStreamEntryId],
          replacement: {
            state_key: entry.state_key!,
            kind: "locked" as const,
            text: `${entry.text}追加`,
            provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          },
        })),
      )!;
      const target = previous.entries.find((entry) => entry.superseded_by_id === null)!;
      const shortBody = {
        state_key: target.state_key,
        kind: "locked",
        text: "短い完全な規則🧭",
        source_stream_entry_ids: [priorAllowedStreamEntryId],
      };
      const operation =
        type === "update"
          ? { type: "update", id: target.id, ...shortBody }
          : { type: "supersede", id: target.id, replacement: shortBody };
      const oversizedOperation =
        type === "update"
          ? { ...operation, text: "x".repeat(target.text.length + 1) }
          : {
              ...operation,
              replacement: { ...shortBody, text: "x".repeat(target.text.length + 1) },
            };
      const llmClient = new FakeLLMClient({
        responses: [
          ...(path === "direct"
            ? []
            : [
                emitRawSharedStateArtifactPatchResponse({
                  operations:
                    path === "schema_repair" ? [{ type: "replace" }] : [oversizedOperation],
                }),
              ]),
          emitRawSharedStateArtifactPatchResponse({ operations: [operation] }),
        ],
      });
      const trace = createTraceRecorder();
      const result = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        compilePass,
        tracer: trace,
        previousArtifactSummaryOptions: {
          fullLockedEntries: false,
          maxEntries: { locked: 0 },
          maxEntryTextTokens: 1,
          summaryTokenBudget: 1,
        },
      });

      expect(result.operations).toHaveLength(1);
      expect(repository.get(audience)!.entries).toContainEqual(
        expect.objectContaining({
          state_key: target.state_key,
          text: shortBody.text,
        }),
      );
      expect(llmClient.requests).toHaveLength(path === "direct" ? 1 : 2);
      for (const request of llmClient.requests) {
        expect(JSON.stringify(request.system)).toContain("4000 UTF-16 code units per row");
        const prompt = JSON.parse(request.messages[0]!.content) as {
          previous_artifact_summary: SharedStatePromptSummary;
        };
        const summary = prompt.previous_artifact_summary;
        expect(summary.active_entries.locked).toHaveLength(17);
        expect(summary.recent_superseded).toEqual([]);
        const history = summary.locked_history_refs.flatMap((group) => group.entries);
        expect(history).toHaveLength(7);
        for (const entry of previous.entries.filter((row) => row.superseded_by_id === null)) {
          const rows = summary.active_entries.locked;
          expect(rows.find((row) => row.id === entry.id)).toMatchObject({
            text: entry.text,
            body_completeness: "full",
            disclosure: expect.any(String),
            disclosure_label: expect.any(Object),
          });
        }
        for (const entry of previous.entries.filter((row) => row.superseded_by_id !== null)) {
          expect(history).toContainEqual({ id: entry.id, original_chars: entry.text.length });
          expect(request.messages[0]!.content).not.toContain(JSON.stringify(entry.text));
        }
      }
      for (const call of trace.events.filter(({ event }) => event === "llm_call.started")) {
        expect(call.data.prompt_exposure).toMatchObject({
          artifact_version: previous.record_version,
          omitted_entry_ids: previous.entries
            .filter((entry) => entry.superseded_by_id !== null)
            .map((entry) => entry.id),
          rows: previous.entries.map((entry) =>
            expect.objectContaining({
              id: entry.id,
              original_chars: entry.text.length,
              rendered_chars: entry.superseded_by_id === null ? entry.text.length : 0,
              completeness: entry.superseded_by_id === null ? "full" : "omitted",
            }),
          ),
          budget: expect.objectContaining({ decision: "selection_floor_exceeded" }),
        });
      }
      if (path === "patch_repair") {
        expect(llmClient.requests[1]!.messages.at(-1)!.content).toContain(
          `${target.text.length + 1} UTF-16 code units; maximum ${target.text.length}`,
        );
      }
      expect(
        trace.events.some(({ data }) => data.reason === "locked_target_not_fully_rendered"),
      ).toBe(false);
    },
  );

  it.each(["update_text", "supersede", "metadata", "prune", "prune_and_replace"] as const)(
    "keeps historical locked rows reference-only for %s",
    async (action) => {
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.history",
          kind: "locked",
          text: "Historical rule",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!.entries[0]!;
      const previous = repository.upsert(audience, [
        {
          type: "supersede",
          id: original.id,
          last_updated_stream_entry_ids: [priorAllowedStreamEntryId],
          replacement: {
            state_key: "decision.current",
            kind: "locked",
            text: "Current rule",
            provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          },
        },
      ])!;
      const body = {
        state_key: original.state_key,
        kind: "locked",
        text: "Rewritten history",
        source_stream_entry_ids: [priorAllowedStreamEntryId],
      };
      const operations =
        action === "update_text"
          ? [{ type: "update", id: original.id, ...body }]
          : action === "supersede"
            ? [{ type: "supersede", id: original.id, replacement: body }]
            : action === "metadata"
              ? [
                  {
                    type: "update",
                    id: original.id,
                    state_key: original.state_key,
                    owner_entity_id: audience,
                    source_stream_entry_ids: [priorAllowedStreamEntryId],
                  },
                ]
              : [
                  { type: "prune", id: original.id },
                  ...(action === "prune_and_replace"
                    ? [
                        {
                          type: "add",
                          ...body,
                          new_key_reason: "Replacement under the original key",
                        },
                      ]
                    : []),
                ];
      const llmClient = new FakeLLMClient({
        responses: [emitRawSharedStateArtifactPatchResponse({ operations })],
      });
      const trace = createTraceRecorder();
      const result = await compileSharedStateArtifact({ ...baseInput(llmClient), tracer: trace });
      const refused =
        action === "update_text" || action === "supersede" || action === "prune_and_replace";
      expect(result.operations).toHaveLength(refused ? 0 : 1);
      const stored = repository.get(audience)!;
      if (refused) expect(stored).toEqual(previous);
      else if (action === "prune")
        expect(stored.entries.some((entry) => entry.id === original.id)).toBe(false);
      else
        expect(stored.entries.find((entry) => entry.id === original.id)).toMatchObject({
          text: original.text,
          owner_entity_id: audience,
        });
      const exposure = trace.events.find(({ event }) => event === "llm_call.started")!.data
        .prompt_exposure;
      expect(exposure).toMatchObject({
        artifact_version: previous.record_version,
        rows: expect.arrayContaining([
          expect.objectContaining({ id: original.id, completeness: "omitted", rendered_chars: 0 }),
        ]),
      });
      expect(
        trace.events.some(({ data }) => data.reason === "locked_target_not_fully_rendered"),
      ).toBe(refused);
      const prompt = JSON.parse(llmClient.requests[0]!.messages[0]!.content) as {
        previous_artifact_summary: SharedStatePromptSummary;
      };
      expect(prompt.previous_artifact_summary.locked_history_refs[0]).toMatchObject({
        body_completeness: "omitted",
        entries: [{ id: original.id, original_chars: original.text.length }],
      });
    },
  );

  it("degrades after a failed length repair without applying paired prunes or other writes", async () => {
    const previous = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.rule",
        kind: "locked",
        text: "Original",
        provenance_stream_entry_ids: [priorAllowedStreamEntryId],
      },
    ])!;
    const response = emitRawSharedStateArtifactPatchResponse({
      operations: [
        { type: "prune", id: previous.entries[0]!.id, reason: "Replace this row" },
        {
          type: "add",
          state_key: "decision.rule",
          kind: "locked",
          text: "🧭".repeat(13),
          new_key_reason: "Replacement",
          source_stream_entry_ids: [priorAllowedStreamEntryId],
        },
        {
          type: "add",
          state_key: "plan.next",
          kind: "live",
          text: "A step",
          new_key_reason: "Separate plan",
          source_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ],
    });
    const llmClient = new FakeLLMClient({ responses: [response, response] });
    const onDegraded = vi.fn();
    const trace = createTraceRecorder();
    const result = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      maxLockedEntryTextChars: 24,
      onDegraded,
      tracer: trace,
    });
    expect(result.operations).toEqual([]);
    expect(repository.get(audience)).toEqual(previous);
    expect(llmClient.requests).toHaveLength(2);
    expect(JSON.stringify(llmClient.requests[0]!.system)).toContain("24 UTF-16 code units per row");
    expect(llmClient.requests[1]!.messages.at(-1)!.content).toContain(
      "26 UTF-16 code units; maximum 24",
    );
    expect(llmClient.requests[1]!.messages.at(-1)!.content).toContain(
      "existing locked targets may use their length before the patch or this operation if longer than the configured limit, never longer",
    );
    expect(onDegraded).toHaveBeenCalledWith(
      "invalid_patch",
      expect.objectContaining({
        message: expect.stringContaining("locked_text_too_long"),
      }),
    );
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          applied: false,
          rejections: [
            expect.objectContaining({
              reason: "locked_text_too_long",
              actual_text_chars: 26,
              max_text_chars: 24,
            }),
          ],
        }),
      }),
    );
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.degraded",
        data: expect.objectContaining({ reason: "locked_text_too_long" }),
      }),
    );
  });

  it("frames the compiler prompt as shared audience state instead of planning state", () => {
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain("canonical shared audience state");
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain(
      "durable decisions and constraints for this audience",
    );
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain(
      "Every artifact entry must pertain to the current audience",
    );
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain("must not be added to this artifact");
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain("directive layer");
    expect(SHARED_STATE_SYSTEM_PROMPT).not.toContain("canonical planning state");
    expect(SHARED_STATE_SYSTEM_PROMPT).not.toContain("canonical shared planning state");
    expect(SHARED_STATE_SYSTEM_PROMPT).not.toContain("shared planning decision state");
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain("Sensitive relationship claim grounding");
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain(
      "relationship_claims with requires_grounding=true",
    );
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain(
      "Before proposing add, scan previous_artifact_summary.active_entries",
    );
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain(
      "third or later live entry with the same state_key",
    );
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain("Do not emit cosmetic or provenance-only updates");
    expect(SHARED_STATE_SYSTEM_PROMPT).toContain("Every add, update, and supersede replacement");
  });

  it("marks each compile-pass tool-and-system head for five-minute caching without changing prompt text", async () => {
    const preAnswerLlm = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });
    const postResponseLlm = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact(baseInput(preAnswerLlm));
    await compileSharedStateArtifact({
      ...baseInput(postResponseLlm),
      compilePass: "post_response",
      assistantResponse: {
        streamEntryId: createStreamEntryId(),
        text: "The route order is now recorded.",
      },
    });

    expect(preAnswerLlm.requests[0]?.system).toEqual([
      {
        type: "text",
        text: buildSharedStateSystemPrompt("pre_answer", undefined, UNKNOWN_MODEL_OUTPUT_TOKEN_CAP),
        cache_control: { type: "ephemeral", ttl: "5m" },
      },
    ]);
    expect(postResponseLlm.requests[0]?.system).toEqual([
      {
        type: "text",
        text: buildSharedStateSystemPrompt(
          "post_response",
          undefined,
          UNKNOWN_MODEL_OUTPUT_TOKEN_CAP,
        ),
        cache_control: { type: "ephemeral", ttl: "5m" },
      },
    ]);
    expect(preAnswerLlm.requests[0]?.system).not.toEqual(postResponseLlm.requests[0]?.system);
    expect(preAnswerLlm.requests[0]?.tools?.some((tool) => tool.cache_control !== undefined)).toBe(
      false,
    );
    expect(
      postResponseLlm.requests[0]?.tools?.some((tool) => tool.cache_control !== undefined),
    ).toBe(false);
  });

  it.each(["pre_answer", "post_response"] as const)(
    "guides corrections and preserves the distinction between decisions and acts in %s",
    (compilePass) => {
      const prompt = buildSharedStateSystemPrompt(compilePass);

      expect(prompt).toContain("Locked adds and promotions are limited to 4000 UTF-16 code units");
      expect(prompt).toContain(
        "Rewriting an existing locked target (update, supersede, or kind change) allows the maximum of this limit and its text lengths before the patch and before this operation",
      );
      expect(prompt).toContain("a row already longer may keep that length, never grow");
      expect(prompt).toContain("A correction or contradiction of an existing entry must supersede");
      expect(prompt).toContain("Never add a sibling entry");
      expect(prompt).toContain("even under a different state_key");
      expect(prompt).toContain(
        "rather than appending commentary that leaves its false assertion in place",
      );
      expect(prompt).toContain(
        "kind=locked marks a durable decision or constraint; correction by update or supersede requires full text exposure",
      );
      expect(prompt).toContain("only when that target id has body_completeness=full");
      expect(prompt).toContain(
        "Any combination of operations in one patch that replaces a locked row's text, or removes it and writes another row under its exact state_key, needs full exposure of that row; otherwise the participating operations are refused.",
      );
      expect(prompt).toContain(
        "A truncated body or an id shown only in a registry or history reference is not eligible",
      );
      expect(prompt).toContain(
        "carry forward its substantive constraints, examples, and qualifiers",
      );
      expect(prompt).toContain("There is no append-text operation");
      expect(prompt).toContain("preserving its stated timing and conditions");
      expect(prompt).toContain("Deciding to act does not establish that the act occurred");
      expect(prompt).toContain("a tool result, an identity event, or a delivered message");
      expect(prompt).toContain(
        "including one in a delivered assistant response, is never evidence",
      );
    },
  );

  it("omits standing rules for a different audience while preserving current-audience rules", async () => {
    const otherAudience = createEntityId();
    const currentAudienceName = "Audience A";
    const otherAudienceName = "Audience B";
    const crossAudienceLlm = new FakeLLMClient({
      responses: [
        (options: Parameters<FakeLLMClient["complete"]>[0]) => {
          const requestPayload = JSON.parse(String(options.messages[0]?.content ?? "{}")) as {
            current_audience?: unknown;
            participant_entities?: unknown;
          };

          expect(options.system).toEqual([
            expect.objectContaining({
              text: expect.stringContaining(
                "Every artifact entry must pertain to the current audience",
              ),
            }),
          ]);
          expect(requestPayload.current_audience).toEqual({
            entity_id: audience,
            display_name: currentAudienceName,
            kind: "person",
          });
          expect(requestPayload.participant_entities).toContainEqual({
            entity_id: otherAudience,
            display_name: otherAudienceName,
          });

          return emitSharedStateArtifactPatchResponse({ operations: [] });
        },
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(crossAudienceLlm),
      currentAudience: {
        entityId: audience,
        displayName: currentAudienceName,
        kind: "person",
      },
      participants: [
        { entityId: audience, displayName: currentAudienceName },
        { entityId: otherAudience, displayName: otherAudienceName },
      ],
      currentUserMessage: "Para el segundo publico, mantened las respuestas breves.",
      promptVisibleLedger:
        "The durable standing rule in scope governs the other listed audience, not the current audience.",
    });

    expect(repository.get(audience)?.entries ?? []).toHaveLength(0);

    const currentAudienceRuleSource = createStreamEntryId();
    const currentAudienceLlm = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              state_key: "rule.current_audience.response_style",
              new_key_reason: "current audience standing response style",
              kind: "locked",
              text: "The current audience wants brief responses.",
              owner_entity_id: audience,
              source_stream_entry_ids: [currentAudienceRuleSource],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(currentAudienceLlm),
      currentAudience: {
        entityId: audience,
        displayName: currentAudienceName,
        kind: "person",
      },
      participants: [{ entityId: audience, displayName: currentAudienceName }],
      currentUserMessage: "Para este publico, mantened las respuestas breves.",
      promptVisibleLedger: "The durable standing rule in scope governs the current audience.",
      allowedSourceStreamEntryIds: [currentAudienceRuleSource],
    });

    expect(repository.get(audience)?.entries).toEqual([
      expect.objectContaining({
        state_key: "rule.current_audience.response_style",
        kind: "locked",
        text: "The current audience wants brief responses.",
        owner_entity_id: audience,
        provenance_stream_entry_ids: [currentAudienceRuleSource],
      }),
    ]);
  });

  it("passes relational slots as structured compiler context", async () => {
    const slotSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId, slotSource],
      relationalSlotsContext: [
        {
          id: createRelationalSlotId(),
          subject_entity_id: alice,
          slot_key: "partner.name",
          value: "Priya",
          state: "established",
          evidence_stream_entry_ids: [slotSource],
          contradicted_by_stream_entry_ids: [],
          alternate_values: [],
        },
      ],
    });

    const content = JSON.parse(String(llmClient.requests[0]?.messages[0]?.content ?? "{}")) as {
      relational_slots_context?: unknown;
    };

    expect(content.relational_slots_context).toEqual([
      expect.objectContaining({
        subject_entity_id: alice,
        slot_key: "partner.name",
        value: "Priya",
        state: "established",
        evidence_stream_entry_ids: [slotSource],
      }),
    ]);
  });

  it("allows prompt-visible relational-slot evidence ids as shared-state citations", async () => {
    const slotSource = createStreamEntryId();
    const slotId = createRelationalSlotId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Priya is Avery's partner for care-planning context.",
              owner_entity_id: audience,
              source_stream_entry_ids: [slotSource],
              relationship_claims: [
                relationshipClaim({
                  label_family: "intimate_partner",
                  object_text: "Priya",
                  evidence_relational_slot_ids: [slotId],
                }),
              ],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId],
      participantRoster: {
        participants: [
          {
            entity_id: alice,
            display_name: "Avery",
            known_relationships: ["partner.name:Priya"],
            audience_role: "speaker",
            relationship_source: `relational_slot:${slotId}`,
          },
        ],
        non_chat_subjects: [],
        unknown_or_uncertain: [],
      },
      relationalSlotsContext: [
        {
          id: slotId,
          subject_entity_id: alice,
          slot_key: "partner.name",
          value: "Priya",
          state: "established",
          evidence_stream_entry_ids: [slotSource],
          contradicted_by_stream_entry_ids: [],
          alternate_values: [],
        },
      ],
    });

    expect(activeEntries()).toEqual([
      expect.objectContaining({
        text: "Priya is Avery's partner for care-planning context.",
        provenance_stream_entry_ids: [slotSource],
      }),
    ]);
  });

  it("adds a locked decision emitted by the LLM", async () => {
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Madrid 3 / SS 3 / Seville 4 / Granada 3",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact(baseInput(llmClient));

    const artifact = repository.get(audience);
    expect(artifact?.entries).toHaveLength(1);
    expect(artifact?.entries[0]).toMatchObject({
      kind: "locked",
      text: "Madrid 3 / SS 3 / Seville 4 / Granada 3",
      owner_entity_id: audience,
      provenance_stream_entry_ids: [priorAllowedStreamEntryId],
    });
    expect(llmClient.requests[0]).toMatchObject({
      model: "claude-haiku-test",
      max_tokens: UNKNOWN_MODEL_OUTPUT_TOKEN_CAP,
      budget: "shared-state-compiler",
      tool_choice: { type: "tool", name: SHARED_STATE_TOOL_NAME },
    });
  });

  it("accepts the legacy decision-artifact patch tool name as an alias", async () => {
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse(
          {
            operations: [
              {
                type: "add",
                kind: "live",
                text: "Avery is waiting on the clinic callback.",
                owner_entity_id: audience,
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          },
          DECISION_ARTIFACT_TOOL_NAME,
        ),
      ],
    });

    await compileSharedStateArtifact(baseInput(llmClient));

    expect(activeEntries()).toEqual([
      expect.objectContaining({
        kind: "live",
        text: "Avery is waiting on the clinic callback.",
      }),
    ]);
  });

  it("retains valid canonicalization ids in the normalized patch", async () => {
    const goalId = createGoalId();
    const commitmentId = createCommitmentId();
    const actionId = createActionId();
    const openQuestionId = createOpenQuestionId();
    const actionRepository = new ActionRepository({ db });
    actionRepository.add(
      makeActionRecord({
        id: actionId,
        actor: audience,
        description: "Track Granada decision",
        state: "committed_to_do",
      }),
    );
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Granada is locked for 3 nights",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goalId],
                commitment_ids: [commitmentId],
                action_ids: [actionId],
                open_question_ids: [openQuestionId],
              },
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      reconciliation: { actionRepository },
      canonicalizationCandidates: {
        goals: [canonicalizationCandidate({ id: goalId, text: "Lock Granada for 3 nights" })],
        commitments: [
          canonicalizationCandidate({
            id: commitmentId,
            text: "Keep the release window locked.",
            kind: "assistant_commitment",
            type: "promise",
            directive_family: "release_window",
            enforcement_class: "advisory",
          }),
        ],
        actions: [canonicalizationCandidate({ id: actionId, text: "Track Granada decision" })],
        openQuestions: [
          canonicalizationCandidate({ id: openQuestionId, text: "Is Granada final?" }),
        ],
      },
    });

    expect(patch.operations[0]).toMatchObject({
      canonicalizes: {
        goal_ids: [goalId],
        commitment_ids: [commitmentId],
        action_ids: [actionId],
        open_question_ids: [openQuestionId],
      },
    });
    expect(repository.get(audience)?.entries[0]?.canonicalizes).toEqual({
      goal_ids: [goalId],
      commitment_ids: [commitmentId],
      action_ids: [actionId],
      open_question_ids: [openQuestionId],
      // R2/R5: normal compilation persists the exact offer proof for continuation.
      action_selections: [
        {
          action_id: actionId,
          candidate_ids: [actionId],
          candidate_omitted_count: 0,
          self_entity_id: self,
        },
      ],
    });
    expect(actionRepository.get(actionId)).toMatchObject({
      state: "completed",
      description: "Track Granada decision",
    });
    expect(actionRepository.readUpdateHistory(actionId, 10).updates).toEqual([
      expect.objectContaining({
        text: "Granada is locked for 3 nights",
        source_stream_entry_ids: [priorAllowedStreamEntryId],
        selection_audit: expect.objectContaining({
          candidate_ids: [actionId],
          chosen_action_id: actionId,
        }),
      }),
    ]);
  });

  it("drops invalid canonicalization ids and reports them in reconciliation trace", async () => {
    const trace = createTraceRecorder();
    const unknownGoalId = createGoalId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Granada is locked for 3 nights",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: ["goal_invalid", unknownGoalId],
              },
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      canonicalizationCandidates: {
        goals: [],
      },
    });

    expect(patch.operations[0]).toMatchObject({
      canonicalizes: {
        goal_ids: [],
        commitment_ids: [],
        action_ids: [],
        open_question_ids: [],
      },
    });
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.reconcile.completed",
        data: expect.objectContaining({
          goals_retired: 0,
          unknown_ids: [
            expect.objectContaining({
              channel: "goal",
              id: "goal_invalid",
              reason: "invalid_id",
            }),
            expect.objectContaining({
              channel: "goal",
              id: unknownGoalId,
              reason: "unknown_id",
            }),
          ] satisfies JsonValue,
        }),
      }),
    );
  });

  it("drops duplicate canonicalization ids across artifact operations before persisting", async () => {
    const trace = createTraceRecorder();
    const goalId = createGoalId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Granada is locked for 3 nights",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goalId],
              },
            },
            {
              type: "add",
              kind: "locked",
              text: "Granada nights are canonical",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goalId],
              },
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      canonicalizationCandidates: {
        goals: [canonicalizationCandidate({ id: goalId, text: "Lock Granada for 3 nights" })],
      },
    });

    const entries = repository.get(audience)?.entries ?? [];
    expect(entries).toHaveLength(2);
    expect(entries[0]?.canonicalizes.goal_ids).toEqual([goalId]);
    expect(entries[1]?.canonicalizes.goal_ids).toEqual([]);
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.reconcile.completed",
        data: expect.objectContaining({
          canonicalization_duplicates_dropped: [
            expect.objectContaining({
              kind: "locked",
              dropped_ids: expect.objectContaining({
                goal_ids: [goalId],
              }),
            }),
          ],
        }),
      }),
    );
  });

  it("lets a surviving entry keep canonicalization ids claimed by a pruned entry", async () => {
    const trace = createTraceRecorder();
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const goal = goalsRepository.add({
      description: "Lock Granada for 3 nights",
      priority: 1,
      provenance: {
        kind: "online",
        process: "test",
      },
      audienceEntityId: audience,
      sourceStreamEntryIds: [currentStreamEntryId],
    });
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Older Granada lock duplicate",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goal.id],
              },
            },
            {
              type: "add",
              kind: "locked",
              text: "Surviving Granada lock",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goal.id],
              },
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      canonicalizationCandidates: {
        goals: [canonicalizationCandidate({ id: goal.id, text: goal.description })],
      },
      reconciliation: {
        goalsRepository,
      },
      lifecycle: {
        maxActiveEntries: 1,
      },
    });

    const entries = repository.get(audience)?.entries ?? [];
    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({
      text: "Surviving Granada lock",
      canonicalizes: {
        goal_ids: [goal.id],
      },
    });
    expect(goalsRepository.get(goal.id)).toMatchObject({
      status: "done",
      canonicalized_by_artifact_entry_id: entries[0]?.id,
    });
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.reconcile.completed",
        data: expect.objectContaining({
          canonicalization_duplicates_dropped: [],
        }),
      }),
    );
  });

  it("canonicalizes a locked entry and retires an active goal after upsert", async () => {
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const goal = goalsRepository.add({
      description: "Lock Granada for 3 nights",
      priority: 1,
      provenance: {
        kind: "online",
        process: "test",
      },
      audienceEntityId: audience,
      sourceStreamEntryIds: [currentStreamEntryId],
    });
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Granada is locked for 3 nights",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goal.id],
              },
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      canonicalizationCandidates: {
        goals: [canonicalizationCandidate({ id: goal.id, text: goal.description })],
      },
      reconciliation: {
        goalsRepository,
      },
    });

    const artifactEntry = repository.get(audience)?.entries[0];
    expect(goalsRepository.get(goal.id)).toMatchObject({
      status: "done",
      canonicalized_by_artifact_entry_id: artifactEntry?.id,
    });
  });

  it("touches canonicalized actions with the supplied global turn counter", async () => {
    const actionId = createActionId();
    const action = {
      id: actionId,
      description: "Follow up with the clinic",
      actor: audience,
      audience_entity_id: audience,
      goal_id: null,
      open_question_id: null,
      state: "committed_to_do",
      confidence: 0.8,
      provenance_episode_ids: [],
      provenance_stream_entry_ids: [currentStreamEntryId],
      created_at: 1_000,
      updated_at: 1_000,
      considering_at: null,
      committed_at: 1_000,
      scheduled_at: null,
      completed_at: null,
      not_done_at: null,
      declined_at: null,
      expired_at: null,
      archived_at: null,
      unknown_at: null,
      canonicalized_by_artifact_entry_id: null,
      session_scope: null,
      session_anchor_id: null,
      last_referenced_at_ms: null,
      last_referenced_turn_counter: 2,
      last_referenced_turn_global: null,
    } satisfies ActionRecord;
    // R2/R4: use the owner's handle and the transactional continuation interface.
    const actionRepository = new ActionRepository({ db });
    actionRepository.add(action);
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Alice owns the clinic callback follow-up",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                action_ids: [actionId],
              },
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      turnCounter: 42,
      canonicalizationCandidates: {
        actions: [canonicalizationCandidate({ id: actionId, text: "Follow up with the clinic" })],
      },
      reconciliation: {
        actionRepository,
      },
    });

    const entry = repository.get(audience)!.entries[0]!;
    expect(actionRepository.get(actionId)).toMatchObject({
      state: "completed",
      actor: audience,
      description: action.description,
      last_referenced_turn_counter: 42,
      last_referenced_turn_global: 42,
      canonicalized_by_artifact_entry_id: entry.id,
    });
    expect(actionRepository.readUpdateHistory(actionId, 10).updates).toEqual([
      expect.objectContaining({
        text: entry.text,
        source_stream_entry_ids: [priorAllowedStreamEntryId],
        selection_audit: expect.objectContaining({
          candidate_ids: [actionId],
          chosen_action_id: actionId,
          shared_state_entry_id: entry.id,
        }),
      }),
    ]);
  });

  it("runs semantic belief revision from an accepted locked artifact entry", async () => {
    const embeddingClient = new TestEmbeddingClient(
      new Map([["Project runtime is Node 22", [1, 0, 0, 0]]]),
    );
    const harness = await createOfflineTestHarness({
      clock,
      embeddingClient,
    });
    const artifactRepository = new SharedStateRepository({
      db: harness.db,
      clock,
    });

    try {
      const sourceEpisode = createEpisodeFixture({
        audience_entity_id: audience,
        shared: false,
      });
      await harness.episodicRepository.createEpisode(sourceEpisode);
      const staleNode = await harness.semanticNodeRepository.insert(
        createSemanticNodeFixture(
          {
            label: "Project runtime is Node 20",
            description: "The project runtime is Node 20.",
            source_episode_ids: [sourceEpisode.id],
          },
          [1, 0, 0, 0],
        ),
      );
      const llmClient = new FakeLLMClient({
        responses: [
          emitSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "add",
                kind: "locked",
                text: "Project runtime is Node 22",
                owner_entity_id: audience,
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
          emitSemanticRevisionResponse({
            verdicts: [
              {
                node_id: staleNode.id,
                verdict: "supersede",
              },
            ],
          }),
        ],
      });

      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        repository: artifactRepository,
        currentUserMessage: "Lock the project runtime as Node 22; the Node 20 note is stale.",
        promptVisibleLedger: "Semantic context says the project runtime is Node 20.",
        semanticBeliefRevision: {
          semanticNodeRepository: harness.semanticNodeRepository,
          episodicRepository: harness.episodicRepository,
          embeddingClient,
          model: "semantic-revision-test",
        },
      });

      const artifactEntry = artifactRepository.get(audience)?.entries[0];
      const updatedStaleNode = await harness.semanticNodeRepository.get(staleNode.id);
      expect(artifactEntry).toMatchObject({
        kind: "locked",
        text: "Project runtime is Node 22",
      });
      expect(updatedStaleNode).toMatchObject({
        status: "superseded",
        corrected_by: priorAllowedStreamEntryId,
        superseded_at: 2_000,
      });

      const semantic = toRetrievedSemantic(
        await resolveSemanticContextForCognition(
          "Project runtime",
          {
            audienceEntityId: audience,
            queryVector: Float32Array.from([1, 0, 0, 0]),
            graphWalkDepth: 1,
            maxGraphNodes: 4,
          },
          {
            embeddingClient,
            episodicRepository: harness.episodicRepository,
            semanticNodeRepository: harness.semanticNodeRepository,
            semanticGraph: harness.semanticGraph,
          },
        ),
      );
      const retrievedStaleNode = semantic.matched_nodes.find((node) => node.id === staleNode.id);
      const summary = summarizeSemanticContext(semantic, 2_000, clock.now());

      expect(retrievedStaleNode).toMatchObject({
        status: "superseded",
        status_retrieval_multiplier: 0.5,
      });
      expect(summary).toContain("[status=superseded, t=2000]");
      expect(summary).not.toContain(currentStreamEntryId);
    } finally {
      await harness.cleanup();
    }
  });

  it.each(["search", "judge", "retired tool name"] as const)(
    "accepts the artifact when semantic revision %s fails",
    async (failure) => {
      const embeddingClient = new TestEmbeddingClient(
        new Map([["Project runtime is Node 22", [1, 0, 0, 0]]]),
      );
      const harness = await createOfflineTestHarness({
        clock,
        embeddingClient,
      });
      const artifactRepository = new SharedStateRepository({
        db: harness.db,
        clock,
      });
      const trace = createTraceRecorder();

      try {
        const sourceEpisode = createEpisodeFixture({
          audience_entity_id: audience,
          shared: false,
        });
        await harness.episodicRepository.createEpisode(sourceEpisode);
        const staleNode = await harness.semanticNodeRepository.insert(
          createSemanticNodeFixture(
            {
              label: "Project runtime is Node 20",
              description: "The project runtime is Node 20.",
              source_episode_ids: [sourceEpisode.id],
            },
            [1, 0, 0, 0],
          ),
        );
        const llmClient = new FakeLLMClient({
          responses: [
            emitSharedStateArtifactPatchResponse({
              operations: [
                {
                  type: "add",
                  kind: "locked",
                  text: "Project runtime is Node 22",
                  owner_entity_id: audience,
                  source_stream_entry_ids: [priorAllowedStreamEntryId],
                },
              ],
            }),
            ...(failure === "judge" ? [throwingResponse] : []),
            ...(failure === "retired tool name"
              ? [
                  emitSemanticRevisionResponse(
                    { verdicts: [{ node_id: staleNode.id, verdict: "supersede" }] },
                    "EmitDecisionArtifactSemanticRevision",
                  ),
                ]
              : []),
          ],
        });
        const semanticNodeRepository = {
          searchByVector:
            failure === "search"
              ? vi.fn(async () => {
                  throw new Error("semantic vector search failed");
                })
              : harness.semanticNodeRepository.searchByVector.bind(harness.semanticNodeRepository),
          markSuperseded: harness.semanticNodeRepository.markSuperseded.bind(
            harness.semanticNodeRepository,
          ),
          markContradicted: harness.semanticNodeRepository.markContradicted.bind(
            harness.semanticNodeRepository,
          ),
        };

        await compileSharedStateArtifact({
          ...baseInput(llmClient),
          repository: artifactRepository,
          currentUserMessage: "Lock the project runtime as Node 22.",
          semanticBeliefRevision: {
            semanticNodeRepository,
            episodicRepository: harness.episodicRepository,
            embeddingClient,
            model: "semantic-revision-test",
          },
          tracer: trace,
        });

        expect(artifactRepository.get(audience)?.entries[0]).toMatchObject({
          kind: "locked",
          text: "Project runtime is Node 22",
        });
        await expect(harness.semanticNodeRepository.get(staleNode.id)).resolves.toMatchObject({
          status: "active",
        });
        expect(trace.events).toContainEqual(
          expect.objectContaining({
            event: "semantic_revision.degraded",
          }),
        );
      } finally {
        await harness.cleanup();
      }
    },
  );

  it("traces top-level semantic revision fail-open errors separately from no-op revision", async () => {
    const embeddingClient = new TestEmbeddingClient(
      new Map([["Project runtime is Node 22", [1, 0, 0, 0]]]),
    );
    const harness = await createOfflineTestHarness({
      clock,
      embeddingClient,
    });
    const artifactRepository = new SharedStateRepository({
      db: harness.db,
      clock,
    });
    const trace = createTraceRecorder();
    const throwingVerdictCache = {
      get() {
        throw new Error("semantic revision cache failed");
      },
      set: vi.fn(),
      clear: vi.fn(),
      size: 0,
    } as unknown as SemanticRevisionVerdictCache;

    try {
      const sourceEpisode = createEpisodeFixture({
        audience_entity_id: audience,
        shared: false,
      });
      await harness.episodicRepository.createEpisode(sourceEpisode);
      await harness.semanticNodeRepository.insert(
        createSemanticNodeFixture(
          {
            label: "Project runtime is Node 20",
            description: "The project runtime is Node 20.",
            source_episode_ids: [sourceEpisode.id],
          },
          [1, 0, 0, 0],
        ),
      );
      const llmClient = new FakeLLMClient({
        responses: [
          emitSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "add",
                kind: "locked",
                text: "Project runtime is Node 22",
                owner_entity_id: audience,
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });

      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        repository: artifactRepository,
        currentUserMessage: "Lock the project runtime as Node 22.",
        semanticBeliefRevision: {
          semanticNodeRepository: harness.semanticNodeRepository,
          episodicRepository: harness.episodicRepository,
          embeddingClient,
          model: "semantic-revision-test",
          verdictCache: throwingVerdictCache,
        },
        tracer: trace,
      });

      expect(artifactRepository.get(audience)?.entries[0]).toMatchObject({
        kind: "locked",
        text: "Project runtime is Node 22",
      });
      expect(trace.events).toContainEqual(
        expect.objectContaining({
          event: "shared_state.semantic_revision.degraded",
          data: expect.objectContaining({
            reason: "semantic revision cache failed",
            skipped_due_to_error: 1,
          }),
        }),
      );
    } finally {
      await harness.cleanup();
    }
  });

  it("retries stranded canonicalizes on an otherwise no-op compile", async () => {
    const trace = createTraceRecorder();
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const strandedSource = createStreamEntryId();
    const goal = goalsRepository.add({
      description: "Lock Granada for 3 nights",
      priority: 1,
      provenance: {
        kind: "online",
        process: "test",
      },
      audienceEntityId: audience,
      sourceStreamEntryIds: [strandedSource],
    });
    repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "decision.granada_duration",
          kind: "locked",
          text: "Granada is locked for 3 nights",
          provenance_stream_entry_ids: [strandedSource],
          canonicalizes: {
            goal_ids: [goal.id],
            commitment_ids: [],
            action_ids: [],
            open_question_ids: [],
          },
        },
      ],
      {
        lastCompiledStreamEntryId: strandedSource,
      },
    );
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      allowedSourceStreamEntryIds: [strandedSource, priorAllowedStreamEntryId],
      reconciliation: {
        goalsRepository,
      },
    });

    const artifactEntry = repository.get(audience)?.entries[0];
    expect(goalsRepository.get(goal.id)).toMatchObject({
      status: "done",
      canonicalized_by_artifact_entry_id: artifactEntry?.id,
    });
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.reconcile.completed",
        data: expect.objectContaining({
          goals_retired: 1,
          current_operation_canonicalization_count: 0,
          retried_stranded_canonicalization_count: 1,
          retry_unsettled_summary: expect.objectContaining({
            unsettled_goal_count: 1,
            unsettled_total_count: 1,
          }) as JsonValue,
        }),
      }),
    );
  });

  it("reconciles retried stranded handles and new canonicalizes in one compile", async () => {
    const trace = createTraceRecorder();
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const strandedSource = createStreamEntryId();
    const strandedGoal = goalsRepository.add({
      description: "Lock Granada for 3 nights",
      priority: 1,
      provenance: {
        kind: "online",
        process: "test",
      },
      audienceEntityId: audience,
      sourceStreamEntryIds: [strandedSource],
    });
    const newGoal = goalsRepository.add({
      description: "Lock Seville for 4 nights",
      priority: 1,
      provenance: {
        kind: "online",
        process: "test",
      },
      audienceEntityId: audience,
      sourceStreamEntryIds: [currentStreamEntryId],
    });
    repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "decision.granada_duration",
          kind: "locked",
          text: "Granada is locked for 3 nights",
          provenance_stream_entry_ids: [strandedSource],
          canonicalizes: {
            goal_ids: [strandedGoal.id],
            commitment_ids: [],
            action_ids: [],
            open_question_ids: [],
          },
        },
      ],
      {
        lastCompiledStreamEntryId: strandedSource,
      },
    );
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Seville is locked for 4 nights",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [newGoal.id],
              },
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      allowedSourceStreamEntryIds: [strandedSource, priorAllowedStreamEntryId],
      canonicalizationCandidates: {
        goals: [canonicalizationCandidate({ id: newGoal.id, text: newGoal.description })],
      },
      reconciliation: {
        goalsRepository,
      },
    });

    expect(goalsRepository.get(strandedGoal.id)).toMatchObject({
      status: "done",
    });
    expect(goalsRepository.get(newGoal.id)).toMatchObject({
      status: "done",
    });
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.reconcile.completed",
        data: expect.objectContaining({
          goals_retired: 2,
          current_operation_canonicalization_count: 1,
          retried_stranded_canonicalization_count: 1,
        }),
      }),
    );
  });

  it("drops canonicalizes emitted on non-locked entries before reconciliation", async () => {
    const trace = createTraceRecorder();
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const goal = goalsRepository.add({
      description: "Lock Granada for 3 nights",
      priority: 1,
      provenance: {
        kind: "online",
        process: "test",
      },
      audienceEntityId: audience,
      sourceStreamEntryIds: [currentStreamEntryId],
    });
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "live",
              text: "Granada is under discussion",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              canonicalizes: {
                goal_ids: [goal.id],
              },
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      canonicalizationCandidates: {
        goals: [canonicalizationCandidate({ id: goal.id, text: goal.description })],
      },
      reconciliation: {
        goalsRepository,
      },
    });

    expect(repository.get(audience)?.entries[0]).toMatchObject({
      kind: "live",
      canonicalizes: {
        goal_ids: [],
        commitment_ids: [],
        action_ids: [],
        open_question_ids: [],
      },
    });
    expect(goalsRepository.get(goal.id)).toMatchObject({
      status: "active",
      canonicalized_by_artifact_entry_id: null,
    });
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          canonicalizes_rejected_non_locked: [
            {
              operation_index: 0,
              kind: "live",
              dropped_ids: {
                goal_ids: [goal.id],
                commitment_ids: [],
                action_ids: [],
                open_question_ids: [],
              },
            },
          ] satisfies JsonValue,
        }),
      }),
    );
  });

  it("rejects an invalid owner entity id with a traced reason", async () => {
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Madrid 3 / SS 3 / Seville 4 / Granada 3",
              owner_entity_id: createEntityId(),
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });

    expect(repository.get(audience)).toBeNull();
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          rejectedCount: 1,
          rejectionReasons: ["invalid_owner_entity_id"] satisfies JsonValue,
          applied: false,
        }),
      }),
    );
  });

  it.each([
    ...SHARED_STATE_TOOL_ENTRY_KINDS.map((kind) => ({ kind, location: "replacement" })),
    { kind: "locked", location: "operation" },
    { kind: "locked", location: "both" },
    { kind: "locked", location: "empty_replacement" },
  ] as const)(
    "honors $location canonicalizes on a $kind supersede using the existing locked-only rule",
    async ({ kind, location }) => {
      const goalsRepository = new GoalsRepository({ db, clock });
      const goals = ["Settle the route", "Settle the schedule"].map((description) =>
        goalsRepository.add({
          description,
          priority: 1,
          provenance: { kind: "online", process: "test" },
          audienceEntityId: audience,
          sourceStreamEntryIds: [priorAllowedStreamEntryId],
        }),
      );
      const goal = goals[0]!;
      const fallbackGoal = goals[1]!;
      const unlistedGoalId = createGoalId();
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.route",
          kind: "live",
          text: "The route is under discussion.",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!.entries[0]!;
      const canonicalizes = { goal_ids: [goal.id, goal.id, unlistedGoalId] };
      const operation = {
        type: "supersede",
        id: original.id,
        replacement: {
          state_key: original.state_key,
          kind,
          text: "The revised route.",
          source_stream_entry_ids: [priorAllowedStreamEntryId],
          ...(location === "operation"
            ? {}
            : { canonicalizes: location === "empty_replacement" ? {} : canonicalizes }),
        },
        ...(location === "operation"
          ? { canonicalizes }
          : location === "both" || location === "empty_replacement"
            ? { canonicalizes: { goal_ids: [fallbackGoal.id] } }
            : {}),
      };
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [emitRawSharedStateArtifactPatchResponse({ operations: [operation] })],
      });

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        canonicalizationCandidates: {
          goals: goals.map((candidate) =>
            canonicalizationCandidate({ id: candidate.id, text: candidate.description }),
          ),
        },
        reconciliation: { goalsRepository },
      });

      expect(llmClient.requests).toHaveLength(1);
      expect(patch.operations).toHaveLength(1);
      expect(
        trace.events.filter(({ event }) => event === "shared_state.compile.completed"),
      ).toHaveLength(1);
      expect(
        trace.events
          .filter(({ event }) => event.startsWith("shared_state.compile.repair_"))
          .map(({ data }) => data.repair_kind),
      ).toEqual([]);
      const replacement = activeEntries()[0]!;
      const canonicalizesGoal = kind === "locked" && location !== "empty_replacement";
      expect(replacement).toMatchObject({
        kind,
        canonicalizes: {
          goal_ids: canonicalizesGoal ? [goal.id] : [],
          commitment_ids: [],
          action_ids: [],
          open_question_ids: [],
        },
      });
      expect(goalsRepository.get(goal.id)).toMatchObject({
        status: canonicalizesGoal ? "done" : "active",
        canonicalized_by_artifact_entry_id: canonicalizesGoal ? replacement.id : null,
      });
      expect(goalsRepository.get(fallbackGoal.id)?.status).toBe("active");
      if (location === "empty_replacement") {
        expect(trace.events).toContainEqual({
          event: "shared_state.reconcile.completed",
          data: expect.objectContaining({
            goals_canonicalized_attempted: 0,
            goals_retired: 0,
            current_operation_canonicalization_count: 0,
            unknown_ids: [],
          }),
        });
      }
      if (kind !== "locked") {
        expect(trace.events).toContainEqual({
          event: "shared_state.compile.completed",
          data: expect.objectContaining({
            canonicalizes_rejected_non_locked: [
              expect.objectContaining({ operation_index: 0, kind }),
            ],
          }),
        });
      }
      expect(
        sharedStatePatchSchema.safeParse({
          operations: [
            { ...operation, replacement: { ...operation.replacement, unknown_field: true } },
          ],
        }).success,
      ).toBe(false);
    },
  );

  it.each(["replacement", "operation"] as const)(
    "filters %s supersede canonicalizes through the allow-list for every id channel",
    async (location) => {
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.route",
          kind: "live",
          text: "The route is under discussion.",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!.entries[0]!;
      const goalId = createGoalId();
      const commitmentId = createCommitmentId();
      const actionId = createActionId();
      const openQuestionId = createOpenQuestionId();
      const actionRepository = new ActionRepository({ db });
      actionRepository.add(
        makeActionRecord({
          id: actionId,
          actor: audience,
          description: "Track the route.",
          state: "committed_to_do",
        }),
      );
      const unlistedGoalId = createGoalId();
      const unlistedCommitmentId = createCommitmentId();
      const unlistedActionId = createActionId();
      const unlistedOpenQuestionId = createOpenQuestionId();
      const canonicalizes = {
        goal_ids: [goalId, unlistedGoalId, goalId],
        commitment_ids: [commitmentId, unlistedCommitmentId, commitmentId],
        action_ids: [actionId, unlistedActionId, actionId],
        open_question_ids: [openQuestionId, unlistedOpenQuestionId, openQuestionId],
      };
      const expectedCanonicalizes = {
        goal_ids: [goalId],
        commitment_ids: [commitmentId],
        action_ids: [actionId],
        open_question_ids: [openQuestionId],
        // R2/R5: both supersede forms carry the compiler's fresh offer proof.
        action_selections: [
          {
            action_id: actionId,
            candidate_ids: [actionId],
            candidate_omitted_count: 0,
            self_entity_id: self,
          },
        ],
      };
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "supersede",
                id: original.id,
                replacement: {
                  state_key: original.state_key,
                  kind: "locked",
                  text: "The revised route.",
                  owner_entity_id: audience,
                  source_stream_entry_ids: [priorAllowedStreamEntryId],
                  ...(location === "replacement" ? { canonicalizes } : {}),
                },
                ...(location === "operation" ? { canonicalizes } : {}),
              },
            ],
          }),
        ],
      });

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        reconciliation: { actionRepository },
        canonicalizationCandidates: {
          goals: [canonicalizationCandidate({ id: goalId, text: "Settle the route." })],
          commitments: [
            canonicalizationCandidate({
              id: commitmentId,
              text: "Keep the route locked.",
              kind: "assistant_commitment",
              type: "promise",
              directive_family: "route",
              enforcement_class: "advisory",
            }),
          ],
          actions: [canonicalizationCandidate({ id: actionId, text: "Track the route." })],
          openQuestions: [
            canonicalizationCandidate({ id: openQuestionId, text: "Is the route final?" }),
          ],
        },
      });

      expect(llmClient.requests).toHaveLength(1);
      expect(patch.operations).toMatchObject([
        { type: "supersede", id: original.id, canonicalizes: expectedCanonicalizes },
      ]);
      expect(activeEntries()[0]?.canonicalizes).toEqual(expectedCanonicalizes);
      expect(actionRepository.get(actionId)).toMatchObject({
        state: "completed",
        description: "Track the route.",
      });
      expect(actionRepository.readUpdateHistory(actionId, 10).updates).toEqual([
        expect.objectContaining({
          text: "The revised route.",
          source_stream_entry_ids: [priorAllowedStreamEntryId],
          selection_audit: expect.objectContaining({
            candidate_ids: [actionId],
            chosen_action_id: actionId,
            shared_state_entry_id: activeEntries()[0]!.id,
          }),
        }),
      ]);
      expect(trace.events).toContainEqual({
        event: "shared_state.reconcile.completed",
        data: expect.objectContaining({
          unknown_ids: [
            { channel: "goal", id: unlistedGoalId },
            { channel: "commitment", id: unlistedCommitmentId },
            { channel: "action", id: unlistedActionId },
            { channel: "open_question", id: unlistedOpenQuestionId },
          ].map((unknownId) => ({
            ...unknownId,
            reason: "unknown_id",
            operationType: "supersede",
            operationIndex: 0,
          })),
        }),
      });
      expect(
        trace.events.filter(({ event }) => event === "shared_state.compile.completed"),
      ).toHaveLength(1);
      expect(
        trace.events
          .filter(({ event }) => event.startsWith("shared_state.compile.repair_"))
          .map(({ data }) => data.repair_kind),
      ).toEqual([]);
    },
  );

  it("supersedes an existing entry with a replacement entry", async () => {
    const firstSource = createStreamEntryId();
    const initial = repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "decision.route",
          kind: "locked",
          text: "Locked route order: Madrid 3 / SS 3 / Seville 4 / Granada 2",
          provenance_stream_entry_ids: [firstSource],
        },
      ],
      {
        lastCompiledStreamEntryId: firstSource,
      },
    );
    const oldEntryId = initial?.entries[0]?.id;

    expect(oldEntryId).toBeDefined();

    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "supersede",
              id: oldEntryId!,
              replacement: {
                kind: "locked",
                text: "Locked route order: Madrid 3 / SS 3 / Seville 4 / Granada 3",
                owner_entity_id: audience,
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [firstSource, priorAllowedStreamEntryId],
    });

    const artifact = repository.get(audience);
    const oldEntry = artifact?.entries.find((entry) => entry.id === oldEntryId);
    const replacement = artifact?.entries.find((entry) => entry.id !== oldEntryId);

    expect(artifact?.entries).toHaveLength(2);
    expect(oldEntry?.superseded_by_id).toBe(replacement?.id);
    expect(replacement).toMatchObject({
      kind: "locked",
      text: "Locked route order: Madrid 3 / SS 3 / Seville 4 / Granada 3",
      provenance_stream_entry_ids: [priorAllowedStreamEntryId],
    });
  });

  it.each(["pre_answer", "post_response"] as const)(
    "presents a locked correction target and applies the model's same-key supersede in %s",
    async (compilePass) => {
      const stateKey = "decision.migration";
      const originalText = "La migration a été exécutée.";
      const correctedText =
        "La migration est décidée pour la prochaine fenêtre; elle n'a pas encore été exécutée.";
      const originalSource = createStreamEntryId();
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: stateKey,
          kind: "locked",
          text: originalText,
          provenance_stream_entry_ids: [originalSource],
        },
      ])!.entries[0]!;
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "supersede",
                id: original.id,
                replacement: {
                  state_key: stateKey,
                  kind: "locked",
                  text: correctedText,
                  source_stream_entry_ids: [priorAllowedStreamEntryId],
                },
                // Correcting a shared-state row requires no goal/action canonicalization.
                canonicalizes: {},
              },
            ],
          }),
        ],
      });

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        compilePass,
        currentUserMessage: "Vérifions l'état de la migration.",
        promptVisibleLedger: `${priorAllowedStreamEntryId}: ${correctedText}`,
        ...(compilePass === "post_response"
          ? { assistantResponse: { streamEntryId: priorAllowedStreamEntryId, text: correctedText } }
          : {}),
        tracer: trace,
      });

      expect(llmClient.requests).toHaveLength(1);
      const request = llmClient.requests[0]!;
      const payload = JSON.parse(request.messages[0]!.content) as {
        previous_artifact_summary: SharedStatePromptSummary;
        existing_state_key_registry: Array<{ active_entry_ids: string[]; kinds: string[] }>;
      };
      expect(payload.previous_artifact_summary.active_entries_by_state_key[stateKey]).toEqual([
        original.id,
      ]);
      expect(payload.previous_artifact_summary.active_entries.locked).toEqual([
        expect.objectContaining({
          id: original.id,
          state_key: stateKey,
          kind: "locked",
          text: originalText,
          body_completeness: "full",
          disclosure_label: expect.objectContaining({ disclosure_class: "relationship_private" }),
        }),
      ]);
      expect(payload.existing_state_key_registry).toEqual([
        expect.objectContaining({ active_entry_ids: [original.id], kinds: ["locked"] }),
      ]);
      for (const tool of request.tools ?? []) {
        expect(JSON.stringify(tool.inputSchema)).toContain('"supersede"');
        expect(tool.description).toContain(
          "including locked entries; never add a correcting sibling",
        );
        expect(tool.description).toContain("never from a stated intention");
      }
      expect(patch.operations).toEqual([
        expect.objectContaining({ type: "supersede", id: original.id }),
      ]);
      const currentEntries = activeEntries();
      expect(currentEntries).toEqual([
        expect.objectContaining({
          state_key: stateKey,
          kind: "locked",
          text: correctedText,
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        }),
      ]);
      const artifact = repository.get(audience)!;
      expect(artifact.entries).toHaveLength(2);
      expect(artifact.entries.find((entry) => entry.id === original.id)).toMatchObject({
        text: originalText,
        superseded_by_id: currentEntries[0]!.id,
        provenance_stream_entry_ids: [originalSource],
        last_updated_stream_entry_ids: [priorAllowedStreamEntryId],
      });
      expect(trace.events).toContainEqual(
        expect.objectContaining({
          event: "shared_state.compile.completed",
          data: expect.objectContaining({
            applied: true,
            rejectedCount: 0,
            operation_counts_by_kind: { add: 0, update: 0, supersede: 1, prune: 0 },
          }),
        }),
      );
    },
  );

  it.each(
    (["omitted", "truncated", "full"] as const).flatMap((exposure) =>
      [false, true].map((sameKeyWrite) => ({ exposure, sameKeyWrite })),
    ),
  )(
    "checks cap evictions against exposure ($exposure, same-key write=$sameKeyWrite)",
    async ({ exposure, sameKeyWrite }) => {
      mockIncompleteCompileView();
      const previous = repository.upsert(
        audience,
        Array.from({ length: 40 }, (_, index) => ({
          type: "add" as const,
          state_key: `decision.lifecycle_${index}`,
          kind: "locked" as const,
          text: "規則の条件と例。".repeat(100),
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          created_at: 1_000 + index,
          last_updated_at: 1_000 + index,
          rank: index,
        })),
      )!;
      const original = previous.entries.find(
        (entry) => entry.state_key === "decision.lifecycle_0",
      )!;
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              ...(sameKeyWrite
                ? [
                    {
                      type: "add",
                      state_key: original.state_key,
                      kind: "tentative",
                      text: "Replacement",
                      new_key_reason: "Same key",
                      source_stream_entry_ids: [priorAllowedStreamEntryId],
                    },
                  ]
                : []),
              {
                type: "add",
                state_key: "boundary.access",
                kind: "locked",
                text: "Independent operation",
                new_key_reason: "Separate boundary",
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });
      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        previousArtifactSummaryOptions: {
          maxEntries: { locked: exposure === "omitted" ? 0 : 40 },
          maxEntryTextTokens: exposure === "truncated" ? 20 : 1_000,
          summaryTokenBudget: 100_000,
        },
      });
      const refused = exposure !== "full" && sameKeyWrite;
      const stored = repository.get(audience)!.entries;
      expect(stored.find((entry) => entry.id === original.id)).toEqual(
        refused ? original : undefined,
      );
      expect(activeEntries()).toHaveLength(40);
      expect(activeEntries()).toContainEqual(
        expect.objectContaining({ state_key: "boundary.access", text: "Independent operation" }),
      );
      expect(stored.some((entry) => entry.text === "Replacement")).toBe(sameKeyWrite && !refused);
      expect(llmClient.requests).toHaveLength(1);
      const completed = trace.events.find(
        ({ event }) => event === "shared_state.compile.completed",
      )!.data;
      expect(completed.rejections).toEqual(
        refused
          ? [
              expect.objectContaining({
                operation_index: 0,
                reason: "locked_target_not_fully_rendered",
                target_entry_id: original.id,
                state_key: original.state_key,
                target_exposure: exposure,
              }),
            ]
          : [],
      );
      expect(completed.prompt_exposure).toMatchObject({
        rows: expect.arrayContaining([
          expect.objectContaining({ id: original.id, completeness: exposure }),
        ]),
      });
    },
  );

  it.each(
    (["prune", "cap", "none"] as const).flatMap((removal) =>
      (["text_kind", "text", "kind", "owner", "canonicalizes", "none"] as const).map((write) => ({
        removal,
        write,
      })),
    ),
  )(
    "checks surviving same-key sibling writes (removal=$removal, write=$write)",
    async ({ removal, write }) => {
      mockIncompleteCompileView();
      const goalId = createGoalId();
      const previous = repository.upsert(audience, [
        ...Array.from({ length: removal === "cap" ? 39 : 1 }, (_, index) => ({
          type: "add" as const,
          state_key: `decision.lifecycle_${index}`,
          kind: "locked" as const,
          text: `Original rule ${index}`,
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          created_at: 1_000 + index,
          last_updated_at: 1_000 + index,
          rank: index,
        })),
        {
          type: "add",
          state_key: "decision.lifecycle_0",
          kind: write === "canonicalizes" ? "locked" : "tentative",
          text: "Existing sibling",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          created_at: 1_500,
          last_updated_at: 1_500,
          rank: 39,
        },
      ])!;
      const original = previous.entries.find((entry) => entry.text === "Original rule 0")!;
      const sibling = previous.entries.find((entry) => entry.text === "Existing sibling")!;
      const textWrite = write === "text" || write === "text_kind";
      const kindWrite = write === "kind" || write === "text_kind";
      const refused = removal !== "none" && (textWrite || kindWrite);
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              ...(removal === "prune" ? [{ type: "prune", id: original.id }] : []),
              ...(write === "none"
                ? []
                : [
                    {
                      type: "update",
                      id: sibling.id,
                      state_key: original.state_key,
                      ...(textWrite ? { text: "Updated sibling" } : {}),
                      ...(kindWrite ? { kind: "locked" } : {}),
                      ...(write === "owner" ? { owner_entity_id: audience } : {}),
                      ...(write === "canonicalizes"
                        ? { canonicalizes: { goal_ids: [goalId] } }
                        : {}),
                      source_stream_entry_ids: [priorAllowedStreamEntryId],
                    },
                  ]),
              {
                type: "add",
                state_key: "boundary.access",
                kind: "locked",
                text: "Independent operation",
                new_key_reason: "Separate boundary",
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });
      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        previousArtifactSummaryOptions: { maxEntries: { locked: 0 } },
        canonicalizationCandidates: {
          goals: [canonicalizationCandidate({ id: goalId, text: "Goal handle" })],
        },
      });
      const stored = repository.get(audience)!.entries;
      expect(stored.find((entry) => entry.id === original.id)).toEqual(
        refused || removal === "none" ? original : undefined,
      );
      const storedSibling = stored.find((entry) => entry.id === sibling.id)!;
      if (refused || write === "none") expect(storedSibling).toEqual(sibling);
      expect(storedSibling).toMatchObject({
        text: textWrite && !refused ? "Updated sibling" : sibling.text,
        kind: kindWrite && !refused ? "locked" : sibling.kind,
        owner_entity_id: write === "owner" ? audience : null,
        canonicalizes: { goal_ids: write === "canonicalizes" ? [goalId] : [] },
      });
      expect(activeEntries()).toContainEqual(
        expect.objectContaining({ state_key: "boundary.access", text: "Independent operation" }),
      );
      if (removal === "cap") expect(activeEntries()).toHaveLength(40);
      expect(llmClient.requests).toHaveLength(1);
      const completed = trace.events.find(
        ({ event }) => event === "shared_state.compile.completed",
      )!.data;
      expect(completed.applied).toBe(true);
      expect(completed.rejections).toEqual(
        refused
          ? (removal === "prune" ? [0, 1] : [0]).map((operation_index) =>
              expect.objectContaining({
                operation_index,
                operation_type: removal === "prune" && operation_index === 0 ? "prune" : "update",
                reason: "locked_target_not_fully_rendered",
                target_entry_id: original.id,
                state_key: original.state_key,
                target_exposure: "omitted",
              }),
            )
          : [],
      );
    },
  );

  it.each(
    (["omitted", "truncated", "full"] as const).flatMap((exposure) =>
      ["decision.rule", "archive.retired"].map((replacementKey) => ({ exposure, replacementKey })),
    ),
  )(
    "checks supersede + prune together ($exposure, replacement key=$replacementKey)",
    async ({ exposure, replacementKey }) => {
      mockIncompleteCompileView();
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.rule",
          kind: "locked",
          text: "規則の条件と例。".repeat(100),
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!.entries[0]!;
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "supersede",
                id: original.id,
                replacement: {
                  state_key: replacementKey,
                  kind: "locked",
                  text: "Replacement",
                  source_stream_entry_ids: [priorAllowedStreamEntryId],
                },
              },
              { type: "prune", id: original.id },
              {
                type: "add",
                state_key: "plan.meeting",
                kind: "live",
                text: "Independent operation",
                new_key_reason: "Separate plan",
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });
      const result = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        previousArtifactSummaryOptions: {
          maxEntries: { locked: exposure === "omitted" ? 0 : 1 },
          maxEntryTextTokens: exposure === "truncated" ? 20 : 1_000,
        },
      });
      const refused = exposure !== "full";
      expect(result.operations).toHaveLength(refused ? 1 : 3);
      expect(repository.get(audience)!.entries.find((entry) => entry.id === original.id)).toEqual(
        refused ? original : undefined,
      );
      expect(activeEntries()).toContainEqual(
        expect.objectContaining({ state_key: "plan.meeting" }),
      );
      expect(
        trace.events.find(({ event }) => event === "shared_state.compile.completed")!.data
          .rejections,
      ).toEqual(
        refused
          ? [0, 1].map((operation_index) =>
              expect.objectContaining({
                operation_index,
                reason: "locked_target_not_fully_rendered",
                target_entry_id: original.id,
                state_key: "decision.rule",
                target_exposure: exposure,
              }),
            )
          : [],
      );
    },
  );

  it.each(["omitted", "full"] as const)(
    "uses the changed H → M → S graph with %s history",
    async (exposure) => {
      mockIncompleteCompileView();
      const historicalId = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.history",
          kind: "locked",
          text: "Historical rule",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!.entries[0]!.id;
      const middleId = createSharedStateEntryId();
      repository.upsert(audience, [
        {
          type: "supersede",
          id: historicalId,
          replacement: {
            id: middleId,
            state_key: "observation.middle",
            kind: "live",
            text: "Middle",
            provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          },
          last_updated_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ]);
      const successorId = createSharedStateEntryId();
      const previous = repository.upsert(audience, [
        {
          type: "supersede",
          id: middleId,
          replacement: {
            id: successorId,
            state_key: "observation.successor",
            kind: "live",
            text: "Successor",
            provenance_stream_entry_ids: [priorAllowedStreamEntryId],
          },
          last_updated_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!;
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "supersede",
                id: middleId,
                replacement: {
                  state_key: "observation.middle",
                  kind: "live",
                  text: "Revised middle",
                  source_stream_entry_ids: [priorAllowedStreamEntryId],
                },
              },
              { type: "prune", id: successorId },
              {
                type: "add",
                state_key: "decision.history",
                kind: "locked",
                text: "New active rule",
                new_key_reason: "New active record",
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });
      const result = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        previousArtifactSummaryOptions:
          exposure === "omitted"
            ? { summaryTokenBudget: 1, maxEntries: { locked: 0, live: 0 } }
            : undefined,
      });
      expect(result.operations).toHaveLength(3);
      expect(repository.get(audience)!.entries.find((entry) => entry.id === historicalId)).toEqual(
        previous.entries.find((entry) => entry.id === historicalId),
      );
      expect(repository.get(audience)!.entries.some((entry) => entry.id === successorId)).toBe(
        false,
      );
      expect(activeEntries()).toContainEqual(
        expect.objectContaining({ state_key: "decision.history", text: "New active rule" }),
      );
      expect(llmClient.requests).toHaveLength(1);
      const completed = trace.events.find(
        ({ event }) => event === "shared_state.compile.completed",
      )!.data;
      expect(completed.rejections).toEqual([]);
      expect(completed.prompt_exposure).toMatchObject({
        rows: expect.arrayContaining([
          expect.objectContaining({ id: historicalId, completeness: exposure }),
        ]),
      });
    },
  );

  it.each([
    { exposure: "omitted", addKey: "decision.rule", refused: true },
    { exposure: "truncated", addKey: "decision.rule", refused: true },
    { exposure: "full", addKey: "decision.rule", refused: false },
    { exposure: "omitted", addKey: null, refused: false },
    { exposure: "omitted", addKey: "boundary.access", refused: false },
  ] as const)(
    "checks prune + add exposure ($exposure, key=$addKey)",
    async ({ exposure, addKey, refused }) => {
      mockIncompleteCompileView();
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.rule",
          kind: "locked",
          text: "規則の条件と例。".repeat(100),
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!.entries[0]!;
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          emitRawSharedStateArtifactPatchResponse({
            operations: [
              { type: "prune", id: original.id },
              ...(addKey === null
                ? []
                : [
                    {
                      type: "add",
                      state_key: addKey,
                      kind: "locked",
                      text: "Replacement",
                      new_key_reason: "Recreated record",
                      source_stream_entry_ids: [priorAllowedStreamEntryId],
                    },
                  ]),
              {
                type: "add",
                state_key: "plan.meeting",
                kind: "live",
                text: "Independent operation",
                new_key_reason: "Separate plan",
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });
      const result = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        previousArtifactSummaryOptions: {
          maxEntries: { locked: exposure === "omitted" ? 0 : 1 },
          maxEntryTextTokens: exposure === "truncated" ? 20 : 1_000,
        },
      });

      expect(llmClient.requests).toHaveLength(1);
      expect(result.operations).toHaveLength(refused ? 1 : addKey === null ? 2 : 3);
      const stored = repository.get(audience)!.entries;
      expect(stored.find((entry) => entry.id === original.id)).toEqual(
        refused ? original : undefined,
      );
      expect(stored).toContainEqual(
        expect.objectContaining({ state_key: "plan.meeting", text: "Independent operation" }),
      );
      if (!refused && addKey !== null)
        expect(stored).toContainEqual(
          expect.objectContaining({ state_key: addKey, text: "Replacement" }),
        );
      const completed = trace.events.find(
        ({ event }) => event === "shared_state.compile.completed",
      )!.data;
      expect(completed.applied).toBe(true);
      expect(completed.rejections).toEqual(
        refused
          ? [0, 1].map((operationIndex) =>
              expect.objectContaining({
                operation_index: operationIndex,
                reason: "locked_target_not_fully_rendered",
                target_entry_id: original.id,
                state_key: "decision.rule",
                target_exposure: exposure,
              }),
            )
          : [],
      );
    },
  );

  it.each(
    (["direct", "schema_repair", "patch_repair"] as const).flatMap((path) =>
      (["full", "truncated", "omitted"] as const).flatMap((completeness) =>
        (["update", "supersede"] as const).map((type) => ({ path, completeness, type })),
      ),
    ),
  )(
    "enforces and traces $completeness locked exposure for $type through $path",
    async ({ path, completeness, type }) => {
      mockIncompleteCompileView();
      const originalText = "規則：条件と例を引き継いでください。".repeat(70);
      const previous = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.rule",
          kind: "locked",
          text: originalText,
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!;
      const original = previous.entries[0]!;
      const replacement = {
        state_key: "decision.rule",
        kind: "locked",
        text: "別の本文。",
        source_stream_entry_ids: [priorAllowedStreamEntryId],
      };
      const replacingOperation =
        type === "update"
          ? { type, id: original.id, ...replacement }
          : { type, id: original.id, replacement };
      const validAdd = {
        type: "add",
        state_key: "plan.followup",
        kind: "live",
        text: "Independent operation",
        new_key_reason: "A separate planning record",
        source_stream_entry_ids: [priorAllowedStreamEntryId],
      };
      const trace = createTraceRecorder();
      const llmClient = new FakeLLMClient({
        responses: [
          ...(path === "schema_repair"
            ? [emitRawSharedStateArtifactPatchResponse({ operations: [{ type: "replace" }] })]
            : path === "patch_repair"
              ? [
                  emitRawSharedStateArtifactPatchResponse({
                    operations: [replacingOperation, { ...validAdd, new_key_reason: undefined }],
                  }),
                ]
              : []),
          emitRawSharedStateArtifactPatchResponse({
            operations: [replacingOperation, validAdd],
          }),
        ],
      });

      const result = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        compilePass: "post_response",
        previousArtifactSummaryOptions: {
          maxEntries: { locked: completeness === "omitted" ? 0 : 1 },
          maxEntryTextTokens: completeness === "truncated" ? 20 : 1_000,
        },
      });

      expect(result.operations).toHaveLength(completeness === "full" ? 2 : 1);
      expect(activeEntries()).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            state_key: "decision.rule",
            text: completeness === "full" ? replacement.text : originalText,
          }),
          expect.objectContaining({ state_key: "plan.followup", text: validAdd.text }),
        ]),
      );
      expect(llmClient.requests).toHaveLength(path === "direct" ? 1 : 2);
      if (path !== "direct") {
        expectSingleSuccessfulRepair(
          trace,
          path === "schema_repair" ? "schema_or_output_limit" : "patch_rejection",
        );
      }

      const calls = trace.events.filter(({ event }) => event === "llm_call.started");
      const prompt = JSON.parse(llmClient.requests.at(-1)!.messages[0]!.content) as {
        previous_artifact_summary: SharedStatePromptSummary;
      };
      const rendered = prompt.previous_artifact_summary.active_entries.locked[0];
      expect(rendered?.body_completeness).toBe(
        completeness === "omitted" ? undefined : completeness,
      );
      const expectedExposure = {
        artifact_version: previous.record_version,
        rows: [
          {
            id: original.id,
            state_key: "decision.rule",
            kind: "locked",
            original_chars: originalText.length,
            rendered_chars: rendered?.text.length ?? 0,
            completeness,
          },
        ],
        omitted_entry_ids: completeness === "omitted" ? [original.id] : [],
        budget: expect.objectContaining({
          decision: "within_budget",
          max_entry_text_tokens: completeness === "truncated" ? 20 : 1_000,
        }),
      };
      for (const call of calls) {
        expect(call.data).toMatchObject({
          model: baseInput(llmClient).model,
          previous_artifact_version: previous.record_version,
          prompt_exposure: expectedExposure,
          budget_decision: "within_warning_budget",
        });
      }
      const completed = trace.events.find(
        ({ event }) => event === "shared_state.compile.completed",
      )!;
      expect(completed.data).toMatchObject({
        model: baseInput(llmClient).model,
        previous_artifact_version: previous.record_version,
        prompt_exposure: expectedExposure,
        input_token_estimate: calls.at(-1)!.data.input_token_estimate,
        applied: true,
        rejectedCount: completeness === "full" ? 0 : 1,
      });
      if (completeness !== "full") {
        expect(completed.data.rejections).toEqual([
          expect.objectContaining({
            reason: "locked_target_not_fully_rendered",
            operation_type: type,
            target_entry_id: original.id,
            target_exposure: completeness,
          }),
        ]);
        const refusals = trace.events.filter(
          ({ event, data }) =>
            event === "shared_state.compile.degraded" &&
            data.reason === "locked_target_not_fully_rendered",
        );
        expect(refusals).toHaveLength(path === "patch_repair" ? 2 : 1);
        for (const refusal of refusals) {
          expect(refusal.data.prompt_exposure).toMatchObject(expectedExposure);
          expect(refusal.data.rejections).toEqual([
            expect.objectContaining({ targetEntryId: original.id, targetExposure: completeness }),
          ]);
        }
      }
      if (path === "schema_repair") {
        const heads = calls.at(-1)!.data.prompt as { messages: Array<{ head: string }> };
        expect(heads.messages).toHaveLength(2);
        expect(heads.messages[1]!.head).toContain("failed client-side schema validation");
        expect(calls[1]!.data.input_token_estimate as number).toBeGreaterThan(
          calls[0]!.data.input_token_estimate as number,
        );
      }
    },
  );

  it.each([false, true])(
    "gates bounded compile prompt heads per tracer sink (payloads=%s)",
    async (includePayloads) => {
      const payloadTrace = { ...createTraceRecorder(), includePayloads };
      const redactedTrace = { ...createTraceRecorder(), includePayloads: false };
      const llmClient = new FakeLLMClient({
        responses: [emitRawSharedStateArtifactPatchResponse({ operations: [] })],
      });
      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        currentUserMessage: "😀".repeat(5_000),
        tracer: new CompositeTracer([payloadTrace, redactedTrace]),
      });
      const data = payloadTrace.events.find(({ event }) => event === "llm_call.started")!.data;
      const redacted = redactedTrace.events.find(({ event }) => event === "llm_call.started")!.data;
      expect(redacted.prompt).toBeUndefined();
      expect(redacted.budget_decision).toBe("within_warning_budget");
      if (includePayloads) {
        const prompt = data.prompt as {
          system_head: string;
          messages: Array<{ head: string; original_chars: number }>;
          omitted_message_count: number;
        };
        expect(prompt.system_head).toHaveLength(2_000);
        expect(prompt.messages).toHaveLength(1);
        expect(prompt.messages[0]!.head.length).toBeLessThanOrEqual(2_000);
        const head = prompt.messages[0]!.head;
        expect(new TextDecoder().decode(new TextEncoder().encode(head))).toBe(head);
        expect(prompt.messages[0]!.original_chars).toBeGreaterThan(2_000);
        expect(prompt.omitted_message_count).toBe(0);
      } else {
        expect(data.prompt).toBeUndefined();
      }
    },
  );

  it("returns a traced validation outcome when every operation targets an omitted locked body", async () => {
    mockIncompleteCompileView();
    const previous = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.rule",
        kind: "locked",
        text: "Original rule",
        provenance_stream_entry_ids: [priorAllowedStreamEntryId],
      },
    ])!;
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitRawSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "update",
              id: previous.entries[0]!.id,
              state_key: "decision.rule",
              text: "Replacement",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });
    const result = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      previousArtifactSummaryOptions: { maxEntries: { locked: 0 } },
    });
    expect(result.operations).toEqual([]);
    expect(repository.get(audience)).toEqual(previous);
    expect(llmClient.requests).toHaveLength(1);
    expect(trace.events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          event: "shared_state.compile.completed",
          data: expect.objectContaining({
            applied: false,
            rejectionReasons: ["locked_target_not_fully_rendered"],
          }),
        }),
        expect.objectContaining({
          event: "shared_state.compile.degraded",
          data: expect.objectContaining({ reason: "all_operations_rejected" }),
        }),
      ]),
    );
  });

  it("skips gracefully when the LLM call fails", async () => {
    const onDegraded = vi.fn();
    const llmClient = new FakeLLMClient({
      responses: [throwingResponse],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      onDegraded,
    });

    expect(repository.get(audience)).toBeNull();
    expect(onDegraded).toHaveBeenCalledWith("llm_failed", expect.any(Error));
  });

  it("advances compile metadata and record version for a no-op compile", async () => {
    const initial = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.live",
        kind: "live",
        text: "Question: Granada pacing",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact(baseInput(llmClient));

    expect(repository.get(audience)?.record_version).toBe((initial?.record_version ?? 0) + 1);
    expect(repository.get(audience)?.last_compiled_stream_entry_id).toBe(currentStreamEntryId);
  });

  it("succeeds without degradation when all operations are dropped empty updates", async () => {
    const trace = createTraceRecorder();
    const onDegraded = vi.fn();
    const initial = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.route",
        kind: "live",
        text: "Madrid 3 is locked.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
      {
        type: "add",
        state_key: "decision.pacing",
        kind: "locked",
        text: "Keep the first leg short.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
      {
        type: "add",
        state_key: "decision.rooms",
        kind: "pending",
        text: "Room assignments are unresolved.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);
    const entries = repository.get(audience)?.entries ?? [];
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: entries.map((entry) => ({
            type: "update",
            id: entry.id,
            state_key: entry.state_key,
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          })),
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      onDegraded,
    });

    expect(patch.operations).toEqual([]);
    expect(onDegraded).not.toHaveBeenCalled();
    expect(repository.get(audience)?.record_version).toBe((initial?.record_version ?? 0) + 1);
    expect(repository.get(audience)?.entries).toHaveLength(3);
    expect(
      trace.events.filter((event) => event.event === "shared_state.compile.empty_update_dropped"),
    ).toHaveLength(3);
    expect(
      trace.events.some(
        (event) =>
          event.event === "shared_state.compile.degraded" && event.data.reason === "invalid_patch",
      ),
    ).toBe(false);
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          applied: false,
          operationCount: 0,
          rejectedCount: 0,
          update_checked_for_empty_count: 3,
          empty_update_attempted_count: 3,
          empty_update_dropped_count: 3,
          empty_update_repaired_count: 0,
        }),
      }),
    );
  });

  it("drops empty updates while applying other valid operations", async () => {
    const trace = createTraceRecorder();
    repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.route",
        kind: "live",
        text: "Madrid 3 is locked.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);
    const existing = repository.get(audience)?.entries[0];
    expect(existing).toBeDefined();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "update",
              id: existing?.id,
              state_key: existing?.state_key,
              text: existing?.text,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
            {
              type: "add",
              state_key: "decision.hotel",
              new_key_reason: "test fixture hotel decision",
              kind: "live",
              text: "Hotel selection is still open.",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });

    expect(patch.operations).toEqual([
      expect.objectContaining({
        type: "add",
        state_key: "decision.hotel",
      }),
    ]);
    expect(activeEntries()).toHaveLength(2);
    expect(
      trace.events.filter((event) => event.event === "shared_state.compile.empty_update_dropped"),
    ).toEqual([
      expect.objectContaining({
        data: expect.objectContaining({
          operation_index: 0,
          operation_id: existing?.id,
          state_key: "decision.route",
          field_presence: {
            kind: false,
            text: true,
            owner_entity_id: false,
            canonicalizes: false,
          },
        }),
      }),
    ]);
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          applied: true,
          operationCount: 1,
          rejectedCount: 0,
          update_checked_for_empty_count: 1,
          empty_update_attempted_count: 1,
          empty_update_dropped_count: 1,
          empty_update_repaired_count: 0,
        }),
      }),
    );
  });

  it("creates an empty artifact on a first no-op compile so later turns can delta from it", async () => {
    const firstSource = createStreamEntryId();
    const secondSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      currentUserStreamEntryId: firstSource,
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId],
    });

    const artifact = repository.get(audience);
    const ledger = evidenceLedger([
      ledgerEntry({ streamEntryId: firstSource, streamIndex: 0, text: "first no-op turn" }),
      ledgerEntry({ streamEntryId: secondSource, streamIndex: 1, text: "second turn" }),
    ]);
    const context = buildSharedStateLedgerPromptContext({
      ledger,
      previousArtifact: artifact,
      fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
      enabled: true,
      minTailPerSection: 1,
    });

    expect(artifact).toMatchObject({
      record_version: 1,
      last_compiled_stream_entry_id: firstSource,
      entries: [],
    });
    expect(context.ledgerMode).toBe("delta");
    expect(context.promptVisibleLedger).not.toContain("first no-op turn");
    expect(context.promptVisibleLedger).toContain("second turn");
  });

  it("advances no-op compile anchors so the next ledger delta starts after the no-op turn", async () => {
    const firstSource = createStreamEntryId();
    const secondSource = createStreamEntryId();
    const thirdSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "live",
              text: "Live shared-state decision",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
        emitSharedStateArtifactPatchResponse({ operations: [] }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      currentUserStreamEntryId: firstSource,
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId],
    });
    const afterFirst = repository.get(audience);

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      currentUserStreamEntryId: secondSource,
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId, firstSource],
    });

    const afterNoOp = repository.get(audience);
    const ledger = evidenceLedger([
      ledgerEntry({ streamEntryId: firstSource, streamIndex: 0, text: "first compile turn" }),
      ledgerEntry({ streamEntryId: secondSource, streamIndex: 1, text: "no-op compile turn" }),
      ledgerEntry({ streamEntryId: thirdSource, streamIndex: 2, text: "third compile turn" }),
    ]);
    const context = buildSharedStateLedgerPromptContext({
      ledger,
      previousArtifact: afterNoOp,
      fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
      enabled: true,
      minTailPerSection: 1,
    });

    expect(afterNoOp?.record_version).toBe((afterFirst?.record_version ?? 0) + 1);
    expect(afterNoOp?.last_compiled_stream_entry_id).toBe(secondSource);
    expect(context.ledgerMode).toBe("delta");
    expect(context.promptVisibleLedger).not.toContain("first compile turn");
    expect(context.promptVisibleLedger).not.toContain("no-op compile turn");
    expect(context.promptVisibleLedger).toContain("third compile turn");
  });

  it("rejects citations hidden by the delta-rendered ledger context", async () => {
    const trace = createTraceRecorder();
    const olderSource = createStreamEntryId();
    const anchorSource = createStreamEntryId();
    const deltaSource = createStreamEntryId();
    repository.upsert(audience, [], {
      lastCompiledStreamEntryId: anchorSource,
    });
    const ledger = evidenceLedger([
      ledgerEntry({ streamEntryId: olderSource, streamIndex: 0, text: "older hidden turn" }),
      ledgerEntry({ streamEntryId: anchorSource, streamIndex: 1, text: "anchor turn" }),
      ledgerEntry({ streamEntryId: deltaSource, streamIndex: 2, text: "visible delta turn" }),
    ]);
    const context = buildSharedStateLedgerPromptContext({
      ledger,
      previousArtifact: repository.get(audience),
      fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
      enabled: true,
      minTailPerSection: 1,
    });
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Hidden citation should not be accepted",
              owner_entity_id: audience,
              source_stream_entry_ids: [olderSource],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      currentUserStreamEntryId: deltaSource,
      promptVisibleLedger: context.promptVisibleLedger,
      previousArtifact: repository.get(audience),
      allowedSourceStreamEntryIds: context.visibleStreamEntryIds,
      tracer: trace,
      ledgerMode: context.ledgerMode,
    });

    expect(context.ledgerMode).toBe("delta");
    expect(context.visibleStreamEntryIds).toEqual([deltaSource]);
    expect(repository.get(audience)?.entries).toHaveLength(0);
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          rejectedCount: 1,
          rejectionReasons: ["disallowed_source_stream_entry_id"] satisfies JsonValue,
          rejections: [
            expect.objectContaining({
              operation_index: 0,
              operation_type: "add",
              entry_kind: "locked",
              reason: "disallowed_source_stream_entry_id",
              state_key: expect.stringContaining("decision.fixture_"),
              source_stream_entry_id: olderSource,
            }),
          ],
          applied: false,
        }),
      }),
    );
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.degraded",
        data: expect.objectContaining({
          reason: "all_operations_rejected",
          error: expect.stringContaining("disallowed_source_stream_entry_id"),
        }),
      }),
    );
  });

  it("keeps quarantined ledger entries visible while removing their stream ids from the source allow-list", () => {
    const quarantinedSource = createStreamEntryId();
    const trustedSource = createStreamEntryId();
    const ledger = evidenceLedger([
      ledgerEntry({
        streamEntryId: quarantinedSource,
        streamIndex: 0,
        text: "Quarantined context remains visible.",
        taint: "quarantined",
      }),
      ledgerEntry({
        streamEntryId: trustedSource,
        streamIndex: 1,
        text: "Trusted context remains citable.",
      }),
    ]);
    const context = buildSharedStateLedgerPromptContext({
      ledger,
      previousArtifact: null,
      fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
      enabled: true,
      minTailPerSection: 1,
      sourceTrustValidator: (streamEntryId) =>
        streamEntryId === quarantinedSource
          ? { allowed: false, reason: "quarantined" }
          : { allowed: true },
    });

    expect(context.ledgerMode).toBe("full_fallback");
    expect(context.visibleStreamEntryIds).toEqual([trustedSource]);
    expect(context.offLimitsSourceStreamEntryIds).toEqual([quarantinedSource]);
    expect(context.promptVisibleLedger).toContain("Quarantined context remains visible.");
    expect(context.promptVisibleLedger).toContain(quarantinedSource);
  });

  it("names the kind a refused operation asked for, not the kind anything landed with", async () => {
    const trace = createTraceRecorder();
    const olderSource = createStreamEntryId();
    const anchorSource = createStreamEntryId();
    const deltaSource = createStreamEntryId();
    repository.upsert(audience, [], {
      lastCompiledStreamEntryId: anchorSource,
    });
    const ledger = evidenceLedger([
      ledgerEntry({ streamEntryId: olderSource, streamIndex: 0, text: "older hidden turn" }),
      ledgerEntry({ streamEntryId: anchorSource, streamIndex: 1, text: "anchor turn" }),
      ledgerEntry({ streamEntryId: deltaSource, streamIndex: 2, text: "visible delta turn" }),
    ]);
    const context = buildSharedStateLedgerPromptContext({
      ledger,
      previousArtifact: repository.get(audience),
      fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
      enabled: true,
      minTailPerSection: 1,
    });
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "invalidated",
              text: "An earlier claim of mine that turned out to be false",
              owner_entity_id: audience,
              source_stream_entry_ids: [olderSource],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      currentUserStreamEntryId: deltaSource,
      promptVisibleLedger: context.promptVisibleLedger,
      previousArtifact: repository.get(audience),
      allowedSourceStreamEntryIds: context.visibleStreamEntryIds,
      tracer: trace,
      ledgerMode: context.ledgerMode,
    });

    // Nothing landed, so the store cannot answer what kind was asked for. If the trace does not
    // carry it either, a kind that was proposed and refused reads exactly like one the entity
    // never reached for -- which is a claim about its judgement, not about the gate.
    expect(repository.get(audience)?.entries ?? []).toHaveLength(0);
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          rejections: [
            expect.objectContaining({
              operation_index: 0,
              operation_type: "add",
              entry_kind: "invalidated",
              reason: "disallowed_source_stream_entry_id",
            }),
          ],
          applied: false,
        }),
      }),
    );
  });

  it("separates a citation barred as the current message from one that only fell out of the window", async () => {
    const olderSource = createStreamEntryId();
    const anchorSource = createStreamEntryId();
    const deltaSource = createStreamEntryId();
    const ledger = evidenceLedger([
      ledgerEntry({ streamEntryId: olderSource, streamIndex: 0, text: "older hidden turn" }),
      ledgerEntry({ streamEntryId: anchorSource, streamIndex: 1, text: "anchor turn" }),
      ledgerEntry({ streamEntryId: deltaSource, streamIndex: 2, text: "visible delta turn" }),
    ]);

    const compileCiting = async (citedSource: string): Promise<Record<string, unknown>> => {
      const trace = createTraceRecorder();
      repository.upsert(audience, [], { lastCompiledStreamEntryId: anchorSource });
      const context = buildSharedStateLedgerPromptContext({
        ledger,
        previousArtifact: repository.get(audience),
        fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
        enabled: true,
        minTailPerSection: 1,
      });
      const llmClient = new FakeLLMClient({
        responses: [
          emitSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "add",
                kind: "locked",
                text: "A durable claim citing a source the gate refuses",
                owner_entity_id: audience,
                source_stream_entry_ids: [citedSource],
              },
            ],
          }),
        ],
      });

      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        currentUserStreamEntryId: deltaSource,
        promptVisibleLedger: context.promptVisibleLedger,
        previousArtifact: repository.get(audience),
        allowedSourceStreamEntryIds: context.visibleStreamEntryIds.filter(
          (streamEntryId) => streamEntryId !== deltaSource,
        ),
        offLimitsSourceStreamEntryIds: [deltaSource],
        tracer: trace,
        ledgerMode: context.ledgerMode,
      });

      const completed = trace.events.find(
        (event) => event.event === "shared_state.compile.completed",
      );
      return (
        (completed?.data as unknown as { rejections: Record<string, unknown>[] }).rejections[0] ??
        {}
      );
    };

    // Both refusals carry the same reason, so without the barrier a window that moved reads as a
    // boundary that held -- the first is permanent for this turn, the second citable again as soon
    // as the ledger shows the id.
    expect(await compileCiting(deltaSource)).toMatchObject({
      reason: "disallowed_source_stream_entry_id",
      disallowed_citation_barrier: "off_limits",
    });
    expect(await compileCiting(olderSource)).toMatchObject({
      reason: "disallowed_source_stream_entry_id",
      disallowed_citation_barrier: "not_eligible",
    });
  });

  it("marks citation-guard rejections for quarantined stream ids with source trust details", async () => {
    const trace = createTraceRecorder();
    const quarantinedSource = createStreamEntryId();
    const trustedSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Canonical decision from an off-limits source",
              owner_entity_id: audience,
              source_stream_entry_ids: [quarantinedSource],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      promptVisibleLedger: "Trusted context and off-limits context are both visible.",
      allowedSourceStreamEntryIds: [trustedSource],
      offLimitsSourceStreamEntryIds: [quarantinedSource],
      sourceTrustValidator: (streamEntryId) =>
        streamEntryId === quarantinedSource
          ? { allowed: false, reason: "quarantined" }
          : { allowed: true },
      tracer: trace,
    });

    const requestPayload = JSON.parse(String(llmClient.requests[0]?.messages[0]?.content)) as {
      source_trust?: unknown;
    };
    const completed = trace.events.find(
      (event) => event.event === "shared_state.compile.completed",
    );

    expect(repository.get(audience)?.entries ?? []).toHaveLength(0);
    expect(requestPayload.source_trust).toEqual({
      citation_eligible_source_stream_entry_id_count: 1,
      citation_eligible_source_stream_entry_ids: [trustedSource],
      off_limits_source_stream_entry_ids: [quarantinedSource],
    });
    expect(completed?.data).toEqual(
      expect.objectContaining({
        rejectedCount: 1,
        rejectionReasons: ["quarantined_source_stream_entry_id"] satisfies JsonValue,
        source_trust_rejections: [
          {
            operation_index: 0,
            operation_type: "add",
            source_stream_entry_id: quarantinedSource,
            source_trust_reason: "quarantined",
          },
        ] satisfies JsonValue,
      }),
    );
  });

  it("does not re-allow the current user turn through relational-slot evidence", async () => {
    const trace = createTraceRecorder();
    const trustedSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Current user sourced decision",
              owner_entity_id: audience,
              source_stream_entry_ids: [currentStreamEntryId],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [trustedSource],
      offLimitsSourceStreamEntryIds: [currentStreamEntryId],
      relationalSlotsContext: [
        {
          id: createRelationalSlotId(),
          subject_entity_id: alice,
          slot_key: "context.current_turn",
          value: "current turn",
          state: "established",
          evidence_stream_entry_ids: [currentStreamEntryId],
          contradicted_by_stream_entry_ids: [],
          alternate_values: [],
        },
      ],
      sourceTrustValidator: () => ({ allowed: true }),
      tracer: trace,
    });

    const requestPayload = JSON.parse(String(llmClient.requests[0]?.messages[0]?.content)) as {
      source_trust?: unknown;
    };
    const completed = trace.events.find(
      (event) => event.event === "shared_state.compile.completed",
    );

    expect(repository.get(audience)?.entries ?? []).toHaveLength(0);
    expect(requestPayload.source_trust).toEqual({
      citation_eligible_source_stream_entry_id_count: 1,
      citation_eligible_source_stream_entry_ids: [trustedSource],
      off_limits_source_stream_entry_ids: [currentStreamEntryId],
    });
    expect(completed?.data).toEqual(
      expect.objectContaining({
        rejectedCount: 1,
        rejectionReasons: ["disallowed_source_stream_entry_id"] satisfies JsonValue,
      }),
    );
  });

  it("does not re-allow the current user turn even when it appears in allowedSourceStreamEntryIds directly", async () => {
    const trace = createTraceRecorder();
    const trustedSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Current user sourced decision",
              owner_entity_id: audience,
              source_stream_entry_ids: [currentStreamEntryId],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [trustedSource, currentStreamEntryId],
      offLimitsSourceStreamEntryIds: [currentStreamEntryId],
      sourceTrustValidator: () => ({ allowed: true }),
      tracer: trace,
    });

    const requestPayload = JSON.parse(String(llmClient.requests[0]?.messages[0]?.content)) as {
      source_trust?: unknown;
    };
    const completed = trace.events.find(
      (event) => event.event === "shared_state.compile.completed",
    );

    expect(repository.get(audience)?.entries ?? []).toHaveLength(0);
    expect(requestPayload.source_trust).toEqual({
      citation_eligible_source_stream_entry_id_count: 1,
      citation_eligible_source_stream_entry_ids: [trustedSource],
      off_limits_source_stream_entry_ids: [currentStreamEntryId],
    });
    expect(completed?.data).toEqual(
      expect.objectContaining({
        rejectedCount: 1,
        rejectionReasons: ["disallowed_source_stream_entry_id"] satisfies JsonValue,
      }),
    );
  });

  it("advances safe prefilter skip markers so the next ledger delta starts after the skip turn", async () => {
    const firstSource = createStreamEntryId();
    const skippedSource = createStreamEntryId();
    const thirdSource = createStreamEntryId();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "live",
              text: "Live shared-state decision",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      currentUserStreamEntryId: firstSource,
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId],
    });

    const afterFirst = repository.get(audience);
    const skipped = advanceSharedStateCompileSkipAnchor({
      repository,
      audienceEntityId: audience,
      previousArtifact: afterFirst,
      currentUserStreamEntryId: skippedSource,
      nowMs: clock.now(),
    });
    const ledger = evidenceLedger([
      ledgerEntry({ streamEntryId: firstSource, streamIndex: 0, text: "first compile turn" }),
      ledgerEntry({ streamEntryId: skippedSource, streamIndex: 1, text: "skipped closure turn" }),
      ledgerEntry({ streamEntryId: thirdSource, streamIndex: 2, text: "third compile turn" }),
    ]);
    const context = buildSharedStateLedgerPromptContext({
      ledger,
      previousArtifact: skipped.artifact,
      fullPromptVisibleLedger: renderEvidenceLedger(ledger) ?? "",
      enabled: true,
      minTailPerSection: 1,
    });

    expect(skipped.advanced).toBe(true);
    expect(skipped.artifact?.record_version).toBe((afterFirst?.record_version ?? 0) + 1);
    expect(skipped.artifact?.last_compiled_stream_entry_id).toBe(skippedSource);
    expect(context.ledgerMode).toBe("delta");
    expect(context.promptVisibleLedger).not.toContain("first compile turn");
    expect(context.promptVisibleLedger).not.toContain("skipped closure turn");
    expect(context.promptVisibleLedger).toContain("third compile turn");
  });

  it("sends a labeled summarized previous artifact instead of the full artifact JSON", async () => {
    const initial = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.live.old",
        kind: "live",
        text: "Old live shared-state decision",
        owner_entity_id: alice,
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);
    const oldEntryId = initial?.entries[0]?.id;

    expect(oldEntryId).toBeDefined();

    repository.upsert(audience, [
      {
        type: "supersede",
        id: oldEntryId!,
        replacement: {
          state_key: "decision.live",
          kind: "live",
          text: "Live shared-state decision",
          owner_entity_id: alice,
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
        last_updated_stream_entry_ids: [priorAllowedStreamEntryId],
      },
    ]);
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact(baseInput(llmClient));

    const prompt = JSON.parse(llmClient.requests[0]?.messages[0]?.content ?? "{}") as {
      previous_artifact?: unknown;
      previous_artifact_summary?: {
        active_entries?: {
          live?: Array<{
            id: string;
            text: string;
            disclosure?: string;
            disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
          }>;
        };
        active_entries_by_state_key?: Record<string, string[]>;
        recent_superseded?: Array<{
          text: string;
          disclosure?: string;
          disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
        }>;
      };
    };
    const activeSummary = prompt.previous_artifact_summary?.active_entries?.live?.[0];
    const supersededSummary = prompt.previous_artifact_summary?.recent_superseded?.[0];

    expect(prompt.previous_artifact).toBeUndefined();
    expect(prompt.previous_artifact_summary?.active_entries?.live).toEqual([
      expect.objectContaining({
        state_key: "decision.live",
        text: "Live shared-state decision",
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
          private_to_entity_ids: expect.arrayContaining([audience, alice]),
        }),
      }),
    ]);
    expect(activeSummary?.disclosure).toContain("disclosure_class=relationship_private");
    expect(activeSummary?.disclosure_label?.disclosure_class).not.toBe("public");
    expect(supersededSummary).toMatchObject({
      text: "Old live shared-state decision",
      disclosure_label: expect.objectContaining({
        disclosure_class: "relationship_private",
        private_to_entity_ids: expect.arrayContaining([audience, alice]),
      }),
    });
    expect(supersededSummary?.disclosure).toContain("disclosure_class=relationship_private");
    expect(supersededSummary?.disclosure_label?.disclosure_class).not.toBe("public");
    expect(prompt.previous_artifact_summary?.active_entries_by_state_key).toMatchObject({
      "decision.live": [activeSummary!.id],
    });
  });

  it("renders every active state_key in a prominent registry before the artifact summary", async () => {
    repository.upsert(audience, [
      {
        type: "add",
        state_key: "observation.nora.video_call_repeated_question",
        kind: "live",
        text: "The active observation thread is preserved.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
      {
        type: "add",
        state_key: "decision.architecture.api_boundary",
        kind: "pending",
        text: "The active pending decision is preserved.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      previousArtifactSummaryOptions: {
        maxEntries: {
          live: 0,
        },
      },
    });

    const promptContent = llmClient.requests[0]?.messages[0]?.content ?? "{}";
    const prompt = JSON.parse(promptContent) as {
      existing_state_key_registry?: Array<{
        state_key: string;
        bucket: string;
        active_entry_ids: string[];
        active_entry_count: number;
        kinds: SharedStateEntryKind[];
        most_recent_update_at: number;
        most_recent_stream_entry_id: string | null;
      }>;
      previous_artifact_summary?: {
        active_entries?: {
          live?: Array<{ text: string }>;
          pending?: Array<{ text: string }>;
        };
      };
    };

    expect(promptContent.indexOf('"existing_state_key_registry"')).toBeLessThan(
      promptContent.indexOf('"previous_artifact_summary"'),
    );
    expect(prompt.existing_state_key_registry).toEqual([
      expect.objectContaining({
        state_key: "decision.architecture.api_boundary",
        bucket: "decision.architecture",
        active_entry_count: 1,
        kinds: ["pending"],
        active_entry_ids: [expect.any(String)],
        most_recent_update_at: expect.any(Number),
        most_recent_stream_entry_id: currentStreamEntryId,
      }),
      expect.objectContaining({
        state_key: "observation.nora.video_call_repeated_question",
        bucket: "observation.nora",
        active_entry_count: 1,
        kinds: ["live"],
        active_entry_ids: [expect.any(String)],
        most_recent_update_at: expect.any(Number),
        most_recent_stream_entry_id: currentStreamEntryId,
      }),
    ]);
    expect(prompt.previous_artifact_summary?.active_entries?.live).toEqual([]);
    expect(prompt.previous_artifact_summary?.active_entries?.pending).toEqual([]);
  });

  it("names which registry ids the summary still gives a body to", async () => {
    repository.upsert(audience, [
      {
        type: "add",
        state_key: "observation.nora.video_call_repeated_question",
        kind: "live",
        text: "The active observation thread is preserved.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);

    const registryFor = async (summaryOptions?: {
      maxEntries: Partial<Record<SharedStateEntryKind, number>>;
    }): Promise<{ active_entry_ids: string[]; text_visible_entry_ids: string[] | null }> => {
      const llmClient = new FakeLLMClient({
        responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
      });

      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        ...(summaryOptions === undefined ? {} : { previousArtifactSummaryOptions: summaryOptions }),
      });

      const prompt = JSON.parse(String(llmClient.requests[0]?.messages[0]?.content)) as {
        existing_state_key_registry?: Array<{
          state_key: string;
          active_entry_ids: string[];
          text_visible_entry_ids: string[] | null;
        }>;
      };

      return prompt.existing_state_key_registry?.[0]!;
    };

    // Registry visibility describes body presence. Locked text replacement additionally
    // requires full exposure; this live row retains the existing write behavior.
    const withBody = await registryFor();
    expect(withBody.text_visible_entry_ids).toEqual(withBody.active_entry_ids);

    const withoutBody = await registryFor({ maxEntries: { live: 0 } });
    expect(withoutBody.active_entry_ids).toEqual(withBody.active_entry_ids);
    expect(withoutBody.text_visible_entry_ids).toEqual([]);
  });

  it("exposes and rewrites the theoretical hard-cap maximum of 40 locked rows while warning once", async () => {
    const config = DEFAULT_CONFIG.generation.evidenceLedger.decisionArtifact;
    const previous = repository.upsert(
      audience,
      Array.from({ length: config.maxActiveEntries }, (_, index) => ({
        type: "add" as const,
        state_key: `decision.rule_${index}`,
        kind: "locked" as const,
        text: "x".repeat(config.maxLockedEntryTextChars),
        provenance_stream_entry_ids: [priorAllowedStreamEntryId],
      })),
    )!;
    const target = previous.entries[0]!;
    const shortenedText = "Shortened locked decision.";
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "update",
              id: target.id,
              state_key: target.state_key,
              text: shortenedText,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });
    const trace = createTraceRecorder();
    const result = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      lifecycle: config,
      maxLockedEntryTextChars: config.maxLockedEntryTextChars,
      previousArtifactSummaryOptions: config.previousArtifactSummary,
    });

    expect(llmClient.requests).toHaveLength(1);
    const prompt = JSON.parse(llmClient.requests[0]!.messages[0]!.content) as {
      previous_artifact_summary: SharedStatePromptSummary;
    };
    const summary = prompt.previous_artifact_summary;
    expect(summary.active_entries.locked).toHaveLength(config.maxActiveEntries);
    for (const entry of previous.entries) {
      expect(summary.active_entries.locked).toContainEqual(
        expect.objectContaining({ id: entry.id, text: entry.text, body_completeness: "full" }),
      );
    }
    const summaryTokens = estimatePromptTokens(JSON.stringify(summary));
    expect(summaryTokens).toBeGreaterThan(SHARED_STATE_PROMPT_WARNING_TOKEN_THRESHOLD);
    const warnings = trace.events.filter(
      (event) =>
        event.event === "shared_state.compile.degraded" &&
        event.data.reason === "prompt_over_budget",
    );
    expect(warnings).toHaveLength(1);
    expect(warnings[0]!.data).toMatchObject({
      budget_decision: "warn_only_prompt_unchanged",
      input_token_budget: SHARED_STATE_PROMPT_WARNING_TOKEN_THRESHOLD,
      breakdown: { previous_artifact_summary: summaryTokens },
    });
    expect(warnings[0]!.data.input_token_estimate).toBeGreaterThan(summaryTokens);
    expect(result.operations).toHaveLength(1);
    expect(activeEntries()).toHaveLength(config.maxActiveEntries);
    expect(activeEntries()).toContainEqual(
      expect.objectContaining({ id: target.id, text: shortenedText }),
    );
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          applied: true,
          rejectedCount: 0,
          rejectionReasons: [],
          input_token_estimate: warnings[0]!.data.input_token_estimate,
          artifact_pruned_entry_count_this_turn: 0,
        }),
      }),
    );
  });

  it("warns when the compiler input estimate exceeds the prompt budget", async () => {
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      promptVisibleLedger: "large ledger entry ".repeat(180_000),
      tracer: trace,
      ledgerMode: "delta",
    });

    const warning = trace.events.find((event) => event.event === "shared_state.compile.degraded");
    const completed = trace.events.find(
      (event) => event.event === "shared_state.compile.completed",
    );

    expect(warning).toBeDefined();
    expect(warning?.data.ledger_mode).toBe("delta");
    expect(warning?.data.model).toBe(baseInput(llmClient).model);
    expect(warning?.data.budget_decision).toBe("warn_only_prompt_unchanged");
    expect(warning?.data.previous_artifact_version).toBeNull();
    expect(warning?.data.prompt_exposure).toBeNull();
    expect(JSON.parse(llmClient.requests[0]!.messages[0]!.content).prompt_visible_ledger).toBe(
      "large ledger entry ".repeat(180_000),
    );
    expect(typeof warning?.data.input_token_estimate).toBe("number");
    expect(warning?.data.input_token_estimate as number).toBeGreaterThan(35_000);
    expect(warning?.data.breakdown).toEqual(
      expect.objectContaining({
        prompt_visible_ledger: expect.any(Number),
      }),
    );
    expect(completed?.data).toEqual(
      expect.objectContaining({
        ledger_mode: "delta",
        input_token_estimate: warning?.data.input_token_estimate,
      }),
    );
  });

  it("repairs an invalid compiler payload once and applies the corrected patch", async () => {
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitRawSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "replace",
              text: "Invalid operation type",
            },
          ],
        }),
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "live",
              text: "Corrected live shared-state entry",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });
    const repairPrompt = String(llmClient.requests[1]?.messages.at(-1)?.content);

    expect(llmClient.requests).toHaveLength(2);
    expect(repairPrompt).toContain("failed client-side schema validation");
    expect(repairPrompt).toContain("operations.0.type");
    expect(repairPrompt).toContain('"type":"replace"');
    expect(patch.operations).toHaveLength(1);
    expect(activeEntries().map((entry) => entry.text)).toContain(
      "Corrected live shared-state entry",
    );
    expectSingleSuccessfulRepair(trace, "schema_or_output_limit");
    expect(trace.events.map((event) => event.event)).toEqual(
      expect.arrayContaining([
        "llm_call.schema_repair.attempted",
        "llm_call.schema_repair.succeeded",
      ]),
    );
  });

  it.each([
    ...(["schema", "output_limit", "patch"] as const).flatMap((firstFailure) =>
      (["success", "rejected", "schema_error"] as const).map((lastResult) => ({
        firstFailure,
        lastResult,
      })),
    ),
    ...(["schema", "output_limit", "patch", "patch_output_limit"] as const).map((firstFailure) => ({
      firstFailure,
      lastResult: "transport_error" as const,
    })),
    ...(["success", "output_limit"] as const).map((lastResult) => ({
      firstFailure: "patch_output_limit" as const,
      lastResult,
    })),
  ])(
    "uses independent repair budgets after $firstFailure, ending in $lastResult without a fourth call",
    async ({ firstFailure, lastResult }) => {
      const previous = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.project.release_order",
          kind: "locked",
          text: "Original release order.",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!;
      const original = previous.entries[0]!;
      const independentAdd = {
        type: "add",
        state_key: "agenda.review",
        kind: "live",
        text: "Schedule the review.",
        new_key_reason: "A separate review agenda.",
        source_stream_entry_ids: [priorAllowedStreamEntryId],
      };
      const supersede = {
        type: "supersede",
        id: original.id,
        replacement: {
          state_key: original.state_key,
          kind: "locked",
          text: "Revised release order.",
          source_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      };
      const rejectedResponse = emitRawSharedStateArtifactPatchResponse({
        operations: [
          {
            type: "add",
            state_key: "decision.project.release_order.reconfirmed",
            kind: "live",
            text: "Reconfirmed release order.",
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
          {
            ...supersede,
            replacement: { ...supersede.replacement, text: "x".repeat(4_304) },
          },
          independentAdd,
        ],
      });
      const validResponse = emitRawSharedStateArtifactPatchResponse({
        operations: [supersede, independentAdd],
      });
      const cutResponse = { ...validResponse, stop_reason: "max_tokens" };
      const schemaErrorResponse = emitRawSharedStateArtifactPatchResponse({
        operations: [{ type: "replace" }],
      });
      const unexpectedFourthCall = vi.fn(throwingResponse);
      const patchFirst = firstFailure === "patch" || firstFailure === "patch_output_limit";
      const finalResponses = {
        success: validResponse,
        rejected: rejectedResponse,
        schema_error: schemaErrorResponse,
        transport_error: throwingResponse,
        output_limit: cutResponse,
      };
      const llmClient = new FakeLLMClient({
        responses: [
          patchFirst
            ? rejectedResponse
            : firstFailure === "schema"
              ? schemaErrorResponse
              : cutResponse,
          patchFirst
            ? firstFailure === "patch"
              ? schemaErrorResponse
              : cutResponse
            : rejectedResponse,
          finalResponses[lastResult],
          unexpectedFourthCall,
        ],
      });
      const trace = createTraceRecorder();
      const onDegraded = vi.fn();

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        onDegraded,
      });

      expect(llmClient.requests).toHaveLength(3);
      expect(unexpectedFourthCall).not.toHaveBeenCalled();
      const rejectionRepairIndex = patchFirst ? 1 : 2;
      const repairPrompt = llmClient.requests[rejectionRepairIndex]!.messages[0]!.content;
      expect(repairPrompt).toContain("appears to cover the same thread");
      expect(repairPrompt).toContain("state_key=decision.project.release_order.reconfirmed");
      expect(repairPrompt).toContain("locked_text_too_long");
      expect(repairPrompt).toContain("4304 UTF-16 code units; maximum 4000");
      if (firstFailure === "output_limit" || firstFailure === "patch_output_limit") {
        const outputLimitRetryIndex = patchFirst ? 2 : 1;
        expect(llmClient.requests[outputLimitRetryIndex]!.messages.at(-1)!.content).toBe(
          `Your previous output reached the limit of ${UNKNOWN_MODEL_OUTPUT_TOKEN_CAP} output tokens, and nothing from it was stored. Emit a complete patch that fits: the operations that matter most, each text as short as accuracy allows. An operation you leave out is not queued for a later compile.`,
        );
      } else {
        const schemaRetryIndex = firstFailure === "patch" ? 2 : 1;
        expect(llmClient.requests[schemaRetryIndex]!.messages.at(-1)!.content).toContain(
          "failed client-side schema validation",
        );
      }
      if (lastResult === "success") {
        expect(patch.operations).toHaveLength(2);
        expect(activeEntries().map((entry) => entry.text)).toEqual([
          supersede.replacement.text,
          independentAdd.text,
        ]);
        expect(
          repository.get(audience)?.entries.find((entry) => entry.id === original.id),
        ).toMatchObject({ superseded_by_id: activeEntries()[0]!.id });
        expect(onDegraded).not.toHaveBeenCalled();
      } else {
        expect(patch.operations).toEqual([]);
        expect(repository.get(audience)).toEqual(previous);
        expect(onDegraded).toHaveBeenCalledWith(
          lastResult === "rejected"
            ? "invalid_patch"
            : lastResult === "schema_error" || firstFailure === "patch"
              ? "invalid_payload"
              : "llm_failed",
          expect.any(Error),
        );
        expect(onDegraded).toHaveBeenCalledTimes(1);
      }
      const completed = trace.events.filter(
        ({ event }) => event === "shared_state.compile.completed",
      );
      expect(completed).toHaveLength(1);
      expect(completed[0]!.data).toMatchObject({
        operationCount: lastResult === "success" ? 2 : 0,
        applied: lastResult === "success",
      });
      const patchOutcome = lastResult === "success" ? "succeeded" : "failed";
      const retryOutcome =
        lastResult === "success" || lastResult === "rejected" ? "succeeded" : "failed";
      expect(
        trace.events
          .filter(({ event }) => event.startsWith("shared_state.compile.repair_"))
          .map(({ event, data }) => ({ event, repair_kind: data.repair_kind })),
      ).toEqual(
        (patchFirst
          ? [
              ["attempted", "patch_rejection"],
              ["attempted", "schema_or_output_limit"],
              [retryOutcome, "schema_or_output_limit"],
              [patchOutcome, "patch_rejection"],
            ]
          : [
              ["attempted", "schema_or_output_limit"],
              ["succeeded", "schema_or_output_limit"],
              ["attempted", "patch_rejection"],
              [patchOutcome, "patch_rejection"],
            ]
        ).map(([status, repairKind]) => ({
          event: `shared_state.compile.repair_${status}`,
          repair_kind: repairKind,
        })),
      );
    },
  );

  it.each([
    { position: "first call", firstFailure: null, reason: "llm_failed" },
    { position: "schema retry", firstFailure: "schema", reason: "invalid_payload" },
    { position: "output-limit retry", firstFailure: "output_limit", reason: "llm_failed" },
    { position: "rejection repair", firstFailure: "patch", reason: "llm_failed" },
  ] as const)(
    "keeps the previous artifact after transport failure on the $position",
    async ({ firstFailure, reason }) => {
      const previous = repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.existing",
          kind: "locked",
          text: "Preserve the existing decision.",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ])!;
      const proposedResponse = emitRawSharedStateArtifactPatchResponse({
        operations: [
          {
            type: "add",
            state_key: "decision.new",
            kind: "live",
            text: "A new decision missing its new-key reason.",
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
          {
            type: "add",
            state_key: "agenda.review",
            kind: "live",
            text: "This otherwise valid operation must also be discarded.",
            new_key_reason: "A separate review agenda.",
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
        ],
      });
      const transportFailure = vi.fn(throwingResponse);
      const unexpectedNextCall = vi.fn(throwingResponse);
      const llmClient = new FakeLLMClient({
        responses: [
          ...(firstFailure === null
            ? []
            : [
                firstFailure === "schema"
                  ? emitRawSharedStateArtifactPatchResponse({})
                  : firstFailure === "output_limit"
                    ? { ...proposedResponse, stop_reason: "max_tokens" }
                    : proposedResponse,
              ]),
          transportFailure,
          unexpectedNextCall,
        ],
      });
      const trace = createTraceRecorder();
      const onDegraded = vi.fn();

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        tracer: trace,
        onDegraded,
      });

      expect(llmClient.requests).toHaveLength(firstFailure === null ? 1 : 2);
      expect(transportFailure).toHaveBeenCalledTimes(1);
      expect(unexpectedNextCall).not.toHaveBeenCalled();
      expect(patch.operations).toEqual([]);
      expect(repository.get(audience)).toEqual(previous);
      expect(onDegraded).toHaveBeenCalledTimes(1);
      expect(onDegraded).toHaveBeenCalledWith(reason, expect.any(Error));
      const completed = trace.events.filter(
        ({ event }) => event === "shared_state.compile.completed",
      );
      expect(completed).toHaveLength(1);
      expect(completed[0]!.data).toMatchObject({ operationCount: 0, applied: false });
      expect(
        trace.events
          .filter(({ event }) => event.startsWith("shared_state.compile.repair_"))
          .map(({ event, data }) => ({ event, repair_kind: data.repair_kind })),
      ).toEqual(
        firstFailure === null
          ? []
          : ["attempted", "failed"].map((status) => ({
              event: `shared_state.compile.repair_${status}`,
              repair_kind: firstFailure === "patch" ? "patch_rejection" : "schema_or_output_limit",
            })),
      );
    },
  );

  it("repairs live adds that exceed the per-key active-entry cap", async () => {
    const firstSource = createStreamEntryId();
    const secondSource = createStreamEntryId();
    repository.upsert(audience, [
      {
        type: "add",
        state_key: "observation.recurring",
        kind: "live",
        text: "Live observation cluster A",
        owner_entity_id: audience,
        provenance_stream_entry_ids: [firstSource],
        created_at: 1_000,
        last_updated_at: 1_000,
        rank: 0,
      },
      {
        type: "add",
        state_key: "observation.recurring",
        kind: "live",
        text: "Live observation cluster B",
        owner_entity_id: audience,
        provenance_stream_entry_ids: [secondSource],
        created_at: 1_100,
        last_updated_at: 1_100,
        rank: 1,
      },
    ]);
    const targetEntryId = activeEntries()[1]?.id;
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              state_key: "observation.recurring",
              kind: "live",
              text: "Third parallel live observation",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "update",
              id: targetEntryId,
              state_key: "observation.recurring",
              text: "Merged recurring observation cluster",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      lifecycle: {
        maxLiveEntriesPerKey: 2,
      },
    });
    const repairPayload = JSON.parse(String(llmClient.requests[1]?.messages[0]?.content)) as {
      additional_prompt_sections?: string[];
    };

    expect(targetEntryId).toBeDefined();
    expect(llmClient.requests).toHaveLength(2);
    expect(repairPayload.additional_prompt_sections?.[0]).toContain(
      "structural shared-state constraints",
    );
    expect(repairPayload.additional_prompt_sections?.[0]).toContain("observation.recurring");
    expect(patch.operations).toEqual([
      expect.objectContaining({
        type: "update",
        id: targetEntryId,
        state_key: "observation.recurring",
        text: "Merged recurring observation cluster",
      }),
    ]);
    expect(
      activeEntries().filter((entry) => entry.state_key === "observation.recurring"),
    ).toHaveLength(2);
    expect(activeEntries().map((entry) => entry.text)).toContain(
      "Merged recurring observation cluster",
    );
    expect(trace.events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          event: "shared_state.compile.add_rejected_cap_exceeded",
          data: expect.objectContaining({
            state_key: "observation.recurring",
            current_count: 2,
            proposed_count: 3,
            max_live_entries_per_key: 2,
            target_entry_id: targetEntryId,
          }),
        }),
        expect.objectContaining({ event: "shared_state.compile.repair_succeeded" }),
        expect.objectContaining({
          event: "shared_state.compile.completed",
          data: expect.objectContaining({
            add_rejected_cap_exceeded_count: 1,
          }),
        }),
      ]),
    );
    expectSingleSuccessfulRepair(trace);
  });

  it("repairs near-duplicate add state_keys by reusing the active key", async () => {
    repository.upsert(audience, [
      {
        type: "add",
        state_key: "observation.nora.video_call_repeated_question",
        kind: "live",
        text: "Existing repeated-question video call observation.",
        provenance_stream_entry_ids: [currentStreamEntryId],
      },
    ]);
    const targetEntryId = activeEntries()[0]?.id;
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitRawSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              state_key: "observation.nora.video_call_repeated_question_reconfirm",
              kind: "live",
              text: "Reconfirmed repeated-question video call observation.",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "update",
              id: targetEntryId,
              state_key: "observation.nora.video_call_repeated_question",
              text: "Merged repeated-question video call observation.",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });
    const repairPayload = JSON.parse(String(llmClient.requests[1]?.messages[0]?.content)) as {
      additional_prompt_sections?: string[];
    };

    expect(targetEntryId).toBeDefined();
    expect(llmClient.requests).toHaveLength(2);
    expect(repairPayload.additional_prompt_sections?.[0]).toContain(
      "appears to cover the same thread",
    );
    expect(repairPayload.additional_prompt_sections?.[0]).toContain(
      "observation.nora.video_call_repeated_question_reconfirm",
    );
    expect(repairPayload.additional_prompt_sections?.[0]).toContain(
      "observation.nora.video_call_repeated_question",
    );
    expect(patch.operations).toEqual([
      expect.objectContaining({
        type: "update",
        id: targetEntryId,
        state_key: "observation.nora.video_call_repeated_question",
        text: "Merged repeated-question video call observation.",
      }),
    ]);
    expect(
      activeEntries().filter(
        (entry) => entry.state_key === "observation.nora.video_call_repeated_question",
      ),
    ).toHaveLength(1);
    expect(trace.events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          event: "shared_state.compile.add_rejected_near_duplicate_state_key",
          data: expect.objectContaining({
            state_key: "observation.nora.video_call_repeated_question_reconfirm",
            similar_state_keys: ["observation.nora.video_call_repeated_question"],
            shared_state_key_tokens: expect.arrayContaining(["observation", "nora", "video"]),
          }),
        }),
        expect.objectContaining({ event: "shared_state.compile.repair_succeeded" }),
      ]),
    );
    expectSingleSuccessfulRepair(trace);
  });

  it("repairs never-seen add state_keys without new_key_reason", async () => {
    const trace = createTraceRecorder();
    repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "decision.existing",
          kind: "locked",
          text: "Existing shared-state key.",
          provenance_stream_entry_ids: [currentStreamEntryId],
        },
      ],
      {
        lastCompiledStreamEntryId: currentStreamEntryId,
      },
    );
    const llmClient = new FakeLLMClient({
      responses: [
        emitRawSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              state_key: "decision.architecture.api_boundary",
              kind: "live",
              text: "New architecture decision boundary.",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              state_key: "decision.architecture.api_boundary",
              kind: "live",
              text: "New architecture decision boundary.",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              new_key_reason: "Represents a new architecture boundary thread.",
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });
    const repairPayload = JSON.parse(String(llmClient.requests[1]?.messages[0]?.content)) as {
      additional_prompt_sections?: string[];
    };

    expect(llmClient.requests).toHaveLength(2);
    expect(repairPayload.additional_prompt_sections?.[0]).toContain("new_key_reason");
    expect(repairPayload.additional_prompt_sections?.[0]).toContain(
      "decision.architecture.api_boundary",
    );
    expect(patch.operations).toEqual([
      expect.objectContaining({
        type: "add",
        state_key: "decision.architecture.api_boundary",
        text: "New architecture decision boundary.",
      }),
    ]);
    expect(trace.events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          event: "shared_state.compile.add_rejected_missing_new_key_reason",
          data: expect.objectContaining({
            state_key: "decision.architecture.api_boundary",
          }),
        }),
        expect.objectContaining({ event: "shared_state.compile.repair_succeeded" }),
      ]),
    );
    expectSingleSuccessfulRepair(trace);
  });

  it("repairs shared-state operations with ungrounded relationship claims", async () => {
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Use the parent constraint for care planning.",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              relationship_claims: [relationshipClaim({ object_text: "la persona responsable" })],
            },
          ],
        }),
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "Use the parent constraint for care planning.",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
              relationship_claims: [
                relationshipClaim({
                  object_text: "la persona responsable",
                  evidence_stream_entry_ids: [priorAllowedStreamEntryId],
                }),
              ],
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      relationshipEvidenceStreamEntryTrust: (streamEntryId) =>
        streamEntryId === priorAllowedStreamEntryId
          ? { allowed: true }
          : { allowed: false, reason: "missing" },
    });
    const repairPayload = JSON.parse(String(llmClient.requests[1]?.messages[0]?.content)) as {
      additional_prompt_sections?: string[];
    };

    expect(llmClient.requests).toHaveLength(2);
    expect(repairPayload.additional_prompt_sections?.[0]).toContain("relationship_claims");
    expect(repairPayload.additional_prompt_sections?.[0]).toContain("evidence_relational_slot_ids");
    expect(patch.operations).toEqual([
      expect.objectContaining({
        type: "add",
        text: "Use the parent constraint for care planning.",
      }),
    ]);
    expect(trace.events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          event: "shared_state.compile.claim_ungrounded",
          data: expect.objectContaining({
            relationship_claim_label_families: ["kinship"],
            ungrounded_relationship_claims: [
              expect.objectContaining({ object_text: "la persona responsable" }),
            ],
          }),
        }),
        expect.objectContaining({ event: "shared_state.compile.repair_succeeded" }),
      ]),
    );
    expectSingleSuccessfulRepair(trace);
  });

  it("degrades when compiler payload repair is still invalid", async () => {
    const trace = createTraceRecorder();
    const invalidResponse = emitRawSharedStateArtifactPatchResponse({
      operations: [
        {
          type: "replace",
          text: "Still invalid operation type",
        },
      ],
    });
    const llmClient = new FakeLLMClient({
      responses: [invalidResponse, invalidResponse],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });

    expect(llmClient.requests).toHaveLength(2);
    expect(patch.operations).toHaveLength(0);
    expect(activeEntries()).toHaveLength(0);
    expect(trace.events.map((event) => event.event)).toContain("shared_state.compile.degraded");
    expect(trace.events.map((event) => event.event)).toEqual(
      expect.arrayContaining([
        "shared_state.compile.repair_attempted",
        "shared_state.compile.repair_failed",
        "llm_call.schema_repair.failed",
      ]),
    );
    expect(
      trace.events.find((event) => event.event === "shared_state.compile.degraded")?.data.reason,
    ).toBe("invalid_payload");
  });

  it.each(["success", "cut"] as const)(
    "bounds the compiler transport to two calls after a no-tool cut, ending with %s",
    async (lastResult) => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      const trace = createTraceRecorder();
      const valid = emitSharedStateArtifactPatchResponse({
        operations: [
          {
            type: "add",
            kind: "locked",
            text: "Retain the agreed decision.",
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
        ],
      });
      let calls = 0;
      const create = vi.fn(async (_params: unknown): Promise<Message> => {
        calls += 1;
        const cut = calls === 1 || lastResult === "cut";
        return {
          id: "msg_compiler",
          type: "message",
          role: "assistant",
          model: OPUS_56_MODEL,
          content: cut
            ? [{ type: "text", text: "Unfinished output.", citations: null }]
            : [{ type: "tool_use", ...valid.tool_calls[0]! }],
          stop_reason: cut ? "max_tokens" : "tool_use",
          stop_sequence: null,
          usage: { input_tokens: 12, output_tokens: cut ? 16_000 : 8 },
        } as Message;
      });
      const llmClient = new AnthropicLLMClient({ client: { messages: { create } } });

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        model: OPUS_56_MODEL,
        tracer: trace,
      });

      expect(create).toHaveBeenCalledTimes(2);
      const firstRequest = create.mock.calls[0]![0] as { messages: unknown[] };
      expect(create.mock.calls[1]![0]).toMatchObject({
        messages: [
          ...firstRequest.messages,
          {
            role: "user",
            content:
              "Your previous output reached the limit of 16000 output tokens, and nothing from it was stored. Emit a complete patch that fits: the operations that matter most, each text as short as accuracy allows. An operation you leave out is not queued for a later compile.",
          },
        ],
      });
      expect(patch.operations).toHaveLength(lastResult === "success" ? 1 : 0);
      expect(activeEntries()).toHaveLength(lastResult === "success" ? 1 : 0);
      if (lastResult === "cut") {
        expect(trace.events).toContainEqual({
          event: "shared_state.compile.degraded",
          data: expect.objectContaining({ stopReason: "max_tokens", reason: "llm_failed" }),
        });
      }
    },
  );

  it.each(
    COMPILER_MODEL_CAP_CASES.flatMap((modelCase) =>
      (["pre_answer", "post_response"] as const).map((compilePass) => ({
        ...modelCase,
        compilePass,
      })),
    ),
  )(
    "states the effective output cap for $model in the $compilePass instructions",
    async ({ model, maxOutputTokens, compilePass }) => {
      const llmClient = new FakeLLMClient({
        responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
      });

      await compileSharedStateArtifact({ ...baseInput(llmClient), model, compilePass });

      expect(MAX_PATCH_OUTPUT_TOKENS).toBe(16_000);
      expect(llmClient.requests).toHaveLength(1);
      expect(llmClient.requests[0]).toMatchObject({
        max_tokens: maxOutputTokens,
        system: [
          {
            text: expect.stringContaining(
              `The patch must fit in ${maxOutputTokens} output tokens. An output cut at that limit is discarded whole, and an operation you leave out is not queued for a later compile. When more needs recording than fits, write the operations that matter most and keep each text as short as accuracy allows.`,
            ),
          },
        ],
      });
    },
  );

  it.each(
    COMPILER_MODEL_CAP_CASES.flatMap((modelCase) =>
      (["response", "malformed_arguments"] as const).map((shape) => ({ ...modelCase, shape })),
    ),
  )(
    "uses the $model cap rather than aggregated usage in the existing $shape repair attempt",
    async ({ model, maxOutputTokens, shape }) => {
      const trace = createTraceRecorder();
      const consumedOutputTokens = maxOutputTokens + 1_000;
      const cutResponse = {
        ...emitRawSharedStateArtifactPatchResponse({}),
        stop_reason: "max_tokens",
        output_tokens: consumedOutputTokens,
      };
      const llmClient = new FakeLLMClient({
        responses: [
          shape === "response"
            ? cutResponse
            : () => {
                throw new LLMToolArgumentsError("Incomplete tool input", {
                  toolName: SHARED_STATE_TOOL_NAME,
                  stopReason: cutResponse.stop_reason,
                  usage: cutResponse,
                });
              },
          emitSharedStateArtifactPatchResponse({
            operations: [
              {
                type: "add",
                kind: "locked",
                text: "Keep the most important decision.",
                source_stream_entry_ids: [priorAllowedStreamEntryId],
              },
            ],
          }),
        ],
      });

      const patch = await compileSharedStateArtifact({
        ...baseInput(llmClient),
        model,
        tracer: trace,
      });

      expect(llmClient.requests).toHaveLength(2);
      expect(llmClient.requests.map((request) => request.max_tokens)).toEqual([
        maxOutputTokens,
        maxOutputTokens,
      ]);
      expect(llmClient.requests[1]?.messages.at(-1)?.content).toBe(
        `Your previous output reached the limit of ${maxOutputTokens} output tokens, and nothing from it was stored. Emit a complete patch that fits: the operations that matter most, each text as short as accuracy allows. An operation you leave out is not queued for a later compile.`,
      );
      expect(patch.operations).toHaveLength(1);
      expect(activeEntries()).toEqual([
        expect.objectContaining({ text: "Keep the most important decision." }),
      ]);
      expect(trace.events).toContainEqual({
        event: "shared_state.compile.repair_attempted",
        data: expect.objectContaining({
          stopReason: "max_tokens",
          stopReasonClassification: { kind: "max_tokens", raw: "max_tokens" },
          usage: expect.objectContaining({ outputTokens: consumedOutputTokens }),
        }),
      });
      expectSingleSuccessfulRepair(trace, "schema_or_output_limit");
    },
  );

  it.each(["cap", "schema", "patch"] as const)(
    "traces a terminal cap stop after %s repair without exceeding either repair budget",
    async (firstFailure) => {
      repository.upsert(audience, [
        {
          type: "add",
          state_key: "decision.existing",
          kind: "locked",
          text: "Preserve the existing decision.",
          provenance_stream_entry_ids: [priorAllowedStreamEntryId],
        },
      ]);
      const previousArtifact = repository.get(audience);
      const trace = { ...createTraceRecorder(), includePayloads: false };
      const cutResponse = {
        ...emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              kind: "locked",
              text: "This partial output must never be applied.",
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
        stop_reason: "max_tokens",
        output_tokens: MAX_PATCH_OUTPUT_TOKENS,
      };
      const llmClient = new FakeLLMClient({
        responses: [
          firstFailure === "cap"
            ? cutResponse
            : emitRawSharedStateArtifactPatchResponse(
                firstFailure === "schema"
                  ? {}
                  : {
                      operations: [
                        {
                          type: "add",
                          state_key: "decision.new",
                          kind: "locked",
                          text: "A patch missing its new-key reason.",
                          source_stream_entry_ids: [priorAllowedStreamEntryId],
                        },
                      ],
                    },
              ),
          cutResponse,
          ...(firstFailure === "patch" ? [cutResponse] : []),
        ],
      });

      const patch = await compileSharedStateArtifact({ ...baseInput(llmClient), tracer: trace });

      expect(llmClient.requests).toHaveLength(firstFailure === "patch" ? 3 : 2);
      expect(patch.operations).toEqual([]);
      expect(repository.get(audience)).toEqual(previousArtifact);
      expect(
        trace.events.filter(({ event }) => event === "shared_state.compile.completed"),
      ).toHaveLength(1);
      for (const event of ["shared_state.compile.repair_failed", "shared_state.compile.degraded"]) {
        expect(trace.events).toContainEqual({
          event,
          data: expect.objectContaining({
            stopReason: "max_tokens",
            stopReasonClassification: { kind: "max_tokens", raw: "max_tokens" },
            usage: expect.objectContaining({ outputTokens: MAX_PATCH_OUTPUT_TOKENS }),
          }),
        });
      }
      expect(
        trace.events.find((event) => event.event === "shared_state.compile.degraded")?.data.reason,
      ).toBe(firstFailure === "schema" ? "invalid_payload" : "llm_failed");
      expect(
        trace.events
          .filter(({ event }) => event.startsWith("shared_state.compile.repair_"))
          .map(({ event, data }) => ({ event, repair_kind: data.repair_kind })),
      ).toEqual(
        (firstFailure === "patch"
          ? [
              ["attempted", "patch_rejection"],
              ["attempted", "schema_or_output_limit"],
              ["failed", "schema_or_output_limit"],
              ["failed", "patch_rejection"],
            ]
          : [
              ["attempted", "schema_or_output_limit"],
              ["failed", "schema_or_output_limit"],
            ]
        ).map(([status, repairKind]) => ({
          event: `shared_state.compile.repair_${status}`,
          repair_kind: repairKind,
        })),
      );
    },
  );

  it("repairs max-token-truncated compiler payloads once before degrading", async () => {
    const trace = createTraceRecorder();
    const invalidResponse = emitRawSharedStateArtifactPatchResponse({
      operations: [
        {
          type: "replace",
          text: "Partial invalid operation from truncation",
        },
      ],
    });
    const llmClient = new FakeLLMClient({
      responses: [
        {
          ...invalidResponse,
          stop_reason: "max_tokens",
        },
        invalidResponse,
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });

    expect(llmClient.requests).toHaveLength(2);
    expect(patch.operations).toHaveLength(0);
    expect(trace.events.map((event) => event.event)).toEqual(
      expect.arrayContaining([
        "shared_state.compile.repair_attempted",
        "shared_state.compile.repair_failed",
        "llm_call.schema_repair.failed",
      ]),
    );
    expect(
      trace.events.find((event) => event.event === "shared_state.compile.degraded")?.data.reason,
    ).toBe("invalid_payload");
  });

  it("does not attempt compiler payload repair when the first patch is valid", async () => {
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });

    expect(llmClient.requests).toHaveLength(1);
    expect(
      trace.events.some((event) => event.event === "shared_state.compile.repair_attempted"),
    ).toBe(false);
  });

  it("enforces the active-entry lifecycle budget on a no-op patch", async () => {
    const source = createStreamEntryId();

    repository.upsert(
      audience,
      Array.from({ length: 50 }, (_, index) => ({
        type: "add" as const,
        state_key: `decision.lifecycle_${index}`,
        kind: "locked" as const,
        text: `Locked planning entry ${index}`,
        provenance_stream_entry_ids: [source],
        created_at: 1_000 + index,
        last_updated_at: 1_000 + index,
        rank: index,
      })),
      {
        lastCompiledStreamEntryId: source,
      },
    );

    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });
    const trace = createTraceRecorder();
    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [source, priorAllowedStreamEntryId],
      tracer: trace,
    });

    expect(activeEntries()).toHaveLength(40);
    expect(patch.operations.filter((operation) => operation.type === "prune")).toHaveLength(10);
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          artifact_total_entry_count: 40,
          artifact_active_entry_count: 40,
          artifact_omitted_entry_count: 26,
          artifact_pruned_entry_count_this_turn: 10,
          artifact_superseded_count_this_turn: 0,
          rendered_by_kind: expect.objectContaining({
            locked: 14,
          }),
        }),
      }),
    );
  });

  it("names every lifecycle-evicted entry by state key in the compile trace", async () => {
    const source = createStreamEntryId();

    repository.upsert(
      audience,
      Array.from({ length: 45 }, (_, index) => ({
        type: "add" as const,
        state_key: `decision.evicted_${index}`,
        kind: "locked" as const,
        text: `Locked planning entry ${index}`,
        provenance_stream_entry_ids: [source],
        created_at: 1_000 + index,
        last_updated_at: 1_000 + index,
        rank: index,
      })),
      {
        lastCompiledStreamEntryId: source,
      },
    );

    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });
    const trace = createTraceRecorder();
    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [source, priorAllowedStreamEntryId],
      tracer: trace,
    });

    const completed = trace.events
      .filter((event) => event.event === "shared_state.compile.completed")
      .at(-1);
    const countsByStateKey = completed?.data.operation_counts_by_state_key as
      | Record<string, Record<string, number>>
      | undefined;
    const prunedStateKeys = Object.entries(countsByStateKey ?? {})
      .filter(([, counts]) => (counts.prune ?? 0) > 0)
      .map(([stateKey]) => stateKey);
    const survivingStateKeys = new Set(activeEntries().map((entry) => entry.state_key));

    expect(completed?.data.artifact_pruned_entry_count_this_turn).toBe(5);
    expect(prunedStateKeys.sort()).toEqual([
      "decision.evicted_0",
      "decision.evicted_1",
      "decision.evicted_2",
      "decision.evicted_3",
      "decision.evicted_4",
    ]);
    expect(prunedStateKeys.some((stateKey) => survivingStateKeys.has(stateKey))).toBe(false);
  });

  it("names a lifecycle eviction of an entry the same patch added", async () => {
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "add",
              state_key: "route.granada_nights",
              kind: "locked",
              text: "Granada is locked for 3 nights",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
            {
              type: "add",
              state_key: "budget.museum_pass",
              kind: "locked",
              text: "Museum pass bought in advance",
              owner_entity_id: audience,
              source_stream_entry_ids: [priorAllowedStreamEntryId],
            },
          ],
        }),
      ],
    });
    const trace = createTraceRecorder();

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      lifecycle: {
        maxActiveEntries: 1,
      },
    });

    const completed = trace.events
      .filter((event) => event.event === "shared_state.compile.completed")
      .at(-1);
    const countsByStateKey = completed?.data.operation_counts_by_state_key as
      | Record<string, Record<string, number>>
      | undefined;
    const prunedStateKeys = Object.entries(countsByStateKey ?? {})
      .filter(([, counts]) => (counts.prune ?? 0) > 0)
      .map(([stateKey]) => stateKey);
    const namedPruneCount = Object.values(countsByStateKey ?? {}).reduce(
      (total, counts) => total + (counts.prune ?? 0),
      0,
    );
    const survivingStateKeys = activeEntries().map((entry) => entry.state_key);

    expect(survivingStateKeys).toHaveLength(1);
    expect(completed?.data.artifact_pruned_entry_count_this_turn).toBe(1);
    expect(namedPruneCount).toBe(completed?.data.artifact_pruned_entry_count_this_turn);
    expect(prunedStateKeys).toHaveLength(1);
    expect(survivingStateKeys).not.toContain(prunedStateKeys[0]);
    expect([...survivingStateKeys, ...prunedStateKeys].sort()).toEqual([
      "budget.museum_pass",
      "route.granada_nights",
    ]);
  });

  it("keeps long compile sequences inside the active artifact budget while reserving live render slots", async () => {
    const maxActiveEntries = 40;
    const liveRenderReservation = 8;
    const responses = Array.from({ length: 60 }, (_, index) =>
      emitSharedStateArtifactPatchResponse({
        operations: [
          {
            type: "add",
            kind: "locked",
            text: `Locked long-plan route invariant ${index}`,
            owner_entity_id: audience,
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
          {
            type: "add",
            kind: "live",
            text: `Live long-plan detail ${index}`,
            owner_entity_id: audience,
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
          {
            type: "add",
            kind: "tentative",
            text: `Tentative long-plan decision ${index}`,
            owner_entity_id: audience,
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          },
        ],
      }),
    );
    const llmClient = new FakeLLMClient({ responses });
    const trace = createTraceRecorder();
    let sawRenderedOmission = false;
    let sawLifecyclePrune = false;

    for (let index = 0; index < responses.length; index += 1) {
      await compileSharedStateArtifact({
        ...baseInput(llmClient),
        currentUserMessage: `Long planning turn ${index}`,
        tracer: trace,
      });

      const artifact = repository.get(audience);
      const active = activeEntries();
      const activeLive = active.filter((entry) => entry.kind === "live");
      const expectedLiveEntries = [...activeLive]
        .sort(
          (left, right) =>
            right.last_updated_at - left.last_updated_at ||
            left.rank - right.rank ||
            right.created_at - left.created_at ||
            left.id.localeCompare(right.id),
        )
        .slice(0, Math.min(activeLive.length, liveRenderReservation));
      const rendered = renderSharedStateArtifact(artifact) ?? "";
      const renderedLiveEntryCount = rendered.match(/kind=live/g)?.length ?? 0;
      const completed = trace.events
        .filter((event) => event.event === "shared_state.compile.completed")
        .at(-1);
      const artifactTotalEntryCount = completed?.data.artifact_total_entry_count;
      const artifactActiveEntryCount = completed?.data.artifact_active_entry_count;
      const artifactOmittedEntryCount = completed?.data.artifact_omitted_entry_count;
      const artifactRenderedEntryCount = completed?.data.artifactEntryCount;
      const artifactPrunedEntryCount = completed?.data.artifact_pruned_entry_count_this_turn;

      expect(active.length).toBeLessThanOrEqual(maxActiveEntries);
      expect(renderedLiveEntryCount).toBeGreaterThanOrEqual(expectedLiveEntries.length);
      expect(expectedLiveEntries.every((entry) => rendered.includes(entry.text))).toBe(true);
      expect(completed?.data).toEqual(
        expect.objectContaining({
          artifact_total_entry_count: expect.any(Number),
          artifact_active_entry_count: expect.any(Number),
          artifact_omitted_entry_count: expect.any(Number),
          artifact_pruned_entry_count_this_turn: expect.any(Number),
          artifact_superseded_count_this_turn: expect.any(Number),
          rendered_by_kind: expect.any(Object),
        }),
      );
      expect(artifactTotalEntryCount as number).toBeGreaterThanOrEqual(active.length);
      expect(artifactActiveEntryCount as number).toBe(active.length);
      if (typeof artifactOmittedEntryCount === "number" && artifactOmittedEntryCount > 0) {
        sawRenderedOmission = true;
      }
      if (typeof artifactPrunedEntryCount === "number" && artifactPrunedEntryCount > 0) {
        sawLifecyclePrune = true;
      }
      if (
        typeof artifactRenderedEntryCount === "number" &&
        typeof artifactOmittedEntryCount === "number" &&
        active.length > artifactRenderedEntryCount
      ) {
        expect(artifactOmittedEntryCount).toBe(active.length - artifactRenderedEntryCount);
      }
    }

    expect(sawRenderedOmission).toBe(true);
    expect(sawLifecyclePrune).toBe(true);
  });

  it("prunes superseded dependencies before pruning a referenced replacement", async () => {
    const firstSource = createStreamEntryId();
    const secondSource = createStreamEntryId();
    const extraSource = createStreamEntryId();
    const initial = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.original_route",
        kind: "locked",
        text: "Original locked route",
        provenance_stream_entry_ids: [firstSource],
        created_at: 1_000,
        last_updated_at: 1_000,
        rank: 0,
      },
    ]);
    const originalId = initial?.entries[0]?.id;

    expect(originalId).toBeDefined();
    const superseded = repository.upsert(audience, [
      {
        type: "supersede",
        id: originalId!,
        replacement: {
          state_key: "decision.original_route",
          kind: "locked",
          text: "Replacement locked route",
          provenance_stream_entry_ids: [secondSource],
          created_at: 1_100,
          last_updated_at: 1_100,
          rank: 1,
        },
        last_updated_stream_entry_ids: [secondSource],
      },
      {
        type: "add",
        state_key: "decision.extra_route_1",
        kind: "locked",
        text: "Extra locked route 1",
        provenance_stream_entry_ids: [extraSource],
        created_at: 2_000,
        last_updated_at: 2_000,
        rank: 2,
      },
      {
        type: "add",
        state_key: "decision.extra_route_2",
        kind: "locked",
        text: "Extra locked route 2",
        provenance_stream_entry_ids: [extraSource],
        created_at: 3_000,
        last_updated_at: 3_000,
        rank: 3,
      },
    ]);
    const replacementId = superseded?.entries.find((entry) => entry.id !== originalId)?.id;

    expect(replacementId).toBeDefined();

    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [
        firstSource,
        secondSource,
        extraSource,
        priorAllowedStreamEntryId,
      ],
      lifecycle: {
        maxActiveEntries: 1,
        kindSoftCaps: {
          locked: 0,
        },
      },
    });

    const artifact = repository.get(audience);

    expect(activeEntries()).toHaveLength(1);
    expect(activeEntries()[0]?.text).toBe("Extra locked route 2");
    expect(artifact?.entries.find((entry) => entry.id === originalId)).toBeUndefined();
    expect(artifact?.entries.find((entry) => entry.id === replacementId)).toBeUndefined();
    expect(
      patch.operations
        .filter((operation) => operation.type === "prune")
        .map((operation) => operation.id),
    ).toEqual(expect.arrayContaining([originalId, replacementId]));
  });

  it("keeps the active-entry cap hard when every replacement has a superseded referrer", async () => {
    const source = createStreamEntryId();
    const originalIds: string[] = [];
    const replacementIds: string[] = [];

    for (let index = 0; index < 42; index += 1) {
      const originalText = `Original locked route ${index}`;
      const replacementText = `Replacement locked route ${index}`;
      const original = repository.upsert(audience, [
        {
          type: "add",
          state_key: `decision.route_${index}`,
          kind: "locked",
          text: originalText,
          provenance_stream_entry_ids: [source],
          created_at: 1_000 + index,
          last_updated_at: 1_000 + index,
          rank: index,
        },
      ]);
      const originalId = original?.entries.find((entry) => entry.text === originalText)?.id;

      expect(originalId).toBeDefined();

      const superseded = repository.upsert(audience, [
        {
          type: "supersede",
          id: originalId!,
          replacement: {
            state_key: `decision.route_${index}`,
            kind: "locked",
            text: replacementText,
            provenance_stream_entry_ids: [source],
            created_at: 10_000 + index,
            last_updated_at: 10_000 + index,
            rank: index,
          },
          last_updated_stream_entry_ids: [source],
        },
      ]);
      const replacementId = superseded?.entries.find((entry) => entry.text === replacementText)?.id;

      expect(replacementId).toBeDefined();
      originalIds.push(originalId!);
      replacementIds.push(replacementId!);
    }

    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });
    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [source, priorAllowedStreamEntryId],
      tracer: trace,
      lifecycle: {
        maxActiveEntries: 40,
        kindSoftCaps: {
          locked: 40,
        },
      },
    });
    const pruneIds = patch.operations
      .filter((operation) => operation.type === "prune")
      .map((operation) => operation.id);

    expect(activeEntries()).toHaveLength(40);
    expect(pruneIds).toHaveLength(4);
    for (const replacementId of replacementIds.filter((id) => pruneIds.includes(id))) {
      const originalId = originalIds[replacementIds.indexOf(replacementId)];

      expect(pruneIds.indexOf(originalId!)).toBeGreaterThanOrEqual(0);
      expect(pruneIds.indexOf(originalId!)).toBeLessThan(pruneIds.indexOf(replacementId));
    }
    expect(
      trace.events.find((event) => event.event === "shared_state.lifecycle.degraded"),
    ).toBeUndefined();
  });

  it("expands dependencies for an LLM-emitted prune of a referenced replacement", async () => {
    const firstSource = createStreamEntryId();
    const secondSource = createStreamEntryId();
    const initial = repository.upsert(audience, [
      {
        type: "add",
        state_key: "decision.original_route",
        kind: "locked",
        text: "Original locked route",
        provenance_stream_entry_ids: [firstSource],
        created_at: 1_000,
        last_updated_at: 1_000,
        rank: 0,
      },
    ]);
    const originalId = initial?.entries[0]?.id;

    expect(originalId).toBeDefined();

    const superseded = repository.upsert(audience, [
      {
        type: "supersede",
        id: originalId!,
        replacement: {
          state_key: "decision.original_route",
          kind: "locked",
          text: "Replacement locked route",
          provenance_stream_entry_ids: [secondSource],
          created_at: 1_100,
          last_updated_at: 1_100,
          rank: 1,
        },
        last_updated_stream_entry_ids: [secondSource],
      },
    ]);
    const replacementId = superseded?.entries.find((entry) => entry.id !== originalId)?.id;

    expect(replacementId).toBeDefined();

    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "prune",
              id: replacementId!,
            },
          ],
        }),
      ],
    });
    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [firstSource, secondSource, priorAllowedStreamEntryId],
    });
    const pruneIds = patch.operations
      .filter((operation) => operation.type === "prune")
      .map((operation) => operation.id);
    const artifact = repository.get(audience);

    expect(pruneIds).toEqual([originalId, replacementId]);
    expect(artifact?.entries.find((entry) => entry.id === originalId)).toBeUndefined();
    expect(artifact?.entries.find((entry) => entry.id === replacementId)).toBeUndefined();
  });

  it("accepts all shared state kinds emitted by the compiler", async () => {
    const kinds = [
      "locked",
      "live",
      "tentative",
      "invalidated",
    ] as const satisfies readonly SharedStateEntryKind[];
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: kinds.map((kind) => ({
            type: "add" as const,
            kind,
            text: `Artifact entry kind ${kind}`,
            owner_entity_id: audience,
            source_stream_entry_ids: [priorAllowedStreamEntryId],
          })),
        }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
    });

    expect(
      repository
        .get(audience)
        ?.entries.map((entry) => entry.kind)
        .sort(),
    ).toEqual([...kinds].sort());
    expect(trace.events).toContainEqual(
      expect.objectContaining({
        event: "shared_state.compile.completed",
        data: expect.objectContaining({
          rejectedCount: 0,
          rejectionReasons: [],
          applied: true,
          operation_counts_by_kind: {
            add: 4,
            update: 0,
            supersede: 0,
            prune: 0,
          },
        }),
      }),
    );
  });

  it("applies internal lifecycle demotion after patch normalization without refreshing last update metadata", async () => {
    const oldSource = createStreamEntryId();
    const initial = repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "state.placeholder",
          kind: "live",
          text: "Placeholder shared state for the fixture",
          provenance_stream_entry_ids: [oldSource],
          last_updated_stream_entry_ids: [oldSource],
          created_at: 100,
          last_updated_at: 100,
        },
      ],
      {
        now: 100,
      },
    );
    const entryId = initial?.entries[0]?.id;
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      turnCounter: 12,
      renderOptions: {
        currentTurnCounter: 12,
        lastUpdatedTurnByStreamEntryId: {
          [oldSource]: 1,
        },
      },
      lifecycle: {
        recentTurnThreshold: 5,
        dormantTurnThreshold: 15,
      },
    });

    const entryAfterDemotion = repository
      .get(audience)
      ?.entries.find((entry) => entry.id === entryId);

    expect(entryAfterDemotion).toMatchObject({
      kind: "low_salience_live",
      last_updated_at: 100,
      last_updated_stream_entry_ids: [oldSource],
    });
    expect(trace.events).toContainEqual({
      event: "shared_state.lifecycle.demoted",
      data: expect.objectContaining({
        entry_id: entryId,
        from_kind: "live",
        to_kind: "low_salience_live",
        reason: "old_live_without_structural_pull",
      }),
    });
    expect(
      trace.events.find((event) => event.event === "shared_state.compile.completed")?.data,
    ).toMatchObject({
      lifecycle_demoted_live_to_low_salience_count: 1,
      active_by_kind: expect.objectContaining({
        low_salience_live: 1,
      }),
    });
  });

  it("emits lifecycle aging blocker diagnostics in compile completion trace", async () => {
    const ledgerSource = createStreamEntryId();
    const unknownAgeSource = createStreamEntryId();
    const initial = repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "state.blocked",
          kind: "live",
          text: "A structurally protected shared state entry.",
          provenance_stream_entry_ids: [ledgerSource],
          last_updated_stream_entry_ids: [ledgerSource],
        },
        {
          type: "add",
          state_key: "state.unknown-age",
          kind: "live",
          text: "A shared state entry without turn age.",
          provenance_stream_entry_ids: [unknownAgeSource],
          last_updated_stream_entry_ids: [unknownAgeSource],
        },
      ],
      { now: 100 },
    );
    const entryId = initial?.entries.find((entry) => entry.state_key === "state.blocked")?.id;
    const unknownAgeEntryId = initial?.entries.find(
      (entry) => entry.state_key === "state.unknown-age",
    )?.id;
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [emitSharedStateArtifactPatchResponse({ operations: [] })],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      tracer: trace,
      turnCounter: 12,
      renderOptions: {
        ledgerStreamEntryIds: [ledgerSource],
        currentTurnCounter: 12,
        lastUpdatedTurnByStreamEntryId: {
          [ledgerSource]: 1,
        },
      },
      lifecycle: {
        recentTurnThreshold: 5,
        dormantTurnThreshold: 15,
      },
    });

    expect(
      trace.events.find((event) => event.event === "shared_state.compile.completed")?.data,
    ).toMatchObject({
      lifecycle_aging_blocker_counts_live_to_low_salience: {
        demotable_count: 1,
        demoted_count: 0,
        blocked_by_ledger_overlap: 1,
      },
      lifecycle_aging_blocker_counts_low_salience_to_dormant: {
        demotable_count: 0,
        demoted_count: 0,
      },
      lifecycle_aging_blocked_sample: [
        {
          entry_id: entryId,
          state_key: "state.blocked",
          age_turns: 11,
          rendered: true,
          block_reasons: ["ledger_overlap"],
          block_strengths: ["hard"],
          block_reasons_with_strength: [{ reason: "ledger_overlap", strength: "hard" }],
          active_canonicalizer_kinds: null,
        },
      ],
      lifecycle_aging_unknown_age_sample: [
        {
          entry_id: unknownAgeEntryId,
          state_key: "state.unknown-age",
          kind: "live",
          last_updated_stream_entry_ids_count: 1,
          last_updated_turn_global: null,
          rendered: true,
        },
      ],
    });
  });

  it("maps omitted update kinds for demoted entries back to public live kind", async () => {
    const oldSource = createStreamEntryId();
    const initial = repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "state.placeholder",
          kind: "dormant_live",
          text: "Placeholder shared state before direct update",
          provenance_stream_entry_ids: [oldSource],
          last_updated_stream_entry_ids: [oldSource],
          created_at: 100,
          last_updated_at: 100,
        },
      ],
      {
        now: 100,
      },
    );
    const entryId = initial?.entries[0]?.id;
    const trace = createTraceRecorder();
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({
          operations: [
            {
              type: "update",
              id: entryId,
              text: "Updated placeholder shared state",
              source_stream_entry_ids: [oldSource],
            },
          ],
        }),
      ],
    });

    const patch = await compileSharedStateArtifact({
      ...baseInput(llmClient),
      allowedSourceStreamEntryIds: [priorAllowedStreamEntryId, oldSource],
      tracer: trace,
      turnCounter: 30,
      renderOptions: {
        currentTurnCounter: 30,
        lastUpdatedTurnByStreamEntryId: {
          [oldSource]: 1,
        },
      },
      lifecycle: {
        recentTurnThreshold: 5,
        dormantTurnThreshold: 15,
      },
    });

    expect(patch.operations).toEqual([
      expect.objectContaining({
        type: "update",
        id: entryId,
        kind: "live",
        text: "Updated placeholder shared state",
      }),
    ]);
    expect(repository.get(audience)?.entries.find((entry) => entry.id === entryId)?.kind).toBe(
      "live",
    );
    expect(trace.events).toContainEqual({
      event: "shared_state.lifecycle.reactivated",
      data: expect.objectContaining({
        entry_id: entryId,
        from_kind: "dormant_live",
        to_kind: "live",
        reason: "touched_by_patch",
      }),
    });
  });

  it("advances live entries through low-salience and dormant states across compiles", async () => {
    const oldSource = createStreamEntryId();
    const initial = repository.upsert(
      audience,
      [
        {
          type: "add",
          state_key: "state.placeholder",
          kind: "live",
          text: "Placeholder shared state before aging",
          provenance_stream_entry_ids: [oldSource],
          last_updated_stream_entry_ids: [oldSource],
          created_at: 100,
          last_updated_at: 100,
        },
      ],
      {
        now: 100,
      },
    );
    const entryId = initial?.entries[0]?.id;
    const llmClient = new FakeLLMClient({
      responses: [
        emitSharedStateArtifactPatchResponse({ operations: [] }),
        emitSharedStateArtifactPatchResponse({ operations: [] }),
      ],
    });

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      turnCounter: 10,
      renderOptions: {
        currentTurnCounter: 10,
        lastUpdatedTurnByStreamEntryId: {
          [oldSource]: 1,
        },
      },
      lifecycle: {
        recentTurnThreshold: 5,
        dormantTurnThreshold: 15,
      },
    });

    expect(repository.get(audience)?.entries.find((entry) => entry.id === entryId)?.kind).toBe(
      "low_salience_live",
    );

    await compileSharedStateArtifact({
      ...baseInput(llmClient),
      turnCounter: 20,
      renderOptions: {
        currentTurnCounter: 20,
        lastUpdatedTurnByStreamEntryId: {
          [oldSource]: 1,
        },
      },
      lifecycle: {
        recentTurnThreshold: 5,
        dormantTurnThreshold: 15,
      },
    });

    expect(repository.get(audience)?.entries.find((entry) => entry.id === entryId)?.kind).toBe(
      "dormant_live",
    );
  });
});
