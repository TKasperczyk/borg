import { ToolDispatcher } from "../../tools/dispatcher.js";
import { recordTestAnnotation } from "../../offline/evidence-test-support.js";
import { RECORD_ANNOTATION_GUIDANCE } from "../../memory/common/record-evidence.js";
import { createOpenQuestionsCorrectResolutionTool } from "../../tools/internal/open-questions-correct-resolution.js";
import { TURN_REFLECTION_SYSTEM_PROMPT } from "../prompts/reflector.js";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

import { afterEach, describe, expect, it, vi } from "vitest";

import { SuppressionSet } from "../attention/index.js";
import {
  Reflector,
  RESOLVED_QUESTIONS_REFLECTION_MAX_CHARS,
  type ReflectorOptions,
} from "./reflector.js";
import { correctOpenQuestionResolutionThroughIdentityService } from "../../memory/lifecycle-ops/correct-resolution.js";
import { RecordCorrectionService } from "../../memory/lifecycle-ops/correct-record.js";
import { createRecordIdResolver } from "../../tools/record-id-resolver.js";
import {
  buildRecordEvidenceLedger,
  createRecordEvidenceFixture,
  createWarmRecordEvidenceFixture,
} from "../record-evidence-test-support.js";
import {
  memoryDisclosureLabelMetadata,
  relationshipPrivateMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { WorkingMemoryStore } from "../../memory/working/index.js";
import { SessionLock } from "../session-lock.js";
import { TurnSelfContextBuilder } from "../self/turn-self-context.js";
import type { EmbeddingClient } from "../../embeddings/index.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import { LanceDbStore } from "../../storage/lancedb/index.js";
import { composeMigrations, openDatabase } from "../../storage/sqlite/index.js";
import { selfMigrations } from "../../memory/self/migrations.js";
import { episodicMigrations } from "../../memory/episodic/migrations.js";
import { EpisodicRepository, createEpisodesTableSchema } from "../../memory/episodic/repository.js";
import { executiveMigrations, ExecutiveStepsRepository } from "../../executive/index.js";
import {
  GoalsRepository,
  OpenQuestionsRepository,
  TraitsRepository,
  ValuesRepository,
  type TraitRecord,
} from "../../memory/self/index.js";
import { retrievalMigrations } from "../../retrieval/migrations.js";
import {
  StreamReader,
  StreamWriter,
  StreamWatermarkRepository,
  streamWatermarkMigrations,
} from "../../stream/index.js";
import { FixedClock } from "../../util/clock.js";
import { SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE } from "../../util/self-memory-voice.js";
import {
  DEFAULT_SESSION_ID,
  createEntityId,
  createExecutiveStepId,
  createOpenQuestionId,
  createScheduledWakeId,
  createSessionId,
  createStreamEntryId,
  createTraitId,
} from "../../util/ids.js";
import type { RetrievalConfidence, RetrievedEpisode } from "../../retrieval/index.js";
import {
  NOOP_TRACER,
  type TurnTraceData,
  type TurnTraceEventName,
  type TurnTracer,
} from "../../tracing/tracer.js";
import {
  createEpisodeFixture,
  createOfflineTestHarness,
  createSemanticNodeFixture,
  createRetrievalScoreFixture,
  createWorkingMemoryFixture,
} from "../../offline/test-support.js";

const OPUS_56_MODEL = "claude-opus-5-6";

function createTurnSelectionScoreBasis() {
  return {
    score_context: "turn_selection" as const,
    deadline_lookahead_ms: 604_800_000,
    progress_debt_stale_ms: 1_209_600_000,
  };
}

type AdvancedGoalArtifactReferenceFixture =
  | { kind: "journal_entry"; id: number }
  | { kind: "created_open_question"; id: string }
  | { kind: "resolved_open_question"; id: string }
  | { kind: "scheduled_wake"; id: string }
  | { kind: "executive_step_outcome"; id: string }
  | { kind: "delivered_outbound_post"; id: string }
  | { kind: "stream_entry"; id: string };

function createReflectionResponse(
  advancedGoals: Array<{
    goal_id: string;
    evidence: string;
    artifact_reference?: AdvancedGoalArtifactReferenceFixture;
  }> = [],
  proceduralOutcomes: Array<{
    classification: "success" | "failure" | "unclear";
    evidence: string;
    grounded?: boolean;
    attempt_turn_counter?: number;
    skill_actually_applied?: boolean;
  }> = [],
  intentUpdates: Array<{
    session_id?: string;
    pending_action_id?: string;
    description: string;
    next_action: string | null;
    actor: "user" | "borg";
    status: "completed" | "abandoned" | "declined";
    evidence: string;
  }> = [],
  traitDemonstrations: Array<{
    trait_label: string;
    evidence: string;
    strength_delta: number;
  }> = [],
  stepOutcomes: Array<{
    step_id: string;
    new_status: "doing" | "done" | "blocked" | "abandoned";
    evidence: string;
  }> = [],
  proposedSteps: Array<{
    goal_id: string;
    description: string;
    kind: "think" | "ask_user" | "research" | "act" | "wait";
    due_at?: number | null;
    rationale: string;
  }> = [],
  openQuestions: Array<{
    question: string;
    urgency: number;
    related_episode_ids: string[];
  }> = [],
  resolvedOpenQuestions: Array<{
    question_id: string;
    resolution_note: string;
    evidence_episode_ids: string[];
    evidence_stream_entry_ids: string[];
  }> = [],
  retiredGoals: Array<{
    goal_id: string;
    disposition: "satisfied" | "superseded" | "no_longer_pursued";
    evidence: {
      note: string;
      evidence_episode_ids?: string[];
      evidence_stream_entry_ids?: string[];
    };
  }> = [],
) {
  return {
    text: "",
    input_tokens: 8,
    output_tokens: 4,
    stop_reason: "tool_use",
    tool_calls: [
      {
        id: "toolu_reflection",
        name: "EmitTurnReflection",
        input: {
          advanced_goals: advancedGoals,
          procedural_outcomes: proceduralOutcomes.map((outcome) => ({
            grounded: true,
            // Default to grading the turn-1 attempt unless the test specifies.
            attempt_turn_counter: 1,
            // Sprint 56: default to crediting the selected skill when the
            // test does not explicitly stub otherwise.
            skill_actually_applied: true,
            ...outcome,
          })),
          trait_demonstrations: traitDemonstrations,
          intent_updates: intentUpdates.map((update) => ({
            session_id: DEFAULT_SESSION_ID,
            pending_action_id: "pact_zzzzzzzzzzzzzzzz",
            ...update,
          })),
          step_outcomes: stepOutcomes,
          proposed_steps: proposedSteps,
          open_questions: openQuestions,
          resolved_open_questions: resolvedOpenQuestions,
          retired_goals: retiredGoals,
        },
      },
    ],
  };
}

class CaptureTracer implements TurnTracer {
  readonly enabled = true;
  readonly includePayloads = true;
  readonly events: Array<{ event: TurnTraceEventName; data: TurnTraceData }> = [];

  emit(event: TurnTraceEventName, data: TurnTraceData): void {
    this.events.push({ event, data });
  }
}

function createRawReflectionResponse(input: Record<string, unknown>) {
  return {
    text: "",
    input_tokens: 8,
    output_tokens: 4,
    stop_reason: "tool_use",
    tool_calls: [
      {
        id: "toolu_reflection",
        name: "EmitTurnReflection",
        input,
      },
    ],
  };
}

function createRetrievedEpisode(
  episode: RetrievedEpisode["episode"],
  score = 0.8,
): RetrievedEpisode {
  return {
    episode,
    score,
    rawScore: score,
    scoreBreakdown: createRetrievalScoreFixture({
      similarity: score,
      decayedSalience: 0.4,
      heat: 0.3,
    }),
    citationChain: [],
  };
}

function createRetrievalConfidence(
  overrides: Partial<RetrievalConfidence> = {},
): RetrievalConfidence {
  return {
    overall: overrides.overall ?? 0.8,
    evidenceStrength: overrides.evidenceStrength ?? 0.8,
    coverage: overrides.coverage ?? 1,
    sourceDiversity: overrides.sourceDiversity ?? 1,
    contradictionPresent: overrides.contradictionPresent ?? false,
    sampleSize: overrides.sampleSize ?? 3,
    semanticSampleSize: overrides.semanticSampleSize ?? 0,
    coverageExpected: overrides.coverageExpected ?? 3,
    diversitySources: overrides.diversitySources ?? 3,
    diversitySampleSize: overrides.diversitySampleSize ?? 3,
    evidenceEpisodeStrength: overrides.evidenceEpisodeStrength ?? 0,
    evidenceSemanticStrength: overrides.evidenceSemanticStrength ?? 0,
  };
}

function createTraitRecord(
  overrides: Pick<TraitRecord, "label" | "state" | "strength"> & Partial<TraitRecord>,
): TraitRecord {
  return {
    ...overrides,
    id: overrides.id ?? createTraitId(),
    label: overrides.label,
    strength: overrides.strength,
    last_reinforced: 0,
    last_decayed: null,
    state: overrides.state,
    established_at: overrides.state === "established" ? 0 : null,
    confidence: 0.8,
    last_tested_at: null,
    last_contradicted_at: null,
    support_count: overrides.state === "established" ? 5 : 1,
    contradiction_count: 0,
    evidence_episode_ids: [],
    provenance: {
      kind: "manual",
    },
  };
}

type ReflectionHarness = Awaited<ReturnType<typeof createOfflineTestHarness>>;

function createHarnessReflector(
  harness: ReflectionHarness,
  overrides: Partial<ReflectorOptions> = {},
): Reflector {
  return new Reflector({
    episodicRepository: harness.episodicRepository,
    goalsRepository: harness.goalsRepository,
    traitsRepository: harness.traitsRepository,
    actionRepository: harness.actionRepository,
    ...overrides,
  });
}

function createOpenQuestionReflectionContext(
  options: {
    retrievedEpisodes?: RetrievedEpisode[];
    referencedEpisodeIds?: RetrievedEpisode["episode"]["id"][] | null;
    retrievalConfidence?: RetrievalConfidence;
    response?: string;
  } = {},
) {
  const workingMemory = createWorkingMemoryFixture({
    hot_entities: ["Atlas"],
    mode: "reflective",
  });
  const response = options.response ?? "I still need to compare more evidence.";

  return {
    userMessage: "Why is Atlas still failing?",
    workingMemory,
    selfSnapshot: {
      values: [],
      goals: [],
      traits: [],
    },
    deliberationResult: {
      path: "system_2" as const,
      response,
      thoughts: [],
      tool_calls: [],
      usage: {
        input_tokens: 1,
        output_tokens: 1,
        stop_reason: "end_turn" as const,
      },
      decision_reason: "low confidence" as const,
      retrievedEpisodes: options.retrievedEpisodes ?? [],
      referencedEpisodeIds: options.referencedEpisodeIds ?? null,
      intents: [],
      thoughtsPersisted: false,
    },
    actionResult: {
      response,
      tool_calls: [],
      intents: [],
      workingMemory,
    },
    retrievedEpisodes: options.retrievedEpisodes ?? [],
    retrievalConfidence:
      options.retrievalConfidence ??
      createRetrievalConfidence({
        overall: 0.2,
        evidenceStrength: 0.2,
        coverage: 0.2,
        sampleSize: 1,
      }),
    suppressionSet: new SuppressionSet(1),
  } satisfies Parameters<Reflector["reflect"]>[0];
}

function createPendingProceduralReflectionContext() {
  const pendingAttempt = {
    problem_text: "I hit a Rust lifetime issue again.",
    approach_summary: "Shrink borrow scopes and use intermediate bindings.",
    selected_skill_id: null,
    source_stream_ids: [createStreamEntryId(), createStreamEntryId()],
    turn_counter: 1,
    audience_entity_id: null,
  };
  const workingMemory = {
    session_id: DEFAULT_SESSION_ID,
    turn_counter: 2,
    hot_entities: ["Rust"],
    pending_actions: [],
    pending_social_attribution: null,
    pending_trait_attribution: null,
    suppressed: [],
    mood: null,
    pending_procedural_attempts: [pendingAttempt],
    discourse_state: {
      stop_until_substantive_content: null,
    },
    mode: "problem_solving" as const,
    updated_at: 0,
  };

  return {
    userMessage: "No clear result yet.",
    perception: {
      entities: ["Rust"],
      mode: "problem_solving" as const,
      affectiveSignal: {
        valence: 0,
        arousal: 0,
        dominant_emotion: null,
      },
      temporalCue: null,
    },
    workingMemory,
    selfSnapshot: {
      values: [],
      goals: [],
      traits: [],
    },
    deliberationResult: {
      path: "system_1" as const,
      response: "Next response.",
      thoughts: [],
      tool_calls: [],
      usage: {
        input_tokens: 1,
        output_tokens: 1,
        stop_reason: "end_turn" as const,
      },
      decision_reason: "confidence" as const,
      retrievedEpisodes: [],
      referencedEpisodeIds: null,
      intents: [],
      thoughtsPersisted: false,
    },
    actionResult: {
      response: "Next response.",
      tool_calls: [],
      intents: [],
      workingMemory,
    },
    retrievedEpisodes: [],
    retrievalConfidence: createRetrievalConfidence(),
    selectedSkillId: null,
    suppressionSet: new SuppressionSet(2),
  } satisfies Parameters<Reflector["reflect"]>[0];
}

async function createExecutiveReflectionHarness(clock = new FixedClock(1_000)) {
  const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
  const store = new LanceDbStore({
    uri: join(tempDir, "lancedb"),
  });
  const db = openDatabase(join(tempDir, "borg.db"), {
    migrations: composeMigrations(
      episodicMigrations,
      selfMigrations,
      executiveMigrations,
      retrievalMigrations,
      streamWatermarkMigrations,
    ),
  });
  const table = await store.openTable({
    name: "episodes",
    schema: createEpisodesTableSchema(4),
  });
  const episodicRepository = new EpisodicRepository({
    table,
    db,
    clock,
  });
  const goalsRepository = new GoalsRepository({
    db,
    clock,
    watermarkRepository: new StreamWatermarkRepository({ db, clock }),
  });
  const traitsRepository = new TraitsRepository({
    db,
    clock,
  });
  const executiveStepsRepository = new ExecutiveStepsRepository({
    db,
    clock,
  });
  const writer = new StreamWriter({
    dataDir: tempDir,
    sessionId: DEFAULT_SESSION_ID,
    clock,
  });

  return {
    tempDir,
    clock,
    store,
    db,
    episodicRepository,
    goalsRepository,
    traitsRepository,
    executiveStepsRepository,
    writer,
    cleanup: async () => {
      writer.close();
      db.close();
      await store.close();
      rmSync(tempDir, { recursive: true, force: true });
    },
  };
}

function createExecutiveReflectionContext(input: {
  origin?: "user" | "autonomous";
  goal: ReturnType<GoalsRepository["add"]>;
  nextStep?: ReturnType<ExecutiveStepsRepository["add"]> | null;
  pendingIntents?: Array<{
    description: string;
    next_action: string | null;
    pending_action_id?: string;
  }>;
}) {
  const pendingIntents = input.pendingIntents ?? [];
  const workingMemory = {
    session_id: DEFAULT_SESSION_ID,
    turn_counter: 1,
    hot_entities: ["Apollo"],
    pending_actions: pendingIntents,
    pending_social_attribution: null,
    pending_trait_attribution: null,
    suppressed: [],
    mood: null,
    pending_procedural_attempts: [],
    discourse_state: {
      stop_until_substantive_content: null,
    },
    mode: "problem_solving" as const,
    updated_at: 0,
  };

  return {
    origin: input.origin ?? "user",
    userMessage: "Let's move the Apollo launch plan forward.",
    perception: {
      entities: ["Apollo"],
      mode: "problem_solving" as const,
      affectiveSignal: {
        valence: 0,
        arousal: 0,
        dominant_emotion: null,
      },
      temporalCue: null,
    },
    workingMemory,
    selfSnapshot: {
      values: [],
      goals: [input.goal],
      traits: [],
    },
    deliberationResult: {
      path: "system_1" as const,
      response: "I worked on Apollo.",
      thoughts: [],
      tool_calls: [],
      usage: {
        input_tokens: 1,
        output_tokens: 1,
        stop_reason: "end_turn" as const,
      },
      decision_reason: "confidence" as const,
      retrievedEpisodes: [],
      referencedEpisodeIds: null,
      intents: [],
      thoughtsPersisted: false,
    },
    actionResult: {
      response: "I worked on Apollo.",
      tool_calls: [],
      intents: pendingIntents,
      workingMemory,
    },
    retrievedEpisodes: [],
    retrievalConfidence: createRetrievalConfidence(),
    executiveFocus: {
      selected_goal: input.goal,
      selected_score: null,
      next_step: input.nextStep ?? null,
      candidates: [],
      threshold: 0.45,
      score_basis: createTurnSelectionScoreBasis(),
    },
    selectedSkillId: null,
    suppressionSet: new SuppressionSet(1),
  } satisfies Parameters<Reflector["reflect"]>[0];
}

describe("reflector", () => {
  const cleanup: Array<() => Promise<void>> = [];

  it("shows an exact audited correction beside the unchanged retrieved narrative in online reflection", async () => {
    const llm = new FakeLLMClient({ responses: [createReflectionResponse()] });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({ narrative: "Original observation.\n原文。" }),
    );
    const correction = "更正。 Zażółć. تصحيح. 🧭\nSecond line.";
    recordTestAnnotation(harness.identityEventRepository, episode.id, correction);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "synthetic-model",
      recordEvidenceReader: harness,
    });
    await reflector.reflect(
      createOpenQuestionReflectionContext({ retrievedEpisodes: [createRetrievedEpisode(episode)] }),
      harness.streamWriter,
    );
    const payload = JSON.parse(String(llm.requests[0]!.messages[0]!.content));
    expect(payload.available_evidence_episodes[0]).toMatchObject({
      id: episode.id,
      narrative: episode.narrative,
      annotations: [{ text: correction }],
    });
    expect(payload.evidence_guidance).toBe(RECORD_ANNOTATION_GUIDANCE);
    expect(payload.available_evidence_episodes[0]).not.toHaveProperty("lifecycle");
  });

  afterEach(async () => {
    while (cleanup.length > 0) {
      await cleanup.pop()?.();
    }
  });

  it.each(["associated", "unrelated", "wrong_entry", "autonomous"] as const)(
    "reopens a presented goal only for a model-associated inbound handle: %s",
    async (scenario) => {
      const h = await createExecutiveReflectionHarness();
      cleanup.push(h.cleanup);
      const goal = h.goalsRepository.add({
        description: "資料",
        priority: 5,
        provenance: { kind: "manual" },
      });
      const store = h.goalsRepository.presentation!;
      store.presented([store.snapshot(goal)], "turn_before");
      const inbound = createStreamEntryId();
      const associations =
        scenario === "unrelated"
          ? []
          : [
              {
                goal_id: goal.id,
                stream_entry_id: scenario === "wrong_entry" ? createStreamEntryId() : inbound,
              },
            ];
      const response = createRawReflectionResponse({
        ...createReflectionResponse().tool_calls[0]!.input,
        goal_input_associations: associations,
      });
      const llm = new FakeLLMClient({ responses: [response, response] });
      const reflector = new Reflector({
        clock: h.clock,
        llmClient: llm,
        model: "haiku",
        episodicRepository: h.episodicRepository,
        goalsRepository: h.goalsRepository,
        traitsRepository: h.traitsRepository,
        executiveStepsRepository: h.executiveStepsRepository,
      });
      const context = {
        ...createExecutiveReflectionContext({
          goal,
          origin: scenario === "autonomous" ? "autonomous" : "user",
        }),
        turnId: "turn_association",
        currentTurnInboundStreamEntryIds: [inbound],
        currentTurnStreamEntryIds: [inbound],
      };
      await reflector.reflect(context, h.writer);
      expect(store.wasPresented(h.goalsRepository.get(goal.id)!)).toBe(scenario !== "associated");
      store.presented([store.snapshot(h.goalsRepository.get(goal.id)!)], "turn_after");
      await reflector.reflect(context, h.writer);
      expect(store.wasPresented(h.goalsRepository.get(goal.id)!)).toBe(true);
    },
  );

  it("applies valid executive step outcomes and drops invalid outcomes", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const legal = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Start launch readiness review",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const illegal = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Skip straight to done",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const emptyEvidence = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Needs actual evidence",
      kind: "think",
      provenance: { kind: "manual" },
    });
    const missingStepId = createExecutiveStepId();
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [
            {
              step_id: legal.id,
              new_status: "doing",
              evidence: "The assistant started the readiness review.",
            },
            {
              step_id: illegal.id,
              new_status: "done",
              evidence: "Queued cannot jump directly to done.",
            },
            {
              step_id: missingStepId,
              new_status: "doing",
              evidence: "The model referenced a stale step id.",
            },
            {
              step_id: emptyEvidence.id,
              new_status: "doing",
              evidence: "   ",
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });
    const updateSpy = vi.spyOn(harness.executiveStepsRepository, "update");

    await reflector.reflect(
      createExecutiveReflectionContext({
        goal,
        nextStep: legal,
      }),
      harness.writer,
    );

    expect(harness.executiveStepsRepository.get(legal.id)).toMatchObject({
      status: "doing",
      last_attempt_ts: harness.clock.now(),
    });
    expect(harness.executiveStepsRepository.get(illegal.id)?.status).toBe("queued");
    expect(harness.executiveStepsRepository.get(emptyEvidence.id)?.status).toBe("queued");
    expect(updateSpy).not.toHaveBeenCalledWith(
      illegal.id,
      expect.objectContaining({ status: "done" }),
    );

    const droppedEvents = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    })
      .tail(10)
      .filter((entry) => entry.kind === "internal_event")
      .map((entry) => entry.content as { reason?: string });
    const droppedReasons = droppedEvents.map((event) => event.reason);

    expect(droppedReasons).toEqual(
      expect.arrayContaining(["invalid_transition", "missing_step", "empty_evidence"]),
    );
    expect(droppedReasons).not.toContain("repository_update_failed");
    expect(droppedEvents).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          reason: "invalid_transition",
          step_id: illegal.id,
          current_status: "queued",
          new_status: "done",
        }),
      ]),
    );
  });

  it("drops executive step outcomes for goals outside the audience-scoped self snapshot", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const visibleGoal = harness.goalsRepository.add({
      description: "Visible Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const hiddenGoal = harness.goalsRepository.add({
      description: "Private background plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const hiddenStep = harness.executiveStepsRepository.add({
      goalId: hiddenGoal.id,
      description: "Mutate hidden step",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [
            {
              step_id: hiddenStep.id,
              new_status: "doing",
              evidence: "The reflected tool call reached across goal scope.",
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    await reflector.reflect(
      createExecutiveReflectionContext({
        goal: visibleGoal,
        nextStep: null,
      }),
      harness.writer,
    );

    expect(harness.executiveStepsRepository.get(hiddenStep.id)?.status).toBe("queued");
    expect(
      new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      })
        .tail(5)
        .some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { reason?: string }).reason === "step_goal_not_visible",
        ),
    ).toBe(true);
  });

  it("drops autonomous done step outcomes but applies the same outcome on user turns", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const step = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Finish readiness review",
      kind: "act",
      status: "doing",
      provenance: { kind: "manual" },
    });
    const stepDoneOutcome = [
      {
        step_id: step.id,
        new_status: "done" as const,
        evidence: "The turn claims the readiness review is complete.",
      },
    ];
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([], [], [], [], stepDoneOutcome),
        createReflectionResponse([], [], [], [], stepDoneOutcome),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    await reflector.reflect(
      createExecutiveReflectionContext({
        origin: "autonomous",
        goal,
        nextStep: step,
      }),
      harness.writer,
    );

    expect(harness.executiveStepsRepository.get(step.id)?.status).toBe("doing");

    await reflector.reflect(
      createExecutiveReflectionContext({
        origin: "user",
        goal,
        nextStep: step,
      }),
      harness.writer,
    );

    expect(harness.executiveStepsRepository.get(step.id)?.status).toBe("done");
  });

  it("applies handle-addressed intent updates from autonomous reflection", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const pendingIntent = {
      pending_action_id: "pact_0000000000000000",
      description: "Ask the user to review Apollo readiness",
      next_action: "Ask for review",
    };
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [
            {
              ...pendingIntent,
              actor: "borg",
              status: "completed",
              evidence: "Autonomous self-talk claimed the intent was done.",
            },
          ],
          [],
          [
            {
              step_id: createExecutiveStepId(),
              new_status: "doing",
              evidence: "Keeps executive reflection work present.",
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      createExecutiveReflectionContext({
        origin: "autonomous",
        goal,
        nextStep: null,
        pendingIntents: [pendingIntent],
      }),
      harness.writer,
    );

    expect(reflected.pending_actions).toEqual([]);
    expect(
      new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      })
        .tail(10)
        .some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { hook?: string }).hook === "reflector_intent_update_dropped",
        ),
    ).toBe(false);
  });

  it.each([
    {
      executiveOutput: {
        step_outcomes: [
          {
            new_status: "doing",
            evidence: "Missing step_id rejects the whole reflection.",
          },
        ],
        proposed_steps: [],
      },
    },
    {
      executiveOutput: {
        step_outcomes: [],
        proposed_steps: [
          {
            description: "Review launch notes",
            kind: "think",
            rationale: "Missing goal_id rejects the whole reflection.",
          },
        ],
      },
    },
  ])(
    "rejects the whole reflection when executive output is malformed",
    async ({ executiveOutput }) => {
      const invalidResponse = createRawReflectionResponse({
        advanced_goals: [],
        procedural_outcomes: [
          {
            attempt_turn_counter: 1,
            classification: "success",
            evidence: "The user's follow-up confirmed the approach worked.",
            grounded: true,
            skill_actually_applied: true,
          },
        ],
        trait_demonstrations: [],
        intent_updates: [],
        ...executiveOutput,
      });
      const harness = await createOfflineTestHarness({
        llmClient: new FakeLLMClient({
          responses: [invalidResponse, invalidResponse],
        }),
      });
      cleanup.push(harness.cleanup);
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: harness.llmClient,
        model: "haiku",
        proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
      });

      const { workingMemory: reflected } = await reflector.reflect(
        createPendingProceduralReflectionContext(),
        harness.streamWriter,
      );
      const events = new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      }).tail(10);

      expect(reflected.pending_procedural_attempts).toHaveLength(1);
      expect(harness.proceduralEvidenceRepository.list()).toEqual([]);
      expect(
        events.some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { hook?: string; error?: string }).hook === "reflection_judgment" &&
            (entry.content as { error?: string }).error?.startsWith(
              "LLMError: Reflector returned invalid reflection payload",
            ),
        ),
      ).toBe(true);
      expect(
        events.some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { hook?: string }).hook === "reflector_executive_item_dropped",
        ),
      ).toBe(false);
    },
  );

  it("creates proposed executive steps and drops proposals over the open-step cap", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const proposedSteps = [
      "Review launch notes",
      "Ask user for risk tolerance",
      "Wait for date",
      "Extra",
    ].map((description, index) => ({
      goal_id: goal.id,
      description,
      kind: index === 1 ? ("ask_user" as const) : ("think" as const),
      due_at: index === 2 ? 2_000 : null,
      rationale: "No open step exists for the selected goal.",
    }));
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse([], [], [], [], [], proposedSteps)],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    await reflector.reflect(
      createExecutiveReflectionContext({
        goal,
        nextStep: null,
      }),
      harness.writer,
    );

    const openStepDescriptions = harness.executiveStepsRepository
      .listOpen(goal.id)
      .map((step) => step.description);

    expect(openStepDescriptions[0]).toBe("Wait for date");
    expect(openStepDescriptions).toEqual(
      expect.arrayContaining(["Review launch notes", "Ask user for risk tolerance"]),
    );
    expect(openStepDescriptions).toHaveLength(3);
    expect(
      new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      })
        .tail(10)
        .some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { reason?: string }).reason === "open_step_cap",
        ),
    ).toBe(true);
  });

  it("drops autonomous close-and-replace proposals for the same goal", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const step = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Investigate the launch blocker",
      kind: "act",
      status: "doing",
      provenance: { kind: "manual" },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [
            {
              step_id: step.id,
              new_status: "blocked",
              evidence: "The autonomous turn hit a missing dependency.",
            },
          ],
          [
            {
              goal_id: goal.id,
              description: "Try a replacement step immediately",
              kind: "act",
              due_at: harness.clock.now(),
              rationale: "The previous step was blocked.",
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    await reflector.reflect(
      createExecutiveReflectionContext({
        origin: "autonomous",
        goal,
        nextStep: step,
      }),
      harness.writer,
    );

    expect(harness.executiveStepsRepository.get(step.id)?.status).toBe("blocked");
    expect(harness.executiveStepsRepository.listOpen(goal.id)).toEqual([]);
    expect(
      new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      })
        .tail(10)
        .some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { hook?: string }).hook ===
              "reflector_proposal_dropped_close_and_replace",
        ),
    ).toBe(true);
  });

  it("drops proposed wait steps without due_at before repository write", async () => {
    const harness = await createExecutiveReflectionHarness();
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [],
          [
            {
              goal_id: goal.id,
              description: "Wait without a concrete time",
              kind: "wait",
              due_at: null,
              rationale: "The model proposed a wait but no deadline.",
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    await reflector.reflect(
      createExecutiveReflectionContext({
        goal,
        nextStep: null,
      }),
      harness.writer,
    );

    expect(harness.executiveStepsRepository.listOpen(goal.id)).toEqual([]);
    expect(
      new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      })
        .tail(10)
        .some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { reason?: string }).reason === "wait_without_due_at",
        ),
    ).toBe(true);
  });

  it("bumps LLM-marked goal progress, skips unreferenced episode use, and ticks suppression", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    const clock = new FixedClock(1_000);
    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: composeMigrations(episodicMigrations, selfMigrations, retrievalMigrations),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const episodicRepository = new EpisodicRepository({
      table,
      db,
      clock,
    });
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const traitsRepository = new TraitsRepository({
      db,
      clock,
    });
    const valuesRepository = new ValuesRepository({
      db,
      clock,
    });
    const openQuestionsRepository = new OpenQuestionsRepository({
      db,
      clock,
    });
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock,
    });

    cleanup.push(async () => {
      writer.close();
      db.close();
      await store.close();
      rmSync(tempDir, { recursive: true, force: true });
    });

    const goal = goalsRepository.add({
      description: "stabilize atlas release",
      priority: 5,
      provenance: { kind: "manual" },
    });
    const episode = await episodicRepository.createEpisode({
      id: "ep_aaaaaaaaaaaaaaaa" as never,
      title: "Atlas incident",
      narrative: "Atlas deployment failed.",
      participants: ["team"],
      location: null,
      start_time: 0,
      end_time: 1,
      source_stream_ids: ["strm_aaaaaaaaaaaaaaaa" as never],
      significance: 0.8,
      tags: ["atlas"],
      confidence: 0.8,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 0,
      updated_at: 0,
    });
    const suppressionSet = SuppressionSet.fromEntries(
      [
        {
          id: "ep_stale",
          reason: "temporary",
          until_turn: 1,
        },
      ],
      1,
    );

    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([
          {
            goal_id: goal.id,
            evidence: "Updated the Atlas release stabilization plan.",
          },
        ]),
      ],
    });
    const reflector = new Reflector({
      clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository,
      goalsRepository,
      traitsRepository,
    });
    const retrieved: RetrievedEpisode = {
      episode,
      score: 0.9,
      rawScore: 0.9,
      scoreBreakdown: createRetrievalScoreFixture({
        similarity: 0.9,
        decayedSalience: 0.3,
        heat: 1,
        goalRelevance: 0.2,
        timeRelevance: 0,
        suppressionPenalty: 0,
      }),
      citationChain: [],
    };
    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "We need to stabilize the Atlas release",
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: ["Atlas"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: valuesRepository.list(),
          goals: [goal],
          traits: traitsRepository.list(),
        },
        deliberationResult: {
          path: "system_1",
          response: "To stabilize the Atlas release, check the atlas deployment.",
          thoughts: ["brief thought"],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: true,
        },
        actionResult: {
          response: "To stabilize the Atlas release, check the atlas deployment.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: ["Atlas"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet,
      },
      writer,
    );

    expect(goalsRepository.list({ status: "active" })[0]?.progress_notes).toContain(
      "Updated the Atlas release stabilization plan.",
    );
    expect(episodicRepository.getStats(episode.id)?.use_count).toBe(1);
    expect(traitsRepository.list()).toEqual([]);
    expect(reflected.pending_trait_attribution).toBeNull();
    expect(suppressionSet.isSuppressed(episode.id)).toBe(true);
    expect(suppressionSet.isSuppressed("ep_stale")).toBe(false);
    // Phase E removed scratchpad/recent_thoughts from working memory. The
    // reflector no longer clears scratchpad or pushes thoughts into the
    // cache; thoughts live in the stream (persisted by the deliberator),
    // and working memory holds derived live-turn state only.
    expect(reflected.turn_counter).toBe(1);
    expect(reflected.hot_entities).toEqual(["Atlas"]);
  });

  it("applies user-turn reflector progress without an artifact reference or review", async () => {
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(4_000),
    });
    cleanup.push(harness.cleanup);

    const goal = harness.goalsRepository.add({
      description: "stabilize atlas release",
      priority: 5,
      provenance: {
        kind: "episodes",
        episode_ids: ["ep_aaaaaaaaaaaaaaaa" as never],
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([
          {
            goal_id: goal.id,
            evidence: "Updated the deployment checklist.",
          },
        ]),
      ],
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      identityService: harness.identityService,
      reviewQueueRepository: harness.reviewQueueRepository,
    });

    await reflector.reflect(
      {
        userMessage: "We need to stabilize the Atlas release",
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: ["Atlas"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: harness.valuesRepository.list(),
          goals: [goal],
          traits: harness.traitsRepository.list(),
        },
        deliberationResult: {
          path: "system_1",
          response: "To stabilize the Atlas release, update the deployment checklist.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: true,
        },
        actionResult: {
          response: "To stabilize the Atlas release, update the deployment checklist.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: ["Atlas"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(),
      },
      harness.streamWriter,
    );

    const updatedGoal = harness.goalsRepository.get(goal.id);
    expect(updatedGoal?.progress_notes).toContain("Updated the deployment checklist.");
    expect(updatedGoal?.last_progress_ts).toBe(4_000);
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
    expect(
      harness.identityEventRepository.list({ recordType: "goal", recordId: goal.id })[0],
    ).toEqual(
      expect.objectContaining({
        action: "update",
        provenance: {
          kind: "online",
          process: "reflector",
        },
        new_value: expect.objectContaining({
          progress_notes: expect.stringContaining("Updated the deployment checklist."),
          last_progress_ts: 4_000,
        }),
        review_item_id: null,
        overwrite_without_review: false,
      }),
    );
    expect(llm.requests[0]?.system).toContain(
      "I apply common-sense task linkage: when a turn describes the user completing a recognizable sub-task of one of my active goals, I mark advanced_goals for that goal even if the user doesn't name the goal explicitly.",
    );
    expect(llm.requests[0]?.system).toContain(
      "artifact_reference naming an artifact distinct from the turn's emission; the emission alone is not progress",
    );
    expect(llm.requests[0]?.system).toContain(SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE);
  });

  it("keeps both notes when one reflection advances the same goal twice", async () => {
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(4_000),
    });
    cleanup.push(harness.cleanup);

    const goal = harness.goalsRepository.add({
      description: "stabilize atlas release",
      priority: 5,
      provenance: {
        kind: "episodes",
        episode_ids: ["ep_aaaaaaaaaaaaaaaa" as never],
      },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([
          { goal_id: goal.id, evidence: "Updated the deployment checklist." },
          { goal_id: goal.id, evidence: "Named the rollback owner." },
        ]),
      ],
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      identityService: harness.identityService,
      reviewQueueRepository: harness.reviewQueueRepository,
    });

    await reflector.reflect(
      {
        userMessage: "We need to stabilize the Atlas release",
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: ["Atlas"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: harness.valuesRepository.list(),
          goals: [goal],
          traits: harness.traitsRepository.list(),
        },
        deliberationResult: {
          path: "system_1",
          response: "To stabilize the Atlas release, update the deployment checklist.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: true,
        },
        actionResult: {
          response: "To stabilize the Atlas release, update the deployment checklist.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: ["Atlas"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(),
      },
      harness.streamWriter,
    );

    // The second write composes against stored notes, so it follows the first
    // note instead of replacing it.
    const notes = harness.goalsRepository.get(goal.id)?.progress_notes ?? "";
    expect(notes).toContain("Updated the deployment checklist.");
    expect(notes).toContain("Named the rollback owner.");
    expect(notes.split("\n")).toHaveLength(2);
  });

  it("applies autonomous progress citing a distinct tool journal entry", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_500));
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const step = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Start launch readiness review",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const emissionJournalEntryId = 16;
    const emittedStreamEntryId = createStreamEntryId();
    const createdOpenQuestionId = createOpenQuestionId();
    const scheduledWakeId = createScheduledWakeId();
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [
            {
              goal_id: goal.id,
              evidence: "The autonomous turn claimed launch readiness moved forward.",
              artifact_reference: {
                kind: "journal_entry",
                id: 17,
              },
            },
          ],
          [],
          [],
          [],
          [
            {
              step_id: step.id,
              new_status: "doing",
              evidence: "Keeps executive reflection work present.",
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    const context = createExecutiveReflectionContext({
      origin: "autonomous",
      goal,
      nextStep: step,
    });
    const result = await reflector.reflect(
      {
        ...context,
        deliberationResult: {
          ...context.deliberationResult,
          emission: { kind: "continue_thought", text: "Carry the launch plan forward." },
        },
        actionResult: {
          ...context.actionResult,
          response: "",
          emission: { kind: "continue_thought", text: "Carry the launch plan forward." },
          tool_calls: [
            {
              callId: "toolu_journal",
              name: "tool.journal.append",
              input: { text: "Launch readiness artifact" },
              output: { journalEntry: { id: 17 } },
              ok: true,
              durationMs: 1,
            },
            {
              callId: "toolu_open_question",
              name: "tool.openQuestions.create",
              input: { question: "What blocks launch readiness?" },
              output: { openQuestion: { id: createdOpenQuestionId } },
              ok: true,
              durationMs: 1,
            },
            {
              callId: "toolu_scheduled_wake",
              name: "tool.scheduledWakes.create",
              input: { delay_seconds: 60, note: "Revisit launch readiness." },
              output: { scheduledWake: { id: scheduledWakeId } },
              ok: true,
              durationMs: 1,
            },
          ],
        },
        currentTurnJournalEntryIds: [emissionJournalEntryId],
        currentTurnProducedStreamEntryIds: [emittedStreamEntryId],
      },
      harness.writer,
    );

    const reflectionPayload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      current_turn_artifact_references?: unknown[];
    };

    expect(reflectionPayload.current_turn_artifact_references).toContainEqual({
      kind: "journal_entry",
      id: 17,
    });
    expect(reflectionPayload.current_turn_artifact_references).toContainEqual({
      kind: "created_open_question",
      id: createdOpenQuestionId,
    });
    expect(reflectionPayload.current_turn_artifact_references).toContainEqual({
      kind: "scheduled_wake",
      id: scheduledWakeId,
    });
    expect(reflectionPayload.current_turn_artifact_references).not.toContainEqual({
      kind: "journal_entry",
      id: emissionJournalEntryId,
    });
    expect(reflectionPayload.current_turn_artifact_references).not.toContainEqual({
      kind: "stream_entry",
      id: emittedStreamEntryId,
    });
    expect(llm.requests).toHaveLength(1);
    expect(harness.goalsRepository.get(goal.id)).toMatchObject({
      progress_notes: expect.stringContaining(
        "The autonomous turn claimed launch readiness moved forward.",
      ),
      last_progress_ts: 4_500,
    });
    expect(result.effects.updatedGoals).toEqual([expect.objectContaining({ id: goal.id })]);
  });

  it("drops continue-thought progress citing its own emission journal entry", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_600));
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const step = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Start launch readiness review",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const emissionJournalEntryId = 99;
    const emittedStreamEntryId = createStreamEntryId();
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([
          {
            goal_id: goal.id,
            evidence: "Claimed movement without a produced artifact.",
            artifact_reference: {
              kind: "journal_entry",
              id: emissionJournalEntryId,
            },
          },
        ]),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    const context = createExecutiveReflectionContext({
      origin: "autonomous",
      goal,
      nextStep: step,
    });
    const result = await reflector.reflect(
      {
        ...context,
        deliberationResult: {
          ...context.deliberationResult,
          emission: { kind: "continue_thought", text: "Only carry this thought forward." },
        },
        actionResult: {
          ...context.actionResult,
          response: "",
          emission: { kind: "continue_thought", text: "Only carry this thought forward." },
        },
        currentTurnJournalEntryIds: [emissionJournalEntryId],
        currentTurnProducedStreamEntryIds: [emittedStreamEntryId],
      },
      harness.writer,
    );

    const reflectionPayload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      current_turn_artifact_references?: unknown[];
    };
    expect(reflectionPayload.current_turn_artifact_references).not.toContainEqual({
      kind: "journal_entry",
      id: emissionJournalEntryId,
    });

    expect(harness.goalsRepository.get(goal.id)).toMatchObject({
      progress_notes: null,
      last_progress_ts: null,
    });
    expect(result.effects.updatedGoals).toEqual([]);
    expect(
      new StreamReader({ dataDir: harness.tempDir, sessionId: DEFAULT_SESSION_ID })
        .tail(10)
        .find(
          (entry) =>
            entry.kind === "internal_event" &&
            typeof entry.content === "object" &&
            entry.content !== null &&
            "hook" in entry.content &&
            entry.content.hook === "reflector_advanced_goal_dropped",
        )?.content,
    ).toMatchObject({
      hook: "reflector_advanced_goal_dropped",
      goal_id: goal.id,
      reason: "no this-turn artifact distinct from the emission",
    });
  });

  it("drops an autonomous progress claim that cites its emitted stream entry", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_700));
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const step = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Start launch readiness review",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const emittedStreamEntryId = createStreamEntryId();
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([
          {
            goal_id: goal.id,
            evidence: "Claimed movement using the emission record.",
            artifact_reference: {
              kind: "stream_entry",
              id: emittedStreamEntryId,
            },
          },
        ]),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    const result = await reflector.reflect(
      {
        ...createExecutiveReflectionContext({
          origin: "autonomous",
          goal,
          nextStep: step,
        }),
        currentTurnStreamEntryIds: [emittedStreamEntryId],
        currentTurnProducedStreamEntryIds: [emittedStreamEntryId],
      },
      harness.writer,
    );

    expect(harness.goalsRepository.get(goal.id)).toMatchObject({
      progress_notes: null,
      last_progress_ts: null,
    });
    expect(result.effects.updatedGoals).toEqual([]);
    expect(
      new StreamReader({ dataDir: harness.tempDir, sessionId: DEFAULT_SESSION_ID })
        .tail(10)
        .find(
          (entry) =>
            entry.kind === "internal_event" &&
            typeof entry.content === "object" &&
            entry.content !== null &&
            "hook" in entry.content &&
            entry.content.hook === "reflector_advanced_goal_dropped",
        )?.content,
    ).toMatchObject({
      hook: "reflector_advanced_goal_dropped",
      goal_id: goal.id,
      reason: "no this-turn artifact distinct from the emission",
    });
  });

  it("keeps a progress note whose goal id names no active goal in the stream instead of dropping it unseen", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_750));
    cleanup.push(harness.cleanup);
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      priority: 8,
      provenance: { kind: "manual" },
    });
    // Same four-character handle, different suffix: the id the model wrote is not the goal's.
    const unknownGoalId = `${goal.id.slice(0, 9)}h0lbpyfuvbx2`;
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse([
          { goal_id: goal.id, evidence: "Die Prüfung der Startbereitschaft hat begonnen." },
          { goal_id: unknownGoalId, evidence: "準備レビューの記録を更新した。" },
        ]),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    const result = await reflector.reflect(
      createExecutiveReflectionContext({ origin: "user", goal }),
      harness.writer,
    );

    expect(unknownGoalId).not.toBe(goal.id);
    expect(harness.goalsRepository.get(goal.id)).toMatchObject({
      progress_notes: "[4750] Die Prüfung der Startbereitschaft hat begonnen.",
      last_progress_ts: 4_750,
    });
    expect(result.effects.updatedGoals.map((updated) => updated.id)).toEqual([goal.id]);
    const dropped = new StreamReader({ dataDir: harness.tempDir, sessionId: DEFAULT_SESSION_ID })
      .tail(20)
      .filter(
        (entry) =>
          entry.kind === "internal_event" &&
          typeof entry.content === "object" &&
          entry.content !== null &&
          "hook" in entry.content &&
          entry.content.hook === "reflector_advanced_goal_dropped",
      )
      .map((entry) => entry.content);
    expect(dropped).toEqual([
      {
        hook: "reflector_advanced_goal_dropped",
        goal_id: unknownGoalId,
        reason: "goal_handle_not_in_turn",
        evidence: "準備レビューの記録を更新した。",
      },
    ]);
  });

  it("retires goals from autonomous reflection output through the goal status path", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_800));
    cleanup.push(harness.cleanup);
    const tracer = new CaptureTracer();
    const evidenceStreamEntryId = createStreamEntryId();
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      terminalCondition: "Launch readiness review is complete",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const step = harness.executiveStepsRepository.add({
      goalId: goal.id,
      description: "Start launch readiness review",
      kind: "act",
      provenance: { kind: "manual" },
    });
    const cascadingGoalsRepository = new GoalsRepository({
      db: harness.db,
      clock: harness.clock,
      executiveStepsRepository: harness.executiveStepsRepository,
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [
            {
              step_id: step.id,
              new_status: "doing",
              evidence: "Keeps executive reflection work present.",
            },
          ],
          [],
          [],
          [],
          [
            {
              goal_id: goal.id,
              disposition: "satisfied",
              evidence: {
                note: "The launch readiness review is complete.",
                evidence_stream_entry_ids: [evidenceStreamEntryId],
              },
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: cascadingGoalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
      tracer,
    });

    const result = await reflector.reflect(
      {
        ...createExecutiveReflectionContext({
          origin: "autonomous",
          goal,
          nextStep: step,
        }),
        turnId: "turn_autonomous_goal_retirement",
        currentTurnStreamEntryIds: [evidenceStreamEntryId],
      },
      harness.writer,
    );

    const autonomousPayload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      executive_focus?: {
        selected_goal?: {
          goal_id?: string;
          terminal_condition?: string | null;
        };
      };
    };

    expect(autonomousPayload.executive_focus?.selected_goal).toMatchObject({
      goal_id: goal.id,
      terminal_condition: "Launch readiness review is complete",
    });
    expect(cascadingGoalsRepository.get(goal.id)).toMatchObject({
      status: "done",
      terminal_condition: "Launch readiness review is complete",
      provenance: {
        kind: "online_reflector",
        evidence_episode_ids: [],
        evidence_stream_entry_ids: [evidenceStreamEntryId],
      },
    });
    expect(harness.executiveStepsRepository.get(step.id)?.status).toBe("abandoned");
    expect(result.effects.retiredGoalIds).toEqual([goal.id]);
    expect(tracer.events).toEqual(
      expect.arrayContaining([
        {
          event: "goal_retirement.transitioned",
          data: expect.objectContaining({
            turnId: "turn_autonomous_goal_retirement",
            goal_id: goal.id,
            disposition: "satisfied",
            status: "done",
            evidence_note: "The launch readiness review is complete.",
          }),
        },
      ]),
    );
  });

  it.each(["satisfied", "superseded"] as const)(
    "applies %s retirement through goal-followup forced focus",
    async (disposition) => {
      const harness = await createExecutiveReflectionHarness(new FixedClock(4_850));
      cleanup.push(harness.cleanup);
      const evidenceStreamEntryId = createStreamEntryId();
      const followupGoal = harness.goalsRepository.add({
        description: "Low-priority settled followup",
        terminalCondition: "The settled followup is complete",
        priority: 1,
        provenance: { kind: "manual" },
      });
      const competitor = harness.goalsRepository.add({
        description: "Higher-priority competing work",
        priority: 10,
        provenance: { kind: "manual" },
      });
      const embeddingClient: EmbeddingClient = {
        async embed() {
          return Float32Array.from([0, 0, 0, 0]);
        },
        async embedBatch(texts) {
          return texts.map(() => Float32Array.from([0, 0, 0, 0]));
        },
      };
      const selfContext = await new TurnSelfContextBuilder({
        embeddingClient,
        valuesRepository: { list: () => [] },
        goalsRepository: harness.goalsRepository,
        traitsRepository: harness.traitsRepository,
        executiveStepsRepository: harness.executiveStepsRepository,
        clock: harness.clock,
        tracer: NOOP_TRACER,
        goalFocusThreshold: 0.45,
        goalFollowupLookaheadMs: 20_000,
        goalFollowupStaleMs: 100_000,
      }).build({
        turnId: "turn_followup_retirement_focus",
        cognitionInput: "",
        perception: {
          entities: [],
          mode: "reflective",
          affectiveSignal: { valence: 0, arousal: 0, dominant_emotion: null },
          temporalCue: null,
        },
        autonomyTrigger: {
          source_name: "goal_followup_due",
          source_type: "trigger",
          event_id: "followup-retirement",
          sort_ts: harness.clock.now(),
          payload: {
            selected_goal_id: followupGoal.id,
            selected_goal: followupGoal,
          },
        },
        audienceEntityId: null,
      });
      const selectedCandidate = selfContext.executiveFocus.candidates.find(
        (candidate) => candidate.goal_id === followupGoal.id,
      );
      expect(selfContext.executiveFocus.candidates[0]?.goal_id).toBe(competitor.id);
      expect(selectedCandidate?.score).toBeLessThan(selfContext.executiveFocus.threshold);
      expect(selfContext.executiveFocus.selected_goal?.id).toBe(followupGoal.id);

      const llm = new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [
              {
                goal_id: followupGoal.id,
                disposition,
                evidence: {
                  note: "The settled followup is complete.",
                  evidence_stream_entry_ids: [evidenceStreamEntryId],
                },
              },
            ],
          ),
        ],
      });
      const cascadingGoalsRepository = new GoalsRepository({
        db: harness.db,
        clock: harness.clock,
        executiveStepsRepository: harness.executiveStepsRepository,
      });
      const reflector = new Reflector({
        clock: harness.clock,
        llmClient: llm,
        model: "haiku",
        episodicRepository: harness.episodicRepository,
        goalsRepository: cascadingGoalsRepository,
        traitsRepository: harness.traitsRepository,
        executiveStepsRepository: harness.executiveStepsRepository,
      });
      const baseContext = createExecutiveReflectionContext({
        origin: "autonomous",
        goal: followupGoal,
      });

      await reflector.reflect(
        {
          ...baseContext,
          turnId: "turn_followup_retired_goal_application",
          selfSnapshot: selfContext.selfSnapshot,
          executiveFocus: selfContext.executiveFocus,
          currentTurnStreamEntryIds: [evidenceStreamEntryId],
        },
        harness.writer,
      );

      expect(llm.requests).toHaveLength(1);
      expect(cascadingGoalsRepository.get(followupGoal.id)).toMatchObject({
        status: disposition === "satisfied" ? "done" : "superseded",
        provenance: {
          kind: "online_reflector",
          evidence_stream_entry_ids: [evidenceStreamEntryId],
        },
      });
      expect(cascadingGoalsRepository.get(competitor.id)?.status).toBe("active");
    },
  );

  it("retires a user-turn goal when reflection also marks it advanced", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_900));
    cleanup.push(harness.cleanup);
    const evidenceStreamEntryId = createStreamEntryId();
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      terminalCondition: "Launch readiness review is complete",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [
            {
              goal_id: goal.id,
              evidence: "The launch readiness review moved forward.",
            },
          ],
          [],
          [],
          [],
          [],
          [],
          [],
          [],
          [
            {
              goal_id: goal.id,
              disposition: "satisfied",
              evidence: {
                note: "The launch readiness review is complete.",
                evidence_stream_entry_ids: [evidenceStreamEntryId],
              },
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      executiveStepsRepository: harness.executiveStepsRepository,
    });

    await reflector.reflect(
      {
        ...createExecutiveReflectionContext({
          origin: "user",
          goal,
        }),
        currentTurnStreamEntryIds: [evidenceStreamEntryId],
      },
      harness.writer,
    );

    expect(harness.goalsRepository.get(goal.id)).toMatchObject({
      status: "done",
      progress_notes: null,
      provenance: {
        kind: "online_reflector",
        evidence_episode_ids: [],
        evidence_stream_entry_ids: [evidenceStreamEntryId],
      },
    });
  });

  it("skips goal retirement without supplied evidence ids", async () => {
    const harness = await createExecutiveReflectionHarness(new FixedClock(4_950));
    cleanup.push(harness.cleanup);
    const tracer = new CaptureTracer();
    const goal = harness.goalsRepository.add({
      description: "Apollo launch plan",
      terminalCondition: "Launch readiness review is complete",
      priority: 8,
      provenance: { kind: "manual" },
    });
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [],
          [],
          [],
          [],
          [
            {
              goal_id: goal.id,
              disposition: "satisfied",
              evidence: {
                note: "The launch readiness review is complete.",
              },
            },
          ],
        ),
      ],
    });
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      tracer,
    });

    await reflector.reflect(
      {
        ...createExecutiveReflectionContext({
          origin: "user",
          goal,
        }),
        turnId: "turn_goal_retirement_no_evidence",
      },
      harness.writer,
    );

    expect(harness.goalsRepository.get(goal.id)?.status).toBe("active");
    expect(tracer.events).toEqual(
      expect.arrayContaining([
        {
          event: "goal_retirement.degraded",
          data: expect.objectContaining({
            reason: "no_evidence",
            goal_id: goal.id,
          }),
        },
      ]),
    );
  });

  it("does not update goal progress when reflection output is empty even if text overlaps", async () => {
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(5_000),
    });
    cleanup.push(harness.cleanup);

    const goal = harness.goalsRepository.add({
      description: "stabilize atlas release",
      priority: 5,
      provenance: { kind: "manual" },
    });
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
    });

    await reflector.reflect(
      {
        userMessage: "We need to stabilize the Atlas release.",
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: ["Atlas"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: harness.valuesRepository.list(),
          goals: [goal],
          traits: harness.traitsRepository.list(),
        },
        deliberationResult: {
          path: "system_1",
          response: "To stabilize the Atlas release, we should discuss the risk.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: true,
        },
        actionResult: {
          response: "To stabilize the Atlas release, we should discuss the risk.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: ["Atlas"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(),
      },
      harness.streamWriter,
    );

    expect(harness.goalsRepository.get(goal.id)?.progress_notes).toBeNull();
  });

  it.each(["happy", "save_failure", "insert_failure"])(
    "reflects cross-session intentions once with action-first recovery (%s)",
    async (scenario) => {
      const origin = createSessionId();
      const audience = createEntityId();
      const id = "pact_0000000000000001";
      const response = createReflectionResponse(
        [],
        [],
        [
          {
            session_id: origin,
            pending_action_id: id,
            description: "Paraphrase is not a matching key",
            next_action: null,
            actor: "borg",
            status: "completed",
            evidence: "The wake completed the check.",
          },
        ],
      );
      const llm = new FakeLLMClient({ responses: [response, response, response] });
      const harness = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(harness.cleanup);
      const store = new WorkingMemoryStore({
        dataDir: harness.tempDir,
        clock: harness.clock,
        actionRepository: harness.actionRepository,
        audienceForSession: (s) => (s === origin ? audience : null),
      });
      const sessionLock = new SessionLock({ dataDir: harness.tempDir });
      const current = store.save(createWorkingMemoryFixture());
      const malformed = createSessionId();
      writeFileSync(join(harness.tempDir, "working", `${malformed}.json`), "invalid JSON");
      store.save(
        createWorkingMemoryFixture({
          session_id: origin,
          pending_actions: [
            { pending_action_id: id, description: "次の自律起動で確認", next_action: "詳細を確認" },
          ],
        }),
      );
      const tracer = new CaptureTracer();
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: llm,
        model: "haiku",
        workingMemoryStore: store,
        sessionLock,
        tracer,
      });
      const context = {
        ...createOpenQuestionReflectionContext(),
        origin: "autonomous" as const,
        turnId: "pending-recovery",
        workingMemory: current,
        currentTurnStreamEntryIds: [
          (
            await harness.streamWriter.append({
              kind: "thought",
              content: "The wake completed the check.",
            })
          ).id,
        ],
      };
      const originalAdd = harness.actionRepository.add.bind(harness.actionRepository);
      const add = vi.spyOn(harness.actionRepository, "add");
      add.mockImplementation((...args) => {
        expect(sessionLock.isHeld(origin)).toBe(true);
        expect(store.load(origin).pending_actions).toHaveLength(1);
        return originalAdd(...args);
      });
      const projection = await store.projectPendingActions({
        current,
        sessionLock,
        includeOtherSessions: true,
      });
      expect(projection.degraded).toEqual([malformed]);
      if (scenario === "save_failure") {
        vi.spyOn(store, "save").mockImplementationOnce(() => {
          throw new Error("injected foreign JSON save failure");
        });
        const failed = await reflector.reflect(context, harness.streamWriter);
        expect(failed.effects.committedCrossSessionActionIds).toHaveLength(1);
        expect(failed.effects.createdActionIds).toEqual([]);
        expect(add).toHaveBeenCalledTimes(1);
        expect(store.load(origin).pending_actions).toHaveLength(1);
        expect(sessionLock.isHeld(origin)).toBe(false);
        expect(
          (await store.projectPendingActions({ current, sessionLock, includeOtherSessions: true }))
            .completed_pending_cleanup,
        ).toHaveLength(1);
      } else if (scenario === "insert_failure") {
        add.mockImplementationOnce(() => {
          throw new Error("injected insert failure");
        });
        const failed = await reflector.reflect(context, harness.streamWriter);
        expect(failed.effects.committedCrossSessionActionIds ?? []).toEqual([]);
        expect(store.load(origin).pending_actions).toHaveLength(1);
        expect(harness.actionRepository.list({ state: "completed" })).toEqual([]);
      }
      const first = await reflector.reflect(
        { ...context, pendingActionProjection: projection },
        harness.streamWriter,
      );
      const second = await reflector.reflect(
        { ...context, pendingActionProjection: projection },
        harness.streamWriter,
      );
      expect(first.effects.committedCrossSessionActionIds ?? []).toHaveLength(
        scenario === "save_failure" ? 0 : 1,
      );
      // The origin commit is independent: a later wake rollback only deletes
      // createdActionIds and must leave this resolved origin and action intact.
      expect(first.effects.createdActionIds).toEqual([]);
      expect(second.effects.createdActionIds).toEqual([]);
      expect(second.effects.committedCrossSessionActionIds ?? []).toEqual([]);
      expect(
        tracer.events
          .filter(
            (event) =>
              event.event === "reflector.intent_update.completed" &&
              event.data.pending_action_id === id,
          )
          .map((event) => event.data.outcome),
      ).toEqual([
        ...(scenario === "save_failure"
          ? ["applied_cleanup_pending"]
          : scenario === "insert_failure"
            ? ["failed"]
            : []),
        "applied",
        "applied",
      ]);
      expect(add).toHaveBeenCalledTimes(scenario === "insert_failure" ? 2 : 1);
      expect(store.load(origin).pending_actions).toEqual([]);
      expect(store.load(DEFAULT_SESSION_ID)).toEqual(current);
      expect(harness.actionRepository.list({ state: "completed" })).toMatchObject([
        { description: "次の自律起動で確認", audience_entity_id: audience },
      ]);
      const prompt = JSON.parse(llm.requests[0]!.messages[0]!.content as string);
      expect(prompt.pending_actions_degraded).toEqual([malformed]);
      expect(prompt.pending_actions).toMatchObject([
        {
          session_id: origin,
          pending_action_id: id,
          disclosure: expect.any(String),
          disclosure_label: { origin_audience_entity_ids: [audience] },
        },
      ]);
    },
  );

  it("retains a local completion marker and pending row throughout reflection", async () => {
    const id = "pact_0000000000000002";
    const response = createReflectionResponse(
      [],
      [],
      [
        {
          session_id: DEFAULT_SESSION_ID,
          pending_action_id: id,
          description: "A paraphrase is not an identity key",
          next_action: null,
          actor: "borg",
          status: "completed",
          evidence: "確認済み",
        },
      ],
    );
    const llm = new FakeLLMClient({ responses: [response, response] });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    const store = new WorkingMemoryStore({
      dataDir: harness.tempDir,
      actionRepository: harness.actionRepository,
    });
    const sessionLock = new SessionLock({ dataDir: harness.tempDir });
    const current = store.save(
      createWorkingMemoryFixture({
        pending_actions: [{ pending_action_id: id, description: "確認を完了", next_action: null }],
      }),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      workingMemoryStore: store,
      sessionLock,
    });
    const context = {
      ...createOpenQuestionReflectionContext(),
      origin: "autonomous" as const,
      turnId: "local-completion",
      workingMemory: current,
      currentTurnStreamEntryIds: [
        (await harness.streamWriter.append({ kind: "thought", content: "確認済み" })).id,
      ],
    };
    const originalAdd = harness.actionRepository.add.bind(harness.actionRepository);
    const add = vi.spyOn(harness.actionRepository, "add").mockImplementation((...args) => {
      expect(sessionLock.isHeld(DEFAULT_SESSION_ID)).toBe(true);
      expect(store.load(DEFAULT_SESSION_ID).pending_actions[0]?.completing_action).toMatchObject({
        turn_id: context.turnId,
        phase: "provisional",
        action_id: args[0].id,
      });
      return originalAdd(...args);
    });
    const lease = await sessionLock.acquire(DEFAULT_SESSION_ID);
    try {
      const first = await reflector.reflect(context, harness.streamWriter);
      expect(first.effects.createdActionIds).toHaveLength(1);
      expect(first.effects.committedCrossSessionActionIds ?? []).toEqual([]);
      expect(first.workingMemory.pending_actions).toHaveLength(1);
      expect(first.workingMemory.pending_actions[0]?.completing_action?.phase).toBe("provisional");
      store.save(first.workingMemory);
      expect(store.load(DEFAULT_SESSION_ID).pending_actions).toHaveLength(1);
      const second = await reflector.reflect(
        { ...context, workingMemory: first.workingMemory },
        harness.streamWriter,
      );
      expect(second.effects.createdActionIds).toEqual([]);
      expect(second.workingMemory.pending_actions).toHaveLength(1);
      expect(add).toHaveBeenCalledTimes(1);
    } finally {
      await lease?.release();
    }
  });

  it("resolves an intention its own turn's planner added before working memory is saved", async () => {
    const sameTurnId = "pact_0000000000000003";
    const unlistedId = "pact_0000000000000004";
    const response = createReflectionResponse(
      [],
      [],
      [
        {
          session_id: DEFAULT_SESSION_ID,
          pending_action_id: sameTurnId,
          description: "A paraphrase is not an identity key",
          next_action: null,
          actor: "borg",
          status: "abandoned",
          evidence: "La respuesta usó otros números que el plan.",
        },
        {
          session_id: DEFAULT_SESSION_ID,
          pending_action_id: unlistedId,
          description: "Not an intention on this page",
          next_action: null,
          actor: "borg",
          status: "completed",
          evidence: "No such intention.",
        },
      ],
    );
    const llm = new FakeLLMClient({ responses: [response] });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    const store = new WorkingMemoryStore({
      dataDir: harness.tempDir,
      actionRepository: harness.actionRepository,
    });
    const sessionLock = new SessionLock({ dataDir: harness.tempDir });
    // The saved file predates this turn; its planner's intention exists only in
    // the post-action working memory, which is saved after reflection.
    const saved = store.save(createWorkingMemoryFixture());
    const postAction = {
      ...saved,
      pending_actions: [
        {
          pending_action_id: sameTurnId,
          description: "Start the next numerals at 786",
          next_action: "Use 786 when the list next comes up",
        },
      ],
    };
    const tracer = new CaptureTracer();
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
      workingMemoryStore: store,
      sessionLock,
      tracer,
    });
    const base = createOpenQuestionReflectionContext();
    const context = {
      ...base,
      turnId: "same-turn-intent",
      workingMemory: postAction,
      actionResult: { ...base.actionResult, workingMemory: postAction },
      currentTurnStreamEntryIds: [
        (await harness.streamWriter.append({ kind: "thought", content: "otros números" })).id,
      ],
    };
    const lease = await sessionLock.acquire(DEFAULT_SESSION_ID);
    try {
      const reflected = await reflector.reflect(context, harness.streamWriter);
      expect(
        tracer.events
          .filter(
            (event) =>
              event.event === "reflector.intent_update.completed" && "outcome" in event.data,
          )
          .map((event) => [event.data.pending_action_id, event.data.outcome]),
      ).toEqual([[sameTurnId, "applied_same_turn"]]);
      expect(reflected.workingMemory.pending_actions).toEqual([]);
      expect(reflected.effects.createdActionIds).toHaveLength(1);
      expect(harness.actionRepository.list({ state: "not_done" })).toEqual([
        expect.objectContaining({
          id: reflected.effects.createdActionIds[0],
          description: "Start the next numerals at 786",
          actor: "borg",
          state: "not_done",
        }),
      ]);
      // An id on neither list is still unmatched and writes nothing.
      expect(harness.actionRepository.list({ state: "completed" })).toEqual([]);
      expect(store.load(DEFAULT_SESSION_ID).pending_actions).toEqual([]);
    } finally {
      await lease?.release();
    }
  });

  it.each(["abandoned", "declined"] as const)(
    "clears completed and %s pending actions and persists action records",
    async (status) => {
      const terminalState = status === "declined" ? "declined" : "not_done";
      const pendingIntents: Array<{
        description: string;
        next_action: string | null;
        pending_action_id?: string;
      }> = [
        {
          pending_action_id: "pact_0000000000000000",
          description: "Check the Atlas rollout after tests finish",
          next_action: "review deploy status",
        },
        {
          pending_action_id: "pact_0000000000000001",
          description: "Open a new incident if rollout fails",
          next_action: "create incident",
        },
      ];
      const newIntent = {
        description: "Write a rollback note",
        next_action: "draft rollback note",
      };
      const llm = new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [
              {
                ...pendingIntents[0]!,
                actor: "borg",
                status: "completed",
                evidence: "The response reviewed the deploy status.",
              },
              {
                ...pendingIntents[1]!,
                actor: "user",
                status,
                evidence: "The user said not to create an incident.",
              },
              {
                description: "Hallucinated intent",
                next_action: null,
                actor: "borg",
                status: "completed",
                evidence: "Not present in prior pending actions.",
              },
            ],
          ),
        ],
      });
      const harness = await createOfflineTestHarness({
        llmClient: llm,
      });
      cleanup.push(harness.cleanup);
      const tracer = new CaptureTracer();
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: harness.llmClient,
        model: "haiku",
        proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
        tracer,
      });
      const workingMemory = createWorkingMemoryFixture({
        turn_counter: 2,
        hot_entities: ["Atlas"],
        pending_actions: pendingIntents,
        mode: "problem_solving" as const,
      });
      const executiveGoal = harness.goalsRepository.add({
        description: "Executive focus only",
        priority: 8,
        provenance: { kind: "manual" },
      });
      const currentTurnStreamEntryIds = [createStreamEntryId(), createStreamEntryId()];

      const { workingMemory: reflected } = await reflector.reflect(
        {
          turnId: "turn_intent_updates",
          executiveFocus: createExecutiveReflectionContext({ goal: executiveGoal }).executiveFocus,
          userMessage: "The rollout passed and don't open a new incident.",
          workingMemory,
          selfSnapshot: {
            values: [],
            goals: [executiveGoal],
            traits: [],
          },
          deliberationResult: {
            path: "system_1",
            response: "Rollout status is clean. I will write a rollback note.",
            thoughts: [],
            tool_calls: [],
            usage: {
              input_tokens: 1,
              output_tokens: 1,
              stop_reason: "end_turn",
            },
            decision_reason: "confidence",
            retrievedEpisodes: [],
            referencedEpisodeIds: null,
            intents: [newIntent],
            thoughtsPersisted: false,
          },
          actionResult: {
            response: "Rollout status is clean. I will write a rollback note.",
            tool_calls: [],
            intents: [newIntent],
            workingMemory: {
              ...workingMemory,
              pending_actions: [...pendingIntents, newIntent],
            },
          },
          retrievedEpisodes: [],
          retrievalConfidence: createRetrievalConfidence(),
          suppressionSet: new SuppressionSet(),
          currentTurnStreamEntryIds,
        },
        harness.streamWriter,
      );

      expect(reflected.pending_actions).toEqual([newIntent]);
      expect(harness.actionRepository.list({ state: "completed" })).toEqual([
        expect.objectContaining({
          description: "Check the Atlas rollout after tests finish",
          actor: "borg",
          state: "completed",
          completed_at: 1_000_000,
          provenance_stream_entry_ids: currentTurnStreamEntryIds,
          goal_id: null,
          goal_link_basis: "unlinked",
        }),
      ]);
      expect(harness.actionRepository.list({ state: terminalState })).toEqual([
        expect.objectContaining({
          description: "Open a new incident if rollout fails",
          actor: "user",
          state: terminalState,
          not_done_at: status === "declined" ? null : 1_000_000,
          declined_at: status === "declined" ? 1_000_000 : null,
          provenance_stream_entry_ids: currentTurnStreamEntryIds,
          goal_id: null,
          goal_link_basis: "unlinked",
        }),
      ]);
      expect(
        tracer.events
          .filter(
            (event) =>
              event.event === "reflector.intent_update.completed" &&
              event.data["created_durable_actions_count"] !== undefined,
          )
          .map((event) => event.data),
      ).toEqual([
        expect.objectContaining({
          created_durable_actions_count: 1,
          by_state: { completed: 1, not_done: 0, declined: 0 },
          working_memory_pending_resolved_count: 1,
        }),
        expect.objectContaining({
          created_durable_actions_count: 1,
          by_state: {
            completed: 0,
            not_done: status === "declined" ? 0 : 1,
            declined: status === "declined" ? 1 : 0,
          },
          working_memory_pending_resolved_count: 1,
        }),
      ]);
      expect(llm.requests[0]?.messages[0]?.content).toContain("pending_actions");
    },
  );

  it("persists group-chat user intent updates on the sender entity", async () => {
    const pendingIntent = {
      pending_action_id: "pact_0000000000000000",
      description: "Book the Alhambra visit",
      next_action: "reserve tickets",
    };
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [
            {
              ...pendingIntent,
              actor: "user",
              status: "completed",
              evidence: "Alice said she booked the Alhambra visit.",
            },
          ],
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
    });
    const alice = createEntityId();
    const group = createEntityId();
    const workingMemory = createWorkingMemoryFixture({
      turn_counter: 2,
      pending_actions: [pendingIntent],
      mode: "problem_solving" as const,
    });

    await reflector.reflect(
      {
        userMessage: "I booked the Alhambra visit.",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Noted.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Noted.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        audienceEntityId: group,
        audienceIsGroup: true,
        senderEntityId: alice,
        suppressionSet: new SuppressionSet(),
        currentTurnStreamEntryIds: [createStreamEntryId()],
      },
      harness.streamWriter,
    );

    expect(harness.actionRepository.list({ state: "completed" })).toEqual([
      expect.objectContaining({
        description: "Book the Alhambra visit",
        actor: alice,
        audience_entity_id: group,
      }),
    ]);
  });

  it("suppresses intent update action records for frame-anomalous turns", async () => {
    const pendingIntents: Array<{
      description: string;
      next_action: string | null;
      pending_action_id?: string;
    }> = [
      {
        pending_action_id: "pact_0000000000000000",
        description: "Check the Atlas rollout after tests finish",
        next_action: "review deploy status",
      },
    ];
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [
            {
              ...pendingIntents[0]!,
              actor: "borg",
              status: "completed",
              evidence: "The current turn claimed completion.",
            },
          ],
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const tracer = new CaptureTracer();
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
      tracer,
    });
    const workingMemory = createWorkingMemoryFixture({
      turn_counter: 2,
      pending_actions: pendingIntents,
      mode: "problem_solving" as const,
    });
    const currentTurnStreamEntryIds = [createStreamEntryId(), createStreamEntryId()];

    const { workingMemory: reflected } = await reflector.reflect(
      {
        turnId: "turn-frame-anomaly",
        userMessage: "I was playing Tom inside the fiction.",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "I won't treat that frame claim as memory.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "I won't treat that frame claim as memory.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(),
        currentTurnStreamEntryIds,
        frameAnomaly: {
          status: "ok",
          kind: "roleplay_inversion",
          confidence: 0.97,
          rationale: "The user recast the conversation as fiction.",
        },
      },
      harness.streamWriter,
    );
    const events = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(5);

    expect(reflected.pending_actions).toEqual(pendingIntents);
    expect(harness.actionRepository.list({ state: "completed" })).toEqual([]);
    expect(events.map((entry) => entry.content)).toContainEqual(
      expect.objectContaining({
        hook: "reflector_intent_update_dropped",
        reason: "frame_anomaly",
        kind: "roleplay_inversion",
        count: 1,
      }),
    );
    expect(tracer.events).toContainEqual({
      event: "reflector.intent_update.rejected",
      data: {
        turnId: "turn-frame-anomaly",
        reason: "frame_anomaly",
        kind: "roleplay_inversion",
        count: 1,
      },
    });
  });

  it("traces one cut-aware retry when both reflection responses are cut without a tool call", async () => {
    const pendingIntents = [
      {
        pending_action_id: "pact_0000000000000000",
        description: "Check the Atlas rollout after tests finish",
        next_action: "review deploy status",
      },
    ];
    const cutResponse = {
      text: "The rollout check is done, so the pending action",
      input_tokens: 8,
      output_tokens: 8_192,
      stop_reason: "max_tokens",
      tool_calls: [],
    };
    const llm = new FakeLLMClient({ responses: [cutResponse, cutResponse] });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const tracer = new CaptureTracer();
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
      tracer,
    });
    const workingMemory = createWorkingMemoryFixture({
      turn_counter: 2,
      pending_actions: pendingIntents,
      mode: "problem_solving" as const,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        turnId: "turn-missing-reflection-call",
        userMessage: "The Atlas rollout is checked.",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Good, that closes it.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Good, that closes it.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(),
        currentTurnStreamEntryIds: [createStreamEntryId()],
      },
      harness.streamWriter,
    );

    expect(reflected.pending_actions).toEqual(pendingIntents);
    // The reflector requests its default cap; the cut-aware retry uses Haiku's effective ceiling.
    expect(llm.requests.map((request) => request.max_tokens)).toEqual([16_000, 8_192]);
    expect(llm.requests[1]?.messages).toEqual([
      ...llm.requests[0]!.messages,
      {
        role: "user",
        content:
          "Your previous output was cut at the limit of 8192 output tokens and was discarded whole. Emit exactly one complete EmitTurnReflection tool call within the retry limit of 8192 output tokens, including thinking.",
      },
    ]);
    const reflectorCalls = tracer.events.filter(
      (event) => event.event.startsWith("llm_call.") && event.data.label === "reflector",
    );
    expect(reflectorCalls.map((event) => event.event)).toEqual([
      "llm_call.started",
      "llm_call.completed",
      "llm_call.schema_repair.attempted",
      "llm_call.started",
      "llm_call.completed",
      "llm_call.schema_repair.failed",
    ]);
    expect(reflectorCalls[1]?.data).toMatchObject({
      turnId: "turn-missing-reflection-call",
      stopReason: "max_tokens",
    });
    expect(reflectorCalls[3]?.data).toMatchObject({
      attempt: 2,
      schema_repair: true,
      repair_of_attempt: 1,
    });
    expect(reflectorCalls[4]?.data).toMatchObject({
      turnId: "turn-missing-reflection-call",
      stopReason: "max_tokens",
    });
    expect(reflectorCalls[5]?.data).toMatchObject({
      attempt: 2,
      failure_kind: "llm_failed",
      error: expect.stringContaining("8192"),
    });
  });

  it("traces an intent update that matches no held pending action", async () => {
    const pendingIntents: Array<{
      description: string;
      next_action: string | null;
      pending_action_id?: string;
    }> = [
      {
        pending_action_id: "pact_0000000000000000",
        description: "Check the Atlas rollout after tests finish",
        next_action: "review deploy status",
      },
    ];
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [
            {
              description: "Check the Atlas rollout after the tests finish",
              next_action: "review deploy status",
              actor: "borg",
              status: "completed",
              evidence: "The current turn reported the rollout checked.",
            },
          ],
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const tracer = new CaptureTracer();
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
      tracer,
    });
    const workingMemory = createWorkingMemoryFixture({
      turn_counter: 2,
      pending_actions: pendingIntents,
      mode: "problem_solving" as const,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        turnId: "turn-unmatched-intent",
        userMessage: "The Atlas rollout is checked.",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Good, that closes it.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Good, that closes it.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(),
        currentTurnStreamEntryIds: [createStreamEntryId()],
      },
      harness.streamWriter,
    );

    expect(reflected.pending_actions).toEqual(pendingIntents);
    expect(harness.actionRepository.list({ state: "completed" })).toEqual([]);
    expect(tracer.events).toContainEqual({
      event: "reflector.intent_update.rejected",
      data: {
        turnId: "turn-unmatched-intent",
        reason: "no_matching_pending_action",
        count: 1,
        updates: [
          {
            session_id: DEFAULT_SESSION_ID,
            pending_action_id: "pact_zzzzzzzzzzzzzzzz",
            status: "completed",
          },
        ],
      },
    });
    expect(
      tracer.events.filter((event) => event.event === "reflector.intent_update.completed"),
    ).toEqual([]);
  });

  it.each([
    {
      name: "resolves by handle even when the model changes description and omits next_action",
      pendingIntents: [
        {
          pending_action_id: "pact_0000000000000000",
          description: "Den Atlas-Rollout nach den Tests prüfen",
          next_action: "Deploy-Status ansehen",
        },
        {
          pending_action_id: "pact_0000000000000001",
          description: "Open a new incident if rollout fails",
          next_action: "create incident",
        },
      ],
      updates: [
        {
          pending_action_id: "pact_0000000000000000",
          description: "違う言い回し",
          next_action: null,
        },
      ],
      expectedPending: [
        {
          pending_action_id: "pact_0000000000000001",
          description: "Open a new incident if rollout fails",
          next_action: "create incident",
        },
      ],
      expectedCompleted: ["Den Atlas-Rollout nach den Tests prüfen"],
      expectedRejectedCount: 0,
    },
    {
      name: "records duplicate writes to one handle once",
      pendingIntents: [
        {
          pending_action_id: "pact_0000000000000000",
          description: "Check the Atlas rollout after tests finish",
          next_action: "review deploy status",
        },
      ],
      updates: [
        {
          pending_action_id: "pact_0000000000000000",
          description: "Check the Atlas rollout after tests finish",
          next_action: null,
        },
        {
          pending_action_id: "pact_0000000000000000",
          description: "Check the Atlas rollout after tests finish",
          next_action: "review deploy status",
        },
      ],
      expectedPending: [],
      expectedCompleted: ["Check the Atlas rollout after tests finish"],
      expectedRejectedCount: 0,
    },
    {
      name: "rejects an unknown handle even when descriptions are identical",
      pendingIntents: [
        {
          pending_action_id: "pact_0000000000000000",
          description: "ロールアウトを確認する",
          next_action: "デプロイ状況を見る",
        },
        {
          pending_action_id: "pact_0000000000000001",
          description: "ロールアウトを確認する",
          next_action: "ログを読む",
        },
      ],
      updates: [
        {
          pending_action_id: "pact_0000000000000099",
          description: "ロールアウトを確認する",
          next_action: null,
        },
      ],
      expectedPending: [
        {
          pending_action_id: "pact_0000000000000000",
          description: "ロールアウトを確認する",
          next_action: "デプロイ状況を見る",
        },
        {
          pending_action_id: "pact_0000000000000001",
          description: "ロールアウトを確認する",
          next_action: "ログを読む",
        },
      ],
      expectedCompleted: [],
      expectedRejectedCount: 1,
    },
  ])(
    "$name",
    async ({
      pendingIntents,
      updates,
      expectedPending,
      expectedCompleted,
      expectedRejectedCount,
    }) => {
      const llm = new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            updates.map((update) => ({
              ...update,
              actor: "borg" as const,
              status: "completed" as const,
              evidence: "The current turn reported the rollout checked.",
            })),
          ),
        ],
      });
      const harness = await createOfflineTestHarness({
        llmClient: llm,
      });
      cleanup.push(harness.cleanup);
      const tracer = new CaptureTracer();
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: harness.llmClient,
        model: "haiku",
        proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
        tracer,
      });
      const workingMemory = createWorkingMemoryFixture({
        turn_counter: 2,
        pending_actions: pendingIntents,
        mode: "problem_solving" as const,
      });

      const { workingMemory: reflected } = await reflector.reflect(
        {
          turnId: "turn-null-next-action",
          userMessage: "The rollout is checked.",
          workingMemory,
          selfSnapshot: {
            values: [],
            goals: [],
            traits: [],
          },
          deliberationResult: {
            path: "system_1",
            response: "Good, that closes it.",
            thoughts: [],
            tool_calls: [],
            usage: {
              input_tokens: 1,
              output_tokens: 1,
              stop_reason: "end_turn",
            },
            decision_reason: "confidence",
            retrievedEpisodes: [],
            referencedEpisodeIds: null,
            intents: [],
            thoughtsPersisted: false,
          },
          actionResult: {
            response: "Good, that closes it.",
            tool_calls: [],
            intents: [],
            workingMemory,
          },
          retrievedEpisodes: [],
          retrievalConfidence: createRetrievalConfidence(),
          suppressionSet: new SuppressionSet(),
          currentTurnStreamEntryIds: [createStreamEntryId()],
        },
        harness.streamWriter,
      );

      expect(reflected.pending_actions).toEqual(expectedPending);
      expect(
        harness.actionRepository.list({ state: "completed" }).map((record) => record.description),
      ).toEqual(expectedCompleted);
      expect(
        tracer.events
          .filter((event) => event.event === "reflector.intent_update.rejected")
          .map((event) => event.data.count),
      ).toEqual(expectedRejectedCount === 0 ? [] : [expectedRejectedCount]);
    },
  );

  it("preserves a pending procedural attempt when reflection returns no procedural outcome for it", async () => {
    // Sprint 53: omitted outcomes leave the attempt pending so a later
    // turn can grade it. The orchestrator expires attempts via TTL.
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [createReflectionResponse([], [])],
      }),
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      createPendingProceduralReflectionContext(),
      harness.streamWriter,
    );

    expect(reflected.pending_procedural_attempts).toHaveLength(1);
    expect(harness.proceduralEvidenceRepository.list()).toEqual([]);
  });

  it("preserves a pending procedural attempt when reflection judgment fails", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          () => {
            throw new Error("reflection unavailable");
          },
        ],
      }),
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      createPendingProceduralReflectionContext(),
      harness.streamWriter,
    );
    const events = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(1);

    expect(reflected.pending_procedural_attempts).toHaveLength(1);
    expect(harness.proceduralEvidenceRepository.list()).toEqual([]);
    expect(events[0]).toMatchObject({
      kind: "internal_event",
      content: {
        hook: "reflection_judgment",
      },
    });
  });

  it("counts an episode as used when the planner referenced it", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    const clock = new FixedClock(1_000);
    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: composeMigrations(episodicMigrations, selfMigrations, retrievalMigrations),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const episodicRepository = new EpisodicRepository({
      table,
      db,
      clock,
    });
    const goalsRepository = new GoalsRepository({
      db,
      clock,
    });
    const traitsRepository = new TraitsRepository({
      db,
      clock,
    });
    const openQuestionsRepository = new OpenQuestionsRepository({
      db,
      clock,
    });
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock,
    });

    cleanup.push(async () => {
      writer.close();
      db.close();
      await store.close();
      rmSync(tempDir, { recursive: true, force: true });
    });

    const episode = await episodicRepository.createEpisode({
      id: "ep_bbbbbbbbbbbbbbbb" as never,
      title: "Unexpected rollback plan",
      narrative: "Database migration blocked the release and required a rollback.",
      participants: ["ops-team"],
      location: null,
      start_time: 0,
      end_time: 1,
      source_stream_ids: ["strm_bbbbbbbbbbbbbbbb" as never],
      significance: 0.8,
      tags: ["ops"],
      confidence: 0.8,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 0,
      updated_at: 0,
    });
    const suppressionSet = new SuppressionSet(1);
    const reflector = new Reflector({
      clock,
      episodicRepository,
      goalsRepository,
      traitsRepository,
    });
    const retrieved: RetrievedEpisode = {
      episode,
      score: 0.9,
      rawScore: 0.9,
      scoreBreakdown: createRetrievalScoreFixture({
        similarity: 0.9,
        decayedSalience: 0.3,
        heat: 1,
        goalRelevance: 0.2,
        timeRelevance: 0,
        suppressionPenalty: 0,
      }),
      citationChain: [],
    };

    await reflector.reflect(
      {
        userMessage: "How should we recover the release?",
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Use the safer recovery path.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [episode.id],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Use the safer recovery path.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet,
      },
      writer,
    );

    expect(episodicRepository.getStats(episode.id)?.use_count).toBe(1);
  });

  it("persists LLM-emitted open questions with structured urgency and provenance", async () => {
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        title: "Atlas uncertainty",
        narrative: "The logs were incomplete and the root cause stayed unclear.",
        tags: ["atlas"],
      }),
    );
    const retrieved = createRetrievedEpisode(episode, 0.92);
    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question: "¿Qué evidencia falta sobre Atlas?",
            urgency: 0.73,
            related_episode_ids: [episode.id],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
    });
    const workingMemory = createWorkingMemoryFixture({
      hot_entities: ["Atlas"],
      mode: "reflective",
    });

    await reflector.reflect(
      {
        userMessage: "Why is Atlas still failing?",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "I still need to compare more evidence.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "low confidence",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [episode.id],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "I still need to compare more evidence.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence({
          overall: 0.2,
          evidenceStrength: 0.1,
          coverage: 0.2,
          sampleSize: 1,
        }),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    const promptContext = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      retrieval_confidence?: RetrievalConfidence;
    };

    expect(promptContext.retrieval_confidence?.overall).toBe(0.2);
    expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([
      expect.objectContaining({
        question: "¿Qué evidencia falta sobre Atlas?",
        urgency: 0.73,
        source: "reflection",
        related_episode_ids: [episode.id],
        provenance: {
          kind: "episodes",
          episode_ids: [episode.id],
        },
      }),
    ]);
  });

  it("instructs reflection open questions toward answerable near-future evidence", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });

    await reflector.reflect(createOpenQuestionReflectionContext(), harness.streamWriter);

    expect(llm.requests[0]?.system).toContain(
      "the answer should be able to land within a few days of additional context",
    );
    expect(llm.requests[0]?.system).toContain("not predictions about long-arc behavior");
    expect(llm.requests[0]?.system).toContain(
      "When the trait my completed turn demonstrated matches by meaning one of the labels in current_trait_vocabulary, I reuse that exact existing label string; I coin a new trait_label only for a genuinely new trait not already in my vocabulary.",
    );
    expect(llm.requests[0]?.system).toContain("For retired_goals");
    expect(llm.requests[0]?.system).toContain("The default is to leave goals active.");
    expect(llm.requests[0]?.system).toContain(SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE);
  });

  it("leaves the reflection call room to reason before its tool call", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: OPUS_56_MODEL,
    });

    await reflector.reflect(createOpenQuestionReflectionContext(), harness.streamWriter);

    expect(llm.requests[0]?.max_tokens).toBe(16_000);
  });

  it("passes the turn's tool calls to the reflection without their outputs", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: OPUS_56_MODEL,
    });
    const context = createOpenQuestionReflectionContext();

    await reflector.reflect(
      {
        ...context,
        actionResult: {
          ...context.actionResult,
          tool_calls: [
            {
              callId: "toolu_read",
              name: "tool.stream.get",
              input: { stream_entry_id: "strm_aaaaaaaaaaaaaaaa" },
              output: { entry: { text: "recorded output body ".repeat(5_000) } },
              ok: true,
              durationMs: 13,
            },
            {
              callId: "toolu_search",
              name: "tool.episodic.search",
              input: { query: "zakupy na głodniaka", limit: 5 },
              ok: false,
              durationMs: 40,
            },
          ],
        },
      },
      harness.streamWriter,
    );
    const content = llm.requests[0]?.messages[0]?.content ?? "{}";
    const payload = JSON.parse(typeof content === "string" ? content : "{}") as {
      current_turn_tool_calls?: unknown;
    };

    expect(payload.current_turn_tool_calls).toEqual([
      { name: "tool.stream.get", input: { stream_entry_id: "strm_aaaaaaaaaaaaaaaa" }, ok: true },
      {
        name: "tool.episodic.search",
        input: { query: "zakupy na głodniaka", limit: 5 },
        ok: false,
      },
    ]);
    expect(String(content)).not.toContain("recorded output body");
  });

  it("passes a failed call's error text to the reflection and cuts it past 1,000 chars", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: OPUS_56_MODEL,
    });
    const context = createOpenQuestionReflectionContext();
    const longError = `ToolError: ${"ż".repeat(1_500)}`;

    await reflector.reflect(
      {
        ...context,
        actionResult: {
          ...context.actionResult,
          tool_calls: [
            {
              callId: "toolu_resolve",
              name: "tool.openQuestions.resolve",
              input: { open_question_id: "oq_aaaaaaaaaaaaaaaa" },
              error: "StorageError: Cannot resolve open question in status resolved",
              ok: false,
              durationMs: 18,
            },
            {
              callId: "toolu_long",
              name: "tool.episodic.search",
              input: { query: "x" },
              error: longError,
              ok: false,
              durationMs: 5,
            },
            {
              callId: "toolu_no_error",
              name: "tool.stream.get",
              input: { stream_entry_id: "strm_aaaaaaaaaaaaaaaa" },
              ok: false,
              durationMs: 1,
            },
          ],
        },
      },
      harness.streamWriter,
    );
    const content = llm.requests[0]?.messages[0]?.content ?? "{}";
    const payload = JSON.parse(typeof content === "string" ? content : "{}") as {
      current_turn_tool_calls?: unknown;
    };

    expect(payload.current_turn_tool_calls).toEqual([
      {
        name: "tool.openQuestions.resolve",
        input: { open_question_id: "oq_aaaaaaaaaaaaaaaa" },
        ok: false,
        error: "StorageError: Cannot resolve open question in status resolved",
      },
      {
        name: "tool.episodic.search",
        input: { query: "x" },
        ok: false,
        error: longError.slice(0, 1_000),
        error_chars: longError.length,
      },
      { name: "tool.stream.get", input: { stream_entry_id: "strm_aaaaaaaaaaaaaaaa" }, ok: false },
    ]);
  });

  it("passes current trait vocabulary with established traits and capped strongest candidates", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const establishedHigh = createTraitRecord({
      label: "established-high",
      state: "established",
      strength: 0.99,
    });
    const candidateTraits = Array.from({ length: 45 }, (_, index) =>
      createTraitRecord({
        label: `candidate-${String(index).padStart(2, "0")}`,
        state: "candidate",
        strength: 0.9 - index * 0.01,
      }),
    );
    const establishedLow = createTraitRecord({
      label: "established-low",
      state: "established",
      strength: 0.01,
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [establishedHigh, ...candidateTraits, establishedLow],
        },
      },
      harness.streamWriter,
    );
    const payload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      current_trait_vocabulary?: Array<{
        label?: string;
        state?: string;
        strength?: number;
        support_count?: number;
      }>;
    };
    const vocabulary = payload.current_trait_vocabulary ?? [];

    expect(vocabulary).toEqual([
      {
        label: "established-high",
        state: "established",
        strength: 0.99,
      },
      ...candidateTraits.slice(0, 40).map((trait) => ({
        label: trait.label,
        state: "candidate",
        strength: trait.strength,
      })),
      {
        label: "established-low",
        state: "established",
        strength: 0.01,
      },
    ]);
    expect(vocabulary.map((trait) => trait.label)).not.toContain("candidate-40");
    expect(vocabulary.every((trait) => trait.support_count === undefined)).toBe(true);
  });

  it("passes an empty current trait vocabulary when no traits exist yet", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
      },
      harness.streamWriter,
    );
    const payload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      current_trait_vocabulary?: unknown;
    };

    expect(payload.current_trait_vocabulary).toEqual([]);
  });

  it("budgets goal progress-note tails without filtering goals or losing metadata", async () => {
    const goalNotesBudget = 1_200;
    const overBudgetTotalChars = 2_000;
    const newestTailSentinel = "najnowszy wpis";
    const maximumMarker = `[older progress_notes elided; total_chars=${overBudgetTotalChars}; retained_tail_chars=${goalNotesBudget}]\n`;
    const tailBudget = goalNotesBudget - maximumMarker.length;
    const prefixLength = overBudgetTotalChars - tailBudget;
    const suffixAfterSplitPair = `${"n".repeat(
      tailBudget - 1 - newestTailSentinel.length,
    )}${newestTailSentinel}`;
    // Place a surrogate pair exactly across the nominal tail boundary. The
    // renderer must drop both halves rather than retaining a lone low surrogate.
    const overBudgetNotes = `${"s".repeat(prefixLength - 1)}😀${suffixAfterSplitPair}`;
    const underBudgetNotes = "Ostatni krok został wykonany bez zmian w starszych notatkach.";
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const alice = createEntityId();
    const counterparty = createEntityId();
    const overBudgetGoalSeed = harness.goalsRepository.add({
      description: "Track Alice's multilingual launch history",
      terminalCondition: "Alice's launch reaches a documented handoff",
      priority: 8,
      audienceEntityId: alice,
      ownerEntityId: alice,
      counterpartyEntityId: counterparty,
      provenance: { kind: "manual" },
    });
    const underBudgetGoalSeed = harness.goalsRepository.add({
      description: "Zachować krótką notatkę celu",
      terminalCondition: "Krótka notatka pozostaje dostępna bez zmian",
      priority: 5,
      provenance: { kind: "manual" },
    });
    harness.goalsRepository.updateProgress(overBudgetGoalSeed.id, overBudgetNotes, {
      kind: "manual",
    });
    harness.goalsRepository.updateProgress(underBudgetGoalSeed.id, underBudgetNotes, {
      kind: "manual",
    });
    const overBudgetGoal = harness.goalsRepository.get(overBudgetGoalSeed.id);
    const underBudgetGoal = harness.goalsRepository.get(underBudgetGoalSeed.id);

    if (overBudgetGoal === null || underBudgetGoal === null) {
      throw new Error("Expected reflection goal fixtures to exist");
    }

    expect(overBudgetNotes).toHaveLength(overBudgetTotalChars);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        selfSnapshot: {
          values: [],
          goals: [overBudgetGoal, underBudgetGoal],
          traits: [],
        },
        executiveFocus: {
          selected_goal: overBudgetGoal,
          selected_score: null,
          next_step: null,
          candidates: [],
          threshold: 0.45,
          score_basis: createTurnSelectionScoreBasis(),
        },
      },
      harness.streamWriter,
    );
    const payload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      active_goals?: Array<{
        goal_id?: string;
        description?: string;
        status?: string;
        terminal_condition?: string | null;
        progress_notes?: string | null;
        audience_entity_id?: string | null;
        owner_entity_id?: string | null;
        counterparty_entity_id?: string | null;
        disclosure?: string;
        disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
      }>;
      executive_focus?: {
        selected_goal?: {
          goal_id?: string;
          progress_notes?: string | null;
          counterparty_entity_id?: string | null;
          disclosure?: string;
          disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
        };
      };
    };
    const activeGoals = payload.active_goals ?? [];
    const renderedOverBudgetGoal = activeGoals.find((goal) => goal.goal_id === overBudgetGoal.id);
    const renderedUnderBudgetGoal = activeGoals.find((goal) => goal.goal_id === underBudgetGoal.id);
    const renderedNotes = renderedOverBudgetGoal?.progress_notes;

    expect(activeGoals.map((goal) => goal.goal_id)).toEqual([
      overBudgetGoal.id,
      underBudgetGoal.id,
    ]);
    expect(renderedOverBudgetGoal).toMatchObject({
      description: overBudgetGoal.description,
      status: "active",
      terminal_condition: overBudgetGoal.terminal_condition,
      audience_entity_id: alice,
      owner_entity_id: alice,
      counterparty_entity_id: counterparty,
      disclosure_label: {
        disclosure_class: "relationship_private",
        private_to_entity_ids: [alice],
      },
    });
    expect(renderedOverBudgetGoal?.disclosure).toContain(`private-to=${alice}`);
    expect(renderedOverBudgetGoal?.disclosure).not.toContain(counterparty);
    expect(renderedUnderBudgetGoal).toMatchObject({
      status: "active",
      progress_notes: underBudgetNotes,
    });
    expect(typeof renderedNotes).toBe("string");

    if (typeof renderedNotes !== "string") {
      throw new Error("Expected over-budget progress notes to be rendered");
    }

    const markerMatch =
      /^\[older progress_notes elided; total_chars=(\d+); retained_tail_chars=(\d+)\]\n/.exec(
        renderedNotes,
      );

    expect(markerMatch).not.toBeNull();

    if (markerMatch === null) {
      throw new Error("Expected structural progress-note elision marker");
    }

    const marker = markerMatch[0];
    const retainedTail = renderedNotes.slice(marker.length);
    const declaredTotalChars = Number(markerMatch[1]);
    const declaredRetainedTailChars = Number(markerMatch[2]);

    expect(renderedNotes.length).toBeLessThanOrEqual(goalNotesBudget);
    expect(declaredTotalChars).toBe(overBudgetNotes.length);
    expect(declaredRetainedTailChars).toBe(retainedTail.length);
    expect(marker.length + declaredRetainedTailChars).toBe(renderedNotes.length);
    expect(retainedTail).toBe(overBudgetNotes.slice(-declaredRetainedTailChars));
    expect(retainedTail.endsWith(newestTailSentinel)).toBe(true);
    expect(retainedTail.charCodeAt(0) >= 0xdc00 && retainedTail.charCodeAt(0) <= 0xdfff).toBe(
      false,
    );
    expect(payload.executive_focus?.selected_goal).toMatchObject({
      goal_id: overBudgetGoal.id,
      progress_notes: renderedNotes,
      counterparty_entity_id: counterparty,
      disclosure_label: {
        disclosure_class: "relationship_private",
        private_to_entity_ids: [alice],
      },
    });
    expect(payload.executive_focus?.selected_goal?.disclosure).toContain(`private-to=${alice}`);
    expect(harness.goalsRepository.get(overBudgetGoal.id)?.progress_notes).toBe(overBudgetNotes);
    expect(harness.goalsRepository.get(underBudgetGoal.id)?.progress_notes).toBe(underBudgetNotes);
  });

  it("applies the goal progress-note budget exactly at its UTF-16 boundaries", async () => {
    const goalNotesBudget = 1_200;
    const notesBelowBudget = "a".repeat(goalNotesBudget - 1);
    const notesAtBudget = "b".repeat(goalNotesBudget);
    const notesAboveBudget = "c".repeat(goalNotesBudget + 1);
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const noteFixtures = [notesBelowBudget, notesAtBudget, notesAboveBudget];
    const goals = noteFixtures.map((progressNotes, index) => {
      const seed = harness.goalsRepository.add({
        description: `Boundary goal ${index}`,
        priority: noteFixtures.length - index,
        provenance: { kind: "manual" },
      });
      harness.goalsRepository.updateProgress(seed.id, progressNotes, { kind: "manual" });
      const goal = harness.goalsRepository.get(seed.id);

      if (goal === null) {
        throw new Error("Expected boundary goal fixture to exist");
      }

      return goal;
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        selfSnapshot: {
          values: [],
          goals,
          traits: [],
        },
      },
      harness.streamWriter,
    );
    const payload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      active_goals?: Array<{
        goal_id?: string;
        progress_notes?: string | null;
      }>;
    };
    const renderedNotesFor = (goalId: string) =>
      payload.active_goals?.find((goal) => goal.goal_id === goalId)?.progress_notes;

    expect(renderedNotesFor(goals[0]?.id ?? "")).toBe(notesBelowBudget);
    expect(renderedNotesFor(goals[1]?.id ?? "")).toBe(notesAtBudget);

    const renderedAboveBudget = renderedNotesFor(goals[2]?.id ?? "");
    expect(typeof renderedAboveBudget).toBe("string");

    if (typeof renderedAboveBudget !== "string") {
      throw new Error("Expected above-budget notes to be rendered");
    }

    const markerMatch =
      /^\[older progress_notes elided; total_chars=(\d+); retained_tail_chars=(\d+)\]\n/.exec(
        renderedAboveBudget,
      );

    expect(markerMatch).not.toBeNull();

    if (markerMatch === null) {
      throw new Error("Expected boundary elision marker");
    }

    const marker = markerMatch[0];
    const retainedTail = renderedAboveBudget.slice(marker.length);
    const retainedTailChars = Number(markerMatch[2]);

    expect(Number(markerMatch[1])).toBe(goalNotesBudget + 1);
    expect(renderedAboveBudget).toHaveLength(goalNotesBudget);
    expect(retainedTailChars).toBe(retainedTail.length);
    expect(marker.length + retainedTailChars).toBe(goalNotesBudget);
    expect(retainedTail).toBe(notesAboveBudget.slice(-retainedTailChars));
  });

  it("passes goal block history and disclosure labels into reflection payloads", async () => {
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse()],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const alice = createEntityId();
    const bob = createEntityId();
    const privateEpisode = createEpisodeFixture({
      id: "ep_aliceprivate0001" as never,
      title: "Alice private reflection evidence",
      narrative: "Alice-only evidence is available for internal reflection.",
      audience_entity_id: alice,
      shared: false,
    });
    const retrieved = createRetrievedEpisode(privateEpisode);
    const goal = harness.goalsRepository.add({
      description: "Track Alice's private launch follow-up",
      terminalCondition: "Alice's private launch follow-up reaches a handoff decision",
      priority: 8,
      ownerEntityId: alice,
      counterpartyEntityId: bob,
      provenance: { kind: "manual" },
    });
    const historicalOrigin = createEntityId();
    const labeledGoal = {
      ...goal,
      block_history: [
        {
          blocker: { kind: "until" as const, until: harness.clock.now() },
          attempt_status: "attempted_unavailable" as const,
          reason: "試行後、時間待ち",
          disclosure_label: {
            disclosure_class: "unknown" as const,
            origin_audience_entity_ids: [],
            private_to_entity_ids: [],
            public_to_entity_ids: [],
          },
          blocked_at: harness.clock.now() - 60_000,
          unblocked_at: harness.clock.now(),
          unblock_reason: `until timestamp ${harness.clock.now()} passed`,
        },
      ],
      disclosure_label: {
        disclosure_class: "relationship_private" as const,
        origin_audience_entity_ids: [historicalOrigin],
        private_to_entity_ids: [alice],
        public_to_entity_ids: [],
      },
    };
    const nextStep = {
      id: createExecutiveStepId(),
      description: "Draft Alice's private launch follow-up",
      status: "doing",
      kind: "think",
      due_at: null,
    } as never;
    const question = harness.openQuestionsRepository.add({
      question: "What should Sol ask Alice about the private launch?",
      urgency: 0.7,
      audience_entity_id: alice,
      provenance: { kind: "manual" },
      source: "reflection",
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        selfSnapshot: {
          values: [],
          goals: [labeledGoal],
          traits: [],
        },
        activeOpenQuestions: [question],
        retrievedEpisodes: [retrieved],
        audienceEntityId: bob,
        executiveFocus: {
          selected_goal: labeledGoal,
          selected_score: null,
          next_step: nextStep,
          candidates: [],
          threshold: 0.45,
          score_basis: createTurnSelectionScoreBasis(),
        },
      },
      harness.streamWriter,
    );
    const payload = JSON.parse(llm.requests[0]?.messages[0]?.content ?? "{}") as {
      active_goals?: Array<{
        terminal_condition?: string | null;
        counterparty_entity_id?: string | null;
        disclosure?: string;
        disclosure_label?: {
          disclosure_class?: string;
          origin_audience_entity_ids?: string[];
          private_to_entity_ids?: string[];
        };
      }>;
      active_open_questions?: Array<{
        source?: string;
        disclosure?: string;
        disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
      }>;
      available_evidence_episodes?: Array<{
        disclosure?: string;
        disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
      }>;
      executive_focus?: {
        selected_goal?: {
          terminal_condition?: string | null;
          counterparty_entity_id?: string | null;
          disclosure?: string;
          disclosure_label?: {
            disclosure_class?: string;
            origin_audience_entity_ids?: string[];
            private_to_entity_ids?: string[];
          };
        };
        next_step?: {
          disclosure?: string;
          disclosure_label?: { disclosure_class?: string; private_to_entity_ids?: string[] };
        } | null;
      };
    };

    expect(payload.active_goals?.[0]).toMatchObject({
      status: "active",
      block: null,
      block_history: labeledGoal.block_history,
    });
    expect(payload.executive_focus?.selected_goal).toMatchObject({
      status: "active",
      block: null,
      block_history: labeledGoal.block_history,
    });
    expect(payload.active_goals?.[0]?.terminal_condition).toBe(
      "Alice's private launch follow-up reaches a handoff decision",
    );
    expect(payload.active_goals?.[0]?.counterparty_entity_id).toBe(bob);
    expect(payload.active_goals?.[0]?.disclosure).toContain(
      "disclosure_class=relationship_private",
    );
    expect(payload.active_goals?.[0]?.disclosure).toContain(`private-to=${alice}`);
    expect(payload.active_goals?.[0]?.disclosure_label).toMatchObject({
      disclosure_class: "relationship_private",
      origin_audience_entity_ids: [historicalOrigin],
      private_to_entity_ids: [alice],
    });
    expect(payload.active_open_questions?.[0]?.disclosure).toContain(
      "disclosure_class=relationship_private",
    );
    expect(payload.active_open_questions?.[0]?.source).toBe("reflection");
    expect(payload.active_open_questions?.[0]?.disclosure).toContain(`private-to=${alice}`);
    expect(payload.active_open_questions?.[0]?.disclosure_label).toMatchObject({
      disclosure_class: "relationship_private",
      private_to_entity_ids: [alice],
    });
    expect(payload.available_evidence_episodes?.[0]?.disclosure).toContain(
      "disclosure_class=relationship_private",
    );
    expect(payload.available_evidence_episodes?.[0]?.disclosure).toContain(`private-to=${alice}`);
    expect(payload.available_evidence_episodes?.[0]?.disclosure_label).toMatchObject({
      disclosure_class: "relationship_private",
      private_to_entity_ids: [alice],
    });
    expect(payload.executive_focus?.selected_goal?.disclosure_label).toMatchObject({
      disclosure_class: "relationship_private",
      origin_audience_entity_ids: [historicalOrigin],
      private_to_entity_ids: [alice],
    });
    expect(payload.executive_focus?.selected_goal?.terminal_condition).toBe(
      "Alice's private launch follow-up reaches a handoff decision",
    );
    expect(payload.executive_focus?.selected_goal?.counterparty_entity_id).toBe(bob);
    expect(payload.executive_focus?.next_step?.disclosure_label).toMatchObject({
      disclosure_class: "relationship_private",
      private_to_entity_ids: [alice],
    });
  });

  it("logs and skips LLM-emitted open questions when identity service is unavailable", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [],
            [],
            [],
            [
              {
                question: "What uncertainty remains about Atlas?",
                urgency: 0.6,
                related_episode_ids: [],
              },
            ],
          ),
        ],
      }),
    });
    cleanup.push(harness.cleanup);

    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
    });
    const workingMemory = createWorkingMemoryFixture({
      hot_entities: ["Atlas"],
      mode: "reflective",
    });

    await reflector.reflect(
      {
        userMessage: "Why is Atlas still failing?",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "I still need to compare more evidence.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "low confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "I still need to compare more evidence.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence({
          overall: 0.2,
          evidenceStrength: 0.1,
          coverage: 0.2,
          sampleSize: 1,
        }),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    const entries = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(1);

    expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([]);
    expect(entries[0]).toMatchObject({
      kind: "internal_event",
      content: {
        hook: "reflection_open_question",
        error: "Error: identity_service_unavailable",
      },
    });
  });

  it("routes reflector-created open questions through identity events", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [],
            [],
            [],
            [
              {
                question: "What uncertainty remains about Atlas?",
                urgency: 0.6,
                related_episode_ids: [],
              },
            ],
          ),
        ],
      }),
    });
    cleanup.push(harness.cleanup);

    const audienceEntityId = harness.entityRepository.resolve("Bob");
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
    });
    const workingMemory = createWorkingMemoryFixture({
      hot_entities: ["Atlas"],
      mode: "reflective",
    });

    await reflector.reflect(
      {
        userMessage: "Why is Atlas still failing?",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "I still need to compare more evidence.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "low confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "I still need to compare more evidence.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence({
          overall: 0.2,
          evidenceStrength: 0.1,
          coverage: 0.2,
          sampleSize: 1,
        }),
        audienceEntityId,
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    const openQuestion = harness.openQuestionsRepository.list({ status: "open" })[0];

    expect(openQuestion).toEqual(
      expect.objectContaining({
        source: "reflection",
        audience_entity_id: audienceEntityId,
      }),
    );
    expect(
      harness.identityEventRepository.list({
        recordType: "open_question",
        recordId: openQuestion?.id,
      }),
    ).toEqual([
      expect.objectContaining({
        action: "create",
        record_type: "open_question",
        provenance: {
          kind: "online",
          process: "reflector",
        },
      }),
    ]);
  });

  it("writes one record correction per valid conversation proposal and traces malformed siblings", async () => {
    const fixture = createRecordEvidenceFixture();
    const episode = fixture.episodes[0]!.episode;
    const node = fixture.node;
    const evidence = [{ id: episode.id.slice(0, 7), basis: "own_read" }];
    const llm = new FakeLLMClient({
      responses: [
        createRawReflectionResponse({
          record_corrections: [
            { target_id: episode.id, correction_note: "界".repeat(601), evidence },
            {
              target_id: episode.id.slice(0, 7),
              correction_note: "  暫定です。  ",
              corrects_span: "原文。",
              evidence,
            },
            {
              target_id: node.id.slice(0, 9),
              correction_note: "この観察は未確認。",
              corrects_span: "原文。",
              evidence,
            },
          ],
        }),
      ],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    await h.episodicRepository.createEpisode(episode);
    await h.semanticNodeRepository.insert(node);
    const tracer = new CaptureTracer();
    const reflector = createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      tracer,
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
        tracer,
      }),
      recordIdResolver: createRecordIdResolver(h.db),
    });
    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext({ retrievedEpisodes: [fixture.episodes[0]!] }),
        turnId: "synthetic-conversation",
        sessionId: DEFAULT_SESSION_ID,
        origin: "user",
        evidenceLedger: await buildRecordEvidenceLedger(fixture.input, h),
      },
      h.streamWriter,
    );
    const rows = h.identityService.listEvents();
    expect(rows.map((row) => row.record_id)).toEqual([node.id, episode.id]);
    expect(rows[1]?.new_value).toMatchObject({
      annotation: {
        correction: "  暫定です。  ",
        self_correction: {
          seq: 1,
          corrects_span: "原文。",
          evidence: [{ id: episode.id, basis: "own_read" }],
          writer: {
            author: "borg",
            path: "reflector",
            turn_kind: "user",
            turn_id: "synthetic-conversation",
          },
        },
      },
    });
    // The over-long proposal named a real record: the trace says which one.
    expect(tracer.events.filter((entry) => entry.event === "memory.annotations.rejected")).toEqual([
      {
        event: "memory.annotations.rejected",
        data: {
          turnId: "synthetic-conversation",
          path: "reflector",
          reason: "invalid_structure",
          target_id: episode.id,
        },
      },
    ]);
    expect(
      new StreamReader({ dataDir: h.tempDir, sessionId: DEFAULT_SESSION_ID })
        .tail(10)
        .filter(
          (entry) => entry.kind === "internal_event" && entry.turn_id === "synthetic-conversation",
        ),
    ).toHaveLength(2);
  });

  it("names the record of a rejected proposal even when another id in it is malformed", async () => {
    const episode = createEpisodeFixture();
    const llm = new FakeLLMClient({
      responses: [
        createRawReflectionResponse({
          record_corrections: [
            {
              target_id: episode.id.slice(0, 7),
              correction_note: "Provisional observation.",
              evidence: [{ id: "ep_a", basis: "own_read" }],
            },
          ],
        }),
      ],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    await h.episodicRepository.createEpisode(episode);
    const tracer = new CaptureTracer();
    const reflector = createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      tracer,
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
        tracer,
      }),
      recordIdResolver: createRecordIdResolver(h.db),
    });
    await reflector.reflect(
      { ...createOpenQuestionReflectionContext(), turnId: "synthetic-conversation" },
      h.streamWriter,
    );

    expect(h.identityEventRepository.list({ recordType: "episode", recordId: episode.id })).toEqual(
      [],
    );
    expect(tracer.events.filter((entry) => entry.event === "memory.annotations.rejected")).toEqual([
      {
        event: "memory.annotations.rejected",
        data: {
          turnId: "synthetic-conversation",
          path: "reflector",
          reason: "invalid_id_prefix",
          target_id: episode.id,
        },
      },
    ]);
  });

  it("names the record a rejected proposal first resolved to, without looking it up again", async () => {
    const proposed = createEpisodeFixture();
    const later = createEpisodeFixture();
    const handle = proposed.id.slice(0, 7);
    const llm = new FakeLLMClient({
      responses: [
        createRawReflectionResponse({
          record_corrections: [
            {
              target_id: handle,
              correction_note: "Provisional observation.",
              evidence: [{ id: later.id, basis: "own_read" }],
            },
          ],
        }),
      ],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    // Only the evidence episode is stored: the proposed target does not exist.
    await h.episodicRepository.createEpisode(later);
    const tracer = new CaptureTracer();
    let handleLookups = 0;
    const reflector = createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      tracer,
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
        tracer,
      }),
      // The same handle would name a different record on a second lookup.
      recordIdResolver: {
        resolve: (input) => {
          if (input !== handle) return { status: "unchanged", id: input };
          handleLookups += 1;
          return { status: "resolved", id: handleLookups === 1 ? proposed.id : later.id };
        },
      },
    });
    await reflector.reflect(
      { ...createOpenQuestionReflectionContext(), turnId: "synthetic-conversation" },
      h.streamWriter,
    );

    expect(handleLookups).toBe(1);
    expect(tracer.events.filter((entry) => entry.event === "memory.annotations.rejected")).toEqual([
      {
        event: "memory.annotations.rejected",
        data: {
          turnId: "synthetic-conversation",
          path: "reflector",
          reason: "RECORD_CORRECTION_TARGET_NOT_FOUND",
          target_id: proposed.id,
        },
      },
    ]);
  });

  it.each(["object", "oversized array"])(
    "discards an invalid record correction %s and still applies a sibling question proposal",
    async (shape) => {
      const episode = createEpisodeFixture();
      const correction = {
        target_id: episode.id,
        correction_note: "Provisional observation.",
        evidence: [{ id: episode.id, basis: "own_read" }],
      };
      const question = "Which other measurement is needed?";
      const llm = new FakeLLMClient({
        responses: [
          createRawReflectionResponse({
            record_corrections: shape === "object" ? correction : Array(4).fill(correction),
            open_questions: [{ question, urgency: 0.5, related_episode_ids: [] }],
          }),
        ],
      });
      const h = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(h.cleanup);
      await h.episodicRepository.createEpisode(episode);
      const tracer = new CaptureTracer();
      const reflector = createHarnessReflector(h, {
        llmClient: llm,
        model: "test-model",
        identityService: h.identityService,
        tracer,
        recordCorrections: new RecordCorrectionService({
          ...h,
          entryIndex: h.createContext().entryIndex!,
        }),
      });
      await reflector.reflect(
        {
          ...createOpenQuestionReflectionContext(),
          turnId: "synthetic-conversation",
        },
        h.streamWriter,
      );
      expect(h.openQuestionsRepository.list({ status: "open" })).toMatchObject([{ question }]);
      expect(
        h.identityEventRepository.list({ recordType: "episode", recordId: episode.id }),
      ).toEqual([]);
      expect(
        tracer.events.filter((entry) => entry.event === "memory.annotations.rejected"),
      ).toEqual([
        {
          event: "memory.annotations.rejected",
          data: {
            turnId: "synthetic-conversation",
            path: "reflector",
            reason: "invalid_structure",
          },
        },
      ]);
    },
  );

  it.each([false, true])(
    "reports an identity-insert failure through the hook and continues sibling writes (trace: %s)",
    async (tracing) => {
      const episode = createEpisodeFixture();
      const question = "Which other measurement is needed?";
      const llm = new FakeLLMClient({
        responses: [
          createRawReflectionResponse({
            record_corrections: ["Uncommitted correction.", "Committed correction."].map(
              (note) => ({
                target_id: episode.id,
                correction_note: note,
                evidence: [{ id: episode.id, basis: "own_read" }],
              }),
            ),
            open_questions: [{ question, urgency: 0.5, related_episode_ids: [] }],
          }),
        ],
      });
      const h = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(h.cleanup);
      await h.episodicRepository.createEpisode(episode);
      vi.spyOn(h.identityEventRepository, "record").mockImplementationOnce(() => {
        throw new Error("Synthetic identity insert failure");
      });
      const tracer = new CaptureTracer();
      const reflector = createHarnessReflector(h, {
        llmClient: llm,
        model: "test-model",
        identityService: h.identityService,
        tracer: tracing ? tracer : NOOP_TRACER,
        recordCorrections: new RecordCorrectionService({
          ...h,
          entryIndex: h.createContext().entryIndex!,
          tracer: tracing ? tracer : NOOP_TRACER,
        }),
      });
      await reflector.reflect(
        {
          ...createOpenQuestionReflectionContext(),
          turnId: "synthetic-conversation",
        },
        h.streamWriter,
      );
      const entries = new StreamReader({ dataDir: h.tempDir, sessionId: DEFAULT_SESSION_ID }).tail(
        12,
      );
      expect(
        entries.filter(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { hook?: string }).hook === "reflection_record_correction",
        ),
      ).toMatchObject([
        {
          content: {
            code: "RECORD_CORRECTION_IDENTITY_FAILED",
            error: expect.stringContaining("could not be recorded"),
          },
        },
      ]);
      expect(
        entries.filter(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { event?: string }).event === "episode_annotation",
        ),
      ).toHaveLength(2);
      expect(
        h.identityEventRepository.listAnnotationsForTargets([
          { record_type: "episode", record_id: episode.id },
        ])[0]?.annotations,
      ).toMatchObject([{ text: "Committed correction.", self_correction: { seq: 1 } }]);
      expect(h.openQuestionsRepository.list({ status: "open" })).toMatchObject([{ question }]);
      expect(
        tracer.events.filter(({ event }) => event === "memory.annotations.write_failed"),
      ).toHaveLength(tracing ? 1 : 0);
      expect(tracer.events.filter(({ event }) => event === "memory.annotations.rejected")).toEqual(
        [],
      );
    },
  );

  it("hands off only a bounded set of retained semantic rows and preserves the no-node evidence bytes", async () => {
    const fixture = createRecordEvidenceFixture();
    const nodes = Array.from({ length: 5 }, () =>
      createSemanticNodeFixture({ description: "界".repeat(350) }),
    );
    const ledger = await buildRecordEvidenceLedger({
      ...fixture.input,
      retrievedSemantic: {
        ...fixture.semantic,
        matched_nodes: nodes,
        matched_node_ids: nodes.map((node) => node.id),
      },
      retrievedEvidence: [],
    });
    const semSection = ledger.sections.find((section) => section.id === "semantic_graph")!;
    const retainedLedger = {
      ...ledger,
      sections: [{ ...semSection, entries: semSection.entries.slice(1) }],
    };
    const llm = new FakeLLMClient({
      responses: Array.from({ length: 3 }, () => createReflectionResponse()),
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const context = { ...createOpenQuestionReflectionContext(), turnId: "synthetic-conversation" };
    const options = { llmClient: llm, model: "test-model" };
    await createHarnessReflector(h, options).reflect(context, h.streamWriter);
    const reflector = createHarnessReflector(h, {
      ...options,
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
      }),
    });
    await reflector.reflect(context, h.streamWriter);
    await reflector.reflect({ ...context, evidenceLedger: retainedLedger }, h.streamWriter);
    const [baseline, noNodes, withNodes] = llm.requests;
    expect(noNodes!.messages[0]!.content).toBe(baseline!.messages[0]!.content);
    expect(baseline!.tools?.[0]?.inputSchema.properties).not.toHaveProperty("record_corrections");
    expect(noNodes!.tools?.[0]?.inputSchema.properties).toHaveProperty("record_corrections");
    const payload = JSON.parse(String(withNodes!.messages[0]!.content));
    expect(payload.available_evidence_semantic_nodes.map((row: { id: string }) => row.id)).toEqual(
      nodes.slice(1, 4).map((node) => node.id),
    );
    expect(
      payload.available_evidence_semantic_nodes.every(
        (row: { text: string; disclosure_label: unknown }) =>
          row.text.length <= 240 && row.disclosure_label,
      ),
    ).toBe(true);
    expect(
      payload.available_evidence_semantic_nodes.every(
        (row: { text: string; text_chars?: number }) =>
          row.text_chars === 350 &&
          "界".repeat(350).startsWith(row.text) &&
          row.text.length + ',"text_chars":350'.length === 240,
      ),
    ).toBe(true);
    expect(
      JSON.stringify(noNodes!.tools![0]!.inputSchema).length -
        JSON.stringify(baseline!.tools![0]!.inputSchema).length,
    ).toBe(978);
    expect(String(noNodes!.system).length - String(baseline!.system).length).toBe(362);
    expect(
      String(withNodes!.messages[0]!.content).length - String(noNodes!.messages[0]!.content).length,
    ).toBe(1_286);
  });

  it("does not offer a retained warm semantic edge as a node correction target", async () => {
    const fixture = createWarmRecordEvidenceFixture();
    const edge = fixture.records.find((record) => record.target.record_type === "semantic_edge")!;
    const evidenceLedger = await buildRecordEvidenceLedger({
      ...fixture.input,
      retrievedEvidence: [edge.evidence],
    });
    const retained = evidenceLedger.sections.find(
      (section) => section.id === "retrieved_memory_evidence",
    )!.entries;
    expect(retained).toMatchObject([
      {
        source_type: "semantic_node",
        state_metadata: {
          edge_id: edge.target.record_id,
          node_id: edge.evidence.provenance!.nodeId,
        },
      },
    ]);
    const llm = new FakeLLMClient({ responses: [createReflectionResponse()] });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    await createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
      }),
    }).reflect({ ...createOpenQuestionReflectionContext(), evidenceLedger }, h.streamWriter);
    expect(JSON.parse(String(llm.requests[0]?.messages[0]?.content))).not.toHaveProperty(
      "available_evidence_semantic_nodes",
    );
  });

  it("budgets serialized semantic handoff rows with their complete disclosure arrays", async () => {
    const fixture = createRecordEvidenceFixture();
    const nodes = Array.from({ length: 4 }, (_, index) => ({
      ...createSemanticNodeFixture({ description: "Synthetic observation. 🧭 ".repeat(15) }),
      disclosureLabel: relationshipPrivateMemoryDisclosureLabel(
        Array.from({ length: index < 3 ? 45 : 2 }, () => createEntityId()),
      ),
    }));
    const evidenceLedger = await buildRecordEvidenceLedger({
      ...fixture.input,
      retrievedSemantic: {
        ...fixture.semantic,
        matched_nodes: nodes,
        matched_node_ids: nodes.map((node) => node.id),
      },
      retrievedEvidence: [],
    });
    const llm = new FakeLLMClient({
      responses: [createReflectionResponse(), createReflectionResponse()],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const reflector = createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
      }),
    });
    const context = createOpenQuestionReflectionContext();
    await reflector.reflect(context, h.streamWriter);
    await reflector.reflect({ ...context, evidenceLedger }, h.streamWriter);
    const [baseline, withNodes] = llm.requests.map((request) =>
      String(request.messages[0]!.content),
    );
    expect(withNodes!.length - baseline!.length).toBeLessThanOrEqual(1_500);
    const small = nodes[3]!;
    expect(JSON.parse(withNodes!).available_evidence_semantic_nodes[0].text_chars).toBe(
      small.description.length,
    );
    expect(JSON.parse(withNodes!).available_evidence_semantic_nodes).toMatchObject([
      {
        id: small.id,
        text: expect.any(String),
        disclosure_label: memoryDisclosureLabelMetadata(small.disclosureLabel),
      },
    ]);
  });

  it("says how long a cut semantic handoff text is, at the 240-unit edge and across a surrogate pair", async () => {
    const fixture = createRecordEvidenceFixture();
    const descriptions = [
      "c".repeat(240),
      "d".repeat(241),
      `${"a".repeat(222)}🧭${"b".repeat(17)}`,
    ];
    const nodes = descriptions.map((description) => createSemanticNodeFixture({ description }));
    const evidenceLedger = await buildRecordEvidenceLedger({
      ...fixture.input,
      retrievedSemantic: {
        ...fixture.semantic,
        matched_nodes: nodes,
        matched_node_ids: nodes.map((node) => node.id),
      },
      retrievedEvidence: [],
    });
    const entryText = new Map(
      evidenceLedger.sections
        .flatMap((section) => section.entries)
        .map((entry) => [entry.id, entry.text] as const),
    );
    expect(nodes.map((node) => entryText.get(`semantic_node:${node.id}`))).toEqual(descriptions);
    const llm = new FakeLLMClient({ responses: [createReflectionResponse()] });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    await createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      recordCorrections: new RecordCorrectionService({
        ...h,
        entryIndex: h.createContext().entryIndex!,
      }),
    }).reflect({ ...createOpenQuestionReflectionContext(), evidenceLedger }, h.streamWriter);
    const rows = JSON.parse(String(llm.requests[0]!.messages[0]!.content))
      .available_evidence_semantic_nodes as Array<{
      id: string;
      text: string;
      text_chars?: number;
    }>;
    const byId = new Map(rows.map((row) => [row.id, row]));
    const [whole, plain, paired] = nodes.map((node) => byId.get(node.id));
    expect(whole).toMatchObject({ text: descriptions[0] });
    expect(whole).not.toHaveProperty("text_chars");
    expect(plain).toMatchObject({
      text: "d".repeat(240 - ',"text_chars":241'.length),
      text_chars: 241,
    });
    // The prefix stops before a pair it would split, one unit short of the room the count leaves.
    expect(paired).toMatchObject({ text: "a".repeat(222), text_chars: 241 });
  });

  it("corrects resolved notes on conversation turns with shared validation, writer stamps and labeled excerpts", async () => {
    const llm = new FakeLLMClient();
    const tracer = new CaptureTracer();
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const entry = await h.streamWriter.append({
      kind: "thought",
      content: "Stored evidence outside the current turn.",
    });
    const open = h.openQuestionsRepository.add({
      question: "What was established?",
      urgency: 0.5,
      source: "reflection",
      provenance: { kind: "manual" },
      audience_entity_id: createEntityId(),
    });
    const note = `HEAD ${"原文 ".repeat(4_000)} TAIL`;
    h.openQuestionsRepository.resolve(open.id, {
      resolution_note: note,
      resolution_evidence_stream_entry_ids: [entry.id],
    });
    const evidence = [{ id: entry.id, basis: "reported" as const, reported_by: "Another reader" }];
    const base = { open_question_id: open.id, evidence };
    for (const correction_note of ["First correction", "Second correction"]) {
      await correctOpenQuestionResolutionThroughIdentityService({
        input: { ...base, correction_note },
        identityService: h.identityService,
        openQuestionsRepository: h.openQuestionsRepository,
        episodicRepository: h.episodicRepository,
        entryIndex: h.createContext().entryIndex!,
        turnId: "earlier-wake",
        turnOrigin: "autonomous",
        path: "tool",
      });
    }
    const before = h.openQuestionsRepository.get(open.id)!;
    const response = createRawReflectionResponse({
      ...createReflectionResponse().tool_calls[0]!.input,
      resolution_corrections: [
        { ...base, correction_note: "Wrong quote", corrects_span: "absent" },
        {
          ...base,
          correction_note: "Invalid basis",
          evidence: [{ id: entry.id, basis: "reported" }],
        },
        {
          ...base,
          correction_note: "Correction of the earlier correction",
          targets_correction_seq: 1,
          corrects_span: "First correction",
        },
      ],
    });
    llm.pushResponse(response);
    const reflector = createHarnessReflector(h, {
      clock: h.clock,
      llmClient: llm,
      model: "test-model",
      identityService: h.identityService,
      openQuestionsRepository: h.openQuestionsRepository,
      entryIndex: h.createContext().entryIndex!,
      tracer,
    });
    const context = {
      ...createOpenQuestionReflectionContext(),
      turnId: "conversation-turn",
      origin: "user" as const,
      audienceEntityId: createEntityId(),
      resolvedOpenQuestions: [before],
      currentTurnStreamEntryIds: [],
    };
    await reflector.reflect(context, h.streamWriter);
    const stored = h.openQuestionsRepository.get(open.id)!;
    expect(stored.resolution_note).toBe(note);
    expect(stored.resolution_corrections).toHaveLength(3);
    expect(stored.resolution_corrections?.[2]).toMatchObject({
      seq: 3,
      targets_correction_seq: 1,
      writer: {
        author: "borg",
        turn_id: "conversation-turn",
        turn_kind: "user",
        path: "reflector",
        provenance: {
          kind: "online_reflector",
          process: "reflector",
          evidence_stream_entry_ids: [entry.id],
        },
      },
      disclosure_label: { disclosureClass: "unknown" },
    });
    expect(tracer.events).toEqual(
      expect.arrayContaining([
        {
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            operation: "correct_resolution",
            reason: "invalid_structure",
          }),
        },
        {
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            operation: "correct_resolution",
            reason: "correction_rejected",
            error: expect.stringContaining(JSON.stringify(note)),
          }),
        },
      ]),
    );
    const prompt = JSON.parse(String(llm.requests[0]?.messages[0]?.content));
    const rendered = prompt.resolved_open_questions[0];
    expect(rendered).not.toHaveProperty("resolution_note");
    expect(rendered.resolution_note_excerpt.head).toContain("HEAD");
    expect(rendered.resolution_note_excerpt.tail).toContain("TAIL");
    expect(rendered.resolution_note_excerpt).not.toHaveProperty("resolution_corrections");
    expect(rendered.resolution_correction_count).toBe(2);
    expect(rendered.resolution_corrections.map((c: { seq: number }) => c.seq)).toEqual([2, 1]);
    expect(
      rendered.resolution_corrections.every(
        (c: { created_at_iso: string; disclosure: string }) =>
          c.created_at_iso.endsWith("Z") && c.disclosure.includes("unknown"),
      ),
    ).toBe(true);
    llm.pushResponse(response);
    await reflector.reflect(context, h.streamWriter);
    expect(h.openQuestionsRepository.get(open.id)).toEqual(stored);

    for (const correction_note of ["a".repeat(2_000), "b".repeat(2_000)]) {
      await correctOpenQuestionResolutionThroughIdentityService({
        input: { ...base, correction_note },
        identityService: h.identityService,
        openQuestionsRepository: h.openQuestionsRepository,
        episodicRepository: h.episodicRepository,
        entryIndex: h.createContext().entryIndex!,
        turnId: "later-wake",
        turnOrigin: "autonomous",
        path: "tool",
      });
    }
    llm.pushResponse(createReflectionResponse());
    await reflector.reflect(
      { ...context, resolvedOpenQuestions: [h.openQuestionsRepository.get(open.id)!] },
      h.streamWriter,
    );
    expect(
      JSON.parse(String(llm.requests.at(-1)?.messages[0]?.content)).resolved_open_questions[0],
    ).toMatchObject({
      resolution_correction_count: 5,
      resolution_corrections_omitted: { count: 4, total: 5, reason: "budget" },
    });
  });

  it.each(["complete", "cut", "resolution_changed"])(
    "discards a cut correction before the %s retry and keeps the shown generation",
    async (retryOutcome) => {
      const llm = new FakeLLMClient();
      const tracer = new CaptureTracer();
      const h = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(h.cleanup);
      const entry = await h.streamWriter.append({ kind: "thought", content: "Evidence" });
      const open = h.openQuestionsRepository.add({
        question: "Reading?",
        urgency: 0.5,
        source: "reflection",
        provenance: { kind: "manual" },
      });
      const resolved = h.openQuestionsRepository.resolve(open.id, {
        resolution_note: "Original note",
        resolution_evidence_stream_entry_ids: [entry.id],
      });
      const eventsBefore = h.identityEventRepository.list({ recordId: open.id });
      const response = (correction_note: string) =>
        createRawReflectionResponse({
          ...createReflectionResponse().tool_calls[0]!.input,
          resolution_corrections: [
            {
              open_question_id: open.id,
              correction_note,
              corrects_span: "Original note",
              evidence: [{ id: entry.id, basis: "own_read" }],
            },
          ],
        });
      llm.pushResponse({ ...response("Discarded correction"), stop_reason: "max_tokens" });
      let rowAtRetry: unknown;
      let eventsAtRetry: unknown;
      let expectedUnchangedRow = resolved;
      let expectedUnchangedEvents = eventsBefore;
      llm.pushResponse(() => {
        rowAtRetry = h.openQuestionsRepository.get(open.id);
        eventsAtRetry = h.identityEventRepository.list({ recordId: open.id });
        if (retryOutcome === "resolution_changed") {
          h.openQuestionsRepository.reopenForReversal(open.id);
          expectedUnchangedRow = h.openQuestionsRepository.resolve(open.id, {
            resolution_note: resolved.resolution_note!,
            resolution_evidence_stream_entry_ids: [entry.id],
          });
          expectedUnchangedEvents = h.identityEventRepository.list({ recordId: open.id });
        }
        return {
          ...response("Retried correction"),
          stop_reason: retryOutcome === "cut" ? "max_tokens" : "tool_use",
        };
      });
      const reflector = createHarnessReflector(h, {
        llmClient: llm,
        model: OPUS_56_MODEL,
        maxTokens: 2_000,
        tracer,
        identityService: h.identityService,
        openQuestionsRepository: h.openQuestionsRepository,
        entryIndex: h.createContext().entryIndex!,
      });

      await reflector.reflect(
        {
          ...createOpenQuestionReflectionContext(),
          turnId: "cut-correction",
          resolvedOpenQuestions: [resolved],
        },
        h.streamWriter,
      );

      expect(llm.requests.map((request) => request.max_tokens)).toEqual([2_000, 4_000]);
      expect(llm.requests[1]?.messages.at(-1)?.content).toContain(
        "cut at the limit of 2000 output tokens and was discarded whole",
      );
      expect(rowAtRetry).toEqual(resolved);
      expect(eventsAtRetry).toEqual(eventsBefore);
      const stored = h.openQuestionsRepository.get(open.id)!;
      if (retryOutcome === "complete") {
        expect(stored.resolution_note).toBe(resolved.resolution_note);
        expect(stored.resolution_version).toBe(resolved.resolution_version);
        expect(stored.resolution_corrections).toEqual([
          expect.objectContaining({ seq: 1, text: "Retried correction" }),
        ]);
        expect(h.identityEventRepository.list({ recordId: open.id })).toHaveLength(
          eventsBefore.length + 1,
        );
      } else {
        expect(stored).toEqual(expectedUnchangedRow);
        expect(h.identityEventRepository.list({ recordId: open.id })).toEqual(
          expectedUnchangedEvents,
        );
      }
      if (retryOutcome === "resolution_changed") {
        expect(tracer.events).toContainEqual({
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            operation: "correct_resolution",
            reason: "resolution_changed",
            question_id: open.id,
          }),
        });
      }
    },
  );

  it.each(["B", "A"])(
    "rejects a changed resolution during the actual reflection model call (%s)",
    async (note) => {
      const llm = new FakeLLMClient();
      const tracer = new CaptureTracer();
      const h = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(h.cleanup);
      const entry = await h.streamWriter.append({ kind: "thought", content: "Evidence" });
      const open = h.openQuestionsRepository.add({
        question: "Reading?",
        urgency: 0.5,
        source: "reflection",
        provenance: { kind: "manual" },
      });
      const a = h.openQuestionsRepository.resolve(open.id, {
        resolution_note: "A",
        resolution_evidence_stream_entry_ids: [entry.id],
      });
      let b = a;
      let eventsAfterReplacement = h.identityEventRepository.list({ recordId: a.id });
      llm.pushResponse(() => {
        h.openQuestionsRepository.reopenForReversal(a.id);
        b = h.openQuestionsRepository.resolve(a.id, {
          resolution_note: note,
          resolution_evidence_stream_entry_ids: [entry.id],
        });
        eventsAfterReplacement = h.identityEventRepository.list({ recordId: a.id });
        return createRawReflectionResponse({
          ...createReflectionResponse().tool_calls[0]!.input,
          resolution_corrections: [
            {
              open_question_id: a.id,
              correction_note: "Correction aimed at A",
              evidence: [{ id: entry.id, basis: "own_read" }],
            },
          ],
        });
      });
      const reflector = createHarnessReflector(h, {
        llmClient: llm,
        model: "test-model",
        tracer,
        identityService: h.identityService,
        openQuestionsRepository: h.openQuestionsRepository,
        entryIndex: h.createContext().entryIndex!,
      });
      await reflector.reflect(
        { ...createOpenQuestionReflectionContext(), turnId: "race", resolvedOpenQuestions: [a] },
        h.streamWriter,
      );
      const prompt = JSON.parse(String(llm.requests[0]?.messages[0]?.content));
      expect(prompt.resolved_open_questions[0]).toMatchObject({ id: a.id, resolution_note: "A" });
      expect(prompt.resolved_open_questions[0]).not.toHaveProperty("resolution_version");
      expect(b.resolved_at).toBe(a.resolved_at); // The harness fixture uses a fixed clock.
      expect(b.resolution_version).not.toBe(a.resolution_version);
      expect(h.openQuestionsRepository.get(a.id)).toEqual(b);
      expect(h.identityEventRepository.list({ recordId: a.id })).toEqual(eventsAfterReplacement);
      expect(tracer.events).toContainEqual({
        event: "open_question_resolution.degraded",
        data: expect.objectContaining({
          operation: "correct_resolution",
          reason: "resolution_changed",
          question_id: a.id,
        }),
      });
    },
  );

  it("forwards labeled, separately bounded correction-call fields and structural codes without error note text", async () => {
    const llm = new FakeLLMClient();
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const privateTo = createEntityId();
    const episode = createEpisodeFixture({
      shared: false,
      audience_entity_id: privateTo,
      origin_audience_entity_ids: [privateTo],
    });
    await h.episodicRepository.createEpisode(episode);
    const open = h.openQuestionsRepository.add({
      question: "Reading?",
      urgency: 0.5,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const span = "quoted ".repeat(250);
    const note = `NOTE_ONLY_HEAD ${span} ${"middle ".repeat(2_000)} NOTE_ONLY_TAIL`;
    h.openQuestionsRepository.resolve(open.id, {
      resolution_note: note,
      resolution_evidence_episode_ids: [episode.id],
    });
    const tool = createOpenQuestionsCorrectResolutionTool({
      identityService: h.identityService,
      openQuestionsRepository: h.openQuestionsRepository,
      episodicRepository: h.episodicRepository,
      entryIndex: h.createContext().entryIndex!,
    });
    const dispatcher = new ToolDispatcher({
      createStreamWriter: (sessionId) =>
        new StreamWriter({
          dataDir: h.tempDir,
          sessionId,
          entryIndex: h.createContext().entryIndex!,
        }),
    }).register(tool);
    const calls = [];
    for (const corrects_span of ["absent ".repeat(200), span]) {
      const input = {
        open_question_id: open.id,
        correction_note: "修正".repeat(750),
        corrects_span,
        evidence: [{ id: episode.id, basis: "own_read" }],
      };
      const result = await dispatcher.dispatch({
        toolName: tool.name,
        input,
        origin: "autonomous",
        turnOrigin: "autonomous",
        turnId: "direct-turn",
      });
      calls.push({ ...result, name: tool.name, input });
      if (!result.ok) {
        expect(result.error).toContain(JSON.stringify(note));
        expect(result.errorCode).toBe("OPEN_QUESTION_CORRECTION_SPAN_NOT_FOUND");
      }
    }
    const context = createOpenQuestionReflectionContext();
    const reflector = createHarnessReflector(h, { llmClient: llm, model: "test-model" });
    llm.pushResponse(createReflectionResponse());
    await reflector.reflect(
      { ...context, actionResult: { ...context.actionResult, tool_calls: calls } },
      h.streamWriter,
    );
    const forwarded = JSON.parse(
      String(llm.requests.at(-1)?.messages[0]?.content),
    ).current_turn_tool_calls;
    expect(forwarded.map((call: { outcome: string }) => call.outcome)).toEqual([
      "failed",
      "succeeded",
    ]);
    expect(forwarded[0].reason_code).toBe("OPEN_QUESTION_CORRECTION_SPAN_NOT_FOUND");
    for (const call of forwarded) {
      expect(call).toMatchObject({
        open_question_id: open.id,
        disclosure_label: {
          disclosure_class: "relationship_private",
          private_to_entity_ids: [privateTo],
        },
      });
      expect(call.correction_note).toHaveLength(1_000);
      expect(call.corrects_span).toHaveLength(1_000);
      expect(call.correction_note_chars).toBe(1_500);
      expect(JSON.stringify(call)).not.toContain("NOTE_ONLY");
      expect(call).not.toHaveProperty("input");
      expect(call).not.toHaveProperty("error");
      expect(call).not.toHaveProperty("output");
    }
    vi.spyOn(h.episodicRepository, "getMany").mockRejectedValueOnce(
      new Error("lookup unavailable"),
    );
    llm.pushResponse(createReflectionResponse());
    await reflector.reflect(
      { ...context, actionResult: { ...context.actionResult, tool_calls: [calls[0]!] } },
      h.streamWriter,
    );
    expect(
      JSON.parse(String(llm.requests.at(-1)?.messages[0]?.content)).current_turn_tool_calls[0],
    ).toMatchObject({
      disclosure_label: { disclosure_class: "unknown" },
      disclosure_label_status: "evidence_unavailable",
    });
  });

  it("omits an empty resolved block, budgets whole entries together, and rejects corrections outside shown membership", async () => {
    const llm = new FakeLLMClient();
    const tracer = new CaptureTracer();
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const entry = await h.streamWriter.append({ kind: "thought", content: "Evidence" });
    const open = h.openQuestionsRepository.add({
      question: "Reading?",
      urgency: 0.5,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const resolved = h.openQuestionsRepository.resolve(open.id, {
      resolution_note: `HEAD ${"middle ".repeat(2_000)} TAIL`,
      resolution_evidence_stream_entry_ids: [entry.id],
    });
    const base = {
      open_question_id: open.id,
      evidence: [{ id: entry.id, basis: "own_read" as const }],
    };
    for (const correction_note of ["First correction", "Second correction"])
      await correctOpenQuestionResolutionThroughIdentityService({
        input: { ...base, correction_note },
        identityService: h.identityService,
        openQuestionsRepository: h.openQuestionsRepository,
        episodicRepository: h.episodicRepository,
        entryIndex: h.createContext().entryIndex!,
        turnOrigin: "autonomous",
        path: "tool",
      });
    const corrected = h.openQuestionsRepository.get(open.id)!;
    const reflector = createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      identityService: h.identityService,
      entryIndex: h.createContext().entryIndex!,
      tracer,
    });
    const context = {
      ...createOpenQuestionReflectionContext(),
      turnId: "bounded-correction-reflection",
    };
    const run = async (questions: (typeof resolved)[] = [], outsideId?: typeof open.id) => {
      llm.pushResponse(
        createRawReflectionResponse({
          ...createReflectionResponse().tool_calls[0]!.input,
          resolution_corrections:
            outsideId === undefined
              ? []
              : [{ ...base, open_question_id: outsideId, correction_note: "Not shown" }],
        }),
      );
      await reflector.reflect({ ...context, resolvedOpenQuestions: questions }, h.streamWriter);
      return JSON.parse(String(llm.requests.at(-1)?.messages[0]?.content));
    };
    const absent = await run([], open.id);
    const absentSize = String(llm.requests.at(-1)?.messages[0]?.content).length;
    expect(absent).not.toHaveProperty("resolved_open_questions");
    expect(absent).not.toHaveProperty("resolved_open_questions_omitted");
    expect(llm.requests.at(-1)?.system).toBe(TURN_REFLECTION_SYSTEM_PROMPT);
    await run([corrected]);
    const oneSize = String(llm.requests.at(-1)?.messages[0]?.content).length;
    const questions = Array.from({ length: 20 }, (_, i) => ({
      ...corrected,
      id: i === 0 ? open.id : createOpenQuestionId(),
      last_touched: i + 1,
    }));
    const many = await run(questions, open.id);
    const manySize = String(llm.requests.at(-1)?.messages[0]?.content).length;
    const block = {
      resolved_open_questions: many.resolved_open_questions,
      resolved_open_questions_omitted: many.resolved_open_questions_omitted,
    };
    expect(JSON.stringify(block).length).toBeLessThanOrEqual(
      RESOLVED_QUESTIONS_REFLECTION_MAX_CHARS,
    );
    expect(manySize - absentSize).toBeLessThanOrEqual(RESOLVED_QUESTIONS_REFLECTION_MAX_CHARS);
    expect(block.resolved_open_questions.length).toBeGreaterThan(0);
    expect(block.resolved_open_questions.length).toBeLessThanOrEqual(10);
    expect(block.resolved_open_questions.map((q: { id: string }) => q.id)).toEqual(
      [...questions]
        .reverse()
        .slice(0, block.resolved_open_questions.length)
        .map((q) => q.id),
    );
    expect(block.resolved_open_questions_omitted).toMatchObject({
      count: 20 - block.resolved_open_questions.length,
      total: 20,
    });
    expect(h.openQuestionsRepository.get(open.id)).toEqual(corrected);
    expect(
      tracer.events.filter((event) => event.data.reason === "question_not_presented"),
    ).toHaveLength(2);
    const short = await run(
      questions.map((q) => ({ ...q, resolution_note: "Short", resolution_corrections: [] })),
    );
    expect(short.resolved_open_questions).toHaveLength(10);
    expect(short.resolved_open_questions_omitted).toMatchObject({ count: 10, total: 20 });
    // With no corrections, optional new fields do not alter the final serialized row.
    const zero = await run([resolved]);
    const legacy = { ...resolved };
    delete legacy.resolution_corrections;
    const legacyPrompt = await run([legacy]);
    expect(JSON.stringify(zero)).toBe(JSON.stringify(legacyPrompt));
    console.info(
      `Resolved-question prompt chars: absent=${absentSize}; one=${oneSize}; twenty=${manySize}; added=${oneSize - absentSize}/${manySize - absentSize}; block=${JSON.stringify(block).length}`,
    );
  });

  it("traces non-resolved and oversized correction batches without writing them", async () => {
    const llm = new FakeLLMClient();
    const tracer = new CaptureTracer();
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const entry = await h.streamWriter.append({ kind: "thought", content: "Evidence" });
    const question = h.openQuestionsRepository.add({
      question: "Still open?",
      urgency: 0.5,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const correction = {
      open_question_id: question.id,
      correction_note: "A correction",
      evidence: [{ id: entry.id, basis: "own_read" }],
    };
    const reflector = createHarnessReflector(h, {
      llmClient: llm,
      model: "test-model",
      identityService: h.identityService,
      entryIndex: h.createContext().entryIndex!,
      tracer,
    });
    for (const resolution_corrections of [
      [correction],
      Array.from({ length: 4 }, () => correction),
    ]) {
      llm.pushResponse(
        createRawReflectionResponse({
          ...createReflectionResponse().tool_calls[0]!.input,
          resolution_corrections,
        }),
      );
      await reflector.reflect(
        { ...createOpenQuestionReflectionContext(), turnId: "invalid-correction-turn" },
        h.streamWriter,
      );
    }
    expect(h.openQuestionsRepository.get(question.id)?.resolution_corrections).toEqual([]);
    expect(tracer.events).toEqual(
      expect.arrayContaining([
        {
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            operation: "correct_resolution",
            reason: "question_not_presented",
          }),
        },
        {
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            operation: "correct_resolution",
            reason: "invalid_structure",
          }),
        },
      ]),
    );
  });

  it("resolves active open questions with retrieved episode evidence", async () => {
    const alice = createEntityId();
    const episode = createEpisodeFixture({
      id: "ep_aaaaaaaaaaaaaaaa" as never,
      title: "Atlas rollback answer",
      narrative: "Atlas stabilized after rollback rehearsal.",
      audience_entity_id: alice,
      shared: false,
    });
    const retrieved = createRetrievedEpisode(episode);
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);

    const q1 = harness.openQuestionsRepository.add({
      question: "Why did Atlas recover?",
      urgency: 0.8,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const q2 = harness.openQuestionsRepository.add({
      question: "What remains unclear about Atlas?",
      urgency: 0.7,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question_id: q1.id,
            resolution_note: "Atlas recovered after rollback rehearsal.",
            evidence_episode_ids: [episode.id],
            evidence_stream_entry_ids: [],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
      openQuestionsRepository: harness.openQuestionsRepository,
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext({
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [episode.id],
          response: "Atlas recovered after rollback rehearsal.",
        }),
        activeOpenQuestions: [q1, q2],
      },
      harness.streamWriter,
    );

    expect(harness.openQuestionsRepository.get(q1.id)).toMatchObject({
      status: "resolved",
      resolution_evidence_episode_ids: [episode.id],
      resolution_evidence_stream_entry_ids: [],
      resolution_disclosure_label: expect.objectContaining({
        disclosureClass: "relationship_private",
        privateToEntityIds: [alice],
      }),
      resolution_note: "Atlas recovered after rollback rehearsal.",
    });
    const resolved = harness.openQuestionsRepository.get(q1.id)!;
    expect(resolved.resolution_version).toBe(resolved.record_version);
    expect(harness.openQuestionsRepository.get(q2.id)?.status).toBe("open");
    expect(
      harness.identityEventRepository.list({
        recordType: "open_question",
        recordId: q1.id,
      }),
    ).toEqual([
      expect.objectContaining({
        action: "resolve",
        provenance: {
          kind: "online_reflector",
          evidence_episode_ids: [episode.id],
          evidence_stream_entry_ids: [],
        },
      }),
    ]);
  });

  it("resolves active open questions with current-turn stream evidence only", async () => {
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const streamEntryId = "strm_aaaaaaaaaaaaaaaa" as never;
    const question = harness.openQuestionsRepository.add({
      question: "What did this turn clarify?",
      urgency: 0.8,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question_id: question.id,
            resolution_note: "The current turn clarified the answer.",
            evidence_episode_ids: [],
            evidence_stream_entry_ids: [streamEntryId],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
      openQuestionsRepository: harness.openQuestionsRepository,
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext({
          response: "The current turn clarified the answer.",
        }),
        activeOpenQuestions: [question],
        currentTurnStreamEntryIds: [streamEntryId],
      },
      harness.streamWriter,
    );

    expect(harness.openQuestionsRepository.get(question.id)).toMatchObject({
      status: "resolved",
      resolution_evidence_episode_ids: [],
      resolution_evidence_stream_entry_ids: [streamEntryId],
    });
  });

  it("fails closed when resolution evidence mixes public episodes with stream entries", async () => {
    const publicEpisode = createEpisodeFixture({
      id: "ep_publicresolve001" as never,
      title: "Public resolution evidence",
      narrative: "Public evidence partly resolves the question.",
      audience_entity_id: null,
      origin_audience_entity_ids: [],
      shared: true,
    });
    const retrieved = createRetrievedEpisode(publicEpisode);
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const streamEntryId = "strm_aaaaaaaaaaaaaaaa" as never;
    const question = harness.openQuestionsRepository.add({
      question: "What did the combined evidence clarify?",
      urgency: 0.8,
      source: "reflection",
      provenance: { kind: "manual" },
    });

    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question_id: question.id,
            resolution_note: "The episode and current stream evidence together clarified it.",
            evidence_episode_ids: [publicEpisode.id],
            evidence_stream_entry_ids: [streamEntryId],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
      openQuestionsRepository: harness.openQuestionsRepository,
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext({
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [publicEpisode.id],
        }),
        activeOpenQuestions: [question],
        currentTurnStreamEntryIds: [streamEntryId],
      },
      harness.streamWriter,
    );

    expect(harness.openQuestionsRepository.get(question.id)).toMatchObject({
      status: "resolved",
      resolution_evidence_episode_ids: [publicEpisode.id],
      resolution_evidence_stream_entry_ids: [streamEntryId],
      resolution_disclosure_label: expect.objectContaining({
        disclosureClass: "unknown",
      }),
    });
  });

  it("resolves cross-audience open questions directly with labels while same-audience stays direct", async () => {
    const tracer = new CaptureTracer();
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const alice = createEntityId();
    const bob = createEntityId();
    const aliceEpisode = createEpisodeFixture({
      id: "ep_aliceresolve0001" as never,
      title: "Alice private resolution evidence",
      narrative: "Alice-only evidence resolves the private question.",
      audience_entity_id: alice,
      shared: false,
    });
    const retrievedAliceEpisode = createRetrievedEpisode(aliceEpisode);
    const streamEntryId = "strm_aaaaaaaaaaaaaaaa" as never;
    const aliceQuestion = harness.openQuestionsRepository.add({
      question: "What private Alice question was clarified?",
      urgency: 0.8,
      audience_entity_id: alice,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const bobQuestion = harness.openQuestionsRepository.add({
      question: "What Bob question was clarified?",
      urgency: 0.7,
      audience_entity_id: bob,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const resolveSpy = vi.spyOn(harness.identityService, "resolveOpenQuestion");

    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question_id: aliceQuestion.id,
            resolution_note: "The Bob turn supplied enough evidence for Alice's question.",
            evidence_episode_ids: [aliceEpisode.id],
            evidence_stream_entry_ids: [],
          },
          {
            question_id: bobQuestion.id,
            resolution_note: "The Bob turn supplied enough evidence for Bob's question.",
            evidence_episode_ids: [],
            evidence_stream_entry_ids: [streamEntryId],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
      openQuestionsRepository: harness.openQuestionsRepository,
      tracer,
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext({
          retrievedEpisodes: [retrievedAliceEpisode],
          referencedEpisodeIds: [aliceEpisode.id],
        }),
        turnId: "turn_cross_audience_resolution",
        audienceEntityId: bob,
        activeOpenQuestions: [aliceQuestion, bobQuestion],
        currentTurnStreamEntryIds: [streamEntryId],
      },
      harness.streamWriter,
    );

    const aliceCall = resolveSpy.mock.calls.find((call) => call[0] === aliceQuestion.id);
    const bobCall = resolveSpy.mock.calls.find((call) => call[0] === bobQuestion.id);

    expect(harness.openQuestionsRepository.get(aliceQuestion.id)?.status).toBe("resolved");
    expect(harness.openQuestionsRepository.get(bobQuestion.id)?.status).toBe("resolved");
    expect(harness.openQuestionsRepository.get(aliceQuestion.id)).toMatchObject({
      resolution_disclosure_label: expect.objectContaining({
        disclosureClass: "relationship_private",
        privateToEntityIds: [alice],
      }),
    });
    expect(aliceCall?.[3]).toBeUndefined();
    expect(bobCall?.[3]).toBeUndefined();
    expect(
      tracer.events.some(
        (entry) =>
          entry.event === "open_question_resolution.degraded" &&
          (entry.data as { reason?: string }).reason === "audience_mismatch",
      ),
    ).toBe(false);
  });

  it.each([
    {
      name: "source-less",
      reason: "no_evidence",
      active: true,
      evidence_episode_ids: [],
      evidence_stream_entry_ids: [],
    },
    {
      name: "unknown question",
      reason: "unknown_question",
      active: false,
      evidence_episode_ids: [],
      evidence_stream_entry_ids: ["strm_aaaaaaaaaaaaaaaa"],
    },
    {
      name: "hallucinated episode id",
      reason: "unknown_episode",
      active: true,
      evidence_episode_ids: ["ep_bbbbbbbbbbbbbbbb"],
      evidence_stream_entry_ids: [],
    },
    {
      name: "hallucinated stream id",
      reason: "unknown_stream",
      active: true,
      evidence_episode_ids: [],
      evidence_stream_entry_ids: ["strm_bbbbbbbbbbbbbbbb"],
    },
  ])(
    "rejects $name open-question resolutions with a degraded trace event",
    async ({ reason, active, evidence_episode_ids, evidence_stream_entry_ids }) => {
      const tracer = new CaptureTracer();
      const llm = new FakeLLMClient();
      const harness = await createOfflineTestHarness({
        llmClient: llm,
      });
      cleanup.push(harness.cleanup);
      const question = harness.openQuestionsRepository.add({
        question: "What resolution should be validated?",
        urgency: 0.8,
        source: "reflection",
        provenance: { kind: "manual" },
      });
      llm.pushResponse(
        createReflectionResponse(
          [],
          [],
          [],
          [],
          [],
          [],
          [],
          [
            {
              question_id: question.id,
              resolution_note: "Validation should decide whether this closes.",
              evidence_episode_ids,
              evidence_stream_entry_ids,
            },
          ],
        ),
      );
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: llm,
        model: "claude-opus-4-6",
        identityService: harness.identityService,
        openQuestionsRepository: harness.openQuestionsRepository,
        tracer,
      });

      await reflector.reflect(
        {
          ...createOpenQuestionReflectionContext(),
          turnId: "turn_resolution_validation",
          activeOpenQuestions: active ? [question] : [],
          currentTurnStreamEntryIds: ["strm_aaaaaaaaaaaaaaaa" as never],
        },
        harness.streamWriter,
      );

      expect(harness.openQuestionsRepository.get(question.id)?.status).toBe("open");
      expect(tracer.events).toEqual(
        expect.arrayContaining([
          {
            event: "open_question_resolution.degraded",
            data: expect.objectContaining({
              turnId: "turn_resolution_validation",
              reason,
              question_id: question.id,
            }),
          },
        ]),
      );
    },
  );

  it("rejects audience-isolated open-question resolutions outside the active list", async () => {
    const tracer = new CaptureTracer();
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const alice = harness.entityRepository.resolve("Alice");
    const bob = harness.entityRepository.resolve("Bob");
    const streamEntryId = "strm_aaaaaaaaaaaaaaaa" as never;
    const privateQuestion = harness.openQuestionsRepository.add({
      question: "What should Alice know privately?",
      urgency: 0.8,
      audience_entity_id: alice,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    const activeForBob = harness.openQuestionsRepository.list({
      status: "open",
      visibleToAudienceEntityId: bob,
      limit: 20,
    });

    expect(activeForBob.map((question) => question.id)).not.toContain(privateQuestion.id);
    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question_id: privateQuestion.id,
            resolution_note: "This should not cross audience scope.",
            evidence_episode_ids: [],
            evidence_stream_entry_ids: [streamEntryId],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
      openQuestionsRepository: harness.openQuestionsRepository,
      tracer,
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        turnId: "turn_audience_isolation",
        audienceEntityId: bob,
        activeOpenQuestions: activeForBob,
        currentTurnStreamEntryIds: [streamEntryId],
      },
      harness.streamWriter,
    );

    expect(harness.openQuestionsRepository.get(privateQuestion.id)?.status).toBe("open");
    expect(tracer.events).toEqual(
      expect.arrayContaining([
        {
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            reason: "unknown_question",
            question_id: privateQuestion.id,
          }),
        },
      ]),
    );
  });

  it("skips already resolved open questions when a stale active list is replayed", async () => {
    const tracer = new CaptureTracer();
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const streamEntryId = "strm_aaaaaaaaaaaaaaaa" as never;
    const question = harness.openQuestionsRepository.add({
      question: "What was already resolved?",
      urgency: 0.8,
      source: "reflection",
      provenance: { kind: "manual" },
    });
    harness.openQuestionsRepository.resolve(question.id, {
      resolution_evidence_episode_ids: [],
      resolution_evidence_stream_entry_ids: [streamEntryId],
      resolution_note: "Resolved before reflection replay.",
    });
    llm.pushResponse(
      createReflectionResponse(
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [
          {
            question_id: question.id,
            resolution_note: "A second resolution should be ignored.",
            evidence_episode_ids: [],
            evidence_stream_entry_ids: [streamEntryId],
          },
        ],
      ),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
      openQuestionsRepository: harness.openQuestionsRepository,
      tracer,
    });

    await reflector.reflect(
      {
        ...createOpenQuestionReflectionContext(),
        turnId: "turn_resolution_idempotency",
        activeOpenQuestions: [question],
        currentTurnStreamEntryIds: [streamEntryId],
      },
      harness.streamWriter,
    );

    expect(harness.openQuestionsRepository.get(question.id)).toMatchObject({
      status: "resolved",
      resolution_note: "Resolved before reflection replay.",
    });
    expect(
      harness.identityEventRepository.list({
        recordType: "open_question",
        recordId: question.id,
      }),
    ).toEqual([]);
    expect(tracer.events).toEqual(
      expect.arrayContaining([
        {
          event: "open_question_resolution.degraded",
          data: expect.objectContaining({
            reason: "not_open",
            question_id: question.id,
          }),
        },
      ]),
    );
  });

  it("does not add an open question when reflection output has an empty open_questions array", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [createReflectionResponse()],
      }),
    });
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        title: "Atlas settled cause",
        narrative: "Atlas failures were traced to a known rollback gap.",
        tags: ["atlas"],
      }),
    );
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
    });
    const retrieved = createRetrievedEpisode(episode, 0.1);
    const workingMemory = createWorkingMemoryFixture({
      hot_entities: ["Atlas"],
      mode: "reflective",
    });

    await reflector.reflect(
      {
        userMessage: "Why is Atlas still failing?",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "The rollback gap explains the failure.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "low score",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "The rollback gap explains the failure.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence({
          overall: 0.2,
          evidenceStrength: 0.2,
          coverage: 0.2,
          sampleSize: 1,
        }),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([]);
  });

  it("does not add an open question when the reflection tool input omits open_questions", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createRawReflectionResponse({
            advanced_goals: [],
            procedural_outcomes: [],
            trait_demonstrations: [],
            intent_updates: [],
          }),
        ],
      }),
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
    });

    await reflector.reflect(createOpenQuestionReflectionContext(), harness.streamWriter);

    expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([]);
  });

  it.each([
    {
      name: "six proposals",
      openQuestions: Array.from({ length: 6 }, (_, index) => ({
        question: `Question ${index + 1}?`,
        urgency: 0.5,
        related_episode_ids: [],
      })),
    },
    {
      name: "negative urgency",
      openQuestions: [
        {
          question: "What uncertainty remains about Atlas?",
          urgency: -0.1,
          related_episode_ids: [],
        },
      ],
    },
    {
      name: "too-large urgency",
      openQuestions: [
        {
          question: "What uncertainty remains about Atlas?",
          urgency: 1.1,
          related_episode_ids: [],
        },
      ],
    },
    {
      name: "invalid episode id format",
      openQuestions: [
        {
          question: "What uncertainty remains about Atlas?",
          urgency: 0.6,
          related_episode_ids: ["not-a-real-id"],
        },
      ],
    },
  ])(
    "rejects malformed open_questions from reflection output: $name",
    async ({ openQuestions }) => {
      const harness = await createOfflineTestHarness({
        llmClient: new FakeLLMClient({
          responses: [
            createRawReflectionResponse({
              open_questions: openQuestions,
            }),
          ],
        }),
      });
      cleanup.push(harness.cleanup);
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: harness.llmClient,
        model: "claude-opus-4-6",
        identityService: harness.identityService,
      });

      await reflector.reflect(createOpenQuestionReflectionContext(), harness.streamWriter);

      expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([]);
      expect(
        new StreamReader({
          dataDir: harness.tempDir,
          sessionId: DEFAULT_SESSION_ID,
        })
          .tail(5)
          .some(
            (entry) =>
              entry.kind === "internal_event" &&
              (entry.content as { hook?: string }).hook === "reflection_judgment",
          ),
      ).toBe(true);
    },
  );

  it("drops format-valid episode ids that are not referenced by the reflection context", async () => {
    const hallucinatedEpisodeId = "ep_aaaaaaaaaaaaaaaa";
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [],
            [],
            [],
            [
              {
                question: "What uncertainty remains about Atlas?",
                urgency: 0.6,
                related_episode_ids: [hallucinatedEpisodeId],
              },
            ],
          ),
        ],
      }),
    });
    cleanup.push(harness.cleanup);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
      identityService: harness.identityService,
    });

    await reflector.reflect(createOpenQuestionReflectionContext(), harness.streamWriter);

    expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([
      expect.objectContaining({
        question: "What uncertainty remains about Atlas?",
        related_episode_ids: [],
        provenance: {
          kind: "online",
          process: "reflector",
        },
      }),
    ]);
    expect(
      new StreamReader({
        dataDir: harness.tempDir,
        sessionId: DEFAULT_SESSION_ID,
      })
        .tail(5)
        .some(
          (entry) =>
            entry.kind === "internal_event" &&
            (entry.content as { hook?: string; dropped_episode_ids?: string[] }).hook ===
              "reflection_open_question_filtered_episode_ids" &&
            (
              entry.content as {
                dropped_episode_ids?: string[];
              }
            ).dropped_episode_ids?.includes(hallucinatedEpisodeId) === true,
        ),
    ).toBe(true);
  });

  it("logs and continues when the reflection open-question hook fails", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [],
            [],
            [],
            [
              {
                question: "What uncertainty remains about Atlas?",
                urgency: 0.6,
                related_episode_ids: [],
              },
            ],
          ),
        ],
      }),
    });
    cleanup.push(harness.cleanup);

    const brokenIdentityService = {
      addOpenQuestion() {
        throw new Error("hook exploded");
      },
      updateGoal() {
        throw new Error("unexpected goal update");
      },
      updateGoalProgressFromReflection() {
        throw new Error("unexpected goal progress update");
      },
      resolveOpenQuestion() {
        throw new Error("unexpected open question resolution");
      },
    };
    const reflector = new Reflector({
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "claude-opus-4-6",
      episodicRepository: harness.episodicRepository,
      goalsRepository: harness.goalsRepository,
      traitsRepository: harness.traitsRepository,
      identityService: brokenIdentityService,
    });
    const workingMemory = createWorkingMemoryFixture({
      hot_entities: ["Atlas"],
      mode: "reflective",
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "Why is Atlas still failing?",
        workingMemory,
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "I still need to compare more evidence.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "low confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "I still need to compare more evidence.",
          tool_calls: [],
          intents: [],
          workingMemory,
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence({
          overall: 0.2,
          evidenceStrength: 0.2,
          coverage: 0.2,
          sampleSize: 1,
        }),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    const entries = new StreamReader({
      dataDir: harness.tempDir,
      sessionId: DEFAULT_SESSION_ID,
    }).tail(1);

    expect(reflected.turn_counter).toBe(1);
    expect(entries[0]).toMatchObject({
      kind: "internal_event",
      content: {
        hook: "reflection_open_question",
      },
    });
  });

  it.each(["success", "failure", "unclear"] as const)(
    "stages structured procedural %s outcomes as evidence",
    async (classification) => {
      const harness = await createOfflineTestHarness({
        llmClient: new FakeLLMClient({
          responses: [
            createReflectionResponse(
              [],
              [
                {
                  classification,
                  evidence:
                    classification === "success"
                      ? "User confirmed the fix worked."
                      : classification === "failure"
                        ? "User reported the same error is still happening."
                        : "User replied without saying whether the attempt worked.",
                },
              ],
            ),
          ],
        }),
      });
      cleanup.push(harness.cleanup);

      const episode = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          title: "Rust lifetime attempt",
          source_stream_ids: ["strm_aaaaaaaaaaaaaaaa", "strm_bbbbbbbbbbbbbbbb"] as never,
        }),
      );
      const skill = await harness.skillRepository.add({
        applies_when: "Rust lifetime debugging",
        approach: "Shrink borrow scopes and use intermediate bindings.",
        sourceEpisodes: [episode.id],
      });
      const reflector = createHarnessReflector(harness, {
        clock: harness.clock,
        llmClient: harness.llmClient,
        model: "haiku",
        skillRepository: harness.skillRepository,
        proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
      });

      const { workingMemory: reflected } = await reflector.reflect(
        {
          userMessage:
            classification === "success"
              ? "That worked, thanks."
              : classification === "failure"
                ? "That didn't work; the same error remains."
                : "I need to look at it again.",
          perception: {
            entities: ["Rust"],
            mode: "problem_solving",
            affectiveSignal: {
              valence: 0,
              arousal: 0,
              dominant_emotion: null,
            },
            temporalCue: null,
          },
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 2,
            hot_entities: ["Rust"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            suppressed: [],
            mood: null,
            pending_procedural_attempts: [
              {
                problem_text: "I hit a Rust lifetime issue again.",
                approach_summary: "Shrink borrow scopes and use intermediate bindings.",
                selected_skill_id: skill.id,
                source_stream_ids: ["strm_aaaaaaaaaaaaaaaa", "strm_bbbbbbbbbbbbbbbb"] as never,
                turn_counter: 1,
                audience_entity_id: null,
              },
            ],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            mode: "problem_solving",
            updated_at: 0,
          },
          selfSnapshot: {
            values: [],
            goals: [],
            traits: [],
          },
          deliberationResult: {
            path: "system_1",
            response: "Next response.",
            thoughts: [],
            tool_calls: [],
            usage: {
              input_tokens: 1,
              output_tokens: 1,
              stop_reason: "end_turn",
            },
            decision_reason: "confidence",
            retrievedEpisodes: [],
            referencedEpisodeIds: null,
            intents: [],
            thoughtsPersisted: false,
          },
          actionResult: {
            response: "Next response.",
            tool_calls: [],
            intents: [],
            workingMemory: {
              session_id: DEFAULT_SESSION_ID,
              turn_counter: 2,
              hot_entities: ["Rust"],
              pending_actions: [],
              pending_social_attribution: null,
              pending_trait_attribution: null,
              suppressed: [],
              mood: null,
              pending_procedural_attempts: [
                {
                  problem_text: "I hit a Rust lifetime issue again.",
                  approach_summary: "Shrink borrow scopes and use intermediate bindings.",
                  selected_skill_id: skill.id,
                  source_stream_ids: ["strm_aaaaaaaaaaaaaaaa", "strm_bbbbbbbbbbbbbbbb"] as never,
                  turn_counter: 1,
                  audience_entity_id: null,
                },
              ],
              discourse_state: {
                stop_until_substantive_content: null,
              },
              mode: "problem_solving",
              updated_at: 0,
            },
          },
          retrievedEpisodes: [],
          retrievalConfidence: createRetrievalConfidence(),
          selectedSkillId: null,
          suppressionSet: new SuppressionSet(2),
        },
        harness.streamWriter,
      );

      // Sprint 53: only actionable (success/failure) outcomes retire the
      // attempt. Grounded "unclear" still records evidence but keeps the
      // attempt pending so a later turn can grade it.
      if (classification === "unclear") {
        expect(reflected.pending_procedural_attempts).toHaveLength(1);
      } else {
        expect(reflected.pending_procedural_attempts).toEqual([]);
      }
      expect(harness.proceduralEvidenceRepository.list()).toEqual([
        expect.objectContaining({
          classification,
          resolved_episode_ids: [episode.id],
          audience_entity_id: null,
        }),
      ]);

      if (classification === "success") {
        expect(harness.skillRepository.get(skill.id)).toMatchObject({
          attempts: 1,
          successes: 1,
          alpha: 2,
        });
      } else if (classification === "failure") {
        expect(harness.skillRepository.get(skill.id)).toMatchObject({
          attempts: 1,
          failures: 1,
          beta: 2,
        });
      } else {
        expect(harness.skillRepository.get(skill.id)?.attempts).toBe(0);
      }
    },
  );

  it("stores non-applied skill evidence without crediting the skill posterior", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [
              {
                classification: "success",
                evidence:
                  "User confirmed the workaround helped, but the selected approach was not used.",
                skill_actually_applied: false,
              },
            ],
          ),
        ],
      }),
    });
    cleanup.push(harness.cleanup);

    const sourceStreamIds = ["strm_aaaaaaaaaaaaaaaa", "strm_bbbbbbbbbbbbbbbb"] as never;
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        title: "Rust lifetime workaround",
        source_stream_ids: sourceStreamIds,
      }),
    );
    const skill = await harness.skillRepository.add({
      applies_when: "Rust lifetime debugging",
      approach: "Shrink borrow scopes and use intermediate bindings.",
      sourceEpisodes: [episode.id],
    });
    const pendingAttempt = {
      problem_text: "I hit a Rust lifetime issue again.",
      approach_summary: "Shrink borrow scopes and use intermediate bindings.",
      selected_skill_id: skill.id,
      source_stream_ids: sourceStreamIds,
      turn_counter: 1,
      audience_entity_id: null,
    };
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      skillRepository: harness.skillRepository,
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "That worked after I changed the whole shape of the code.",
        perception: {
          entities: ["Rust"],
          mode: "problem_solving",
          affectiveSignal: {
            valence: 0,
            arousal: 0,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 2,
          hot_entities: ["Rust"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          suppressed: [],
          mood: null,
          pending_procedural_attempts: [pendingAttempt],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Next response.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Next response.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 2,
            hot_entities: ["Rust"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            suppressed: [],
            mood: null,
            pending_procedural_attempts: [pendingAttempt],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        selectedSkillId: null,
        suppressionSet: new SuppressionSet(2),
      },
      harness.streamWriter,
    );

    expect(reflected.pending_procedural_attempts).toEqual([]);
    expect(harness.proceduralEvidenceRepository.list()).toEqual([
      expect.objectContaining({
        classification: "success",
        skill_actually_applied: false,
        resolved_episode_ids: [episode.id],
      }),
    ]);
    expect(harness.skillRepository.get(skill.id)?.attempts).toBe(0);
  });

  it("does not infer procedural success from assistant wording alone", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
    });

    await reflector.reflect(
      {
        userMessage: "I'm frustrated and tired of this.",
        perception: {
          entities: ["Rust"],
          mode: "problem_solving",
          affectiveSignal: {
            valence: -0.8,
            arousal: 0.3,
            dominant_emotion: "sadness",
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: ["Rust"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          suppressed: [],
          mood: null,
          pending_procedural_attempts: [
            {
              problem_text: "I hit a Rust lifetime issue again.",
              approach_summary: "This works when you shrink the borrow scope.",
              selected_skill_id: null,
              source_stream_ids: ["strm_aaaaaaaaaaaaaaaa"] as never,
              turn_counter: 1,
              audience_entity_id: null,
            },
          ],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "This works when you shrink the borrow scope.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "This works when you shrink the borrow scope.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: ["Rust"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            suppressed: [],
            mood: null,
            pending_procedural_attempts: [
              {
                problem_text: "I hit a Rust lifetime issue again.",
                approach_summary: "This works when you shrink the borrow scope.",
                selected_skill_id: null,
                source_stream_ids: ["strm_aaaaaaaaaaaaaaaa"] as never,
                turn_counter: 1,
                audience_entity_id: null,
              },
            ],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        selectedSkillId: null,
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    expect(harness.proceduralEvidenceRepository.list()).toEqual([]);
  });

  it("rejects self-validating success evidence grounded only in assistant wording", async () => {
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [
              {
                classification: "success",
                evidence: "The assistant response said this works.",
                grounded: false,
              },
            ],
          ),
        ],
      }),
    });
    cleanup.push(harness.cleanup);

    const episode = createEpisodeFixture({
      title: "Rust lifetime frustration",
      narrative: "Rust lifetime errors kept blocking progress.",
      tags: ["rust", "lifetimes"],
    });
    await harness.episodicRepository.createEpisode(episode);

    const skill = await harness.skillRepository.add({
      applies_when: "Rust lifetime debugging",
      approach: "Shrink borrow scopes and use intermediate bindings.",
      sourceEpisodes: [episode.id],
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: harness.llmClient,
      model: "haiku",
      skillRepository: harness.skillRepository,
      proceduralEvidenceRepository: harness.proceduralEvidenceRepository,
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "I'm frustrated and tired of this.",
        perception: {
          entities: ["Rust"],
          mode: "problem_solving",
          affectiveSignal: {
            valence: -0.5,
            arousal: 0.5,
            dominant_emotion: "anger",
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: ["Rust"],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          suppressed: [],
          mood: null,
          pending_procedural_attempts: [
            {
              problem_text: "I hit a Rust lifetime issue again.",
              approach_summary: "Shrink borrow scopes and use intermediate bindings.",
              selected_skill_id: skill.id,
              source_stream_ids: episode.source_stream_ids,
              turn_counter: 1,
              audience_entity_id: null,
            },
          ],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Let's narrow the borrow lifetime a bit more.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Let's narrow the borrow lifetime a bit more.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: ["Rust"],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            suppressed: [],
            mood: null,
            pending_procedural_attempts: [
              {
                problem_text: "I hit a Rust lifetime issue again.",
                approach_summary: "Shrink borrow scopes and use intermediate bindings.",
                selected_skill_id: skill.id,
                source_stream_ids: episode.source_stream_ids,
                turn_counter: 1,
                audience_entity_id: null,
              },
            ],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        selectedSkillId: null,
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    // Sprint 53: ungrounded outcomes leave the attempt pending instead of
    // unconditionally clearing it. The attempt may get graded on a later
    // turn or expire via TTL.
    expect(reflected.pending_procedural_attempts).toHaveLength(1);
    expect(harness.proceduralEvidenceRepository.list()).toEqual([]);
    expect(harness.skillRepository.get(skill.id)?.attempts).toBe(0);
  });

  it("runs trait judgment on ordinary user turns with no goals, intents, attempts, or referenced episodes", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [
            {
              trait_label: "careful",
              evidence: "The response checked the user's constraint before answering.",
              strength_delta: 0.05,
            },
          ],
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);

    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "Please keep the answer short.",
        perception: {
          entities: [],
          mode: "problem_solving",
          affectiveSignal: {
            valence: 0,
            arousal: 0,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Short answer with the requested constraint respected.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Short answer with the requested constraint respected.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
        currentTurnStreamEntryIds: ["strm_aaaaaaaaaaaaaaaa" as never],
      },
      harness.streamWriter,
    );

    expect(llm.requests).toHaveLength(1);
    expect(reflected.pending_trait_attribution).toMatchObject({
      trait_label: "careful",
      strength_delta: 0.05,
      source_stream_entry_ids: ["strm_aaaaaaaaaaaaaaaa"],
    });
  });

  it("anchors S2 trait demonstrations to the current turn's stream entries", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const episodeA = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        id: "ep_aaaaaaaaaaaaaaaa" as never,
        title: "Planning sync A",
      }),
    );
    const episodeB = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        id: "ep_bbbbbbbbbbbbbbbb" as never,
        title: "Planning sync B",
      }),
    );
    const retrievedA = createRetrievedEpisode(episodeA);
    const retrievedB = createRetrievedEpisode(episodeB);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [
              {
                trait_label: "engaged",
                evidence: "The response used both planning syncs as concrete evidence.",
                strength_delta: 0.07,
              },
            ],
          ),
        ],
      }),
      model: "haiku",
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "Let's work through the plan.",
        perception: {
          entities: [],
          mode: "problem_solving",
          affectiveSignal: {
            valence: 0,
            arousal: 0,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "Use both planning syncs as evidence.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "reflective",
          retrievedEpisodes: [retrievedA, retrievedB],
          referencedEpisodeIds: [episodeA.id, episodeB.id],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Use both planning syncs as evidence.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrievedA, retrievedB],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
        currentTurnStreamEntryIds: [
          "strm_aaaaaaaaaaaaaaaa" as never,
          "strm_bbbbbbbbbbbbbbbb" as never,
        ],
      },
      harness.streamWriter,
    );

    // Sprint 56: trait demonstration evidence is the current turn that
    // displayed the trait, not arbitrary memories the planner referenced.
    expect(reflected.pending_trait_attribution).toMatchObject({
      trait_label: "engaged",
      strength_delta: 0.07,
      source_stream_entry_ids: ["strm_aaaaaaaaaaaaaaaa", "strm_bbbbbbbbbbbbbbbb"],
    });
  });

  it("does not attach S2 trait evidence when no current-turn stream entries are provided", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(createEpisodeFixture());
    const retrieved = createRetrievedEpisode(episode);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [
              {
                trait_label: "focused",
                evidence: "The response narrowed the evidence to the retrieved episode.",
                strength_delta: 0.04,
              },
            ],
          ),
        ],
      }),
      model: "haiku",
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "Let's work through the plan.",
        perception: {
          entities: [],
          mode: "problem_solving",
          affectiveSignal: {
            valence: 0,
            arousal: 0,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "No episode evidence was needed.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "reflective",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "No episode evidence was needed.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    expect(reflected.pending_trait_attribution).toBeNull();
  });

  it("anchors S2 trait evidence to current-turn stream entries even when planner referenced episodes", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        id: "ep_aaaaaaaaaaaaaaaa" as never,
      }),
    );
    const retrieved = createRetrievedEpisode(episode);
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [
              {
                trait_label: "focused",
                evidence: "The response narrowed the evidence to the retrieved episode.",
                strength_delta: 0.04,
              },
            ],
          ),
        ],
      }),
      model: "haiku",
    });

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "Let's work through the plan.",
        perception: {
          entities: [],
          mode: "problem_solving",
          affectiveSignal: {
            valence: 0,
            arousal: 0,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "problem_solving",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "Only the retrieved episode should count.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "reflective",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [episode.id, "ep_bbbbbbbbbbbbbbbb"],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Only the retrieved episode should count.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "problem_solving",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
        currentTurnStreamEntryIds: ["strm_aaaaaaaaaaaaaaaa" as never],
      },
      harness.streamWriter,
    );

    // Sprint 56: planner-referenced episodes are no longer the source of
    // trait evidence; the current turn that demonstrated the trait is.
    expect(reflected.pending_trait_attribution).toMatchObject({
      trait_label: "focused",
      strength_delta: 0.04,
      source_stream_entry_ids: ["strm_aaaaaaaaaaaaaaaa"],
    });
  });

  it("does not reinforce traits when no current-turn stream entries are available", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
    });

    await reflector.reflect(
      {
        userMessage: "Thinking out loud.",
        perception: {
          entities: [],
          mode: "reflective",
          affectiveSignal: {
            valence: 0,
            arousal: 0,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "reflective",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_1",
          response: "Staying with it.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [],
          referencedEpisodeIds: null,
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Staying with it.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "reflective",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    expect(harness.traitsRepository.list()).toEqual([]);
  });

  it("uses LLM-judged trait demonstrations for pending attribution", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const episode = createEpisodeFixture({
      title: "Reflective walk",
      narrative: "A slow reflective walk helped untangle a hard feeling.",
      tags: ["reflection"],
    });
    await harness.episodicRepository.createEpisode(episode);

    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: new FakeLLMClient({
        responses: [
          createReflectionResponse(
            [],
            [],
            [],
            [
              {
                trait_label: "patient",
                evidence: "The response stayed with the feeling and traced it carefully.",
                strength_delta: 0.06,
              },
            ],
          ),
        ],
      }),
      model: "haiku",
    });
    const retrieved: RetrievedEpisode = {
      episode,
      score: 0.7,
      rawScore: 0.7,
      scoreBreakdown: createRetrievalScoreFixture({
        similarity: 0.7,
        decayedSalience: 0.4,
        heat: 0.2,
        goalRelevance: 0,
        valueAlignment: 0,
        timeRelevance: 0,
        moodBoost: 0,
        socialRelevance: 0,
        suppressionPenalty: 0,
      }),
      citationChain: [],
    };

    const { workingMemory: reflected } = await reflector.reflect(
      {
        userMessage: "I want to sit with this feeling for a minute.",
        perception: {
          entities: [],
          mode: "reflective",
          affectiveSignal: {
            valence: -0.2,
            arousal: 0.1,
            dominant_emotion: "sadness",
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "reflective",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "Let me stay with it and trace what keeps resurfacing.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [episode.id],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "Let me stay with it and trace what keeps resurfacing.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "reflective",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
        currentTurnStreamEntryIds: [
          "strm_aaaaaaaaaaaaaaaa" as never,
          "strm_bbbbbbbbbbbbbbbb" as never,
        ],
      },
      harness.streamWriter,
    );

    expect(harness.traitsRepository.list()).toEqual([]);
    expect(reflected.pending_trait_attribution).toMatchObject({
      trait_label: "patient",
      strength_delta: 0.06,
      source_stream_entry_ids: ["strm_aaaaaaaaaaaaaaaa", "strm_bbbbbbbbbbbbbbbb"],
      audience_entity_id: null,
    });
  });

  it("does not queue pending trait attribution for autonomous turns", async () => {
    const harness = await createOfflineTestHarness();
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({
        title: "Internal reflective note",
        narrative: "A private autonomous reflection about an earlier feeling.",
      }),
    );
    const llm = new FakeLLMClient({
      responses: [
        createReflectionResponse(
          [],
          [],
          [],
          [
            {
              trait_label: "introspective",
              evidence: "The autonomous response traced the private reflection.",
              strength_delta: 0.05,
            },
          ],
        ),
      ],
    });
    const reflector = createHarnessReflector(harness, {
      clock: harness.clock,
      llmClient: llm,
      model: "haiku",
    });
    const retrieved: RetrievedEpisode = {
      episode,
      score: 0.7,
      rawScore: 0.7,
      scoreBreakdown: createRetrievalScoreFixture({
        similarity: 0.7,
        decayedSalience: 0.4,
        heat: 0.2,
        goalRelevance: 0,
        valueAlignment: 0,
        timeRelevance: 0,
        moodBoost: 0,
        socialRelevance: 0,
        entityRelevance: 0,
        suppressionPenalty: 0,
      }),
      citationChain: [],
    };

    const { workingMemory: reflected } = await reflector.reflect(
      {
        origin: "autonomous",
        userMessage: "Let me sit with this for a moment.",
        perception: {
          entities: [],
          mode: "reflective",
          affectiveSignal: {
            valence: 0,
            arousal: 0.1,
            dominant_emotion: null,
          },
          temporalCue: null,
        },
        workingMemory: {
          session_id: DEFAULT_SESSION_ID,
          turn_counter: 1,
          hot_entities: [],
          pending_actions: [],
          pending_social_attribution: null,
          pending_trait_attribution: null,
          mood: null,
          pending_procedural_attempts: [],
          discourse_state: {
            stop_until_substantive_content: null,
          },
          suppressed: [],
          mode: "reflective",
          updated_at: 0,
        },
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
        },
        deliberationResult: {
          path: "system_2",
          response: "I'll keep tracing this privately.",
          thoughts: [],
          tool_calls: [],
          usage: {
            input_tokens: 1,
            output_tokens: 1,
            stop_reason: "end_turn",
          },
          decision_reason: "confidence",
          retrievedEpisodes: [retrieved],
          referencedEpisodeIds: [episode.id],
          intents: [],
          thoughtsPersisted: false,
        },
        actionResult: {
          response: "I'll keep tracing this privately.",
          tool_calls: [],
          intents: [],
          workingMemory: {
            session_id: DEFAULT_SESSION_ID,
            turn_counter: 1,
            hot_entities: [],
            pending_actions: [],
            pending_social_attribution: null,
            pending_trait_attribution: null,
            mood: null,
            pending_procedural_attempts: [],
            discourse_state: {
              stop_until_substantive_content: null,
            },
            suppressed: [],
            mode: "reflective",
            updated_at: 0,
          },
        },
        retrievedEpisodes: [retrieved],
        retrievalConfidence: createRetrievalConfidence(),
        suppressionSet: new SuppressionSet(1),
      },
      harness.streamWriter,
    );

    expect(harness.traitsRepository.list()).toEqual([]);
    expect(llm.requests).toHaveLength(0);
    expect(reflected.pending_trait_attribution).toBeNull();
  });
});
