import { afterEach, describe, expect, it, vi } from "vitest";

import { createBorgFacades } from "../../borg/facade.js";
import type { BorgDependencies } from "../../borg/types.js";
import type { TurnTraceData, TurnTraceEventName, TurnTracer } from "../../tracing/tracer.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import { episodeParticipantEntityIdTerm } from "../../memory/episodic/index.js";
import { RecordCorrectionService } from "../../memory/lifecycle-ops/correct-record.js";
import { StreamWriter, type StreamWatermarkRepository } from "../../stream/index.js";
import { ConsolidatorProcess } from "../consolidator/index.js";
import { isEpisodeExtracted } from "../extracted-episodes.js";
import {
  createEpisodeFixture,
  createOfflineTestHarness,
  createSemanticEdgeFixture,
  createSemanticNodeFixture,
  TestEmbeddingClient,
} from "../test-support.js";
import { MaintenanceOrchestrator } from "../orchestrator.js";
import { MaintenanceScheduler } from "../scheduler.js";
import type {
  OfflineContext,
  OfflineProcess,
  OfflineProcessName,
  OfflineProcessPlan,
  OfflineResult,
} from "../types.js";
import { recordTestAnnotation, insertMalformedTestAnnotations } from "../evidence-test-support.js";
import { SemanticExtractorProcess } from "./index.js";
import type { SemanticReviewQueueOptions } from "../../memory/semantic/review-service.js";

const SEMANTIC_TOOL_NAME = "EmitSemanticCandidates";

function createSemanticToolResponse(input: { nodes: unknown[]; edges: unknown[] }) {
  return {
    text: "",
    input_tokens: 10,
    output_tokens: 5,
    stop_reason: "tool_use" as const,
    tool_calls: [
      {
        id: "toolu_1",
        name: SEMANTIC_TOOL_NAME,
        input,
      },
    ],
  };
}

function semanticNodeEmbeddingText(input: { label: string; description: string }): string {
  return [input.label, input.description, ""].join("\n");
}

class CaptureTracer implements TurnTracer {
  readonly enabled = true;
  readonly includePayloads = false;
  readonly events: Array<{ event: TurnTraceEventName; data: TurnTraceData }> = [];

  emit(event: TurnTraceEventName, data: TurnTraceData): void {
    this.events.push({ event, data });
  }
}

function createProcess(harness: Awaited<ReturnType<typeof createOfflineTestHarness>>) {
  return new SemanticExtractorProcess({
    semanticNodeRepository: harness.semanticNodeRepository,
    semanticEdgeRepository: harness.semanticEdgeRepository,
    registry: harness.registry,
    clock: harness.clock,
  });
}

function emptyResult(name: OfflineProcessName): OfflineResult {
  return {
    process: name,
    dryRun: false,
    changes: [],
    tokens_used: 0,
    errors: [],
    budget_exhausted: false,
  };
}

function emptyPlan(name: OfflineProcessName): OfflineProcessPlan {
  return {
    process: name,
    items: [],
    errors: [],
    tokens_used: 0,
    budget_exhausted: false,
  } as unknown as OfflineProcessPlan;
}

function fakeProcess(
  name: OfflineProcessName,
  onApply: (ctx: OfflineContext) => Promise<void> | void = () => undefined,
): OfflineProcess {
  return {
    name,
    plan: async () => emptyPlan(name),
    preview: () => emptyResult(name),
    apply: async (ctx) => {
      await onApply(ctx);
      return emptyResult(name);
    },
    run: async (ctx) => {
      await onApply(ctx);
      return emptyResult(name);
    },
  };
}

function createProcessRegistry(
  overrides: Partial<Record<OfflineProcessName, OfflineProcess>>,
): Record<OfflineProcessName, OfflineProcess> {
  const names: OfflineProcessName[] = [
    "consolidator",
    "reflector",
    "semantic-extractor",
    "curator",
    "overseer",
    "review-resolver",
    "ruminator",
    "self-narrator",
    "procedural-synthesizer",
    "belief-reviser",
    "creator-directive-reconciler",
    "commitment-reconciler",
  ];

  return Object.fromEntries(
    names.map((name) => [name, overrides[name] ?? fakeProcess(name)]),
  ) as Record<OfflineProcessName, OfflineProcess>;
}

function baseContextFrom(ctx: OfflineContext) {
  const { runId: _runId, auditLog: _auditLog, streamWriter: _streamWriter, ...baseContext } = ctx;

  return baseContext;
}

describe("semantic extractor process", () => {
  const cleanup: Array<() => Promise<void>> = [];

  afterEach(async () => {
    vi.restoreAllMocks();
    while (cleanup.length > 0) {
      await cleanup.pop()?.();
    }
  });

  it("extracts unrepresented episodes through maintenance apply and records trace/audit", async () => {
    const tracer = new CaptureTracer();
    const episode = createEpisodeFixture({
      title: "Anarres and Urras comparison",
      narrative: "The conversation compared Anarres and Urras as paired social concepts.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: "Anarres-Urras contrast",
              description: "A conceptual contrast between two social orders.",
              domain: "literature",
              aliases: [],
              confidence: 0.64,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      tracer,
    });
    cleanup.push(harness.cleanup);
    const selfEntityId = harness.entityRepository.resolve("self", {
      kind: "self",
      provenance: "assistant_seeded",
    });
    await harness.episodicRepository.createEpisode(episode);
    const process = createProcess(harness);
    const queueDuplicateReview = vi.fn();
    const ctx = {
      ...harness.createContext(),
      semanticReviewService: {
        queueDuplicateReview,
        reviewDuplicateCandidate: vi.fn(),
      } as unknown as OfflineContext["semanticReviewService"],
    };

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);

    expect(plan.episode_ids).toEqual([episode.id]);
    expect(result.candidate_stats).toEqual({
      proposed: 1,
      accepted: 1,
      rejected: 0,
    });
    const prompt = String(llm.requests[0]?.messages[0]?.content ?? "");
    expect(prompt).toContain(`- self (id: ${selfEntityId}`);
    expect(prompt).toContain(
      `Entity ${selfEntityId} is yourself; write your own actions, statements, and decisions in first person, and refer to every other entity by name or stable handle.`,
    );
    await expect(harness.semanticNodeRepository.list()).resolves.toEqual([
      expect.objectContaining({
        label: "Anarres-Urras contrast",
        source_episode_ids: [episode.id],
      }),
    ]);
    expect(harness.auditLog.list({ process: "semantic-extractor" })).toHaveLength(1);
    expect(queueDuplicateReview).toHaveBeenCalledWith(
      expect.objectContaining({
        label: "Anarres-Urras contrast",
      }),
      {
        sourceProcess: "semantic-extractor",
        traceTurnId: ctx.runId,
        mutationRecorder: expect.objectContaining({
          nodes: expect.any(Map),
          edges: expect.any(Map),
        }),
      },
    );
    expect(tracer.events).toContainEqual({
      event: "semantic_extractor.started",
      data: expect.objectContaining({
        turnId: ctx.runId,
        input_episode_count: 1,
        parsed_node_count: 1,
        accepted_node_count: 1,
      }),
    });
  });

  it("keeps equal sender display names distinct by entity id in the semantic roster", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    harness.entityRepository.resolve("team-agent", {
      kind: "self",
      provenance: "assistant_seeded",
    });
    const firstAlex = harness.entityRepository.resolveExternal({
      source: "team-agent.sender",
      externalId: "platform-alex-1",
      canonicalName: "Alex Kim",
      kind: "person",
      provenance: "transport_sender",
    });
    const secondAlex = harness.entityRepository.resolveExternal({
      source: "team-agent.sender",
      externalId: "platform-alex-2",
      canonicalName: "Alex Kim",
      kind: "person",
      provenance: "transport_sender",
    });
    const episode = createEpisodeFixture({
      title: "Release planning",
      narrative: "Two participants named Alex Kim planned the release.",
      participants: [
        "Alex Kim",
        episodeParticipantEntityIdTerm(firstAlex),
        episodeParticipantEntityIdTerm(secondAlex),
      ],
    });
    await harness.episodicRepository.createEpisode(episode);
    const process = createProcess(harness);
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});

    await process.apply(ctx, plan);

    const prompt = String(llm.requests[0]?.messages[0]?.content ?? "");

    expect(prompt).toContain(`- Alex Kim (id: ${firstAlex}`);
    expect(prompt).toContain(`- Alex Kim (id: ${secondAlex}`);
    expect(prompt).toContain(`"${firstAlex}":{"entity_id":"${firstAlex}"`);
    expect(prompt).toContain(`"${secondAlex}":{"entity_id":"${secondAlex}"`);
    expect(prompt).toContain(
      `"participant_entities":[{"entity_id":"${firstAlex}","display_name":"Alex Kim"},{"entity_id":"${secondAlex}","display_name":"Alex Kim"}]`,
    );
  });

  it("repairs when every proposed node is invalid and charges both calls to the process budget", async () => {
    const episode = createEpisodeFixture({
      title: "Repairable semantic extraction",
      narrative: "A grounded concept should survive one structurally invalid model response.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: 42,
              description: "The first candidate has a non-string label.",
              domain: null,
              aliases: [],
              confidence: 0.6,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: "Repaired concept",
              description: "The corrected candidate conforms to the semantic schema.",
              domain: null,
              aliases: [],
              confidence: 0.6,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(episode);
    const process = createProcess(harness);
    const ctx = harness.createContext();

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);

    expect(result.errors).toEqual([]);
    expect(result.tokens_used).toBe(30);
    expect(llm.requests).toHaveLength(2);
    expect(llm.requests.map((request) => request.budget)).toEqual([
      "semantic-extraction",
      "semantic-extraction",
    ]);
    const repairPrompt = llm.requests[1]?.messages.at(-1)?.content ?? "";
    expect(repairPrompt).toContain("nodes.0.label:");
    expect(repairPrompt).toContain('"label":42');
    await expect(harness.semanticNodeRepository.list()).resolves.toEqual([
      expect.objectContaining({ label: "Repaired concept" }),
    ]);
  });

  it("keeps valid node candidates without repair when a sibling candidate is invalid", async () => {
    const episode = createEpisodeFixture({
      title: "Partially valid semantic extraction",
      narrative: "One structurally valid concept should survive a malformed sibling candidate.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: 42,
              description: "The first candidate has a non-string label.",
              domain: null,
              aliases: [],
              confidence: 0.6,
              source_episode_ids: [episode.id],
            },
            {
              kind: "concept",
              label: "Surviving concept",
              description: "The valid sibling conforms to the semantic schema.",
              domain: null,
              aliases: [],
              confidence: 0.7,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(episode);
    const process = createProcess(harness);
    const ctx = harness.createContext();

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);

    expect(result.errors).toEqual([]);
    expect(result.tokens_used).toBe(15);
    expect(result.candidate_stats).toEqual({ proposed: 2, accepted: 1, rejected: 1 });
    expect(llm.requests).toHaveLength(1);
    await expect(harness.semanticNodeRepository.list()).resolves.toEqual([
      expect.objectContaining({ label: "Surviving concept" }),
    ]);
  });

  it("does not replan episodes after a zero-candidate extraction audit", async () => {
    const episode = createEpisodeFixture({
      title: "Sparse semantic content",
      narrative: "A short exchange that produces no durable semantic candidates.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(episode);
    const process = createProcess(harness);
    const ctx = harness.createContext();
    const fullNodes = vi
      .spyOn(harness.semanticNodeRepository, "list")
      .mockRejectedValue(new Error("full node hydration forbidden"));
    const fullEdges = vi
      .spyOn(harness.semanticEdgeRepository, "listEdges")
      .mockImplementation(() => {
        throw new Error("full edge hydration forbidden");
      });
    const fullAudits = vi.spyOn(harness.auditLog, "list").mockImplementation(() => {
      throw new Error("full audit hydration forbidden");
    });
    const touched = vi.spyOn(harness.semanticNodeRepository, "getMany");

    const firstPlan = await process.plan(ctx);
    const result = await process.apply(ctx, firstPlan);
    const secondPlan = await process.plan(ctx);

    expect(firstPlan.episode_ids).toEqual([episode.id]);
    expect(result.candidate_stats).toEqual({
      proposed: 0,
      accepted: 0,
      rejected: 0,
    });
    expect(secondPlan.episode_ids).toEqual([]);
    expect(fullNodes).not.toHaveBeenCalled();
    expect(fullEdges).not.toHaveBeenCalled();
    expect(fullAudits).not.toHaveBeenCalled();
    expect(touched.mock.calls.every(([ids]) => ids.length === 0)).toBe(true);
  });

  it("diffs only touched rows, includes review callback writes, and reverses exact before-images", async () => {
    const episode = createEpisodeFixture();
    const prior = createEpisodeFixture();
    const original = createSemanticNodeFixture({
      kind: "concept",
      label: "Existing concept",
      description: "Original description",
      confidence: 0.4,
      source_episode_ids: [prior.id],
    });
    const target = createSemanticNodeFixture({
      label: "Untouched target",
      source_episode_ids: [prior.id],
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: original.label,
              description: "Updated description",
              domain: null,
              aliases: [],
              confidence: 0.8,
              source_episode_ids: [episode.id],
            },
            {
              kind: "concept",
              label: "Created concept",
              description: "Created description",
              domain: null,
              aliases: [],
              confidence: 0.7,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      embeddingClient: new TestEmbeddingClient(
        new Map([
          [
            semanticNodeEmbeddingText({
              label: original.label,
              description: "Updated description",
            }),
            [0, 0, 1, 0],
          ],
          [
            semanticNodeEmbeddingText({
              label: "Created concept",
              description: "Created description",
            }),
            [1, 0, 0, 0],
          ],
        ]),
      ),
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(episode);
    await harness.episodicRepository.createEpisode(prior);
    await harness.semanticNodeRepository.insert(original);
    await harness.semanticNodeRepository.insert(target);
    const edge = harness.semanticEdgeRepository.addEdge(
      createSemanticEdgeFixture({
        from_node_id: original.id,
        to_node_id: target.id,
        confidence: 0.4,
      }),
    );
    const beforeNode = await harness.semanticNodeRepository.get(original.id);
    const ctx = harness.createContext();
    ctx.semanticReviewService = {
      queueDuplicateReview: (_node: unknown, options: SemanticReviewQueueOptions) => {
        expect(options.mutationRecorder).toBeDefined();
        harness.semanticEdgeRepository.mergeOpenEdgeEvidence({ ...edge, confidence: 0.9 }, options);
      },
    } as OfflineContext["semanticReviewService"];
    const fullNodes = vi
      .spyOn(harness.semanticNodeRepository, "list")
      .mockRejectedValue(new Error("full scan"));
    const fullEdges = vi
      .spyOn(harness.semanticEdgeRepository, "listEdges")
      .mockImplementation(() => {
        throw new Error("full scan");
      });
    const touched = vi.spyOn(harness.semanticNodeRepository, "getMany");
    const process = createProcess(harness);
    const result = await process.apply(ctx, await process.plan(ctx));
    expect(result.errors).toEqual([]);
    expect(fullNodes).not.toHaveBeenCalled();
    expect(fullEdges).not.toHaveBeenCalled();
    expect(touched.mock.calls.flatMap(([ids]) => ids)).not.toContain(target.id);
    const audit = harness.auditLog.list({ process: "semantic-extractor" })[0]!;
    expect(audit.reversal.updated_nodes).toEqual([
      { ...beforeNode, embedding: Array.from(beforeNode!.embedding) },
    ]);
    expect(audit.reversal.updated_edges).toEqual([edge]);
    expect(audit.reversal.created_node_ids).toHaveLength(1);
    await harness.auditLog.revert(audit.id);
    expect(await harness.semanticNodeRepository.get(original.id)).toEqual(beforeNode);
    expect(harness.semanticEdgeRepository.getEdge(edge.id)).toEqual(edge);
  });

  it("reports capped semantic extraction backlog after selected episodes", async () => {
    const processedEpisode = createEpisodeFixture({ title: "Already represented" });
    const archivedEpisode = createEpisodeFixture({ title: "Archived episode" });
    const candidateEpisodes = [
      createEpisodeFixture({
        title: "Candidate oldest",
        created_at: 1_000,
        updated_at: 1_000,
      }),
      createEpisodeFixture({
        title: "Candidate middle",
        created_at: 2_000,
        updated_at: 2_000,
      }),
      createEpisodeFixture({
        title: "Candidate newest",
        created_at: 3_000,
        updated_at: 3_000,
      }),
    ];
    const harness = await createOfflineTestHarness({
      configOverrides: {
        offline: {
          semanticExtractor: {
            maxEpisodesPerRun: 2,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    for (const episode of [processedEpisode, archivedEpisode, ...candidateEpisodes]) {
      await harness.episodicRepository.createEpisode(episode);
    }

    harness.episodicRepository.archiveEpisode(archivedEpisode.id, {
      caller: "semantic-extractor.test",
      reason: "seed an archived episode",
      process: "curator",
    });
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture({
        source_episode_ids: [processedEpisode.id],
      }),
    );

    const process = createProcess(harness);
    const plan = await process.plan(harness.createContext());
    const result = process.preview(plan);

    expect(plan.episode_ids).toEqual(candidateEpisodes.slice(0, 2).map((episode) => episode.id));
    expect(plan.episode_ids).not.toContain(processedEpisode.id);
    expect(plan.episode_ids).not.toContain(archivedEpisode.id);
    expect(plan.pending_episode_count).toBe(1);
    expect(plan.run_capped).toBe(true);
    expect(result.pending_episode_count).toBe(1);
    expect(result.run_capped).toBe(true);
  });

  it("skips repair re-merge versions and selects versions that add raw episodes", async () => {
    const mergeResponse = {
      text: "",
      input_tokens: 20,
      output_tokens: 15,
      stop_reason: "tool_use" as const,
      tool_calls: [
        {
          id: "toolu_merge",
          name: "EmitConsolidation",
          input: { title: "Merged planning notes", narrative: "The team planned a release." },
        },
      ],
    };
    const harness = await createOfflineTestHarness({
      llmClient: new FakeLLMClient({ responses: [mergeResponse, mergeResponse, mergeResponse] }),
    });
    cleanup.push(harness.cleanup);
    const { episodicRepository } = harness;
    const ctx = harness.createContext();
    const extractor = createProcess(harness);
    const consolidator = new ConsolidatorProcess({
      episodicRepository,
      registry: harness.registry,
    });
    const rawEpisodes = Array.from({ length: 2 }, () => createEpisodeFixture());
    for (const episode of rawEpisodes) {
      await episodicRepository.createEpisode(episode);
    }

    const applyOptions = { dryRun: false };
    const noBacklog = { errors: [], pending_episode_count: 0, run_capped: false };
    await consolidator.run(ctx, applyOptions);
    const family = episodicRepository.listConsolidationFamilies()[0]!;
    const firstVersionId = family.current_version_episode_id;
    expect(await extractor.plan(ctx)).toMatchObject({
      ...noBacklog,
      episode_ids: [firstVersionId],
    });
    ctx.auditLog.record({
      run_id: ctx.runId,
      process: "semantic-extractor",
      action: "extract",
      targets: { episode_ids: [...rawEpisodes.map((episode) => episode.id), firstVersionId] },
      reversal: {},
    });

    await consolidator.run(ctx, {
      ...applyOptions,
      params: { remergeFamilyIds: [family.family_id] },
    });
    const repairVersionId = episodicRepository.getConsolidationFamily(
      family.family_id,
    )!.current_version_episode_id;
    expect(repairVersionId).not.toBe(firstVersionId);
    expect(episodicRepository.isEpisodeEffectivelyVisible(repairVersionId)).toBe(true);
    expect(await extractor.plan(ctx)).toMatchObject({ ...noBacklog, episode_ids: [] });
    expect(await isEpisodeExtracted(ctx, repairVersionId)).toBe(false);
    const { maintenance } = createBorgFacades(harness as unknown as BorgDependencies);
    expect(await maintenance.countPendingSemanticExtractionEpisodes()).toBe(0);

    await episodicRepository.createEpisode(createEpisodeFixture({ title: "Another raw note" }));
    await consolidator.run(ctx, applyOptions);
    const extendedVersionId = episodicRepository.getConsolidationFamily(
      family.family_id,
    )!.current_version_episode_id;
    expect(extendedVersionId).not.toBe(repairVersionId);
    expect(await extractor.plan(ctx)).toMatchObject({
      ...noBacklog,
      episode_ids: [extendedVersionId],
    });
  });

  it("drains unprocessed episodes oldest-first across repeated extraction runs", async () => {
    const episodes = Array.from({ length: 5 }, (_, index) =>
      createEpisodeFixture({
        title: `Backlog candidate ${index + 1}`,
        narrative: `Backlog episode ${index + 1} has sparse durable content.`,
        created_at: (index + 1) * 1_000,
        updated_at: (index + 1) * 1_000,
      }),
    );
    const llm = new FakeLLMClient({
      responses: Array.from({ length: 3 }, () =>
        createSemanticToolResponse({
          nodes: [],
          edges: [],
        }),
      ),
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      configOverrides: {
        offline: {
          semanticExtractor: {
            maxEpisodesPerRun: 2,
            maxInputTokensPerRun: 10_000,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    for (const episode of episodes) {
      await harness.episodicRepository.createEpisode(episode);
    }

    const process = createProcess(harness);
    const ctx = harness.createContext();
    const firstPlan = await process.plan(ctx);
    await process.apply(ctx, firstPlan);
    const secondPlan = await process.plan(ctx);
    await process.apply(ctx, secondPlan);
    const thirdPlan = await process.plan(ctx);
    await process.apply(ctx, thirdPlan);
    const fourthPlan = await process.plan(ctx);

    expect([...firstPlan.episode_ids, ...secondPlan.episode_ids, ...thirdPlan.episode_ids]).toEqual(
      episodes.map((episode) => episode.id),
    );
    expect(firstPlan.episode_ids).toEqual(episodes.slice(0, 2).map((episode) => episode.id));
    expect(secondPlan.episode_ids).toEqual(episodes.slice(2, 4).map((episode) => episode.id));
    expect(thirdPlan.episode_ids).toEqual(episodes.slice(4).map((episode) => episode.id));
    expect(fourthPlan.episode_ids).toEqual([]);
  });

  it("caps extraction selection by estimated input tokens and still selects one oversized episode", async () => {
    const tokenBoundedHarness = await createOfflineTestHarness({
      configOverrides: {
        offline: {
          semanticExtractor: {
            maxEpisodesPerRun: 8,
            maxInputTokensPerRun: 540,
          },
        },
      },
    });
    cleanup.push(tokenBoundedHarness.cleanup);
    const tokenBoundedEpisodes = Array.from({ length: 4 }, (_, index) =>
      createEpisodeFixture({
        title: `Token bounded ${index + 1}`,
        narrative: "x".repeat(40),
        created_at: (index + 1) * 1_000,
        updated_at: (index + 1) * 1_000,
      }),
    );

    for (const episode of tokenBoundedEpisodes) {
      await tokenBoundedHarness.episodicRepository.createEpisode(episode);
    }

    const tokenBoundedProcess = createProcess(tokenBoundedHarness);
    const tokenBoundedPlan = await tokenBoundedProcess.plan(tokenBoundedHarness.createContext());

    expect(tokenBoundedPlan.episode_ids).toEqual(
      tokenBoundedEpisodes.slice(0, 2).map((episode) => episode.id),
    );
    expect(tokenBoundedPlan.pending_episode_count).toBe(2);
    expect(tokenBoundedPlan.run_capped).toBe(true);
    recordTestAnnotation(
      tokenBoundedHarness.identityEventRepository,
      tokenBoundedEpisodes[0]!.id,
      "界".repeat(2000),
    );
    const annotatedPlan = await tokenBoundedProcess.plan(tokenBoundedHarness.createContext());
    expect(annotatedPlan.episode_ids).toEqual([tokenBoundedEpisodes[0]!.id]);
    expect(annotatedPlan.pending_episode_count).toBe(3);

    const oversizedHarness = await createOfflineTestHarness({
      configOverrides: {
        offline: {
          semanticExtractor: {
            maxEpisodesPerRun: 8,
            maxInputTokensPerRun: 100,
          },
        },
      },
    });
    cleanup.push(oversizedHarness.cleanup);
    const oversizedEpisode = createEpisodeFixture({
      title: "Oversized episode",
      narrative: "x".repeat(2_000),
      created_at: 1_000,
      updated_at: 1_000,
    });
    const followingEpisode = createEpisodeFixture({
      title: "Following episode",
      narrative: "x".repeat(40),
      created_at: 2_000,
      updated_at: 2_000,
    });

    await oversizedHarness.episodicRepository.createEpisode(oversizedEpisode);
    await oversizedHarness.episodicRepository.createEpisode(followingEpisode);

    const oversizedProcess = createProcess(oversizedHarness);
    const oversizedPlan = await oversizedProcess.plan(oversizedHarness.createContext());

    expect(oversizedPlan.episode_ids).toEqual([oversizedEpisode.id]);
    expect(oversizedPlan.pending_episode_count).toBe(1);
    expect(oversizedPlan.run_capped).toBe(true);
  });

  it("presents the self correction and its original record beside the audited extractor input", async () => {
    const llm = new FakeLLMClient({
      responses: [createSemanticToolResponse({ nodes: [], edges: [] })],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const episode = await h.episodicRepository.createEpisode(
      createEpisodeFixture({ narrative: "  観察は確定。" }),
    );
    recordTestAnnotation(h.identityEventRepository, episode.id, "Synthetic operator annotation");
    await new RecordCorrectionService({ ...h, entryIndex: h.createContext().entryIndex! }).correct(
      {
        target_id: episode.id,
        correction_note: "  仮の観察だった。  ",
        corrects_span: "  観察は確定。",
        evidence: [{ id: episode.id, basis: "own_read" }],
      },
      {
        path: "reflector",
        turnOrigin: "user",
        turnId: "synthetic-conversation",
        streamWriter: h.streamWriter,
      },
    );
    const result = await createProcess(h).run(h.createContext(), { dryRun: false });
    expect(result.errors).toEqual([]);
    const prompt = String(llm.requests[0]?.messages[0]?.content);
    const row = prompt
      .split("\n")
      .filter((line) => line.startsWith("{"))
      .map((line) => JSON.parse(line))
      .find((row) => row.id === episode.id);
    expect(row).toMatchObject({
      narrative: episode.narrative,
      annotations: [
        {
          author: "borg",
          original_record: { record_type: "episode", record_id: episode.id },
          text: "  仮の観察だった。  ",
        },
        { authority: "Synthetic operator", text: "Synthetic operator annotation" },
      ],
      self_correction_count: 1,
    });
  });

  it("shows audited corrections beside unchanged extractor input text", async () => {
    const llm = new FakeLLMClient({
      responses: [createSemanticToolResponse({ nodes: [], edges: [] })],
    });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture({ narrative: "Original account. 原文不变。" }),
    );
    const correction = "更正：尚未确认。\nZażółć. تصحيح 🧭";
    insertMalformedTestAnnotations(harness, episode.id);
    recordTestAnnotation(harness.identityEventRepository, episode.id, correction);
    const process = createProcess(harness);
    const plan = await process.plan(harness.createContext());
    const result = await process.apply(harness.createContext(), plan);
    expect(result.errors).toEqual([]);
    const prompt = String(llm.requests[0]?.messages[0]?.content ?? "");
    const rows = prompt
      .split("\n")
      .filter((line) => line.startsWith("{"))
      .map((line) => JSON.parse(line));
    const row = rows.find((entry) => entry.id === episode.id);
    expect(row).toMatchObject({
      narrative: episode.narrative,
      annotations: [
        {
          text: correction,
          authority: "Synthetic operator",
          written_at: new Date(1000).toISOString(),
        },
      ],
    });
    expect(row).not.toHaveProperty("lifecycle");
    expect((await harness.episodicRepository.get(episode.id))!.narrative).toBe(episode.narrative);
  });

  it("skips invalid edges while keeping valid batch candidates", async () => {
    const tracer = new CaptureTracer();
    const episode = createEpisodeFixture({
      title: "Partial extraction failure",
      narrative: "The episode mentions a support relation before an invalid edge candidate.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: "First concept",
              description: "The first extracted concept.",
              domain: null,
              aliases: [],
              confidence: 0.62,
              source_episode_ids: [episode.id],
            },
            {
              kind: "concept",
              label: "Second concept",
              description: "The second extracted concept.",
              domain: null,
              aliases: [],
              confidence: 0.61,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [
            {
              from_label: "First concept",
              to_label: "Second concept",
              relation: "supports",
              confidence: 0.6,
              evidence_episode_ids: [episode.id],
              valid_from_ts: null,
              valid_to_ts: null,
            },
            {
              from_label: "First concept",
              to_label: "Missing concept",
              relation: "supports",
              confidence: 0.6,
              evidence_episode_ids: [episode.id],
              valid_from_ts: null,
              valid_to_ts: null,
            },
          ],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      tracer,
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(episode);
    const process = createProcess(harness);
    const queueDuplicateReview = vi.fn();
    const ctx = {
      ...harness.createContext(),
      semanticReviewService: {
        queueDuplicateReview,
        reviewDuplicateCandidate: vi.fn(),
      } as unknown as OfflineContext["semanticReviewService"],
    };

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);
    const retryPlan = await process.plan(harness.createContext());

    expect(result.errors).toEqual([]);
    expect(result.candidate_stats).toEqual({
      proposed: 4,
      accepted: 3,
      rejected: 1,
    });
    await expect(harness.semanticNodeRepository.list({ includeArchived: true })).resolves.toEqual(
      expect.arrayContaining([
        expect.objectContaining({ label: "First concept" }),
        expect.objectContaining({ label: "Second concept" }),
      ]),
    );
    expect(harness.semanticEdgeRepository.listEdges({ includeInvalid: true })).toHaveLength(1);
    expect(harness.auditLog.list({ process: "semantic-extractor" })).toHaveLength(1);
    expect(queueDuplicateReview).toHaveBeenCalledTimes(2);
    expect(retryPlan.episode_ids).toEqual([]);
    expect(tracer.events).toContainEqual({
      event: "semantic_extractor.degraded",
      data: expect.objectContaining({
        turnId: ctx.runId,
        skipped_edge_count: 1,
        skip_reasons: expect.arrayContaining(["invalid_endpoint"]),
        skipped_edge_details: [
          expect.objectContaining({
            candidate_index: 1,
            from_label: "First concept",
            to_label: "Missing concept",
            relation: "supports",
            evidence_ids: [episode.id],
            reason: "invalid_endpoint",
          }),
        ],
      }),
    });
  });

  it("restores merged edge evidence when a later batch step fails", async () => {
    const priorEpisode = createEpisodeFixture({
      title: "Prior edge evidence",
      narrative: "Earlier evidence supported the existing semantic edge.",
    });
    const episode = createEpisodeFixture({
      title: "Fresh edge evidence",
      narrative: "Fresh evidence reasserts the same semantic edge before review enqueue fails.",
    });
    const fromNode = createSemanticNodeFixture({
      label: "Atlas rollout",
      description: "The Atlas rollout is tracked as a release concern.",
      source_episode_ids: [priorEpisode.id],
    });
    const toNode = createSemanticNodeFixture({
      label: "Rollback planning",
      description: "Rollback planning is tracked as a release practice.",
      source_episode_ids: [priorEpisode.id],
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label: "Review queue trigger",
              description: "A new concept that triggers duplicate review after extraction.",
              domain: null,
              aliases: [],
              confidence: 0.61,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [
            {
              from_label: fromNode.label,
              to_label: toNode.label,
              relation: "supports",
              confidence: 0.89,
              evidence_episode_ids: [episode.id],
              valid_from_ts: null,
              valid_to_ts: null,
            },
          ],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(priorEpisode);
    await harness.episodicRepository.createEpisode(episode);
    await harness.semanticNodeRepository.insert(fromNode);
    await harness.semanticNodeRepository.insert(toNode);
    const originalEdge = harness.semanticEdgeRepository.addEdge(
      createSemanticEdgeFixture({
        from_node_id: fromNode.id,
        to_node_id: toNode.id,
        relation: "supports",
        confidence: 0.42,
        evidence_episode_ids: [priorEpisode.id],
        created_at: 900_000,
        last_verified_at: 900_000,
        valid_from: 900_000,
      }),
    );
    const process = createProcess(harness);
    const ctx = {
      ...harness.createContext(),
      semanticReviewService: {
        queueDuplicateReview: vi.fn(() => {
          throw new Error("review enqueue failed");
        }),
        reviewDuplicateCandidate: vi.fn(),
      } as unknown as OfflineContext["semanticReviewService"],
    };

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);

    expect(result.changes).toEqual([]);
    expect(result.errors).toHaveLength(1);
    expect(harness.semanticEdgeRepository.getEdge(originalEdge.id)).toEqual(originalEdge);
    await expect(
      harness.semanticNodeRepository.list({ includeArchived: true }),
    ).resolves.not.toEqual(
      expect.arrayContaining([expect.objectContaining({ label: "Review queue trigger" })]),
    );
  });

  it("traces node dedupe when extraction updates an existing compatible node", async () => {
    const tracer = new CaptureTracer();
    const label = "Minds-as-kind";
    const candidateDescription = "Minds are discussed as a kind rather than a single agent.";
    const compatibleVector = [0, 0, 1, 0];
    const priorEpisode = createEpisodeFixture({
      title: "Prior Minds note",
      narrative: "A prior public episode established the Minds-as-kind concept.",
    });
    const episode = createEpisodeFixture({
      title: "Minds follow-up",
      narrative: "The conversation returns to Minds-as-kind with fresh wording.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label,
              description: candidateDescription,
              domain: "philosophy",
              aliases: [],
              confidence: 0.66,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      embeddingClient: new TestEmbeddingClient(
        new Map([
          [
            semanticNodeEmbeddingText({
              label,
              description: candidateDescription,
            }),
            compatibleVector,
          ],
        ]),
      ),
      tracer,
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(priorEpisode);
    await harness.episodicRepository.createEpisode(episode);
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          kind: "concept",
          label,
          description: "Minds are a durable conceptual kind.",
          source_episode_ids: [priorEpisode.id],
        },
        compatibleVector,
      ),
    );
    const process = createProcess(harness);
    const ctx = harness.createContext();

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);

    expect(plan.episode_ids).toEqual([episode.id]);
    expect(result.candidate_stats).toEqual({
      proposed: 1,
      accepted: 1,
      rejected: 0,
    });
    expect(tracer.events).toContainEqual({
      event: "semantic_insert.skipped",
      data: expect.objectContaining({
        turnId: ctx.runId,
        kind: "node",
        reason: "dedupe_match",
      }),
    });
  });

  it("keeps a same-label concept separate when embedding compatibility is low", async () => {
    const tracer = new CaptureTracer();
    const label = "Minds-as-kind";
    const candidateDescription = "Minds-as-kind names a separate taxonomy label in this context.";
    const priorEpisode = createEpisodeFixture({
      title: "Prior Minds note",
      narrative: "A prior public episode established one Minds-as-kind concept.",
    });
    const episode = createEpisodeFixture({
      title: "Distinct Minds follow-up",
      narrative: "The conversation uses the same label for a distinct conceptual taxonomy.",
    });
    const llm = new FakeLLMClient({
      responses: [
        createSemanticToolResponse({
          nodes: [
            {
              kind: "concept",
              label,
              description: candidateDescription,
              domain: "philosophy",
              aliases: [],
              confidence: 0.66,
              source_episode_ids: [episode.id],
            },
          ],
          edges: [],
        }),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      embeddingClient: new TestEmbeddingClient(
        new Map([
          [
            semanticNodeEmbeddingText({
              label,
              description: candidateDescription,
            }),
            [1, 0, 0, 0],
          ],
        ]),
      ),
      tracer,
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(priorEpisode);
    await harness.episodicRepository.createEpisode(episode);
    const existing = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          kind: "concept",
          label,
          description: "Minds are a durable conceptual kind.",
          source_episode_ids: [priorEpisode.id],
        },
        [0, 0, 1, 0],
      ),
    );
    const process = createProcess(harness);
    const ctx = harness.createContext();

    const plan = await process.plan(ctx);
    const result = await process.apply(ctx, plan);
    const nodes = await harness.semanticNodeRepository.list({
      includeArchived: true,
      limit: 10,
    });
    const sameLabelNodes = nodes.filter((node) => node.label === label);

    expect(result.candidate_stats).toEqual({
      proposed: 1,
      accepted: 1,
      rejected: 0,
    });
    expect(sameLabelNodes).toHaveLength(2);
    expect(sameLabelNodes.find((node) => node.id === existing.id)?.source_episode_ids).toEqual([
      priorEpisode.id,
    ]);
    expect(sameLabelNodes.find((node) => node.id !== existing.id)?.source_episode_ids).toEqual([
      episode.id,
    ]);
    expect(tracer.events).not.toContainEqual({
      event: "semantic_insert.skipped",
      data: expect.objectContaining({
        turnId: ctx.runId,
        kind: "node",
        reason: "dedupe_match",
      }),
    });
  });

  it("light maintenance skips episodes archived by consolidator after planning", async () => {
    const tracer = new CaptureTracer();
    const episode = createEpisodeFixture({
      title: "Consolidated before extraction",
      narrative: "This episode is visible at planning time and archived before semantic apply.",
    });
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      tracer,
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(episode);
    const semanticProcess = createProcess(harness);
    const processRegistry = createProcessRegistry({
      consolidator: fakeProcess("consolidator", (ctx) => {
        ctx.episodicRepository.archiveEpisode(episode.id, {
          caller: "semantic-extractor.test",
          reason: "archive an episode mid-cycle",
          process: "consolidator",
        });
      }),
      "semantic-extractor": semanticProcess,
      curator: fakeProcess("curator"),
    });
    const orchestratorContext = harness.createContext();
    const orchestrator = new MaintenanceOrchestrator({
      baseContext: baseContextFrom(orchestratorContext),
      auditLog: harness.auditLog,
      createStreamWriter: () =>
        new StreamWriter({
          dataDir: harness.tempDir,
          clock: harness.clock,
        }),
      processRegistry,
    });
    const cadenceWatermarkRepository: Pick<StreamWatermarkRepository, "get" | "set"> = {
      get: () => null,
      set: (processName, sessionId, input) => ({
        processName,
        sessionId,
        lastTs: input.lastTs,
        lastEntryId: input.lastEntryId,
        updatedAt: harness.clock.now(),
        metadata: input.metadata ?? null,
      }),
    };
    const scheduler = new MaintenanceScheduler({
      enabled: true,
      lightIntervalMs: 1,
      heavyIntervalMs: 1,
      startupGraceMs: 0,
      busyRetryBaseMs: 1,
      busyRetryMaxMs: 1,
      lightProcesses: ["consolidator", "semantic-extractor", "curator"],
      heavyProcesses: [],
      orchestrator,
      processRegistry,
      cadenceWatermarkRepository,
      clock: harness.clock,
    });

    const tick = await scheduler.tick("light");

    expect(tick.status).toBe("ok");
    expect(tick.processes).toEqual(["consolidator", "semantic-extractor", "curator"]);
    expect(tick.result?.results.map((result) => result.process)).toEqual([
      "consolidator",
      "semantic-extractor",
      "curator",
    ]);
    expect(tick.result?.results[1]?.candidate_stats).toEqual({
      proposed: 1,
      accepted: 0,
      rejected: 1,
    });
    expect(llm.requests).toEqual([]);
    expect(tracer.events).toContainEqual({
      event: "semantic_insert.skipped",
      data: expect.objectContaining({
        kind: "episode",
        reason: "episode_archived_post_plan",
      }),
    });
  });
});
