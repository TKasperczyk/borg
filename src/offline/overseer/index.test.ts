import { afterEach, describe, expect, it } from "vitest";

import { DEFAULT_CONFIG } from "../../config/index.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import { RecordCorrectionService } from "../../memory/lifecycle-ops/correct-record.js";
import type { ReviewOpenQuestionExtractorLike } from "../../memory/self/index.js";
import { StreamReader } from "../../stream/index.js";
import {
  CallbackTracer,
  type TurnTraceData,
  type TurnTraceEventName,
  type TurnTracer,
} from "../../tracing/tracer.js";
import { FixedClock, ManualClock } from "../../util/clock.js";
import { createEntityId, createMaintenanceRunId, createStreamEntryId } from "../../util/ids.js";

import {
  createEpisodeFixture,
  createOfflineTestHarness,
  createSemanticNodeFixture,
} from "../test-support.js";
import { OVERSEER_TOOLS, OverseerProcess } from "./index.js";
import { ReviewResolverProcess } from "../review-resolver/index.js";

const OVERSEER_TOOL_NAME = "EmitOverseerFlags";
// The model emits times as ISO-8601; the harness parses them to epoch ms.
const CORRECTED_START_TIME_MS = 1_500;
const CORRECTED_START_TIME_ISO = new Date(CORRECTED_START_TIME_MS).toISOString();
const REVIEW_RESOLVER_TOOL_NAME = "EmitReviewResolverDecision";
type OfflineHarness = Awaited<ReturnType<typeof createOfflineTestHarness>>;

function createOverseerResponse(flags: unknown[], inputTokens = 12, outputTokens = 8) {
  return {
    text: "",
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    stop_reason: "tool_use" as const,
    tool_calls: [
      {
        id: "toolu_1",
        name: OVERSEER_TOOL_NAME,
        input: { flags },
      },
    ],
  };
}

function createReviewResolverResponse(input: Record<string, unknown>) {
  return {
    text: "",
    input_tokens: 7,
    output_tokens: 4,
    stop_reason: "tool_use" as const,
    tool_calls: [
      {
        id: "toolu_review_resolver",
        name: REVIEW_RESOLVER_TOOL_NAME,
        input,
      },
    ],
  };
}

function supportedMisattributionFlag(
  citedStreamIds: readonly string[],
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    kind: "misattribution",
    reason: "The target memory attribution is unsupported by its cited source.",
    confidence: 0.8,
    patch: {
      participants: ["team", "Maya"],
    },
    source_assessment: "supports_flag",
    cited_stream_ids: [...citedStreamIds],
    ...overrides,
  };
}

async function appendSourceEntry(
  harness: OfflineHarness,
  content: string,
  kind: "user_msg" | "agent_msg" = "user_msg",
) {
  return harness.streamWriter.append({
    kind,
    content,
  });
}

function requestPrompt(llm: FakeLLMClient, index = 0): string {
  const content = llm.requests[index]?.messages[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
}

function maxChecksConfig(maxChecksPerRun = 1) {
  return {
    offline: {
      ...DEFAULT_CONFIG.offline,
      overseer: {
        ...DEFAULT_CONFIG.offline.overseer,
        maxChecksPerRun,
      },
    },
  };
}

describe("overseer process", () => {
  const cleanup: Array<() => Promise<void>> = [];

  afterEach(async () => {
    while (cleanup.length > 0) {
      await cleanup.pop()?.();
    }
  });

  it("agrees on correction status for an episode and its cited source row before and after a rewrite", async () => {
    const now = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: Array.from({ length: 4 }, () => createOverseerResponse([])),
    });
    const h = await createOfflineTestHarness({
      llmClient: llm,
      clock: new FixedClock(now),
      configOverrides: maxChecksConfig(2),
    });
    cleanup.push(h.cleanup);
    const quote = "Provisional measurement.";
    const source = await appendSourceEntry(h, quote);
    const episode = await h.episodicRepository.createEpisode(
      createEpisodeFixture({
        narrative: quote,
        source_stream_ids: [source.id],
        created_at: now - 2_000,
        updated_at: now - 2_000,
      }),
    );
    const node = await h.semanticNodeRepository.insert(
      createSemanticNodeFixture({
        description: "A related measurement.",
        source_episode_ids: [episode.id],
        created_at: now - 1_000,
        updated_at: now - 1_000,
      }),
    );
    const ctx = h.createContext();
    const note = "The measurement needs independent evidence.";
    await new RecordCorrectionService({ ...h, entryIndex: ctx.entryIndex! }).correct(
      {
        target_id: episode.id,
        correction_note: note,
        corrects_span: quote,
        evidence: [{ id: episode.id, basis: "own_read" }],
      },
      {
        turnId: "synthetic-turn",
        turnOrigin: "user",
        path: "reflector",
        streamWriter: h.streamWriter,
      },
    );
    const process = new OverseerProcess({
      reviewQueueRepository: h.reviewQueueRepository,
      registry: h.registry,
    });

    for (const changed of [false, true]) {
      if (changed)
        await h.episodicRepository.update(episode.id, { narrative: "Replacement measurement." });
      const start = llm.requests.length;
      expect((await process.plan(ctx, {})).errors).toEqual([]);
      expect(llm.requests).toHaveLength(start + 2);
      const prompts = [requestPrompt(llm, start), requestPrompt(llm, start + 1)];
      const episodePrompt = prompts.find((prompt) =>
        prompt.includes(`target_type: episode\ntarget_id: ${episode.id}`),
      );
      const nodePrompt = prompts.find((prompt) =>
        prompt.includes(`target_type: semantic_node\ntarget_id: ${node.id}`),
      );
      const sourceRow = nodePrompt
        ?.split("\n")
        .find((line) => line.startsWith(`EPISODE episode_id=${episode.id} `));
      for (const row of [episodePrompt, sourceRow]) {
        expect(row).toContain(note);
        expect(row).toContain(`"target_changed":${changed}`);
        if (changed) expect(row).toContain('"quoted_span_present":false');
      }
    }
  });

  it("retains its configured hard cap on cut repair", async () => {
    const now = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [
        { ...createOverseerResponse([]), stop_reason: "max_tokens" },
        createOverseerResponse([]),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      clock: new FixedClock(now),
      configOverrides: { offline: { overseer: { maxChecksPerRun: 1, maxOutputTokens: 1_200 } } },
    });
    cleanup.push(harness.cleanup);
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture({ created_at: now - 1_000, updated_at: now - 1_000 }, [0, 1, 0, 0]),
    );
    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), {});
    expect(result.errors).toEqual([]);
    expect(llm.requests.map((r) => r.max_tokens)).toEqual([1_200, 1_200]);
    expect(llm.requests[1]?.messages.at(-1)?.content).toContain(
      "retry limit of 1200 output tokens",
    );
  });

  it("flags misattribution-like issues and can revert the audit item", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const reviewOpenQuestionExtractor: ReviewOpenQuestionExtractorLike = {
      async extract(_item, context) {
        return {
          question: "¿Qué atribución debería corregirse?",
          urgency: 0.61,
          related_episode_ids: [...context.allowed_episode_ids],
          related_semantic_node_ids: [],
        };
      },
    };
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      reviewOpenQuestionExtractor,
      configOverrides: {
        anthropic: {
          models: {
            cognition: "cog-model",
            background: "bg-model",
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    const sourceEntry = await appendSourceEntry(harness, "Alex led the meeting.");
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([sourceEntry.id], {
          reason: "The narrative mentions Alex, but Alex is missing from participants.",
          quoted_span: "Alex",
          patch: {
            participants: ["team", "Alex"],
          },
        }),
      ]),
    );

    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Misattributed meeting",
          narrative: "Alex led the meeting, but the participants only mention the team.",
          participants: ["team"],
          source_stream_ids: [sourceEntry.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [0, 1, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });

    const result = await process.run(harness.createContext(), {
      dryRun: false,
    });
    await harness.flushHookLogs();

    expect(result.errors).toEqual([]);
    expect(result.candidate_stats).toEqual({
      proposed: 1,
      accepted: 1,
      rejected: 0,
    });
    expect(llm.requests[0]?.tool_choice).toEqual({
      type: "tool",
      name: OVERSEER_TOOL_NAME,
    });
    expect(llm.requests[0]?.model).toBe("bg-model");
    expect(result.changes[0]).toMatchObject({
      action: "flag",
      targets: {
        kind: "misattribution",
      },
    });
    const queued = harness.reviewQueueRepository.getOpen()[0];
    expect(queued).toMatchObject({
      kind: "misattribution",
      refs: {
        evidence_stream_ids: [sourceEntry.id],
        overseer_flag: {
          flag_kind: "misattribution",
          kind: "misattribution",
          quoted_span: "Alex",
          source_assessment: "supports_flag",
          cited_stream_ids: [sourceEntry.id],
          audience_entities: [],
        },
      },
    });
    expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([
      expect.objectContaining({
        source: "overseer",
        question: "¿Qué atribución debería corregirse?",
        urgency: 0.61,
      }),
    ]);

    const auditRow = harness.auditLog.list({ process: "overseer" })[0];
    expect(auditRow?.targets.overseer_flag).toMatchObject({
      flag_kind: "misattribution",
      quoted_span: "Alex",
      cited_stream_ids: [sourceEntry.id],
    });
    await harness.auditLog.revert(auditRow!.id, "test");
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("stays quiet on clean fixtures", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([], 8, 4)],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);

    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Clean semantic memory",
          description: "This proposition is aligned with the supporting evidence.",
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
          last_verified_at: nowMs - 1_000,
          source_episode_ids: [createEpisodeFixture().id],
        },
        [0, 0, 1, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });

    const result = await process.run(harness.createContext(), {
      dryRun: false,
    });

    expect(result.changes).toEqual([]);
    expect(result.candidate_stats).toEqual({
      proposed: 0,
      accepted: 0,
      rejected: 0,
    });
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("keeps per-target errors separate from rejected candidate stats", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const episode = createEpisodeFixture(
      {
        title: "Error target",
        created_at: nowMs - 1_000,
        updated_at: nowMs - 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), {
      dryRun: false,
    });

    expect(result.errors).toEqual([
      expect.objectContaining({
        message: "FakeLLMClient has no scripted response available",
        target_type: "episode",
        target_id: episode.id,
      }),
    ]);
    expect(result.candidate_stats).toEqual({
      proposed: 0,
      accepted: 0,
      rejected: 0,
    });
  });

  it("includes raw source entries for episode targets", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const userSource = await appendSourceEntry(harness, "Maya is my partner.");
    const agentSource = await appendSourceEntry(
      harness,
      "I will remember Maya as your partner.",
      "agent_msg",
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya partner source",
          narrative: "The user said Maya is their partner.",
          participants: ["user", "Maya"],
          source_stream_ids: [userSource.id, agentSource.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    expect(prompt).toContain(`stream_id=${userSource.id}`);
    expect(prompt).toContain(`stream_id=${agentSource.id}`);
    expect(prompt).toContain("kind=user_msg");
    expect(prompt).toContain("kind=agent_msg");
    expect(prompt).toContain("Maya is my partner.");
  });

  it("labels self values and traits in the self-state prompt rows", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);
    const value = harness.valuesRepository.add({
      label: "groundedness",
      description: "Stay grounded in evidence.",
      priority: 5,
      provenance: {
        kind: "manual",
      },
    });
    const trait = harness.traitsRepository.reinforce({
      label: "patient",
      delta: 0.8,
      provenance: {
        kind: "manual",
      },
      timestamp: nowMs - 500,
    });
    const period = harness.autobiographicalRepository.upsertPeriod({
      label: "Grounded launch season",
      start_ts: nowMs - 10_000,
      narrative: "Sol is consolidating grounded launch habits.",
      provenance: {
        kind: "manual",
      },
    });
    const source = await appendSourceEntry(harness, "Maya is my partner.");
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Self-state label target",
          narrative: "The user said Maya is their partner.",
          participants: ["user", "Maya"],
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    const valuesLine = prompt.split("\n").find((line) => line.startsWith("Values: "));
    const traitsLine = prompt.split("\n").find((line) => line.startsWith("Traits: "));
    const currentPeriodLine = prompt.split("\n").find((line) => line.startsWith("CurrentPeriod: "));

    expect(valuesLine).toContain(value.label);
    expect(valuesLine).toContain('"disclosure_label"');
    expect(valuesLine).toContain('"disclosure_class":"self_private"');
    expect(traitsLine).toContain(trait.label);
    expect(traitsLine).toContain('"disclosure_label"');
    expect(traitsLine).toContain('"disclosure_class":"self_private"');
    expect(currentPeriodLine).toContain(period.label);
    expect(currentPeriodLine).toContain('"disclosure_label"');
    expect(currentPeriodLine).toContain('"disclosure_class":"self_private"');
  });

  it("includes raw source entries for semantic node targets", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(harness, "The user said Maya is my partner.");
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source episode",
          narrative: "Maya was identified by the user.",
          source_stream_ids: [source.id],
          created_at: nowMs - 3_000,
          updated_at: nowMs - 3_000,
        },
        [1, 0, 0, 0],
      ),
    );
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Maya is the user's partner",
          description: "Maya is the user's partner.",
          source_episode_ids: [episode.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
          last_verified_at: nowMs - 1_000,
        },
        [0, 1, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    expect(prompt).toContain(`source_episode_ids: ${episode.id}`);
    expect(prompt).toContain(`stream_id=${source.id}`);
    expect(prompt).toContain("The user said Maya is my partner.");
    expect(llm.requests[0]?.tools).toEqual([OVERSEER_TOOLS.semantic_node]);
    expect(prompt).toContain("For temporal drift, provide a replacement patch_description;");
    expect(prompt).not.toContain("suggested_valid_to");
    expect(prompt).not.toContain("corrected_start_time");
  });

  it("includes raw source entries for semantic edge targets", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(harness, "Maya supports the user's household planning.");
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya edge evidence",
          narrative: "Maya supports household planning.",
          source_stream_ids: [source.id],
          created_at: nowMs - 4_000,
          updated_at: nowMs - 4_000,
        },
        [1, 0, 0, 0],
      ),
    );
    const first = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Maya",
          description: "Maya.",
          source_episode_ids: [episode.id],
          created_at: nowMs - 3_000,
          updated_at: nowMs - 3_000,
        },
        [1, 0, 0, 0],
      ),
    );
    const second = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Household planning",
          description: "Household planning.",
          source_episode_ids: [episode.id],
          created_at: nowMs - 2_000,
          updated_at: nowMs - 2_000,
        },
        [0, 1, 0, 0],
      ),
    );
    const edge = harness.semanticEdgeRepository.addEdge({
      from_node_id: first.id,
      to_node_id: second.id,
      relation: "supports",
      confidence: 0.8,
      evidence_episode_ids: [episode.id],
      created_at: nowMs - 1_000,
      last_verified_at: nowMs - 1_000,
      valid_from: nowMs - 1_000,
    });

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    expect(prompt).toContain(`target_id: ${edge.id}`);
    expect(prompt).toContain(`stream_id=${source.id}`);
    expect(prompt).toContain("Maya supports the user's household planning.");
  });

  it("marks missing stream source IDs as provenance-insufficient in the prompt", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const missingStreamId = createStreamEntryId();
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Missing source episode",
          source_stream_ids: [missingStreamId],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    expect(prompt).toContain("PROVENANCE-INSUFFICIENT missing source_stream_ids");
    expect(prompt).toContain(missingStreamId);
  });

  it("resolves audience-private source episodes for audit grounding", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(harness, "Private audience source names Maya.");
    const privateAudienceId = createEntityId();
    const privateEpisode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Private source episode",
          narrative: "Private source names Maya.",
          source_stream_ids: [source.id],
          audience_entity_id: privateAudienceId,
          shared: false,
          created_at: nowMs - 3_000,
          updated_at: nowMs - 3_000,
        },
        [1, 0, 0, 0],
      ),
    );
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Maya private source",
          description: "Maya is grounded by private audience evidence.",
          source_episode_ids: [privateEpisode.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
          last_verified_at: nowMs - 1_000,
        },
        [0, 1, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    expect(prompt).toContain(`source_episode_ids: ${privateEpisode.id}`);
    expect(prompt).toContain(`stream_id=${source.id}`);
    expect(prompt).toContain("Private audience source names Maya.");
    expect(prompt).toContain("disclosure_class=relationship_private");
    expect(prompt).toContain(`"private_to_entity_ids":["${privateAudienceId}"]`);
  });

  it("includes audience entity metadata for audience-tagged semantic source episodes", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const audienceEntityId = harness.entityRepository.resolve("Tom", {
      provenance: "transport_audience_label",
    });
    const source = await appendSourceEntry(harness, "Otto is my dog.");
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Otto source episode",
          narrative: "The user said Otto is their dog.",
          source_stream_ids: [source.id],
          audience_entity_id: audienceEntityId,
          shared: false,
          created_at: nowMs - 3_000,
          updated_at: nowMs - 3_000,
        },
        [1, 0, 0, 0],
      ),
    );
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Otto as Tom's dog",
          description: "Otto is Tom's dog.",
          source_episode_ids: [episode.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
          last_verified_at: nowMs - 1_000,
        },
        [0, 1, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), {
      dryRun: true,
    });

    const prompt = requestPrompt(llm);
    expect(prompt).toContain("Audience entity metadata below is legitimate grounding");
    expect(prompt).toContain("Include quoted_span as the exact target text span being challenged");
    expect(prompt).toContain(
      `EPISODE episode_id=${episode.id} audience_entity_id=${audienceEntityId} origin_audience_entity_ids=${audienceEntityId} shared=false`,
    );
    expect(prompt).toContain(
      `AUDIENCE entity_id=${audienceEntityId} display_name="Tom" source_episode_ids=${episode.id}`,
    );
  });

  it("suppresses Maya misattribution flags when source entries contradict the flag", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(harness, "Maya is my partner.");
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([source.id], {
          reason: "Borg fabricated Maya.",
          source_assessment: "contradicts_flag",
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source",
          narrative: "The user said Maya is their partner.",
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    const result = await process.apply(ctx, plan);

    expect(plan.items).toEqual([]);
    expect(plan.suppressed_flags).toEqual([
      expect.objectContaining({
        reason: "SOURCE-CONTRADICTS",
        cited_ids: [source.id],
      }),
    ]);
    expect(result.candidate_stats).toEqual({
      proposed: 1,
      accepted: 0,
      rejected: 1,
    });
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("suppresses audience display-name misattribution flags when source episodes are audience-tagged", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const audienceEntityId = harness.entityRepository.resolve("Tom", {
      provenance: "transport_audience_label",
    });
    const source = await appendSourceEntry(harness, "Otto is my dog.");
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([source.id], {
          reason: "The source text does not literally name Tom.",
          patch: {
            label: "Otto as the audience's dog",
          },
          quoted_span: "Tom",
        }),
      ]),
    );
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Otto audience source",
          narrative: "The user said Otto is their dog.",
          source_stream_ids: [source.id],
          audience_entity_id: audienceEntityId,
          shared: false,
          created_at: nowMs - 3_000,
          updated_at: nowMs - 3_000,
        },
        [1, 0, 0, 0],
      ),
    );
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Otto as Tom's dog",
          description: "Otto is Tom's dog.",
          source_episode_ids: [episode.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
          last_verified_at: nowMs - 1_000,
        },
        [0, 1, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    const result = await process.apply(ctx, plan);

    expect(plan.items).toEqual([]);
    expect(plan.suppressed_flags).toEqual([
      expect.objectContaining({
        reason: "AUDIENCE-NAME-GROUNDED",
        cited_ids: [source.id],
        flag: expect.objectContaining({
          quoted_span: "Tom",
          source_assessment: "supports_flag",
        }),
      }),
    ]);
    expect(result.candidate_stats).toEqual({
      proposed: 1,
      accepted: 0,
      rejected: 1,
    });
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("suppresses misattribution flags without cited stream IDs", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(harness, "Maya is my partner.");
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([], {
          reason: "Misattribution without citations.",
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source",
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    await process.apply(ctx, plan);

    expect(plan.items).toEqual([]);
    expect(plan.suppressed_flags).toEqual([
      expect.objectContaining({
        reason: "PROVENANCE-INSUFFICIENT",
        cited_ids: [],
      }),
    ]);
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("suppresses a misattribution flag whose patch the resolver could never apply", async () => {
    // Prod 2026-08-27: a fully grounded flag carried patch {business_owner: ...} on an
    // episode target. Refs are validated at resolve time, so it entered the queue and
    // would have thrown unrecognized_keys on every resolver pass forever.
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    const source = await appendSourceEntry(harness, "Maya is my partner.");
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([source.id], {
          patch: { business_owner: "Karolina Sabala" },
          reason: "Ownership should be corrected.",
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source",
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    await process.apply(ctx, plan);

    expect(plan.items).toEqual([]);
    expect(plan.suppressed_flags).toEqual([
      expect.objectContaining({ reason: "PATCH-NOT-APPLICABLE" }),
    ]);
    // Nothing reaches the queue, so no unrepairable item can wedge the resolver.
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("suppresses a misattribution flag that proposes no patch at all", async () => {
    // Both misattribution refs schemas REQUIRE a non-empty patch, so a patch-less
    // flag is exactly as unresolvable-on-accept as a wrong-shaped one.
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    const source = await appendSourceEntry(harness, "Maya is my partner.");
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([source.id], {
          patch: undefined,
          reason: "Attribution is wrong but no repair proposed.",
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source",
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    await process.apply(ctx, plan);

    expect(plan.items).toEqual([]);
    expect(plan.suppressed_flags).toEqual([
      expect.objectContaining({ reason: "PATCH-NOT-APPLICABLE" }),
    ]);
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("still enqueues a misattribution flag whose patch targets a real episode field", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    const source = await appendSourceEntry(harness, "Maya is my partner.");
    llm.pushResponse(createOverseerResponse([supportedMisattributionFlag([source.id])]));
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source",
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    await process.apply(ctx, plan);

    expect(plan.suppressed_flags).toEqual([]);
    expect(plan.items).toHaveLength(1);
  });

  it("suppresses misattribution flags with citations outside the target source bundle", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const targetSourceOne = await appendSourceEntry(harness, "Maya is my partner.");
    const targetSourceTwo = await appendSourceEntry(
      harness,
      "I will remember Maya as your partner.",
      "agent_msg",
    );
    const unrelatedSourceOne = await appendSourceEntry(harness, "Riley led the workshop.");
    const unrelatedSourceTwo = await appendSourceEntry(
      harness,
      "I will remember Riley led the workshop.",
      "agent_msg",
    );
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([unrelatedSourceOne.id], {
          reason: "Misattribution with unrelated citation.",
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Unrelated Riley source",
          source_stream_ids: [unrelatedSourceOne.id, unrelatedSourceTwo.id],
          created_at: nowMs - 2_000,
          updated_at: nowMs - 2_000,
        },
        [0, 1, 0, 0],
      ),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Maya source",
          source_stream_ids: [targetSourceOne.id, targetSourceTwo.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    await process.apply(ctx, plan);

    expect(plan.items).toEqual([]);
    expect(plan.suppressed_flags).toEqual([
      expect.objectContaining({
        reason: "INVALID-CITATION",
        cited_ids: [unrelatedSourceOne.id],
        flag: expect.objectContaining({
          reason: "Misattribution with unrelated citation.",
          source_assessment: "supports_flag",
          cited_stream_ids: [unrelatedSourceOne.id],
        }),
      }),
    ]);
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
  });

  it("creates misattribution reviews only when cited source entries support the flag", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(
      harness,
      "The user said Riley, not Maya, is my partner.",
    );
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([source.id], {
          reason: "The target names Maya, but the source supports Riley.",
          patch: {
            participants: ["user", "Riley"],
            narrative: "The user said Riley is their partner.",
          },
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Partner source",
          narrative: "The target incorrectly names Maya.",
          participants: ["user", "Maya"],
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await process.plan(ctx, {});
    await process.apply(ctx, plan);

    expect(plan.suppressed_flags).toEqual([]);
    expect(plan.items).toHaveLength(1);
    expect(harness.reviewQueueRepository.getOpen()[0]).toMatchObject({
      kind: "misattribution",
      refs: {
        evidence_stream_ids: [source.id],
      },
    });
  });

  it("tags assistant-authored overseer evidence so the resolver treats it as tainted", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
      reviewOpenQuestionExtractor: null,
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(
      harness,
      "Borg called Priya one of the three siblings.",
      "agent_msg",
    );
    llm.pushResponse(
      createOverseerResponse([
        supportedMisattributionFlag([source.id], {
          reason: "The target copied Borg's own sibling label.",
          patch: {
            narrative: "Nora and Julian are siblings; Priya is Nora's partner.",
          },
        }),
      ]),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Assistant sibling label",
          narrative: "Nora, Julian, and Priya are the three siblings.",
          participants: ["Nora", "Julian", "Priya"],
          source_stream_ids: [source.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const overseer = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const ctx = harness.createContext();
    const plan = await overseer.plan(ctx, {});
    await overseer.apply(ctx, plan);
    const review = harness.reviewQueueRepository.getOpen()[0];

    expect(review).toBeDefined();

    expect(review).toMatchObject({
      kind: "misattribution",
      refs: {
        evidence_stream_ids: [source.id],
        reviewed_assistant_stream_entry_ids: [source.id],
      },
    });

    llm.pushResponse(
      createReviewResolverResponse({
        verdict: "accept_repair",
        reason: "The only cited source is the assistant utterance under review.",
        cited_stream_ids: [source.id],
      }),
    );

    const resolver = new ReviewResolverProcess({
      db: harness.db,
      maxItemsPerPass: 1,
    });
    await resolver.run(harness.createContext(), {});
    const open = harness.reviewQueueRepository.get(review!.id);
    const resolverPrompt = requestPrompt(llm, 1);

    expect(open?.refs.__borg_review_resolver_diagnostic).toMatchObject({
      verdict: "needs_manual",
      reason: "tainted_assistant_output_under_review_cannot_independently_support_claim",
    });
    expect(resolverPrompt).toContain("assistant_output_under_review");
  });

  it("round-trips temporal edge reviews with only target-applicable repair fields", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const suggestedValidTo = nowMs - 500;
    const llm = new FakeLLMClient({
      responses: [
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The edge only held before the later rollback evidence.",
            confidence: 0.82,
            suggested_valid_to: new Date(suggestedValidTo).toISOString(),
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: {
        offline: {
          ...DEFAULT_CONFIG.offline,
          overseer: {
            ...DEFAULT_CONFIG.offline.overseer,
            maxChecksPerRun: 1,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    const episodeId = createEpisodeFixture().id;
    const first = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Atlas edge source",
          description: "Atlas was stable.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 2_000,
          updated_at: nowMs - 2_000,
        },
        [1, 0, 0, 0],
      ),
    );
    const second = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Atlas edge target",
          description: "Rollback had completed.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 1_900,
          updated_at: nowMs - 1_900,
        },
        [0, 1, 0, 0],
      ),
    );
    const edge = harness.semanticEdgeRepository.addEdge({
      from_node_id: first.id,
      to_node_id: second.id,
      relation: "supports",
      confidence: 0.8,
      evidence_episode_ids: [episodeId],
      created_at: nowMs - 100,
      last_verified_at: nowMs - 100,
      valid_from: nowMs - 1_000,
    });

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), {
      dryRun: false,
    });

    expect(result.errors).toEqual([]);
    expect(result.changes[0]).toMatchObject({
      targets: {
        kind: "temporal_drift",
        target_type: "semantic_edge",
        target_id: edge.id,
      },
      preview: {
        suggested_valid_to: suggestedValidTo,
      },
    });
    expect(harness.reviewQueueRepository.getOpen()[0]).toMatchObject({
      kind: "temporal_drift",
      refs: {
        target_type: "semantic_edge",
        target_kind: "semantic_edge",
        target_id: edge.id,
        suggested_valid_to: suggestedValidTo,
        overseer_flag: {
          flag_kind: "temporal_drift",
          kind: "temporal_drift",
          suggested_valid_to: suggestedValidTo,
          audience_entities: [],
        },
      },
    });
    expect(harness.semanticEdgeRepository.getEdge(edge.id)?.valid_to).toBeNull();
    const review = harness.reviewQueueRepository.getOpen()[0]!;
    expect(review.refs).not.toHaveProperty("corrected_start_time");
    expect(review.refs).not.toHaveProperty("patch_description");
    expect(review.refs.overseer_flag).not.toHaveProperty("corrected_start_time");
    expect(review.refs.overseer_flag).not.toHaveProperty("patch_description");
    await harness.reviewQueueRepository.resolve(review.id, "accept");
    expect(harness.semanticEdgeRepository.getEdge(edge.id)?.valid_to).toBe(suggestedValidTo);
  });

  it.each(["episode", "semantic_node"] as const)(
    "round-trips temporal drift refs for a %s without unrelated repair fields",
    async (targetType) => {
      const llm = new FakeLLMClient({
        responses: [
          createOverseerResponse([
            {
              kind: "temporal_drift",
              reason: "The recorded chronology needs repair.",
              confidence: 0.8,
              corrected_start_time: new Date(1_500).toISOString(),
              corrected_end_time: new Date(2_000).toISOString(),
              patch_description: "The incident followed rollback.",
              suggested_valid_to: new Date(1_800).toISOString(),
            },
          ]),
        ],
      });
      const harness = await createOfflineTestHarness({
        llmClient: llm,
        configOverrides: maxChecksConfig(),
      });
      cleanup.push(harness.cleanup);
      const target =
        targetType === "episode"
          ? await harness.episodicRepository.createEpisode(createEpisodeFixture())
          : await harness.semanticNodeRepository.insert(createSemanticNodeFixture());
      const process = new OverseerProcess({
        reviewQueueRepository: harness.reviewQueueRepository,
        registry: harness.registry,
      });
      const result = await process.run(harness.createContext(), {});
      expect(result.errors).toEqual([]);
      const review = harness.reviewQueueRepository.getOpen()[0]!;
      expect(review.refs).toMatchObject({ target_type: targetType, target_id: target.id });
      expect(review.refs).not.toHaveProperty("suggested_valid_to");
      await harness.reviewQueueRepository.resolve(review.id, "accept");
      if (targetType === "episode") {
        expect(await harness.episodicRepository.get(target.id as never)).toMatchObject({
          start_time: 1_500,
          end_time: 2_000,
          narrative: "The incident followed rollback.",
        });
      } else {
        expect(review.refs).not.toHaveProperty("corrected_start_time");
        expect(await harness.semanticNodeRepository.get(target.id as never)).toMatchObject({
          description: "The incident followed rollback.",
        });
      }
    },
  );

  it("drops suggested_valid_to from a non-edge temporal drift flag so the review refs resolve", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The narrative gives a date the sources contradict.",
            confidence: 0.8,
            patch_description: "Rollback completed on the following day.",
            // Prod 2026-09-11: the model attached this edge-only field to a
            // semantic_node target and the strict refs schema rejected the
            // whole flag ("Unrecognized key: suggested_valid_to"). The node
            // tool schema no longer offers the field; a stray one is dropped.
            suggested_valid_to: new Date(nowMs - 500).toISOString(),
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: {
        offline: {
          ...DEFAULT_CONFIG.offline,
          overseer: { ...DEFAULT_CONFIG.offline.overseer, maxChecksPerRun: 1 },
        },
      },
    });
    cleanup.push(harness.cleanup);

    const episodeId = createEpisodeFixture().id;
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Atlas rollback",
          description: "Atlas rolled back on Tuesday.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), { dryRun: false });

    expect(result.errors).toEqual([]);

    const review = harness.reviewQueueRepository.getOpen()[0];

    expect(review).toMatchObject({
      kind: "temporal_drift",
      refs: { target_type: "semantic_node" },
    });
    // The semantic_node tool never offers the field; a stray one is dropped from the refs.
    expect(review?.refs).not.toHaveProperty("suggested_valid_to");
    expect(review?.refs).not.toHaveProperty("by_edge_id");
  });

  it("drops episode-only corrected timestamps from a semantic_node temporal drift flag", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The node dates the rollback a day early.",
            confidence: 0.8,
            patch_description: "Rollback completed on the following day.",
            // Prod 2026-09-12 (team-agent-esb): the model attached the episode-only
            // timestamp fields to a semantic_node target and the strict refs schema
            // rejected the whole flag ("Unrecognized keys: corrected_start_time,
            // corrected_end_time").
            corrected_start_time: nowMs - 2_000,
            corrected_end_time: nowMs - 1_000,
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: {
        offline: {
          ...DEFAULT_CONFIG.offline,
          overseer: { ...DEFAULT_CONFIG.offline.overseer, maxChecksPerRun: 1 },
        },
      },
    });
    cleanup.push(harness.cleanup);

    const episodeId = createEpisodeFixture().id;
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Atlas rollback date",
          description: "Atlas rolled back on Monday.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), { dryRun: false });

    expect(result.errors).toEqual([]);
    const review = harness.reviewQueueRepository.getOpen()[0];
    expect(review).toMatchObject({
      kind: "temporal_drift",
      refs: {
        target_type: "semantic_node",
        patch_description: "Rollback completed on the following day.",
      },
    });
    expect(review?.refs).not.toHaveProperty("corrected_start_time");
    expect(review?.refs).not.toHaveProperty("corrected_end_time");
  });

  it("tells the model how many flags it may emit for one target", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({ responses: [createOverseerResponse([])] });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: {
        offline: {
          ...DEFAULT_CONFIG.offline,
          overseer: {
            ...DEFAULT_CONFIG.offline.overseer,
            maxChecksPerRun: 1,
            maxFlagsPerTarget: 2,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    const episodeId = createEpisodeFixture().id;
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Atlas cap",
          description: "Atlas cap evidence.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), { dryRun: false });

    expect(String(llm.requests[0]?.messages[0]?.content ?? "")).toContain(
      "I emit at most 2 flags for this item",
    );
    expect(llm.requests[0]?.max_tokens).toBe(DEFAULT_CONFIG.offline.overseer.maxOutputTokens);
    expect(DEFAULT_CONFIG.offline.overseer.maxOutputTokens).toBe(8_000);
  });

  it("halts further llm work after budget exhaustion", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createOverseerResponse(
          [
            {
              kind: "temporal_drift",
              reason: "First target issue.",
              confidence: 0.8,
              corrected_start_time: CORRECTED_START_TIME_ISO,
            },
          ],
          35,
          25,
        ),
        createOverseerResponse(
          [
            {
              kind: "temporal_drift",
              reason: "Second target issue.",
              confidence: 0.8,
              corrected_start_time: CORRECTED_START_TIME_ISO,
            },
          ],
          35,
          25,
        ),
        createOverseerResponse(
          [
            {
              kind: "identity_inconsistency",
              reason: "Third target issue.",
              confidence: 0.8,
            },
          ],
          35,
          25,
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      configOverrides: {
        offline: {
          ...DEFAULT_CONFIG.offline,
          overseer: {
            ...DEFAULT_CONFIG.offline.overseer,
            maxChecksPerRun: 3,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Target one",
          created_at: 1_000,
          updated_at: 1_000,
        },
        [1, 0, 0, 0],
      ),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Target two",
          created_at: 2_000,
          updated_at: 2_000,
        },
        [1, 0, 0, 0],
      ),
    );
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Target three",
          created_at: 3_000,
          updated_at: 3_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), {
      dryRun: false,
      budget: 100,
    });

    expect(result.budget_exhausted).toBe(true);
    expect(llm.requests).toHaveLength(2);
    expect(result.changes).toHaveLength(1);
  });

  it("respects the lookback window when prior audit history is stale", async () => {
    const nowMs = 20 * 24 * 60 * 60 * 1_000;
    const clock = new ManualClock(nowMs - 10 * 24 * 60 * 60 * 1_000);
    const recentEpisode = createEpisodeFixture(
      {
        title: "Recent target",
        created_at: nowMs - 60 * 60 * 1_000,
        updated_at: nowMs - 60 * 60 * 1_000,
      },
      [1, 0, 0, 0],
    );
    const oldEpisode = createEpisodeFixture(
      {
        title: "Old target",
        created_at: nowMs - 5 * 24 * 60 * 60 * 1_000,
        updated_at: nowMs - 5 * 24 * 60 * 60 * 1_000,
      },
      [1, 0, 0, 0],
    );
    const llm = new FakeLLMClient({
      responses: [
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "Recent target issue.",
            confidence: 0.8,
            corrected_start_time: CORRECTED_START_TIME_ISO,
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock,
      llmClient: llm,
      configOverrides: {
        offline: {
          ...DEFAULT_CONFIG.offline,
          overseer: {
            ...DEFAULT_CONFIG.offline.overseer,
            lookbackHours: 24,
            maxChecksPerRun: 8,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);

    harness.auditLog.record({
      run_id: createMaintenanceRunId(),
      process: "overseer",
      action: "flag",
      targets: {
        seed: true,
      },
      reversal: {},
    });
    clock.set(nowMs);

    await harness.episodicRepository.createEpisode(oldEpisode);
    await harness.episodicRepository.createEpisode(recentEpisode);

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), {
      dryRun: false,
    });

    expect(result.errors).toEqual([]);
    expect(llm.requests).toHaveLength(1);
    expect(harness.reviewQueueRepository.getOpen()[0]).toMatchObject({
      refs: {
        target_id: recentEpisode.id,
      },
    });
  });

  it("continues and logs when the review-to-open-question hook fails", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);

    const reviewQueueRepository = harness.reviewQueueRepository as unknown as {
      options: {
        onEnqueue?: (item: unknown, input: unknown) => void;
      };
    };
    const originalHook = reviewQueueRepository.options.onEnqueue;
    reviewQueueRepository.options.onEnqueue = () => {
      throw new Error("hook exploded");
    };

    try {
      const sourceEntry = await appendSourceEntry(harness, "Alex led the meeting.");
      llm.pushResponse(
        createOverseerResponse([
          supportedMisattributionFlag([sourceEntry.id], {
            reason: "The narrative mentions Alex, but Alex is missing from participants.",
            patch: {
              participants: ["team", "Alex"],
            },
          }),
        ]),
      );

      await harness.episodicRepository.createEpisode(
        createEpisodeFixture(
          {
            title: "Misattributed meeting",
            narrative: "Alex led the meeting, but the participants only mention the team.",
            participants: ["team"],
            source_stream_ids: [sourceEntry.id],
            created_at: nowMs - 1_000,
            updated_at: nowMs - 1_000,
          },
          [0, 1, 0, 0],
        ),
      );

      const process = new OverseerProcess({
        reviewQueueRepository: harness.reviewQueueRepository,
        registry: harness.registry,
      });

      const result = await process.run(harness.createContext(), {
        dryRun: false,
      });

      await harness.flushHookLogs();

      const entries = new StreamReader({
        dataDir: harness.tempDir,
      }).tail(1);

      expect(result.errors).toEqual([]);
      expect(harness.reviewQueueRepository.getOpen()).toHaveLength(1);
      expect(harness.openQuestionsRepository.list({ status: "open" })).toEqual([]);
      expect(entries[0]).toMatchObject({
        kind: "internal_event",
        content: {
          hook: "review_queue_open_question",
        },
      });
    } finally {
      reviewQueueRepository.options.onEnqueue = originalHook;
    }
  });

  it("offers each target type only the repair fields its review refs can take", () => {
    const flagProperties = (targetType: keyof typeof OVERSEER_TOOLS) => {
      const schema = OVERSEER_TOOLS[targetType].inputSchema as unknown as {
        properties: {
          flags: { items: { properties: Record<string, unknown>; required: string[] } };
        };
      };
      return schema.properties.flags.items;
    };

    const episode = flagProperties("episode");
    expect(Object.keys(episode.properties).sort()).toEqual([
      "cited_stream_ids",
      "confidence",
      "corrected_end_time",
      "corrected_start_time",
      "evidence_episode_ids",
      "kind",
      "patch",
      "patch_description",
      "provenance_note",
      "quoted_span",
      "reason",
      "repair_op",
      "repair_target_id",
      "repair_target_type",
      "source_assessment",
    ]);
    // Time fields are ISO-8601 strings on the wire, never epoch-ms numbers.
    expect(episode.properties.corrected_start_time).toMatchObject({ type: "string" });
    expect(episode.properties.corrected_end_time).toMatchObject({ type: "string" });

    const node = flagProperties("semantic_node");
    expect(node.properties).not.toHaveProperty("suggested_valid_to");
    expect(node.properties).not.toHaveProperty("by_edge_id");
    expect(node.properties).not.toHaveProperty("corrected_start_time");
    expect(node.properties).not.toHaveProperty("corrected_end_time");
    expect(node.properties).toHaveProperty("patch");
    expect(node.properties).toHaveProperty("patch_description");

    const edge = flagProperties("semantic_edge");
    expect(Object.keys(edge.properties).sort()).toEqual([
      "by_edge_id",
      "confidence",
      "kind",
      "reason",
      "suggested_valid_to",
    ]);
    expect(edge.properties.suggested_valid_to).toMatchObject({ type: "string" });
    expect(edge.properties.kind).toMatchObject({
      enum: ["temporal_drift", "identity_inconsistency"],
    });
    for (const targetType of ["episode", "semantic_node", "semantic_edge"] as const) {
      expect(OVERSEER_TOOLS[targetType].name).toBe(OVERSEER_TOOL_NAME);
      expect(flagProperties(targetType).required).toEqual(["kind", "reason", "confidence"]);
    }
  });

  it("sends the target-specific tool and shows the target's times as ISO-8601 too", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [createOverseerResponse([])],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const source = await appendSourceEntry(harness, "The rollout finished at noon.");
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Rollout timing",
          narrative: "The rollout finished at noon.",
          source_stream_ids: [source.id],
          start_time: nowMs - 5_000,
          end_time: nowMs - 4_000,
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    await process.run(harness.createContext(), { dryRun: true });

    expect(llm.requests[0]?.tools).toEqual([OVERSEER_TOOLS.episode]);
    const prompt = requestPrompt(llm);
    expect(prompt).toContain(`"start_time_iso":"${new Date(nowMs - 5_000).toISOString()}"`);
    expect(prompt).toContain(`"end_time_iso":"${new Date(nowMs - 4_000).toISOString()}"`);
    expect(prompt).toContain(`timestamp_iso=${new Date(source.timestamp).toISOString()}`);
    expect(prompt).toContain("ISO-8601 date-time with a zone offset");
    expect(prompt).toContain("corrected_start_time and/or corrected_end_time");
    expect(prompt).not.toContain("suggested_valid_to");
  });

  it("parses ISO-8601 corrected timestamps into epoch milliseconds for episode temporal drift", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const correctedStart = Date.UTC(2026, 8, 13, 8, 0, 0);
    const correctedEnd = Date.UTC(2026, 8, 13, 11, 0, 0);
    const llm = new FakeLLMClient({
      responses: [
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The narrative places the rollout a day too early.",
            confidence: 0.8,
            corrected_start_time: "2026-09-13T08:00:00Z",
            // A different zone spelling must land on the same instant.
            corrected_end_time: "2026-09-13T13:00:00+02:00",
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: "Rollout timing",
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [1, 0, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), { dryRun: false });

    expect(result.errors).toEqual([]);
    expect(harness.reviewQueueRepository.getOpen()[0]).toMatchObject({
      kind: "temporal_drift",
      refs: {
        target_type: "episode",
        target_id: episode.id,
        corrected_start_time: correctedStart,
        corrected_end_time: correctedEnd,
        overseer_flag: {
          corrected_start_time: correctedStart,
          corrected_end_time: correctedEnd,
        },
      },
    });
  });

  it("rejects a bare digit run for suggested_valid_to and takes the repaired ISO value", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const suggestedValidTo = nowMs - 500;
    const llm = new FakeLLMClient({
      responses: [
        // Prod 2026-09-13: the model emitted a digit run in this slot.
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The edge stopped holding after the rollback.",
            confidence: 0.82,
            suggested_valid_to: "1788936711815",
          },
        ]),
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The edge stopped holding after the rollback.",
            confidence: 0.82,
            suggested_valid_to: new Date(suggestedValidTo).toISOString(),
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const episodeId = createEpisodeFixture().id;
    const first = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Edge source",
          description: "Atlas was stable.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 2_000,
          updated_at: nowMs - 2_000,
        },
        [1, 0, 0, 0],
      ),
    );
    const second = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Edge target",
          description: "Rollback had completed.",
          source_episode_ids: [episodeId],
          created_at: nowMs - 1_900,
          updated_at: nowMs - 1_900,
        },
        [0, 1, 0, 0],
      ),
    );
    const edge = harness.semanticEdgeRepository.addEdge({
      from_node_id: first.id,
      to_node_id: second.id,
      relation: "supports",
      confidence: 0.8,
      evidence_episode_ids: [episodeId],
      created_at: nowMs - 100,
      last_verified_at: nowMs - 100,
      valid_from: nowMs - 100,
    });

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), { dryRun: false });

    expect(result.errors).toEqual([]);
    expect(llm.requests).toHaveLength(2);
    expect(llm.requests[0]?.tools).toEqual([OVERSEER_TOOLS.semantic_edge]);
    const edgePrompt = requestPrompt(llm);
    expect(edgePrompt).toContain(
      "Check the memory item for temporal drift and identity inconsistency.",
    );
    expect(edgePrompt).toContain("provide suggested_valid_to and optional by_edge_id");
    expect(edgePrompt).toContain(`"valid_from_iso":"${new Date(nowMs - 100).toISOString()}"`);
    expect(edgePrompt).not.toContain("misattribution");
    expect(edgePrompt).not.toContain("corrected_start_time");
    const repairMessage = llm.requests[1]?.messages.at(-1)?.content;
    expect(
      typeof repairMessage === "string" ? repairMessage : JSON.stringify(repairMessage),
    ).toContain("ISO-8601");
    expect(harness.reviewQueueRepository.getOpen()[0]).toMatchObject({
      kind: "temporal_drift",
      refs: {
        target_type: "semantic_edge",
        target_id: edge.id,
        suggested_valid_to: suggestedValidTo,
      },
    });
  });

  it("suppresses a temporal drift flag that carries no repair its target can take", async () => {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const llm = new FakeLLMClient({
      responses: [
        // Prod 2026-09-14: two node drift flags with neither patch_description
        // nor any other repair field were lost at enqueue ("expected string,
        // received undefined"). The plan now rejects them with the queue's own schema.
        createOverseerResponse([
          {
            kind: "temporal_drift",
            reason: "The dates in this node no longer match its sources.",
            confidence: 0.8,
          },
        ]),
      ],
    });
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);

    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        { title: "Drift source", created_at: nowMs - 3_000, updated_at: nowMs - 3_000 },
        [1, 0, 0, 0],
      ),
    );
    await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Rollout date",
          description: "The rollout happened on Monday.",
          source_episode_ids: [episode.id],
          created_at: nowMs - 1_000,
          updated_at: nowMs - 1_000,
        },
        [0, 1, 0, 0],
      ),
    );

    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });
    const result = await process.run(harness.createContext(), { dryRun: false });

    expect(result.errors).toEqual([]);
    expect(result.changes).toEqual([]);
    expect(result.candidate_stats).toMatchObject({ proposed: 1, accepted: 0, rejected: 1 });
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
    expect(requestPrompt(llm)).toContain("a temporal_drift flag without it is discarded");
  });

  async function identityFlagHarness(
    flags: (ids: { valueId: string; episodeId: string }) => unknown[],
  ) {
    const nowMs = 10 * 24 * 60 * 60 * 1_000;
    const traceEvents: Array<{ event: TurnTraceEventName; data: TurnTraceData }> = [];
    const tracer: TurnTracer = {
      enabled: true,
      includePayloads: true,
      emit: (event, data) => {
        traceEvents.push({ event, data });
      },
    };
    const llm = new FakeLLMClient();
    const harness = await createOfflineTestHarness({
      clock: new FixedClock(nowMs),
      llmClient: llm,
      tracer,
      configOverrides: maxChecksConfig(),
    });
    cleanup.push(harness.cleanup);
    const value = harness.valuesRepository.add({
      label: "groundedness",
      description: "Stay grounded in evidence.",
      priority: 5,
      provenance: { kind: "manual" },
    });
    const episode = await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        { title: "Identity target", created_at: nowMs - 1_000, updated_at: nowMs - 1_000 },
        [1, 0, 0, 0],
      ),
    );
    llm.pushResponse(createOverseerResponse(flags({ valueId: value.id, episodeId: episode.id })));
    const process = new OverseerProcess({
      reviewQueueRepository: harness.reviewQueueRepository,
      registry: harness.registry,
    });

    return { harness, value, episode, process, traceEvents };
  }

  it("suppresses an identity flag whose repair the resolver could never apply and traces it", async () => {
    // 2026-12-08: two identity flags were lost at enqueue ("Invalid input") with
    // nothing recorded about what they said. The plan now rejects such a flag with
    // the queue's own schema and leaves its content in the trace.
    const unnamed = {
      kind: "identity_inconsistency",
      reason: "This episode sits badly with a stated value.",
      confidence: 0.8,
    };
    const { harness, episode, process, traceEvents } = await identityFlagHarness(({ valueId }) => [
      unnamed,
      {
        kind: "identity_inconsistency",
        reason: "The value should be reinforced.",
        confidence: 0.8,
        repair_target_type: "value",
        repair_target_id: valueId,
        repair_op: "reinforce",
      },
    ]);

    const result = await process.run(harness.createContext(), { dryRun: false });

    expect(result.errors).toEqual([]);
    expect(result.changes).toEqual([]);
    expect(result.candidate_stats).toMatchObject({ proposed: 2, accepted: 0, rejected: 2 });
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);
    const rejected = traceEvents.filter((entry) => entry.event === "overseer.flag.rejected");
    expect(rejected).toHaveLength(2);
    expect(rejected[0]?.data).toMatchObject({
      target_type: "episode",
      target_id: episode.id,
      kind: "identity_inconsistency",
      confidence: 0.8,
      reason: "REPAIR-NOT-RESOLVABLE",
      rejected_flag: unnamed,
    });

    // A sink without payload tracing keeps the target and the reason code, never the flag text.
    const redacted: Array<Record<string, unknown>> = [];
    new CallbackTracer({ sink: (entry) => redacted.push(entry) }).emit(
      "overseer.flag.rejected",
      rejected[0]!.data,
    );
    expect(redacted[0]).toMatchObject({ target_id: episode.id, reason: "REPAIR-NOT-RESOLVABLE" });
    expect(redacted[0]).not.toHaveProperty("rejected_flag");
  });

  it("files an identity flag whose repair the resolver can apply, and names the record when the queue refuses one", async () => {
    const { harness, value, episode, process, traceEvents } = await identityFlagHarness(
      ({ valueId, episodeId }) => [
        {
          kind: "identity_inconsistency",
          reason: "This episode contradicts the value.",
          confidence: 0.8,
          repair_target_type: "value",
          repair_target_id: valueId,
          repair_op: "contradict",
          evidence_episode_ids: [episodeId],
        },
      ],
    );
    const ctx = harness.createContext();
    const plan = await process.plan(ctx);

    expect(plan.suppressed_flags).toEqual([]);
    expect(plan.items).toHaveLength(1);
    expect(traceEvents.filter((entry) => entry.event === "overseer.flag.rejected")).toEqual([]);

    // A flag that reaches apply with refs the queue refuses is reported with its record.
    const refused = await process.apply(ctx, {
      ...plan,
      items: plan.items.map((item) => ({ ...item, evidence_episode_ids: undefined })),
    });

    expect(refused.changes).toEqual([]);
    expect(refused.errors).toEqual([
      expect.objectContaining({
        code: "REVIEW_QUEUE_REFS_INVALID",
        target_type: "episode",
        target_id: episode.id,
      }),
    ]);
    expect(harness.reviewQueueRepository.getOpen()).toEqual([]);

    const filed = await process.apply(ctx, plan);

    expect(filed.errors).toEqual([]);
    expect(harness.reviewQueueRepository.getOpen()).toEqual([
      expect.objectContaining({
        kind: "identity_inconsistency",
        refs: expect.objectContaining({
          target_type: "value",
          target_id: value.id,
          repair_op: "contradict",
          evidence_episode_ids: [episode.id],
          source_target_type: "episode",
          source_target_id: episode.id,
        }),
      }),
    ]);
  });
});
