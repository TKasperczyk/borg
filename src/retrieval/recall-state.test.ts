import { afterEach, describe, expect, it, vi } from "vitest";

import {
  createEpisodeFixture,
  createOfflineTestHarness,
  createSemanticNodeFixture,
  TestEmbeddingClient,
  testSessionId,
  type OfflineTestHarness,
} from "../offline/test-support.js";
import { StreamWriter } from "../stream/index.js";
import { FRAME_ANOMALY_ANNOTATION_EVENT } from "../stream/frame-anomaly.js";
import { relationshipPrivateMemoryDisclosureLabel } from "../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../memory/common/disclosure-serializers.js";
import { summarizeRetrievedEvidence } from "../cognition/deliberation/prompt/retrieval.js";
import { AutobiographicalRecallService } from "../cognition/autobiographical-recall.js";
import {
  buildRecordEvidenceLedger,
  createRecordEvidenceFixture,
} from "../cognition/record-evidence-test-support.js";
import * as recordAnnotations from "../memory/identity/annotations.js";
import { RecordCorrectionService } from "../memory/lifecycle-ops/correct-record.js";
import { createWorkingMemory, workingMemorySchema } from "../memory/working/index.js";
import { FixedClock } from "../util/clock.js";
import {
  DEFAULT_SESSION_ID,
  createCommitmentId,
  createEntityId,
  createEpisodeId,
  createOpenQuestionId,
  createSemanticEdgeId,
  createSemanticNodeId,
  createStreamEntryId,
  type EntityId,
  type SessionId,
} from "../util/ids.js";

import {
  DEFAULT_RECALL_STATE_REINFORCEMENT_CAP,
  effectiveRecallStateReinforcementCount,
  type RecallStateHandle,
} from "./recall-state.js";
import { SELF_RECALL_SCOPE } from "./recall-context.js";
import { RetrievalPipeline } from "./pipeline.js";

const NOW_MS = 10_000;
const DISTRACTOR_COUNT = 16;
const COGNITION_RECALL_SCOPE_KEY = SELF_RECALL_SCOPE;

function createEmbeddingClient() {
  return new TestEmbeddingClient(
    new Map([
      ["Atlas", [1, 0, 0, 0]],
      ["Cache", [1, 0, 0, 0]],
      ["Atlas current", [1, 0, 0, 0]],
      ["unrelated recall", [0, 1, 0, 0]],
      ["quiet turn", [0, 1, 0, 0]],
      ["warm semantic idle", [0, 0, 1, 0]],
      ["nothing relevant", [0, 1, 0, 0]],
      ["recent memory", [0, 1, 0, 0]],
      ["Maya is my partner. She's making elaborate ramen tonight.", [1, 0, 0, 0]],
      ["My partner isn't Maya. I never said that.", [0, 1, 0, 0]],
    ]),
  );
}

function cognitionRecallOptions(currentAudienceEntityId: EntityId | null = null) {
  return {
    recallContext: {
      reader: SELF_RECALL_SCOPE,
      currentSessionId: DEFAULT_SESSION_ID,
      currentAudienceEntityId,
      currentParticipantEntityIds:
        currentAudienceEntityId === null ? [] : [currentAudienceEntityId],
    },
    rankingAudienceEntityId: currentAudienceEntityId,
    sessionId: DEFAULT_SESSION_ID,
  };
}

async function createHarness(): Promise<OfflineTestHarness> {
  return createOfflineTestHarness({
    clock: new FixedClock(NOW_MS),
    embeddingClient: createEmbeddingClient(),
  });
}

async function insertDistractors(harness: OfflineTestHarness, options: { prefix?: string } = {}) {
  const prefix = options.prefix ?? "Noise";

  for (let index = 0; index < DISTRACTOR_COUNT; index += 1) {
    await harness.episodicRepository.createEpisode(
      createEpisodeFixture(
        {
          title: `${prefix} distractor ${index}`,
          narrative: `${prefix} distractor ${index} should occupy fresh retrieval lanes.`,
          participants: [prefix],
          tags: [prefix],
          significance: 1,
          created_at: 20_000 + index,
          updated_at: 20_000 + index,
        },
        [0, 1, 0, 0],
      ),
    );
  }
}

function loadSerializedState(harness: OfflineTestHarness, scopeKey: string): unknown {
  const row = harness.db
    .prepare("SELECT state_json FROM recall_state WHERE scope_key = ?")
    .get(scopeKey) as { state_json: string } | undefined;

  expect(row).toBeDefined();
  return JSON.parse(row!.state_json) as unknown;
}

function collectKeys(value: unknown): string[] {
  if (value === null || typeof value !== "object") {
    return [];
  }

  if (Array.isArray(value)) {
    return value.flatMap((item) => collectKeys(item));
  }

  return Object.entries(value).flatMap(([key, nested]) => [key, ...collectKeys(nested)]);
}

function collectStringValues(value: unknown): string[] {
  if (typeof value === "string") {
    return [value];
  }

  if (value === null || typeof value !== "object") {
    return [];
  }

  if (Array.isArray(value)) {
    return value.flatMap((item) => collectStringValues(item));
  }

  return Object.values(value).flatMap((nested) => collectStringValues(nested));
}

function seedRecallHandles(input: {
  harness: OfflineTestHarness;
  scopeKey: string;
  activeHandles: RecallStateHandle[];
  lastRefreshTurn?: number;
  ttlTurns?: number;
  suppressedHandles?: Record<string, number>;
}) {
  input.harness.recallStateRepository.save({
    scopeKey: input.scopeKey,
    activeHandles: input.activeHandles,
    suppressedHandles: input.suppressedHandles ?? {},
    lastRefreshTurn: input.lastRefreshTurn ?? 1,
    updatedAt: NOW_MS,
    ttlTurns: input.ttlTurns ?? 6,
  });
}

function seedEpisodeHandle(harness: OfflineTestHarness, scopeKey: string, episodeId: string) {
  seedRecallHandles({
    harness,
    scopeKey,
    activeHandles: [
      {
        handle: {
          source: "episode",
          episodeId: episodeId as never,
        },
        firstSeenTurn: 1,
        lastSeenTurn: 1,
        lastRenderedTurn: 1,
        expiresAfterTurn: 7,
        reinforcementCount: 1,
      },
    ],
  });
}

function seedRawStreamHandle(input: {
  harness: OfflineTestHarness;
  scopeKey: string;
  streamId: string;
  parentEpisodeId: string;
}) {
  input.harness.recallStateRepository.save({
    scopeKey: input.scopeKey,
    activeHandles: [
      {
        handle: {
          source: "raw_stream",
          streamIds: [input.streamId as never],
          parentEpisodeId: input.parentEpisodeId as never,
        },
        firstSeenTurn: 1,
        lastSeenTurn: 1,
        lastRenderedTurn: 1,
        expiresAfterTurn: 7,
        reinforcementCount: 1,
      },
    ],
    suppressedHandles: {},
    lastRefreshTurn: 1,
    updatedAt: NOW_MS,
    ttlTurns: 6,
  });
}

function createStateHandle(
  handle: RecallStateHandle["handle"],
  overrides: Partial<Omit<RecallStateHandle, "handle">> = {},
): RecallStateHandle {
  return {
    handle,
    firstSeenTurn: overrides.firstSeenTurn ?? 1,
    lastSeenTurn: overrides.lastSeenTurn ?? 1,
    lastRenderedTurn: overrides.lastRenderedTurn ?? null,
    expiresAfterTurn: overrides.expiresAfterTurn ?? 100,
    reinforcementCount: overrides.reinforcementCount ?? 1,
  };
}

async function insertMatchingEpisodes(input: {
  harness: OfflineTestHarness;
  count: number;
  prefix: string;
  ids?: readonly ReturnType<typeof createEpisodeId>[];
}) {
  const episodes = [];

  for (let index = 0; index < input.count; index += 1) {
    const episode = createEpisodeFixture(
      {
        ...(input.ids?.[index] === undefined ? {} : { id: input.ids[index] }),
        title: `${input.prefix} ${index}`,
        narrative: `${input.prefix} ${index} should be eligible as fresh recall evidence.`,
        participants: [input.prefix],
        tags: [input.prefix],
        significance: 1,
        created_at: 30_000 + index,
        updated_at: 30_000 + index,
      },
      [1, 0, 0, 0],
    );

    await input.harness.episodicRepository.createEpisode(episode);
    episodes.push(episode);
  }

  return episodes;
}

function episodeHandleIds(
  handles: readonly RecallStateHandle[],
): Set<ReturnType<typeof createEpisodeId>> {
  const ids = new Set<ReturnType<typeof createEpisodeId>>();

  for (const item of handles) {
    if (item.handle.source === "episode") {
      ids.add(item.handle.episodeId);
    }
  }

  return ids;
}

describe("retrieval recall_state", () => {
  let harness: OfflineTestHarness | undefined;

  afterEach(async () => {
    vi.restoreAllMocks();
    await harness?.cleanup();
    harness = undefined;
  });

  it("rehydrates stable episode handles instead of per-intent evidence item ids", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episode = createEpisodeFixture(
      {
        title: "Atlas durable handle",
        narrative: "Atlas should be carried by source handle across turns.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);
    await insertDistractors(harness);

    const staleEvidenceId = `evidence_episode_${episode.id}_recall_known_term_0`;
    seedEpisodeHandle(harness, sessionId, episode.id);

    const second = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 2,
        limit: 1,
      },
    );
    const warm = second.evidence.find(
      (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
    );
    const serialized = JSON.stringify(loadSerializedState(harness, sessionId));

    expect(warm).toBeDefined();
    expect(warm?.episodeEndAtMs).toBe(episode.end_time);
    expect(warm?.id).not.toBe(staleEvidenceId);
    expect(serialized).toContain(episode.id);
    expect(serialized).not.toContain(staleEvidenceId);
    expect(serialized).not.toContain("evidence_episode_");
  });

  it("uses read-time bodies for corrections and skips body lookups and hashes on uncorrected recall", async () => {
    const h = await createOfflineTestHarness({
      clock: new FixedClock(2_000_000),
      embeddingClient: createEmbeddingClient(),
    });
    harness = h;
    const { input, episodes, semantic, node } = createRecordEvidenceFixture();
    const episode = episodes[0]!.episode;
    for (const result of episodes) await h.episodicRepository.createEpisode(result.episode);
    await h.semanticNodeRepository.insert(node);
    const hash = vi.spyOn(recordAnnotations, "recordCorrectionTextHash");
    // Measure annotation reads separately from ordinary retrieval and warm hydration.
    const episodeBodies = vi.fn(h.episodicRepository.getMany.bind(h.episodicRepository));
    const nodeBodies = vi.fn(h.semanticNodeRepository.getMany.bind(h.semanticNodeRepository));
    const annotationReader = {
      identityEventRepository: h.identityEventRepository,
      episodicRepository: {
        getLifecycleMany: h.episodicRepository.getLifecycleMany.bind(h.episodicRepository),
        getMany: episodeBodies,
      },
      semanticNodeRepository: { getMany: nodeBodies },
    };
    const cold = await h.retrievalPipeline.recallEpisodesForCognition("warm semantic idle", {
      ...cognitionRecallOptions(),
      turnCounter: 1,
      limit: 2,
      recordRetrieval: false,
    });
    expect(
      cold.evidence.some(
        (row) => row.source === "episode" && row.provenance?.episodeId === episode.id,
      ),
    ).toBe(true);
    expect(
      cold.evidence.some(
        (row) => row.source === "semantic_node" && row.provenance?.nodeId === node.id,
      ),
    ).toBe(true);
    const autobiographical = await new AutobiographicalRecallService({
      clock: h.clock,
      episodicRepository: h.episodicRepository,
    }).recall({
      sessionId: DEFAULT_SESSION_ID,
      temporalCue: { sinceTs: 0, untilTs: h.clock.now(), label: "Synthetic window" },
      isSelfAudience: false,
      sessionAudienceRole: "operator",
      perceptionMode: "reflective",
    });
    expect(
      autobiographical?.evidence.some(
        (row) => row.kind === "episode" && row.metadata.episode_id === episode.id,
      ),
    ).toBe(true);
    seedRecallHandles({
      harness: h,
      scopeKey: COGNITION_RECALL_SCOPE_KEY,
      activeHandles: [
        createStateHandle({ source: "episode", episodeId: episode.id }),
        createStateHandle({ source: "semantic_node", nodeId: node.id }),
      ],
    });
    // Keep both retained rows observable without letting the fresh lanes replace their handles.
    vi.spyOn(h.episodicRepository, "recallByVectorForCognition").mockResolvedValue([]);
    vi.spyOn(h.episodicRepository, "listRecentForCognition").mockResolvedValue([]);
    vi.spyOn(h.episodicRepository, "listHottestForCognition").mockResolvedValue([]);
    const pipeline = new RetrievalPipeline({
      embeddingClient: h.embeddingClient,
      episodicRepository: h.episodicRepository,
      semanticNodeRepository: h.semanticNodeRepository,
      recallStateRepository: h.recallStateRepository,
      dataDir: h.tempDir,
      clock: h.clock,
    });
    const recalled = await pipeline.recallEpisodesForCognition("warm semantic idle", {
      ...cognitionRecallOptions(),
      turnCounter: 2,
      limit: 1,
      minSimilarity: 0.99,
    });
    const retained = recalled.evidence.filter((item) => item.source === "warm_recall");
    expect(retained).toHaveLength(2);
    expect(retained.map((item) => item.text)).toEqual(
      expect.arrayContaining([
        `${episode.title}: ${episode.narrative}`,
        `${node.label}: ${node.description}`,
      ]),
    );

    const warmInput = {
      ...input,
      retrievedEpisodes: [],
      retrievedSemantic: { ...semantic, matched_node_ids: [], matched_nodes: [] },
      retrievedEvidence: retained,
      autobiographicalRecall: undefined,
    };
    for (const page of [
      {
        ...warmInput,
        retrievedEpisodes: cold.episodes,
        retrievedSemantic: cold.semantic,
        retrievedEvidence: cold.evidence,
      },
      warmInput,
      { ...warmInput, retrievedEvidence: [], autobiographicalRecall: autobiographical },
    ]) {
      await buildRecordEvidenceLedger(page, annotationReader);
      expect(episodeBodies).not.toHaveBeenCalled();
      expect(nodeBodies).not.toHaveBeenCalled();
      expect(hash).not.toHaveBeenCalled();
    }

    const service = new RecordCorrectionService({
      ...h,
      entryIndex: h.createContext().entryIndex!,
    });
    const writeContext = {
      turnId: "synthetic-wake",
      turnOrigin: "autonomous",
      path: "tool",
      streamWriter: h.streamWriter,
    } as const;
    const evidence = [{ id: episodes[1]!.episode.id, basis: "own_read" as const }];
    const targetIds = [episode.id, node.id];
    for (const id of targetIds) {
      await service.correct(
        { target_id: id, correction_note: "First correction.", corrects_span: "原文。", evidence },
        writeContext,
      );
    }

    const replacement = "New observation. 新しい文。";
    await h.episodicRepository.update(episode.id, { narrative: replacement });
    await h.semanticNodeRepository.update(node.id, { description: replacement });
    for (const id of targetIds) {
      expect(
        await service.correct(
          {
            target_id: id,
            correction_note: "Second correction.",
            corrects_span: "新しい文。",
            evidence,
          },
          writeContext,
        ),
      ).toMatchObject({
        seq: 2,
        total_count: 2,
        shown_count: 2,
      });
    }

    hash.mockClear();
    const ledger = await buildRecordEvidenceLedger(warmInput, annotationReader);
    expect(episodeBodies).toHaveBeenCalledExactlyOnceWith([episode.id]);
    expect(nodeBodies).toHaveBeenCalledExactlyOnceWith([node.id], { includeArchived: true });
    expect(hash.mock.calls).toEqual([[replacement], [replacement]]);
    const storedRows = ledger.sections.find(
      (section) => section.id === "retrieved_memory_evidence",
    )!.entries;
    expect(storedRows).toHaveLength(2);
    for (const row of storedRows) {
      expect(row.text).toContain("原文。");
      expect(row.evidence_context).toMatchObject({
        self_correction_count: 2,
        annotations: [
          { seq: 2, target_changed: false },
          { seq: 1, target_changed: true, quoted_span_present: false },
        ],
      });
    }
  });

  it("serializes only handles and counters, not text, descriptions, summaries, or beliefs", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episode = createEpisodeFixture({
      title: "Atlas serialized title",
      narrative: "Atlas serialized narrative must not enter recall_state.",
      participants: ["Atlas"],
      tags: ["Atlas"],
      significance: 0.1,
      created_at: 1_000,
      updated_at: 1_000,
    });
    await harness.episodicRepository.createEpisode(episode);
    seedEpisodeHandle(harness, sessionId, episode.id);

    const state = loadSerializedState(harness, sessionId);
    const keys = collectKeys(state);
    const serialized = JSON.stringify(state);

    expect(keys).not.toEqual(
      expect.arrayContaining([
        "id",
        "text",
        "summary",
        "description",
        "content",
        "belief",
        "claim",
      ]),
    );
    expect(serialized).not.toContain("Atlas serialized title");
    expect(serialized).not.toContain("Atlas serialized narrative");
  });

  it("rehydrates episode text from the current source repository", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episode = createEpisodeFixture(
      {
        title: "Atlas mutable source",
        narrative: "Original source narrative.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);
    seedEpisodeHandle(harness, sessionId, episode.id);

    await harness.episodicRepository.update(episode.id, {
      narrative: "Updated source narrative from storage.",
    });
    await insertDistractors(harness);
    const getSpy = vi.spyOn(harness.episodicRepository, "get");

    const second = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 2,
        limit: 1,
      },
    );
    const warm = second.evidence.find(
      (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
    );

    expect(getSpy).toHaveBeenCalledWith(episode.id);
    expect(warm?.text).toContain("Updated source narrative from storage.");
    expect(warm?.text).not.toContain("Original source narrative.");
  });

  it("ranks fresh matched episode evidence before warm raw-stream evidence", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const cachedEntry = await harness.streamWriter.append({
      kind: "user_msg",
      content: "Cached raw stream receipt",
    });
    for (let index = 0; index < 3; index += 1) {
      await harness.streamWriter.append({
        kind: "user_msg",
        content: `Later stream tail ${index}`,
      });
    }
    const cachedEpisode = createEpisodeFixture(
      {
        title: "Cache source-backed memory",
        narrative: "Cache has a raw stream receipt.",
        participants: ["Cache"],
        tags: ["Cache"],
        source_stream_ids: [cachedEntry.id],
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [0, 1, 0, 0],
    );
    const freshEpisode = createEpisodeFixture(
      {
        title: "Atlas fresh match",
        narrative: "Atlas should beat carried raw stream context.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        significance: 1,
        created_at: 1_500,
        updated_at: 1_500,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(cachedEpisode);
    await harness.episodicRepository.createEpisode(freshEpisode);
    await insertDistractors(harness);
    seedRawStreamHandle({
      harness,
      scopeKey: sessionId,
      streamId: cachedEntry.id,
      parentEpisodeId: cachedEpisode.id,
    });

    const second = await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas current", {
      sessionId,
      turnCounter: 2,
      limit: 1,
      minSimilarity: 0.1,
      entityTerms: ["Atlas"],
    });
    const freshIndex = second.evidence.findIndex(
      (item) => item.source === "episode" && item.provenance?.episodeId === freshEpisode.id,
    );
    const warmRawIndex = second.evidence.findIndex(
      (item) =>
        item.source === "warm_recall" && item.provenance?.streamIds?.includes(cachedEntry.id),
    );

    expect(freshIndex).toBeGreaterThanOrEqual(0);
    expect(warmRawIndex).toBeGreaterThanOrEqual(0);
    expect(freshIndex).toBeLessThan(warmRawIndex);
  });

  it("carries peer annotations through fresh and warm global raw-stream recall", async () => {
    harness = await createHarness();
    const source = await harness.streamWriter.append({
      kind: "user_msg",
      content: "Atlas reporting " + "資料".repeat(400),
    });
    const audienceId = createEntityId();
    const annotation = await harness.streamWriter.append({
      kind: "internal_event",
      content: {
        event: FRAME_ANOMALY_ANNOTATION_EVENT,
        version: 1,
        source_stream_entry_id: source.id,
        source_session_id: source.session_id,
        source_type: "kira",
        source_stream_entry_ids: [source.id],
        kind: "system_prompt_claim",
        confidence: 0.92,
        rationale: "分類器の疑い。",
        classifier_model: "fixture-classifier",
        classifier_turn_id: "fixture-turn",
        classifier_source_event_id: null,
        restores_quarantine_marker_ids: [],
        audience: "peer",
        sender_entity_id: null,
        ...memoryDisclosurePayloadFields(relationshipPrivateMemoryDisclosureLabel([audienceId])),
        source_disclosure_label: memoryDisclosurePayloadFields(
          relationshipPrivateMemoryDisclosureLabel([audienceId]),
        ).disclosure_label,
      },
    });
    const episode = createEpisodeFixture(
      {
        title: "Atlas",
        narrative: "Atlas report",
        participants: ["Atlas"],
        tags: ["Atlas"],
        source_stream_ids: [source.id],
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);
    const fresh = await harness.retrievalPipeline.recallEpisodesForCognition("Atlas", {
      ...cognitionRecallOptions(createEntityId()),
      entityTerms: ["Atlas"],
      turnCounter: 1,
      limit: 4,
    });
    const raw = fresh.evidence.filter(
      (item) =>
        item.provenance?.streamIds?.includes(source.id) &&
        (item.source === "raw_stream" || item.source === "recent_raw_stream"),
    );
    expect(raw.length).toBeGreaterThan(0);
    for (const item of raw)
      expect(item.frame_anomalies).toEqual([
        expect.objectContaining({
          annotation_entry_id: annotation.id,
          disclosure_label: {
            disclosure_class: "relationship_private",
            private_to_entity_ids: [audienceId],
            origin_audience_entity_ids: [audienceId],
            public_to_entity_ids: [],
          },
        }),
      ]);
    // A joined handle exercises warm rendering independently of the fresh
    // singleton copies, which normal provenance compaction would retain instead.
    const reply = await harness.streamWriter.append({ kind: "agent_msg", content: "Receipt." });
    seedRecallHandles({
      harness,
      scopeKey: COGNITION_RECALL_SCOPE_KEY,
      activeHandles: [
        createStateHandle({ source: "raw_stream", streamIds: [source.id, reply.id] }),
      ],
    });
    const warmSessionId = testSessionId();
    const warmOptions = cognitionRecallOptions(createEntityId());
    const recalled = await harness.retrievalPipeline.recallEpisodesForCognition(
      "unrelated recall",
      {
        ...warmOptions,
        sessionId: warmSessionId,
        recallContext: { ...warmOptions.recallContext, currentSessionId: warmSessionId },
        turnCounter: 2,
        limit: 1,
        minSimilarity: 0.99,
      },
    );
    const warm = recalled.evidence.find(
      (item) => item.source === "warm_recall" && item.provenance?.streamIds?.includes(source.id),
    );
    expect(warm).toBeDefined();
    expect(warm?.frame_anomalies?.[0]?.annotation_entry_id).toBe(annotation.id);
    expect(summarizeRetrievedEvidence("Recall", { evidence: [warm!] }, 4_000)).toContain(
      "frame anomaly suspected: system_prompt_claim (0.92)",
    );
    expect(summarizeRetrievedEvidence("Recall", { evidence: [warm!] }, 4_000)).toContain(
      "分類器の疑い。",
    );
  });

  it("fails closed when rehydrating parentless warm raw-stream handles", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const cachedEntry = await harness.streamWriter.append({
      kind: "user_msg",
      content: "Parentless warm raw stream receipt",
    });
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: [
        createStateHandle({
          source: "raw_stream",
          streamIds: [cachedEntry.id],
        }),
      ],
    });

    const result = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 2,
        limit: 1,
      },
    );
    const warm = result.evidence.find(
      (item) =>
        item.source === "warm_recall" && item.provenance?.streamIds?.includes(cachedEntry.id),
    );

    expect(warm).toBeDefined();
    expect(warm?.text).toContain("Parentless warm raw stream receipt");
    expect(warm?.disclosureLabel).toEqual({
      disclosureClass: "unknown",
      originAudienceEntityIds: [],
      privateToEntityIds: [],
      publicToEntityIds: [],
    });
  });

  it("carries one rehydrated entry's kind and instant, and neither for a join", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const reply = await harness.streamWriter.append({
      kind: "agent_msg",
      content: "Warm single reply receipt",
    });
    const joinedQuestion = await harness.streamWriter.append({
      kind: "user_msg",
      content: "Warm joined question receipt",
    });
    const joinedReply = await harness.streamWriter.append({
      kind: "agent_msg",
      content: "Warm joined reply receipt",
    });
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: [
        createStateHandle({ source: "raw_stream", streamIds: [reply.id] }),
        createStateHandle({
          source: "raw_stream",
          streamIds: [joinedQuestion.id, joinedReply.id],
        }),
      ],
    });

    const result = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 2,
        limit: 1,
      },
    );
    const warmRaw = result.evidence.filter(
      (item) => item.source === "warm_recall" && item.provenance?.streamIds !== undefined,
    );
    const single = warmRaw.find((item) => item.provenance?.streamIds?.length === 1);
    const joined = warmRaw.find((item) => item.provenance?.streamIds?.length === 2);

    expect(single?.text).toBe("Warm single reply receipt");
    expect(single).toMatchObject({
      streamEntryKind: "agent_msg",
      streamEntryAtMs: reply.timestamp,
    });
    expect(single?.streamEntrySessionId).toBeUndefined();
    // The handle keeps its ids in its own stored order, which this test does not fix.
    expect(joined?.text.split("\n").sort()).toEqual([
      "Warm joined question receipt",
      "Warm joined reply receipt",
    ]);
    expect(joined?.streamEntryKind).toBeUndefined();
    expect(joined?.streamEntryAtMs).toBeUndefined();
  });

  it("keeps the fresh duplicate evidence item and reinforces the handle", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episode = createEpisodeFixture({
      title: "Atlas duplicate source",
      narrative: "Atlas can be both warm and freshly retrieved.",
      participants: ["Atlas"],
      tags: ["Atlas"],
      significance: 1,
      created_at: 1_000,
      updated_at: 1_000,
    });
    await harness.episodicRepository.createEpisode(episode);
    await insertDistractors(harness);

    await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas", {
      sessionId,
      turnCounter: 1,
      limit: 1,
      entityTerms: ["Atlas"],
    });

    const second = await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas", {
      sessionId,
      turnCounter: 2,
      limit: 1,
      entityTerms: ["Atlas"],
    });
    const duplicateEvidence = second.evidence.filter(
      (item) => item.provenance?.episodeId === episode.id,
    );
    const state = harness.recallStateRepository.load(sessionId);
    const handle = state?.activeHandles.find(
      (item) => item.handle.source === "episode" && item.handle.episodeId === episode.id,
    );
    const key = `episode:${episode.id}`;

    expect(duplicateEvidence).toHaveLength(1);
    expect(duplicateEvidence[0]?.source).toBe("episode");
    expect(handle?.reinforcementCount).toBe(2);
    expect(state?.suppressedHandles[key]).toBeUndefined();
  });

  it("does not renew TTL or reinforcement from rendered warm-only handles", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episode = createEpisodeFixture(
      {
        title: "Atlas warm-only source",
        narrative: "Atlas warm-only evidence must not refresh itself.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);
    await insertDistractors(harness);
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: [
        {
          handle: {
            source: "episode",
            episodeId: episode.id,
          },
          firstSeenTurn: 1,
          lastSeenTurn: 1,
          lastRenderedTurn: 1,
          expiresAfterTurn: 7,
          reinforcementCount: 10,
        },
      ],
    });

    const second = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 2,
        limit: 1,
      },
    );
    const warmEvidence = second.evidence.find(
      (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
    );
    const key = `episode:${episode.id}`;
    const stateAfterWarmRender = harness.recallStateRepository.load(sessionId);
    const handleAfterWarmRender = stateAfterWarmRender?.activeHandles.find(
      (item) => item.handle.source === "episode" && item.handle.episodeId === episode.id,
    );

    expect(warmEvidence).toBeDefined();
    expect(handleAfterWarmRender?.lastSeenTurn).toBe(1);
    expect(handleAfterWarmRender?.lastRenderedTurn).toBe(2);
    expect(handleAfterWarmRender?.expiresAfterTurn).toBe(7);
    expect(handleAfterWarmRender?.reinforcementCount).toBe(DEFAULT_RECALL_STATE_REINFORCEMENT_CAP);
    expect(stateAfterWarmRender?.suppressedHandles[key]).toBe(4);

    const third = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 3,
        limit: 1,
      },
    );

    expect(
      third.evidence.some(
        (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
      ),
    ).toBe(false);

    const fifth = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 5,
        limit: 1,
      },
    );

    expect(
      fifth.evidence.some(
        (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
      ),
    ).toBe(false);
    expect(
      harness.recallStateRepository
        .load(sessionId)
        ?.activeHandles.some(
          (item) => item.handle.source === "episode" && item.handle.episodeId === episode.id,
        ),
    ).toBe(true);
  });

  it("derives idempotent reinforcement decay and uses it for same-turn warm scoring", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episode = createEpisodeFixture(
      {
        title: "Old warm incident",
        narrative: "This incident should cool after inactive turns.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);
    await insertDistractors(harness);
    const handle = createStateHandle(
      { source: "episode", episodeId: episode.id },
      {
        lastSeenTurn: 1,
        expiresAfterTurn: 10,
        reinforcementCount: 6,
      },
    );

    expect(
      [1, 2, 3, 4, 5].map((turn) => effectiveRecallStateReinforcementCount(handle, turn)),
    ).toEqual([6, 6, 5, 4, 3]);

    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: [handle],
      lastRefreshTurn: 1,
      ttlTurns: 10,
    });
    const pipeline = new RetrievalPipeline({
      embeddingClient: harness.embeddingClient,
      episodicRepository: harness.episodicRepository,
      recallStateRepository: harness.recallStateRepository,
      dataDir: harness.tempDir,
      clock: harness.clock,
      recallStateWarmSuppressionTurns: 0,
      recallStateMaxNewHandlesPerTurn: 0,
    });
    const warmScores: number[] = [];

    for (let turnCounter = 2; turnCounter <= 5; turnCounter += 1) {
      const result = await pipeline.searchWithContextForDisclosure("unrelated recall", {
        sessionId,
        turnCounter,
        limit: 1,
        minSimilarity: 0.99,
      });
      const warm = result.evidence.find(
        (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
      );

      warmScores.push(warm?.score ?? -1);
    }

    expect(warmScores).toEqual([0.3, 0.27, 0.24, 0.21]);
    expect(
      harness.recallStateRepository.load(sessionId)?.activeHandles[0]?.reinforcementCount,
    ).toBe(6);
  });

  it("admits newly selected evidence under cap pressure from lifetime-reinforced handles", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const reinforcedEpisodeId = createEpisodeId();
    const activeHandles = [
      createStateHandle(
        {
          source: "episode",
          episodeId: reinforcedEpisodeId,
        },
        {
          reinforcementCount: 10,
        },
      ),
      ...Array.from({ length: 23 }, () =>
        createStateHandle({
          source: "episode",
          episodeId: createEpisodeId(),
        }),
      ),
    ];
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles,
      lastRefreshTurn: 1,
      ttlTurns: 100,
    });
    await insertMatchingEpisodes({
      harness,
      count: 30,
      prefix: "Fresh cap pressure",
    });

    await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas current", {
      sessionId,
      turnCounter: 2,
      limit: 15,
      minSimilarity: 0.99,
    });

    const state = harness.recallStateRepository.load(sessionId);

    expect(state?.activeHandles).toHaveLength(24);
    expect(
      state?.activeHandles.some(
        (item) => item.handle.source === "episode" && item.handle.episodeId === reinforcedEpisodeId,
      ),
    ).toBe(true);
    expect(state?.activeHandles.some((item) => item.firstSeenTurn === 2)).toBe(true);
  });

  it("admits selected episode handles in MMR relevance order", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episodes = [
      createEpisodeFixture(
        {
          id: "ep_zzzzzzzzzzzzzzzz" as never,
          title: "Highest relevance",
          created_at: 30_000,
          updated_at: 30_000,
        },
        [1, 0, 0, 0],
      ),
      createEpisodeFixture(
        {
          id: "ep_mmmmmmmmmmmmmmmm" as never,
          title: "Middle relevance",
          created_at: 30_000,
          updated_at: 30_000,
        },
        [0.9, 0.435_889_9, 0, 0],
      ),
      createEpisodeFixture(
        {
          id: "ep_aaaaaaaaaaaaaaaa" as never,
          title: "Lowest relevance",
          created_at: 30_000,
          updated_at: 30_000,
        },
        [0.8, 0.6, 0, 0],
      ),
    ];

    for (const episode of episodes) {
      await harness.episodicRepository.createEpisode(episode);
    }

    const pipeline = new RetrievalPipeline({
      embeddingClient: harness.embeddingClient,
      episodicRepository: harness.episodicRepository,
      recallStateRepository: harness.recallStateRepository,
      dataDir: harness.tempDir,
      clock: harness.clock,
      mmrLambda: 1,
      recallStateMaxNewHandlesPerTurn: 2,
    });
    const result = await pipeline.searchWithContextForDisclosure("Atlas current", {
      sessionId,
      turnCounter: 1,
      limit: 3,
    });
    const admittedIds = episodeHandleIds(
      harness.recallStateRepository.load(sessionId)?.activeHandles ?? [],
    );

    expect(result.episodes).toHaveLength(3);
    expect(admittedIds).toEqual(
      new Set(result.episodes.slice(0, 2).map((item) => item.episode.id)),
    );
    expect(admittedIds.has(episodes[2]!.id)).toBe(false);
  });

  it("caps production-scale reinforcement across turns and admits newer relevant episodes", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const earlyIds = Array.from({ length: 24 }, () => createEpisodeId());
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: earlyIds.map((episodeId) => ({
        handle: { source: "episode" as const, episodeId },
        firstSeenTurn: 1,
        lastSeenTurn: 789,
        lastRenderedTurn: 789,
        expiresAfterTurn: 1_789,
        // Mirrors the audited frozen bank after hundreds of turns.
        reinforcementCount: 765,
      })),
      lastRefreshTurn: 789,
      ttlTurns: 1_000,
    });
    const newerRelevant = await insertMatchingEpisodes({
      harness,
      count: 15,
      prefix: "New relevant incidents",
    });

    for (let turnCounter = 790; turnCounter < 802; turnCounter += 1) {
      const result = await harness.retrievalPipeline.searchWithContextForDisclosure(
        "Atlas current",
        {
          sessionId,
          turnCounter,
          limit: 15,
          minSimilarity: 0.99,
        },
      );

      expect(result.episodes).toHaveLength(15);
    }

    const state = harness.recallStateRepository.load(sessionId);
    const activeEpisodeIds = episodeHandleIds(state?.activeHandles ?? []);

    expect(newerRelevant.every((episode) => activeEpisodeIds.has(episode.id))).toBe(true);
    expect(earlyIds.filter((episodeId) => activeEpisodeIds.has(episodeId))).toHaveLength(9);
    expect(
      Math.max(...(state?.activeHandles.map((handle) => handle.reinforcementCount) ?? [])),
    ).toBeLessThanOrEqual(DEFAULT_RECALL_STATE_REINFORCEMENT_CAP);
  });

  it("bounds brand-new fresh handle admission per turn", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    await insertMatchingEpisodes({
      harness,
      count: 30,
      prefix: "Fresh admission",
    });

    await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas current", {
      sessionId,
      turnCounter: 1,
      limit: 15,
      minSimilarity: 0.99,
    });

    const state = harness.recallStateRepository.load(sessionId);

    expect(state?.activeHandles).toHaveLength(6);
  });

  it("reinforces a fresh duplicate in a full pool without consuming a new admission slot", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const duplicateEpisodeId = createEpisodeId();
    const activeHandles = [
      createStateHandle({
        source: "episode",
        episodeId: duplicateEpisodeId,
      }),
      ...Array.from({ length: 23 }, () =>
        createStateHandle({
          source: "episode",
          episodeId: createEpisodeId(),
        }),
      ),
    ];
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles,
      lastRefreshTurn: 1,
      ttlTurns: 6,
    });
    await insertMatchingEpisodes({
      harness,
      count: 1,
      prefix: "Fresh duplicate",
      ids: [duplicateEpisodeId],
    });
    const newEpisodes = await insertMatchingEpisodes({
      harness,
      count: 10,
      prefix: "Fresh duplicate admission",
    });
    const newEpisodeIds = new Set(newEpisodes.map((episode) => episode.id));

    await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas current", {
      sessionId,
      turnCounter: 2,
      limit: 6,
      minSimilarity: 0.99,
    });

    const state = harness.recallStateRepository.load(sessionId);
    const duplicate = state?.activeHandles.find(
      (item) => item.handle.source === "episode" && item.handle.episodeId === duplicateEpisodeId,
    );
    const admittedNewCount = [...episodeHandleIds(state?.activeHandles ?? [])].filter((episodeId) =>
      newEpisodeIds.has(episodeId),
    ).length;

    expect(state?.activeHandles).toHaveLength(24);
    expect(duplicate?.reinforcementCount).toBe(2);
    expect(duplicate?.expiresAfterTurn).toBe(8);
    expect(admittedNewCount).toBe(6);
  });

  it("prunes expired handles before cap and bounded admission", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const expiredEpisodeIds = Array.from({ length: 10 }, () => createEpisodeId());
    const activeHandles = [
      ...expiredEpisodeIds.map((episodeId) =>
        createStateHandle(
          {
            source: "episode",
            episodeId,
          },
          {
            expiresAfterTurn: 2,
          },
        ),
      ),
      ...Array.from({ length: 14 }, () =>
        createStateHandle({
          source: "episode",
          episodeId: createEpisodeId(),
        }),
      ),
    ];
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles,
      lastRefreshTurn: 2,
      ttlTurns: 6,
    });
    const freshEpisodes = await insertMatchingEpisodes({
      harness,
      count: 8,
      prefix: "Fresh after expiry",
    });
    const freshEpisodeIds = new Set(freshEpisodes.map((episode) => episode.id));

    await harness.retrievalPipeline.searchWithContextForDisclosure("Atlas current", {
      sessionId,
      turnCounter: 3,
      limit: 4,
      minSimilarity: 0.99,
    });

    const state = harness.recallStateRepository.load(sessionId);
    const activeEpisodeIds = episodeHandleIds(state?.activeHandles ?? []);

    expect(state?.activeHandles.length).toBeLessThanOrEqual(24);
    expect(state?.activeHandles).toHaveLength(20);
    for (const episodeId of expiredEpisodeIds) {
      expect(activeEpisodeIds.has(episodeId)).toBe(false);
    }
    expect(
      [...activeEpisodeIds].filter((episodeId) => freshEpisodeIds.has(episodeId)),
    ).toHaveLength(6);
  });

  it("uses source retention rank when otherwise equal handles exceed the cap", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const parentEpisodeId = createEpisodeId();
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: [
        createStateHandle({
          source: "raw_stream",
          streamIds: [createStreamEntryId()],
        }),
        createStateHandle({
          source: "semantic_node",
          nodeId: createSemanticNodeId(),
        }),
        createStateHandle({
          source: "semantic_edge",
          edgeId: createSemanticEdgeId(),
        }),
        createStateHandle({
          source: "open_question",
          openQuestionId: createOpenQuestionId(),
        }),
        createStateHandle({
          source: "commitment",
          commitmentId: createCommitmentId(),
        }),
        createStateHandle({
          source: "raw_stream",
          streamIds: [createStreamEntryId()],
          parentEpisodeId,
        }),
        createStateHandle({
          source: "episode",
          episodeId: createEpisodeId(),
        }),
      ],
      lastRefreshTurn: 1,
      ttlTurns: 100,
    });
    const pipeline = new RetrievalPipeline({
      embeddingClient: harness.embeddingClient,
      episodicRepository: harness.episodicRepository,
      recallStateRepository: harness.recallStateRepository,
      dataDir: harness.tempDir,
      clock: harness.clock,
      recallStateMaxActiveHandles: 6,
      recallStateMaxNewHandlesPerTurn: 0,
    });

    await pipeline.searchWithContextForDisclosure("quiet turn", {
      sessionId,
      turnCounter: 2,
      limit: 1,
    });

    const state = harness.recallStateRepository.load(sessionId);
    const sources = (state?.activeHandles ?? []).map((item) => {
      if (item.handle.source !== "raw_stream") {
        return item.handle.source;
      }

      return item.handle.parentEpisodeId === undefined ? "raw_stream" : "raw_stream:parent";
    });

    expect(sources).toEqual([
      "episode",
      "raw_stream:parent",
      "commitment",
      "open_question",
      "semantic_edge",
      "semantic_node",
    ]);
    expect(
      state?.activeHandles.some(
        (item) => item.handle.source === "raw_stream" && item.handle.parentEpisodeId === undefined,
      ),
    ).toBe(false);
  });

  it("limits warm evidence rendered per turn by reinforcement then oldest render", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const episodes = await Promise.all(
      Array.from({ length: 5 }, async (_, index) => {
        const episode = createEpisodeFixture(
          {
            title: `Atlas warm candidate ${index}`,
            narrative: `Atlas warm candidate ${index} should be ranked by handle state.`,
            participants: ["Atlas"],
            tags: ["Atlas"],
            significance: 0.1,
            created_at: 1_000 + index,
            updated_at: 1_000 + index,
          },
          [1, 0, 0, 0],
        );
        await harness!.episodicRepository.createEpisode(episode);
        return episode;
      }),
    );
    await insertDistractors(harness);
    seedRecallHandles({
      harness,
      scopeKey: sessionId,
      activeHandles: [
        {
          handle: { source: "episode", episodeId: episodes[0]!.id },
          firstSeenTurn: 1,
          lastSeenTurn: 1,
          lastRenderedTurn: 9,
          expiresAfterTurn: 7,
          reinforcementCount: 5,
        },
        {
          handle: { source: "episode", episodeId: episodes[1]!.id },
          firstSeenTurn: 1,
          lastSeenTurn: 1,
          lastRenderedTurn: 1,
          expiresAfterTurn: 7,
          reinforcementCount: 3,
        },
        {
          handle: { source: "episode", episodeId: episodes[2]!.id },
          firstSeenTurn: 1,
          lastSeenTurn: 1,
          lastRenderedTurn: 2,
          expiresAfterTurn: 7,
          reinforcementCount: 3,
        },
        {
          handle: { source: "episode", episodeId: episodes[3]!.id },
          firstSeenTurn: 1,
          lastSeenTurn: 1,
          lastRenderedTurn: 3,
          expiresAfterTurn: 7,
          reinforcementCount: 3,
        },
        {
          handle: { source: "episode", episodeId: episodes[4]!.id },
          firstSeenTurn: 1,
          lastSeenTurn: 1,
          lastRenderedTurn: 4,
          expiresAfterTurn: 7,
          reinforcementCount: 3,
        },
      ],
    });

    const result = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        sessionId,
        turnCounter: 2,
        limit: 1,
      },
    );
    const warmEpisodeIds = new Set(
      result.evidence
        .filter((item) => item.source === "warm_recall")
        .map((item) => item.provenance?.episodeId)
        .filter(
          (episodeId): episodeId is (typeof episodes)[number]["id"] => episodeId !== undefined,
        ),
    );

    expect(warmEpisodeIds).toEqual(
      new Set([episodes[0]!.id, episodes[1]!.id, episodes[2]!.id, episodes[3]!.id]),
    );
  });

  it("does not persist recent_raw_stream tail evidence", async () => {
    harness = await createHarness();
    const sessionId = testSessionId();
    const streamWriter = new StreamWriter({
      dataDir: harness.tempDir,
      sessionId,
      clock: harness.clock,
    });
    const recent = await streamWriter.append({
      kind: "user_msg",
      content: "Recent stream tail only",
    });
    streamWriter.close();

    const result = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "nothing relevant",
      {
        sessionId,
        turnCounter: 1,
        limit: 1,
      },
    );
    const state = harness.recallStateRepository.load(sessionId);

    expect(
      result.evidence.some(
        (item) =>
          item.source === "recent_raw_stream" && item.provenance?.streamIds?.includes(recent.id),
      ),
    ).toBe(true);
    expect(state?.activeHandles.some((item) => item.handle.source === "raw_stream")).toBe(false);
  });

  it("labels warm-recalled Alice and null-audience open questions in Bob's turn", async () => {
    harness = await createHarness();
    const alice = createEntityId();
    const bob = createEntityId();
    const aliceQuestion = harness.openQuestionsRepository.add({
      question: "Should Alice's private planning question stay labeled?",
      urgency: 0.9,
      source: "reflection",
      audience_entity_id: alice,
      provenance: { kind: "manual" },
    });
    const nullAudienceQuestion = harness.openQuestionsRepository.add({
      question: "Should this private planning question stay labeled?",
      urgency: 0.8,
      source: "reflection",
      audience_entity_id: null,
      provenance: { kind: "manual" },
    });
    seedRecallHandles({
      harness,
      scopeKey: COGNITION_RECALL_SCOPE_KEY,
      activeHandles: [
        createStateHandle({
          source: "open_question",
          openQuestionId: aliceQuestion.id,
        }),
        createStateHandle({
          source: "open_question",
          openQuestionId: nullAudienceQuestion.id,
        }),
      ],
    });

    const result = await harness.retrievalPipeline.recallEpisodesForCognition("quiet turn", {
      ...cognitionRecallOptions(bob),
      turnCounter: 2,
      limit: 3,
    });
    const warmAliceQuestion = result.evidence.find(
      (item) =>
        item.source === "warm_recall" && item.provenance?.openQuestionId === aliceQuestion.id,
    );
    const warmNullAudienceQuestion = result.evidence.find(
      (item) =>
        item.source === "warm_recall" &&
        item.provenance?.openQuestionId === nullAudienceQuestion.id,
    );

    expect(warmAliceQuestion?.disclosureLabel).toMatchObject({
      disclosureClass: "relationship_private",
      privateToEntityIds: [alice],
    });

    expect(warmNullAudienceQuestion?.disclosureLabel).toMatchObject({
      disclosureClass: "self_private",
      privateToEntityIds: [],
    });
  });

  it("uses global cognition recall state and keeps private warm handles internally recallable", async () => {
    harness = await createHarness();
    const audienceA = createEntityId();
    const audienceB = createEntityId();
    const privateEpisode = createEpisodeFixture(
      {
        title: "Atlas private to A",
        narrative: "Audience A private recall should warm global cognition state.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        audience_entity_id: audienceA,
        shared: false,
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(privateEpisode);
    seedEpisodeHandle(harness, COGNITION_RECALL_SCOPE_KEY, privateEpisode.id);

    const audienceBResult = await harness.retrievalPipeline.recallEpisodesForCognition(
      "unrelated recall",
      {
        ...cognitionRecallOptions(audienceB),
        turnCounter: 1,
        limit: 1,
      },
    );

    expect(
      harness.recallStateRepository.load(COGNITION_RECALL_SCOPE_KEY)?.activeHandles.length,
    ).toBeGreaterThan(0);
    expect(
      audienceBResult.evidence.some((item) => item.provenance?.episodeId === privateEpisode.id),
    ).toBe(true);
    expect(harness.recallStateRepository.load(audienceA)).toBeNull();
    expect(harness.recallStateRepository.load(audienceB)).toBeNull();

    const labeledPrivate = await harness.retrievalPipeline.recallEpisodesForCognition("Atlas", {
      ...cognitionRecallOptions(audienceB),
      turnCounter: 1,
      limit: 3,
      entityTerms: ["Atlas"],
    });

    expect(
      labeledPrivate.episodes.find((item) => item.episode.id === privateEpisode.id)
        ?.disclosureLabel,
    ).toMatchObject({
      disclosureClass: "relationship_private",
      privateToEntityIds: [audienceA],
    });

    const publicEpisode = createEpisodeFixture(
      {
        title: "Atlas visibility changes",
        narrative: "This public handle will become private before rehydration.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        significance: 0.1,
        created_at: 900,
        updated_at: 900,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(publicEpisode);
    seedEpisodeHandle(harness, COGNITION_RECALL_SCOPE_KEY, publicEpisode.id);
    await harness.episodicRepository.update(publicEpisode.id, {
      audience_entity_id: audienceA,
      shared: false,
    });

    const publicResult = await harness.retrievalPipeline.recallEpisodesForCognition("quiet turn", {
      ...cognitionRecallOptions(audienceB),
      turnCounter: 2,
      limit: 1,
    });

    expect(
      publicResult.evidence.some((item) => item.provenance?.episodeId === publicEpisode.id),
    ).toBe(true);

    const updatedPrivate = await harness.retrievalPipeline.recallEpisodesForCognition(
      "Atlas current",
      {
        ...cognitionRecallOptions(audienceB),
        turnCounter: 3,
        limit: 3,
      },
    );
    expect(
      updatedPrivate.episodes.find((item) => item.episode.id === publicEpisode.id)?.disclosureLabel,
    ).toMatchObject({
      disclosureClass: "relationship_private",
      privateToEntityIds: [audienceA],
    });
  });

  it("labels warm semantic-edge handles with private target node sources", async () => {
    harness = await createHarness();
    const alice = createEntityId();
    const bob = createEntityId();
    const publicEpisode = createEpisodeFixture(
      {
        title: "Public semantic edge evidence",
        tags: ["Atlas"],
        audience_entity_id: null,
        shared: true,
      },
      [1, 0, 0, 0],
    );
    const privateEpisode = createEpisodeFixture(
      {
        title: "Alice private semantic target",
        tags: ["Atlas"],
        audience_entity_id: alice,
        shared: false,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(publicEpisode);
    await harness.episodicRepository.createEpisode(privateEpisode);
    const root = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Public semantic root",
          source_episode_ids: [publicEpisode.id],
        },
        [1, 0, 0, 0],
      ),
    );
    const privateSupport = await harness.semanticNodeRepository.insert(
      createSemanticNodeFixture(
        {
          label: "Alice private warm support",
          description: "Private target node text must carry the private source label.",
          source_episode_ids: [privateEpisode.id],
        },
        [0, 1, 0, 0],
      ),
    );
    const edge = harness.semanticEdgeRepository.addEdge({
      from_node_id: root.id,
      to_node_id: privateSupport.id,
      relation: "supports",
      confidence: 0.8,
      evidence_episode_ids: [publicEpisode.id],
      created_at: 1_000_000,
      last_verified_at: 1_000_000,
    });
    seedRecallHandles({
      harness,
      scopeKey: COGNITION_RECALL_SCOPE_KEY,
      activeHandles: [
        createStateHandle({
          source: "semantic_edge",
          edgeId: edge.id,
          nodeId: privateSupport.id,
        }),
      ],
    });

    const result = await harness.retrievalPipeline.recallEpisodesForCognition(
      "warm semantic idle",
      {
        ...cognitionRecallOptions(bob),
        turnCounter: 2,
        limit: 1,
        minSimilarity: 0.99,
      },
    );
    const warmEdge = result.evidence.find(
      (item) => item.source === "warm_recall" && item.provenance?.edgeId === edge.id,
    );

    expect(warmEdge?.text).toContain(
      `${root.id} --supports--> ${privateSupport.id}: Alice private warm support`,
    );
    expect(warmEdge?.source_episode_ids).toEqual([privateEpisode.id, publicEpisode.id]);
    expect(warmEdge?.disclosureLabel).toEqual({
      disclosureClass: "relationship_private",
      originAudienceEntityIds: [alice],
      privateToEntityIds: [alice],
      publicToEntityIds: [],
    });
  });

  it("leaves the working memory schema untouched", () => {
    const workingMemory = createWorkingMemory(DEFAULT_SESSION_ID, NOW_MS);

    expect(Object.keys(workingMemory)).not.toEqual(
      expect.arrayContaining(["recall_state", "activeEvidenceIds", "warmEvidence"]),
    );
    expect(
      workingMemorySchema.safeParse({
        ...workingMemory,
        recall_state: {},
      }).success,
    ).toBe(false);
  });

  it("survives session rotation when an audience entity id is present", async () => {
    harness = await createHarness();
    const audienceA = createEntityId();
    const firstSession = testSessionId("sess_aaaaaaaaaaaaaaaa" as SessionId);
    const secondSession = testSessionId("sess_bbbbbbbbbbbbbbbb" as SessionId);
    const episode = createEpisodeFixture(
      {
        title: "Atlas audience continuity",
        narrative: "Audience-keyed recall should survive session rotation.",
        participants: ["Atlas"],
        tags: ["Atlas"],
        audience_entity_id: audienceA,
        shared: false,
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);
    await insertDistractors(harness);
    seedEpisodeHandle(harness, audienceA, episode.id);

    expect(harness.recallStateRepository.load(firstSession)).toBeNull();

    const second = await harness.retrievalPipeline.searchWithContextForDisclosure(
      "unrelated recall",
      {
        audienceEntityId: audienceA,
        sessionId: secondSession,
        turnCounter: 1,
        limit: 1,
      },
    );

    expect(
      second.evidence.some(
        (item) => item.source === "warm_recall" && item.provenance?.episodeId === episode.id,
      ),
    ).toBe(true);
    expect(harness.recallStateRepository.load(audienceA)?.lastRefreshTurn).toBe(2);
  });

  it("carries Maya denial evidence across session rotation without storing text", async () => {
    harness = await createHarness();
    const tomAudience = createEntityId();
    const firstSession = testSessionId("sess_aaaaaaaaaaaaaaaa" as SessionId);
    const secondSession = testSessionId("sess_bbbbbbbbbbbbbbbb" as SessionId);
    const mayaTurn = "Maya is my partner. She's making elaborate ramen tonight.";
    const denialTurn = "My partner isn't Maya. I never said that.";
    const episode = createEpisodeFixture(
      {
        title: "Maya ramen source episode",
        narrative: "Tom said Maya is his partner and that she is making elaborate ramen tonight.",
        participants: ["Maya"],
        tags: ["Maya"],
        audience_entity_id: tomAudience,
        shared: false,
        significance: 0.1,
        created_at: 1_000,
        updated_at: 1_000,
      },
      [1, 0, 0, 0],
    );
    await harness.episodicRepository.createEpisode(episode);

    const first = await harness.retrievalPipeline.searchWithContextForDisclosure(mayaTurn, {
      audienceEntityId: tomAudience,
      sessionId: firstSession,
      turnCounter: 1,
      limit: 1,
      minSimilarity: 0.1,
    });

    expect(
      first.evidence.some(
        (item) => item.source === "episode" && item.provenance?.episodeId === episode.id,
      ),
    ).toBe(true);
    expect(harness.recallStateRepository.load(firstSession)).toBeNull();

    await insertDistractors(harness, { prefix: "Denial" });

    const denial = await harness.retrievalPipeline.searchWithContextForDisclosure(denialTurn, {
      audienceEntityId: tomAudience,
      sessionId: secondSession,
      turnCounter: 2,
      limit: 1,
      minSimilarity: 0.1,
    });
    const mayaEvidence = denial.evidence.find(
      (item) =>
        item.provenance?.episodeId === episode.id &&
        (item.source === "episode" ||
          item.source === "raw_stream" ||
          item.source === "warm_recall"),
    );
    const state = harness.recallStateRepository.load(tomAudience);
    const serializedState = loadSerializedState(harness, tomAudience);
    const stringValues = collectStringValues(serializedState);

    expect(mayaEvidence?.provenance?.episodeId).toBe(episode.id);
    expect(
      state?.activeHandles.some(
        (item) => item.handle.source === "episode" && item.handle.episodeId === episode.id,
      ),
    ).toBe(true);
    expect(collectKeys(serializedState)).not.toEqual(
      expect.arrayContaining(["text", "summary", "description", "content", "belief", "claim"]),
    );
    expect(stringValues).not.toEqual(
      expect.arrayContaining([mayaTurn, denialTurn, episode.title, episode.narrative]),
    );
  });
});
