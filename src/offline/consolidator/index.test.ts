import { afterEach, describe, expect, it, vi } from "vitest";

import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import {
  buildRecordEvidenceLedger,
  createRecordEvidenceFixture,
} from "../../cognition/record-evidence-test-support.js";
import { withRetrievedRecordEvidence } from "../../cognition/record-evidence.js";
import { summarizeRetrievedEpisodes } from "../../cognition/deliberation/prompt/retrieval.js";
import {
  INHERITED_CORRECTION_GUIDANCE,
  MAX_EVIDENCE_ANNOTATION_CHARS,
  MAX_EVIDENCE_ANNOTATIONS_PER_RECORD,
  withEpisodeEvidenceContext,
} from "../../memory/common/episode-evidence.js";
import { SourceStreamAudienceDisclosureResolver } from "../../memory/common/source-stream-audience-disclosure.js";
import {
  buildConsolidationCoverageHash,
  isEpisodeAccessVisible,
  type EpisodeStatsPatch,
} from "../../memory/episodic/index.js";
import { RecordCorrectionService } from "../../memory/lifecycle-ops/correct-record.js";
import { memoryDisclosureLabelFromEpisodeAccess } from "../../retrieval/index.js";
import { SessionsRepository } from "../../sessions/index.js";
import { StreamWriter } from "../../stream/index.js";
import { createEpisodicGetTool } from "../../tools/internal/episodic-get.js";
import {
  createConsolidationFamilyId,
  createSessionId,
  createStreamEntryId,
  DEFAULT_SESSION_ID,
  parseEntityId,
  parseEpisodeId,
  type EpisodeId,
  type StreamEntryId,
} from "../../util/ids.js";
import { ManualClock } from "../../util/clock.js";
import {
  MEMORY_SOURCE_LANGUAGE_GUIDANCE,
  renderSelfReferenceNoteLines,
  SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE,
} from "../../util/self-memory-voice.js";

import {
  createEpisodeFixture,
  createOfflineTestHarness,
  TestEmbeddingClient,
  type OfflineTestHarness,
} from "../test-support.js";
import { recordTestAnnotation, insertMalformedTestAnnotations } from "../evidence-test-support.js";
import { ConsolidatorProcess } from "./index.js";
import { migrationRowText } from "../../../scripts/embedding-migration/inventory.js";

const CONSOLIDATION_TOOL_NAME = "EmitConsolidation";
const FAMILY_CORRECTIONS_HEADING = "Family corrections:";
const RAW_FAMILY_HEADING = "Raw family evidence:";

function promptRows(prompt: string) {
  return prompt
    .split("\n")
    .filter((line) => line.startsWith("{"))
    .map((line) => JSON.parse(line));
}

function createConsolidationResponse(title: string, narrative: string) {
  return {
    text: "",
    input_tokens: 20,
    output_tokens: 15,
    stop_reason: "tool_use" as const,
    tool_calls: [
      {
        id: "toolu_1",
        name: CONSOLIDATION_TOOL_NAME,
        input: { title, narrative },
      },
    ],
  };
}

function createProcess(harness: OfflineTestHarness) {
  return new ConsolidatorProcess({
    episodicRepository: harness.episodicRepository,
    registry: harness.registry,
  });
}

async function recordSelfCorrection(
  h: OfflineTestHarness,
  targetId: EpisodeId,
  evidenceId: EpisodeId | StreamEntryId,
  note: string,
  span?: string,
) {
  const entryIndex = h.createContext().entryIndex!;
  await new RecordCorrectionService({
    ...h,
    entryIndex,
    sourceStreamAudienceDisclosureResolver: new SourceStreamAudienceDisclosureResolver({
      dataDir: h.tempDir,
      entryIndex,
      entityRepository: h.entityRepository,
      sessionsRepository: new SessionsRepository({ db: h.db }),
    }),
  }).correct(
    {
      target_id: targetId,
      correction_note: note,
      corrects_span: span,
      evidence: [{ id: evidenceId, basis: "own_read" }],
    },
    {
      path: "tool",
      turnOrigin: "autonomous",
      turnId: "synthetic-wake",
      streamWriter: h.streamWriter,
    },
  );
}

function consolidationEmbeddingText(
  title: string,
  narrative: string,
  tags = ["planning"],
  participants = ["team"],
): string {
  return `${title}\n${narrative}\n${tags.join(" ")}\n${participants.join(" ")}`;
}

function consolidationCoverageHashForTest(sourceStreamIds: readonly string[]): string {
  return buildConsolidationCoverageHash([...sourceStreamIds, "consolidation_policy_version:1"]);
}

function unitVector(degrees: number): number[] {
  const radians = (degrees * Math.PI) / 180;
  return [Math.cos(radians), Math.sin(radians), 0, 0];
}

describe("consolidator process", () => {
  const cleanup: Array<() => Promise<void>> = [];
  const [firstVector, secondVector, thirdVector] = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
  ];

  async function seedFamilies(
    vectors = [firstVector!],
    membersPerFamily = 2,
    extraMerges = vectors.length,
  ) {
    const clock = new ManualClock(1_000_000);
    const llm = new FakeLLMClient({
      responses: Array.from({ length: vectors.length + extraMerges }, (_, index) =>
        createConsolidationResponse(`Version ${index}`, `Synthetic narrative ${index}.`),
      ),
    });
    const h = await createOfflineTestHarness({
      clock,
      llmClient: llm,
      configOverrides: { offline: { consolidator: { maxClustersPerRun: vectors.length } } },
    });
    cleanup.push(h.cleanup);
    for (const vector of vectors) {
      for (let index = 0; index < membersPerFamily; index += 1) {
        await h.episodicRepository.createEpisode(createEpisodeFixture({ shared: true }, vector));
      }
    }
    const process = createProcess(h);
    const initial = await process.run(h.createContext(), { dryRun: false });
    expect(initial.errors).toEqual([]);
    expect(initial.changes).toHaveLength(vectors.length);
    const families = h.episodicRepository.listConsolidationFamilies();
    return {
      h,
      process,
      clock,
      llm,
      families,
      remergeOptions: { params: { remergeFamilyIds: families.map((family) => family.family_id) } },
    };
  }

  afterEach(async () => {
    while (cleanup.length > 0) {
      await cleanup.pop()?.();
    }
  });

  it("rebuilds a named replacement from its members and keeps the previous version's latest stats", async () => {
    const {
      h,
      process,
      clock,
      families: [family],
      remergeOptions,
    } = await seedFamilies();
    const repo = h.episodicRepository;
    const priorId = family!.current_version_episode_id;
    const [earlyMember, lateMember] = repo.listConsolidationMembers(family!.family_id);
    const earlySpan = { start_time: 950_000, end_time: 951_000 };
    const lateSpan = { start_time: 997_000, end_time: 999_000 };
    const confidence = 0.6;
    const significance = 0.83;
    const emotionalArc = {
      start: { valence: -0.5, arousal: 0.3 },
      peak: { valence: -0.7, arousal: 0.6 },
      end: { valence: -0.2, arousal: 0.25 },
      dominant_emotion: null,
    };
    await repo.update(earlyMember!.raw_episode_id, {
      ...earlySpan,
      confidence,
      emotional_arc: emotionalArc,
    });
    await repo.update(lateMember!.raw_episode_id, { ...lateSpan, significance });
    const step = 10_000;
    clock.advance(step);
    await repo.update(priorId, { ...lateSpan, significance: 0.35, confidence: 0.75 });
    const memberFields = {
      start_time: earlySpan.start_time,
      end_time: lateSpan.end_time,
      significance,
      confidence,
      emotional_arc: emotionalArc,
    };
    const metrics = {
      retrieval_count: 21,
      use_count: 7,
      last_retrieved: clock.now(),
      win_rate: 0.52,
      tier: "T4",
      promoted_at: 970_000,
      promoted_from: "reflector",
      last_decayed_at: 996_000,
      heat_multiplier: 0.61,
      valence_mean: -0.5,
    } satisfies EpisodeStatsPatch;
    repo.updateStats(priorId, {
      ...metrics,
      gist: "Old text gist",
      gist_generated_at: clock.now(),
    });
    const plannedAt = clock.advance(step);
    const plan = await process.plan(h.createContext(), remergeOptions);
    expect(plan.items[0]?.inherited_tier).toBe(metrics.tier);
    expect(plan.items[0]?.merged_episode).toMatchObject({
      ...memberFields,
      created_at: plannedAt,
      updated_at: plannedAt,
    });
    const writtenAt = clock.advance(step);
    repo.updateStats(priorId, {
      retrieval_count: metrics.retrieval_count + 1,
      last_retrieved: clock.now(),
    });
    const result = await process.apply(h.createContext(), plan);
    expect(result.errors).toEqual([]);
    expect(result.changes).toHaveLength(1);
    const nextId = repo.getConsolidationFamily(family!.family_id)!.current_version_episode_id;
    expect(nextId).not.toBe(priorId);
    expect(await repo.get(nextId)).toMatchObject({
      ...memberFields,
      created_at: writtenAt,
      updated_at: writtenAt,
    });
    const previousStats = repo.getStats(priorId)!;
    expect(repo.getStats(nextId)).toEqual({
      ...previousStats,
      episode_id: nextId,
      gist: null,
      gist_generated_at: null,
    });
  });

  it.each(["audited note", "self-correction"] as const)(
    "keeps public members from making the text public when an older version's %s is private",
    async (kind) => {
      const {
        h,
        process,
        llm,
        families: [family],
        remergeOptions,
      } = await seedFamilies(undefined, 2, 2);
      const repo = h.episodicRepository;
      const olderId = family!.current_version_episode_id;
      expect((await process.run(h.createContext(), remergeOptions)).changes).toHaveLength(1);
      const audience = h.entityRepository.add({
        id: parseEntityId("ent_bbbbbbbbbbbbbbbb"),
        canonicalName: "Confirmed participant",
      }).id;
      const note = "An audited detail from a private record.";
      if (kind === "audited note") {
        await repo.update(olderId, { audience_entity_id: audience, shared: false });
        recordTestAnnotation(h.identityEventRepository, olderId, note);
      } else {
        const evidence = await repo.createEpisode(
          createEpisodeFixture(
            {
              audience_entity_id: audience,
              shared: false,
            },
            secondVector,
          ),
        );
        await recordSelfCorrection(h, olderId, evidence.id, note);
        expect((await repo.get(olderId, { includeArchived: true }))?.shared).toBe(true);
      }
      const plan = await process.plan(h.createContext(), remergeOptions);
      expect(plan.errors).toEqual([]);
      expect(String(llm.requests[2]?.messages[0]?.content)).toContain(note);
      expect(plan.items[0]?.merged_episode).toMatchObject({
        shared: false,
        origin_audience_entity_ids: [audience],
      });
      expect((await process.apply(h.createContext(), plan)).changes).toHaveLength(1);
      const replacement = await repo.get(
        repo.getConsolidationFamily(family!.family_id)!.current_version_episode_id,
      );
      expect(replacement?.shared).toBe(false);
    },
  );

  it("uses the disclosure of a self-correction in the first merge's raw evidence", async () => {
    const llm = new FakeLLMClient({
      responses: [createConsolidationResponse("Initial version", "A synthetic consolidation.")],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const repo = h.episodicRepository;
    const audience = h.entityRepository.add({ canonicalName: "Private witness" }).id;
    const target = await repo.createEpisode(createEpisodeFixture({ shared: true }, firstVector));
    await repo.createEpisode(createEpisodeFixture({ shared: true }, firstVector));
    const evidence = await repo.createEpisode(
      createEpisodeFixture({ audience_entity_id: audience, shared: false }, secondVector),
    );
    const note = "A correction supported by a private witness.";
    await recordSelfCorrection(h, target.id, evidence.id, note);
    const plan = await createProcess(h).plan(h.createContext());
    expect(plan.errors).toEqual([]);
    expect(plan.items[0]?.merged_episode).toMatchObject({
      shared: false,
      origin_audience_entity_ids: [audience],
    });
    const prompt = String(llm.requests[0]?.messages[0]?.content);
    expect(prompt).not.toContain(FAMILY_CORRECTIONS_HEADING);
    expect(promptRows(prompt).find((row) => row.id === target.id)).toMatchObject({
      annotations: [{ text: note }],
    });
  });

  it("keeps a correction's outside stream audience out of a merge and re-merge", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse("Initial version", "A first consolidation."),
        createConsolidationResponse("Revised version", "A revised consolidation."),
      ],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const repo = h.episodicRepository;
    const targetAudience = h.entityRepository.add({ canonicalName: "Target room" });
    const outsideAudience = h.entityRepository.add({ canonicalName: "Outside room" });
    const access = { origin_audience_entity_ids: [targetAudience.id], shared: false };
    const target = await repo.createEpisode(createEpisodeFixture(access, firstVector));
    await repo.createEpisode(createEpisodeFixture(access, firstVector));
    const writer = new StreamWriter({
      dataDir: h.tempDir,
      entryIndex: h.createContext().entryIndex!,
      sessionId: createSessionId(),
      clock: h.clock,
    });
    const evidence = await writer.append({
      kind: "user_msg",
      audience: outsideAudience.canonical_name,
      content: "An observation from another conversation.",
    });
    writer.close();
    const note = "The observation needed qualification.";
    await recordSelfCorrection(h, target.id, evidence.id, note);

    const process = createProcess(h);
    const initial = await process.run(h.createContext(), {});
    expect(initial.errors).toEqual([]);
    expect(initial.changes).toHaveLength(1);
    const family = repo.listConsolidationFamilies()[0]!;
    const remerge = await process.run(h.createContext(), {
      params: { remergeFamilyIds: [family.family_id] },
    });
    expect(remerge.errors).toEqual([]);
    expect(remerge.changes).toHaveLength(1);
    const replacement = repo.getConsolidationFamily(family.family_id)!;
    expect(replacement.current_version_episode_id).not.toBe(family.current_version_episode_id);
    for (const version of [family, replacement]) {
      const merged = (await repo.get(version.current_version_episode_id, {
        includeArchived: true,
      }))!;
      expect(merged).toMatchObject(access);
      expect(memoryDisclosureLabelFromEpisodeAccess(merged).disclosureClass).toBe(
        "relationship_private",
      );
      expect(isEpisodeAccessVisible(merged, outsideAudience.id)).toBe(false);
    }
    expect(llm.requests).toHaveLength(2);
    for (const request of llm.requests) {
      expect(String(request.messages[0]?.content)).toContain(note);
    }
    expect(promptRows(String(llm.requests[0]?.messages[0]?.content))).toContainEqual(
      expect.objectContaining({
        id: target.id,
        annotations: [
          expect.objectContaining({
            disclosure_label: expect.objectContaining({
              disclosure_class: "unknown",
              origin_audience_entity_ids: [targetAudience.id],
            }),
          }),
        ],
      }),
    );
  });

  it.each(["origin", "private-to"] as const)(
    "fails closed when a correction names an outside %s audience in planning and apply",
    async (field) => {
      const llm = new FakeLLMClient({
        responses: [createConsolidationResponse("Corrected version", "A corrected consolidation.")],
      });
      const h = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(h.cleanup);
      const repo = h.episodicRepository;
      const audience = h.entityRepository.add({ canonicalName: "Family audience" }).id;
      const outsider = h.entityRepository.add({ canonicalName: "Outside audience" }).id;
      const access = { audience_entity_id: audience, shared: false };
      const target = await repo.createEpisode(createEpisodeFixture(access, firstVector));
      await repo.createEpisode(createEpisodeFixture(access, firstVector));
      const evidence = await repo.createEpisode(
        createEpisodeFixture({ ...access, audience_entity_id: outsider }, secondVector),
      );
      await recordSelfCorrection(h, target.id, evidence.id, "A correction from another room.");

      const fieldWithoutOutsider =
        field === "origin" ? "privateToEntityIds" : "originAudienceEntityIds";
      const annotations = h.identityEventRepository.listAnnotationsForTargets.bind(
        h.identityEventRepository,
      );
      const readAnnotations = vi
        .spyOn(h.identityEventRepository, "listAnnotationsForTargets")
        .mockImplementation((targets) =>
          annotations(targets).map((record) => ({
            ...record,
            annotations: record.annotations.map((annotation) => {
              const correction = annotation.self_correction;
              if (correction === undefined) return annotation;
              return {
                ...annotation,
                self_correction: {
                  ...correction,
                  disclosure_label: {
                    ...correction.disclosure_label,
                    [fieldWithoutOutsider]: [audience],
                  },
                },
              };
            }),
          })),
        );

      const process = createProcess(h);
      const plan = await process.plan(h.createContext());
      expect(plan.errors).toEqual([]);
      expect(plan.items).toHaveLength(1);
      const item = plan.items[0]!;
      expect(memoryDisclosureLabelFromEpisodeAccess(item.merged_episode).disclosureClass).toBe(
        "unknown",
      );
      // Older plans converted the combined label using only its origins.
      item.merged_episode.origin_audience_entity_ids =
        field === "origin" ? [audience, outsider] : [audience];
      if (field === "origin") readAnnotations.mockReturnValue([]);

      const result = await process.apply(h.createContext(), plan);
      expect(result.errors).toEqual([]);
      expect(result.changes).toHaveLength(1);
      const merged = (await repo.get(item.merged_episode.id))!;
      expect(memoryDisclosureLabelFromEpisodeAccess(merged).disclosureClass).toBe("unknown");
      expect(isEpisodeAccessVisible(merged, audience)).toBe(false);
      expect(isEpisodeAccessVisible(merged, outsider)).toBe(false);
    },
  );

  it("reports a mixed family in a saved plan and applies the families before and after it", async () => {
    const vectors = [firstVector, secondVector, thirdVector];
    const llm = new FakeLLMClient({
      responses: vectors.map((_, index) =>
        createConsolidationResponse(`Version ${index}`, `Synthetic narrative ${index}.`),
      ),
    });
    const h = await createOfflineTestHarness({
      llmClient: llm,
      configOverrides: { offline: { consolidator: { maxClustersPerRun: vectors.length } } },
    });
    cleanup.push(h.cleanup);
    const repo = h.episodicRepository;
    const audience = h.entityRepository.add({ canonicalName: "Audience one" }).id;
    const outsider = h.entityRepository.add({ canonicalName: "Audience two" }).id;
    for (const vector of vectors) {
      const access = { audience_entity_id: audience, shared: false };
      await repo.createEpisode(createEpisodeFixture(access, vector));
      await repo.createEpisode(createEpisodeFixture(access, vector));
    }
    const process = createProcess(h);
    const plan = await process.plan(h.createContext());
    expect(plan.items).toHaveLength(vectors.length);
    const [first, mixed, last] = plan.items;
    // Reproduce an older plan that admitted both audiences without changing its lineage.
    await repo.update(mixed!.source_episode_ids[0]!, { origin_audience_entity_ids: [outsider] });
    mixed!.merged_episode.origin_audience_entity_ids = [audience, outsider];

    const context = h.createContext();
    const result = await process.apply(context, plan);
    expect(result.errors).toMatchObject([
      { code: "CONSOLIDATOR_PLAN_INVALID", target_id: mixed!.family_id },
    ]);
    expect(result.changes.map((change) => change.targets.family_id)).toEqual([
      first!.family_id,
      last!.family_id,
    ]);
    expect(h.auditLog.list({ run_id: context.runId }).map((row) => row.targets.familyId)).toEqual([
      last!.family_id,
      first!.family_id,
    ]);
    expect(repo.getConsolidationFamily(mixed!.family_id)).toBeNull();
    expect(await repo.get(mixed!.merged_episode.id, { includeArchived: true })).toBeNull();
  });

  it.each(["membership", "raw body"] as const)(
    "reports a named plan with changed %s and applies the families before and after it",
    async (drift) => {
      const { h, process, families, remergeOptions } = await seedFamilies([
        firstVector!,
        secondVector!,
        thirdVector!,
      ]);
      const repo = h.episodicRepository;
      const plan = await process.plan(h.createContext(), remergeOptions);
      const [first, stale, last] = plan.items;
      const staleRawId = stale!.source_episode_ids[0]!;
      if (drift === "membership") {
        h.db
          .prepare("DELETE FROM consolidation_members WHERE family_id = ? AND raw_episode_id = ?")
          .run(stale!.family_id, staleRawId);
      } else {
        const getMany = repo.getMany.bind(repo);
        vi.spyOn(repo, "getMany").mockImplementation(async (ids) =>
          (await getMany(ids)).filter((episode) => episode.id !== staleRawId),
        );
      }

      const context = h.createContext();
      const result = await process.apply(context, plan);
      expect(result.errors).toMatchObject([{ target_id: stale!.family_id }]);
      expect(result.changes.map((change) => change.targets.family_id)).toEqual([
        first!.family_id,
        last!.family_id,
      ]);
      expect(h.auditLog.list({ run_id: context.runId }).map((row) => row.targets.familyId)).toEqual(
        [last!.family_id, first!.family_id],
      );
      expect(repo.getConsolidationFamily(stale!.family_id)?.current_version_episode_id).toBe(
        families[1]!.current_version_episode_id,
      );
    },
  );

  it.each([
    {
      limit: "count",
      members: 2,
      notes: MAX_EVIDENCE_ANNOTATIONS_PER_RECORD + 1,
      text: "Short correction.",
    },
    { limit: "text", members: 2, notes: 1, text: "字".repeat(MAX_EVIDENCE_ANNOTATION_CHARS + 1) },
    { limit: "record", members: 2, notes: 2, text: "\u0000".repeat(MAX_EVIDENCE_ANNOTATION_CHARS) },
    {
      limit: "prompt",
      members: 8,
      notes: MAX_EVIDENCE_ANNOTATIONS_PER_RECORD,
      text: "字".repeat(MAX_EVIDENCE_ANNOTATION_CHARS),
    },
  ])(
    "refuses a family before calling the model when a correction exceeds the $limit limit",
    async ({ members, notes, text }) => {
      const {
        h,
        process,
        families: [family],
        remergeOptions,
        llm,
      } = await seedFamilies(undefined, members);
      for (const member of h.episodicRepository.listConsolidationMembers(family!.family_id)) {
        for (let index = 0; index < notes; index += 1) {
          recordTestAnnotation(h.identityEventRepository, member.raw_episode_id, text);
        }
      }
      const plan = await process.plan(h.createContext(), remergeOptions);
      expect(plan.items).toEqual([]);
      expect(plan.errors).toMatchObject([
        {
          code: "EVIDENCE_ANNOTATIONS_INCOMPLETE",
          target_id: family!.family_id,
        },
      ]);
      expect(plan.budget_exhausted).toBe(false);
      expect(llm.requests).toHaveLength(1);
    },
  );

  it("keeps the current version's own slots and renders a multi-target event once", async () => {
    const {
      h,
      families: [family],
    } = await seedFamilies();
    const currentId = family!.current_version_episode_id;
    const [member] = h.episodicRepository.listConsolidationMembers(family!.family_id);
    const memberId = member!.raw_episode_id;
    const targetIds = [currentId, memberId];
    const both = "A correction recorded against both versions of the evidence.";
    const own = "A correction recorded against the current version.";
    const inherited = "A correction recorded against the member.";
    const eventId = createStreamEntryId();
    for (const id of targetIds) {
      h.identityEventRepository.record({
        record_type: "episode",
        record_id: id,
        action: "synthetic_operator_audit",
        provenance: { kind: "manual" },
        ts: 1_000,
        new_value: {
          stream_entry_id: eventId,
          annotation: { event: "episode_annotation", target_ids: targetIds, correction: both },
        },
      });
    }
    recordTestAnnotation(h.identityEventRepository, currentId, own, { ts: 2_000 });
    recordTestAnnotation(h.identityEventRepository, memberId, "Older inherited correction.", {
      ts: 3_000,
    });
    recordTestAnnotation(h.identityEventRepository, memberId, inherited, { ts: 4_000 });

    const episode = (await h.episodicRepository.get(currentId))!;
    const fixture = createRecordEvidenceFixture();
    const recalled = await withRetrievedRecordEvidence(h, {
      episodes: [{ ...fixture.episodes[0]!, episode }],
    });
    const source = { record_type: "episode", record_id: memberId };
    const attachedTo = { record_type: "episode", record_id: currentId };
    expect(recalled.episodes[0]?.episode).toMatchObject({
      evidence_context: {
        inherited_correction_guidance: INHERITED_CORRECTION_GUIDANCE,
        annotations: [
          { text: own },
          { text: both, target_ids: targetIds },
          { text: inherited, original_record: source, attached_to: attachedTo },
        ],
        annotations_omitted: 1,
      },
    });
    const rendered = summarizeRetrievedEpisodes("Recall", recalled.episodes);
    expect(rendered).toContain(INHERITED_CORRECTION_GUIDANCE);
    expect(rendered).toContain(`"attached_to":${JSON.stringify(attachedTo)}`);
    expect(rendered).toContain(`"original_record":${JSON.stringify(source)}`);
  });

  it.each([false, true])(
    "persists byte-identical migration input from the real writer with inline legacy lines (copied=%s)",
    async (copied) => {
      const legacy =
        "I corrected the report. OUTCOME fp=legacy-correction decision=filter-by-author";
      const synthesized = `The report was corrected.${copied ? `\n${legacy}` : ""}`;
      const client = new TestEmbeddingClient();
      const spy = vi.spyOn(client, "embed");
      const harness = await createOfflineTestHarness({
        embeddingClient: client,
        llmClient: new FakeLLMClient({
          responses: [createConsolidationResponse("Reporting correction", synthesized)],
        }),
      });
      cleanup.push(harness.cleanup);
      for (const [index, narrative] of [legacy, "The correction was verified."].entries()) {
        await harness.episodicRepository.createEpisode(
          createEpisodeFixture(
            {
              narrative,
              created_at: 10_000 + index,
              updated_at: 10_000 + index,
            },
            [0, 1, 0, 0],
          ),
        );
      }
      const result = await createProcess(harness).run(harness.createContext(), { dryRun: false });
      expect(result.errors).toEqual([]);
      const family = harness.episodicRepository.listConsolidationFamilies()[0]!;
      const stored = await harness.episodicRepository.get(family.current_version_episode_id);
      expect(await withEpisodeEvidenceContext(harness, [stored!])).toEqual([stored]);
      expect(spy).toHaveBeenCalledTimes(1);
      expect(stored?.consolidation_embedding_input?.synthesized_narrative).toBe(synthesized);
      expect(migrationRowText("episodes", stored!)).toBe(spy.mock.calls[0]![0]);
      const serialized = JSON.parse(JSON.stringify(stored));
      expect(migrationRowText("episodes", serialized)).toBe(spy.mock.calls[0]![0]);
    },
  );

  it("creates a family version, hides covered raws without archiving them, and supports reversal", async () => {
    const outcomeLine = "OUTCOME fp=consolidation-receipt role=planner tenant=tenant_42";
    const decisionLine = "decision=create";
    const ticketActionLine = "ticket=AININJAS-1187 action=created";
    const teamsCardLine = "action=teams_card";
    const uncheckedMergedNarrative = [
      "The team merged two overlapping planning notes into one grounded summary.",
      "decision=create:ticket",
      ticketActionLine,
    ].join("\n");
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse("Merged planning incident", uncheckedMergedNarrative),
        createConsolidationResponse("Merged planning incident", uncheckedMergedNarrative),
      ],
    });
    const embeddingClient = new TestEmbeddingClient();
    const embedSpy = vi.spyOn(embeddingClient, "embed");
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      embeddingClient,
    });
    cleanup.push(harness.cleanup);

    const first = createEpisodeFixture(
      {
        title: "Sprint planning note",
        narrative: [
          "The team planned the sprint and listed the deploy checklist.",
          outcomeLine,
          ticketActionLine,
        ].join("\n"),
        tags: ["planning", "deploy"],
        created_at: 10_000,
        updated_at: 10_000,
      },
      [0, 1, 0, 0],
    );
    const second = createEpisodeFixture(
      {
        title: "Sprint planning follow-up",
        narrative: [
          "The same planning session captured the deploy checklist again.",
          decisionLine,
          teamsCardLine,
          ticketActionLine,
        ].join("\n"),
        tags: ["planning", "deploy"],
        created_at: 20_000,
        updated_at: 20_000,
      },
      [0, 0.99, 0, 0],
    );

    await harness.episodicRepository.createEpisode(first);
    await harness.episodicRepository.createEpisode(second);
    harness.episodicRepository.updateStats(first.id, {
      tier: "T2",
    });

    const process = createProcess(harness);

    const dryRun = await process.run(harness.createContext(), {
      dryRun: true,
    });
    expect(dryRun.changes).toHaveLength(1);
    expect(llm.requests[0]?.max_tokens).toBe(8_000);
    expect(llm.requests[0]?.tool_choice).toEqual({
      type: "tool",
      name: CONSOLIDATION_TOOL_NAME,
    });
    expect(String(llm.requests[0]?.messages[0]?.content ?? "")).toContain(
      "Messages with kind agent_msg are your own; write your own actions, statements, and decisions in first person; refer to every other sender by name or stable handle.",
    );
    expect(String(llm.requests[0]?.messages[0]?.content ?? "")).toContain(
      "I treat first-person references inside another participant's message as referring to that participant. When I retell what they said about themselves, I name that participant and preserve who did or experienced what. I preserve the subject of every source statement when merging episodes.",
    );
    expect((await harness.episodicRepository.listAll()).map((episode) => episode.id)).toEqual([
      second.id,
      first.id,
    ]);

    const result = await process.run(harness.createContext(), {
      dryRun: false,
    });
    expect(result.errors).toEqual([]);
    expect(result.tokens_used).toBe(35);

    const family = harness.episodicRepository.listConsolidationFamilies()[0];
    const members = harness.episodicRepository.listConsolidationMembers(family!.family_id);
    const merged = await harness.episodicRepository.get(family!.current_version_episode_id);

    expect(merged).toMatchObject({
      title: "Merged planning incident",
      episode_kind: "consolidation_version",
      consolidation_family_id: family!.family_id,
      consolidation_coverage_hash: family!.coverage_hash,
    });
    expect(merged?.lineage.derived_from).toEqual([first.id, second.id]);
    expect(merged?.lineage.supersedes).toEqual([first.id, second.id]);
    expect(merged?.narrative.split(/\r\n|\n|\r/u)).toEqual([
      "The team merged two overlapping planning notes into one grounded summary.",
      "decision=create:ticket",
      ticketActionLine,
      outcomeLine,
      decisionLine,
      teamsCardLine,
    ]);
    expect(embedSpy).toHaveBeenCalledTimes(2);
    expect(embedSpy).toHaveBeenNthCalledWith(
      2,
      [
        "Merged planning incident",
        "The team merged two overlapping planning notes into one grounded summary.",
        outcomeLine,
        "planning deploy",
        "team",
      ].join("\n"),
    );
    expect(members.map((member) => member.raw_episode_id).sort()).toEqual(
      [first.id, second.id].sort(),
    );
    expect(harness.episodicRepository.getStats(merged!.id)?.tier).toBe("T2");
    expect(harness.episodicRepository.getStats(first.id)?.archived).toBe(false);
    expect(harness.episodicRepository.getStats(second.id)?.archived).toBe(false);
    expect(await harness.episodicRepository.get(first.id)).toBeNull();
    expect(await harness.episodicRepository.get(second.id)).toBeNull();
    expect(await harness.episodicRepository.get(first.id, { includeArchived: true })).toBeDefined();

    const auditEntry = harness.auditLog.list({ process: "consolidator" })[0];
    expect(auditEntry?.action).toBe("consolidate");
    expect(String(llm.requests[0]?.messages[0]?.content ?? "")).toContain(
      "copy that complete line verbatim",
    );
    expect(String(llm.requests[0]?.messages[0]?.content ?? "")).toContain("ticket=<X> action=<Y>");
    expect(String(llm.requests[0]?.messages[0]?.content ?? "")).toContain("action=teams_card");

    await harness.auditLog.revert(auditEntry!.id, "test");

    expect(await harness.episodicRepository.get(merged!.id)).toBeNull();
    expect(harness.episodicRepository.listConsolidationFamilies()).toEqual([]);
    expect(harness.episodicRepository.listConsolidationMembers()).toEqual([]);
    expect(harness.episodicRepository.getStats(first.id)?.archived).toBe(false);
    expect(harness.episodicRepository.getStats(second.id)?.archived).toBe(false);
    expect((await harness.episodicRepository.get(first.id))?.id).toBe(first.id);
    expect((await harness.episodicRepository.get(second.id))?.id).toBe(second.id);
  });

  it("reaches a fixed point and skips stale saved coverage on apply", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse(
          "Merged deploy prep",
          "Two overlapping deploy-prep notes were merged into one grounded episode.",
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const first = createEpisodeFixture(
      {
        title: "Deploy prep one",
        narrative: "The team reviewed rollback steps before the Atlas deploy.",
        tags: ["deploy", "atlas"],
        created_at: 10_000,
        updated_at: 10_000,
      },
      [1, 0, 0, 0],
    );
    const second = createEpisodeFixture(
      {
        title: "Deploy prep two",
        narrative: "The Atlas deploy checklist repeated the rollback prep discussion.",
        tags: ["deploy", "atlas"],
        created_at: 20_000,
        updated_at: 20_000,
      },
      [0.99, 0, 0, 0],
    );

    await harness.episodicRepository.createEpisode(first);
    await harness.episodicRepository.createEpisode(second);

    const process = createProcess(harness);
    const plan = await process.plan(harness.createContext());

    expect(plan.items).toHaveLength(1);
    expect(llm.requests).toHaveLength(1);

    const firstApply = await process.apply(harness.createContext(), plan);
    const episodeCount = (await harness.episodicRepository.listAll()).length;
    const familyCount = harness.episodicRepository.listConsolidationFamilies().length;
    const memberCount = harness.episodicRepository.listConsolidationMembers().length;

    expect(firstApply.changes).toHaveLength(1);

    const staleApply = await process.apply(harness.createContext(), plan);
    expect(staleApply.changes).toEqual([]);
    expect((await harness.episodicRepository.listAll()).length).toBe(episodeCount);
    expect(harness.episodicRepository.listConsolidationFamilies()).toHaveLength(familyCount);
    expect(harness.episodicRepository.listConsolidationMembers()).toHaveLength(memberCount);

    const secondPlan = await process.plan(harness.createContext());
    expect(secondPlan.items).toEqual([]);
    expect(llm.requests).toHaveLength(1);
    expect((await harness.episodicRepository.listAll()).length).toBe(episodeCount);
    expect(harness.episodicRepository.listConsolidationFamilies()).toHaveLength(familyCount);
  });

  it("drops a stale saved plan when any planned raw has become covered", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse(
          "Merged stale cluster",
          "Two overlapping stale-plan raws were merged into one grounded episode.",
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const first = createEpisodeFixture(
      {
        title: "Stale raw one",
        created_at: 10_000,
        updated_at: 10_000,
      },
      [1, 0, 0, 0],
    );
    const second = createEpisodeFixture(
      {
        title: "Stale raw two",
        created_at: 20_000,
        updated_at: 20_000,
      },
      [0.99, 0, 0, 0],
    );

    await harness.episodicRepository.createEpisode(first);
    await harness.episodicRepository.createEpisode(second);

    const process = createProcess(harness);
    const stalePlan = await process.plan(harness.createContext());

    expect(stalePlan.items).toHaveLength(1);

    const familyId = createConsolidationFamilyId();
    const coverageHash = consolidationCoverageHashForTest(first.source_stream_ids);
    const version = createEpisodeFixture(
      {
        title: "Externally covered raw one",
        narrative: "A concurrent consolidation covered the first raw episode.",
        source_stream_ids: first.source_stream_ids,
        lineage: {
          derived_from: [first.id],
          supersedes: [first.id],
        },
        episode_kind: "consolidation_version",
        consolidation_family_id: familyId,
        consolidation_coverage_hash: coverageHash,
        created_at: 30_000,
        updated_at: 30_000,
      },
      [1, 0, 0, 0],
    );

    await harness.episodicRepository.createEpisode(version);
    harness.episodicRepository.createConsolidationFamily({
      familyId,
      currentVersionEpisodeId: version.id,
      coverageHash,
      policyVersion: 1,
      members: [
        {
          raw_episode_id: first.id,
          source_stream_ids: first.source_stream_ids,
          added_by_version_episode_id: version.id,
        },
      ],
    });

    const episodeCount = (await harness.episodicRepository.listAll()).length;
    const familyCount = harness.episodicRepository.listConsolidationFamilies().length;
    const memberCount = harness.episodicRepository.listConsolidationMembers().length;
    const result = await process.apply(harness.createContext(), stalePlan);

    expect(result.changes).toEqual([]);
    expect((await harness.episodicRepository.listAll()).length).toBe(episodeCount);
    expect(harness.episodicRepository.listConsolidationFamilies()).toHaveLength(familyCount);
    expect(harness.episodicRepository.listConsolidationMembers()).toHaveLength(memberCount);
  });

  it("rejects an apply plan whose new-raw set omits a covered source episode", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse(
          "Merged coverage gap",
          "Two overlapping raws were merged into one grounded episode.",
        ),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);
    const first = createEpisodeFixture(
      {
        title: "Coverage raw one",
        created_at: 10_000,
        updated_at: 10_000,
      },
      [1, 0, 0, 0],
    );
    const second = createEpisodeFixture(
      {
        title: "Coverage raw two",
        created_at: 20_000,
        updated_at: 20_000,
      },
      [0.99, 0, 0, 0],
    );

    await harness.episodicRepository.createEpisode(first);
    await harness.episodicRepository.createEpisode(second);

    const process = createProcess(harness);
    const plan = await process.plan(harness.createContext());

    expect(plan.items).toHaveLength(1);
    expect(plan.items[0]!.new_raw_episode_ids).toHaveLength(2);

    // Tamper a saved plan so one source raw is dropped from the new-raw set.
    // Applying it would leave that raw with no consolidation_members row while
    // the version's coverage still claims it -- the double-count gap.
    const tampered = {
      ...plan,
      items: [
        {
          ...plan.items[0]!,
          new_raw_episode_ids: [plan.items[0]!.new_raw_episode_ids[0]!],
        },
      ],
    };

    await expect(process.apply(harness.createContext(), tampered)).rejects.toMatchObject({
      code: "CONSOLIDATOR_PLAN_INVALID",
    });
    expect(harness.episodicRepository.listConsolidationFamilies()).toHaveLength(0);
  });

  it("keeps complete-link cohesion bounded so transitive chains do not percolate", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse("Merged chain one", "A bounded chain pair was merged."),
        createConsolidationResponse("Merged chain two", "A second bounded chain pair was merged."),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      configOverrides: {
        similarity: { overrides: { consolidationSimilarity: 0.9, consolidationDiameter: 0.02 } },
        offline: {
          consolidator: {
            maxClustersPerRun: 10,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);
    const episodes = [0, 10, 20, 30].map((degrees, index) =>
      createEpisodeFixture(
        {
          title: `Chain ${index}`,
          tags: ["chain"],
          created_at: 10_000 + index * 1_000,
          updated_at: 10_000 + index * 1_000,
        },
        unitVector(degrees),
      ),
    );

    for (const episode of episodes) {
      await harness.episodicRepository.createEpisode(episode);
    }

    const process = createProcess(harness);
    const plan = await process.plan(harness.createContext());

    expect(plan.items).toHaveLength(2);
    expect(plan.items.map((item) => item.source_episode_ids)).toEqual(
      expect.arrayContaining([
        expect.arrayContaining([episodes[0]!.id, episodes[1]!.id]),
        expect.arrayContaining([episodes[2]!.id, episodes[3]!.id]),
      ]),
    );
    expect(plan.items.some((item) => item.source_episode_ids.length === 4)).toBe(false);
  });

  it("carries family corrections through re-merge prompts and current-version reads", async () => {
    const operatorAnnotation = "Synthetic operator annotation";
    const correctionNote = "仮の観察だった。";
    const versionAnnotation = "An audited correction targeting the previous version.";
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse("Merged fixture", "Synthetic summary."),
        createConsolidationResponse("Re-merged fixture", "A revised synthetic summary."),
        createConsolidationResponse("Third version", "A further synthetic summary."),
      ],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const originalText = "観察は確定。";
    const original = await h.episodicRepository.createEpisode(
      createEpisodeFixture({ narrative: originalText, tags: ["fixture"] }, [1, 0, 0, 0]),
    );
    const peer = await h.episodicRepository.createEpisode(
      createEpisodeFixture({ tags: ["fixture"] }, [1, 0, 0, 0]),
    );
    const target = { record_type: "episode", record_id: original.id } as const;
    recordTestAnnotation(h.identityEventRepository, original.id, operatorAnnotation);
    await recordSelfCorrection(h, original.id, peer.id, correctionNote, originalText);
    const process = createProcess(h);
    const result = await process.run(h.createContext(), { dryRun: false });
    expect(result.errors).toEqual([]);
    expect(result.changes).toHaveLength(1);
    const prompt = String(llm.requests[0]?.messages[0]?.content);
    const row = promptRows(prompt).find((row) => row.id === original.id);
    expect(row).toMatchObject({
      narrative: original.narrative,
      annotations: [
        { author: "borg", original_record: target, text: correctionNote },
        { authority: "Synthetic operator", text: operatorAnnotation },
      ],
      self_correction_count: 1,
    });
    const family = h.episodicRepository.listConsolidationFamilies()[0]!;
    const currentId = family.current_version_episode_id;
    expect(
      h.identityEventRepository.listAnnotationsForTargets([{ ...target, record_id: currentId }])[0]
        ?.annotations,
    ).toEqual([]);
    expect(
      h.identityEventRepository.listAnnotationsForTargets([target])[0]?.annotations,
    ).toHaveLength(2);

    const versionTarget = { ...target, record_id: currentId };
    recordTestAnnotation(h.identityEventRepository, currentId, versionAnnotation, { ts: 2_000 });
    const remergeOptions = {
      params: { remergeFamilyIds: [family.family_id] },
    };
    const plan = await process.plan(h.createContext(), remergeOptions);
    expect(plan.errors).toEqual([]);
    expect(plan.items).toMatchObject([
      {
        family_id: family.family_id,
        previous_current_version_episode_id: currentId,
        source_episode_ids: expect.arrayContaining([original.id, peer.id]),
        new_raw_episode_ids: [],
        tokens_used: plan.tokens_used,
      },
    ]);
    const remergePrompt = String(llm.requests[1]?.messages[0]?.content);
    const [context, evidence] = remergePrompt.split(RAW_FAMILY_HEADING);
    const [previous] = promptRows(context!);
    const members = promptRows(evidence!);
    const familyCorrections = [
      { original_record: target, annotations: row.annotations },
      { original_record: versionTarget, annotations: [{ text: versionAnnotation }] },
    ];
    expect(promptRows(context!.split(FAMILY_CORRECTIONS_HEADING)[1]!)).toMatchObject(
      familyCorrections,
    );
    expect(context).toContain(
      "I apply these corrections to the whole family, including the raw evidence.",
    );
    expect(context).toContain("do not repeat the corrected wording as fact.");
    expect(context).toContain(
      "For an unaudited correction of my own (author=borg), I also state the disputed claim once when it is available, attributing it to the record or earlier correction that made it",
    );
    expect(llm.requests[1]?.system).toContain("apply the family corrections");
    expect(previous).toMatchObject({ id: currentId });
    expect(previous).not.toHaveProperty("annotations");
    expect(members).toHaveLength(2);
    expect(members).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ id: original.id, narrative: original.narrative }),
        expect.objectContaining({ id: peer.id }),
      ]),
    );
    expect(members.every((member) => member.annotations === undefined)).toBe(true);
    expect(h.episodicRepository.getConsolidationFamily(family.family_id)).toEqual(family);
    expect(h.auditLog.list({ process: "consolidator" })).toHaveLength(1);

    expect((await process.apply(h.createContext(), plan)).changes).toHaveLength(1);
    const next = await process.run(h.createContext(), remergeOptions);
    expect(next.changes).toHaveLength(1);
    const nextPrompt = String(llm.requests[2]?.messages[0]?.content);
    expect(promptRows(nextPrompt).filter((row) => row.original_record !== undefined)).toMatchObject(
      familyCorrections,
    );

    const latestId = h.episodicRepository.getConsolidationFamily(
      family.family_id,
    )!.current_version_episode_id;
    const latest = (await h.episodicRepository.get(latestId))!;
    const expectedCorrections = expect.arrayContaining([
      expect.objectContaining({ original_record: target, text: operatorAnnotation }),
      expect.objectContaining({
        original_record: target,
        text: correctionNote,
        target_changed: false,
      }),
      expect.objectContaining({ original_record: versionTarget, text: versionAnnotation }),
    ]);
    const [decorated] = await withEpisodeEvidenceContext(h, [latest]);
    expect(decorated?.evidence_context?.annotations).toEqual(expectedCorrections);
    const get = createEpisodicGetTool({
      episodicRepository: h.episodicRepository,
      recordEvidenceReader: h,
    });
    const read = get.outputSchema.parse(
      await get.invoke(
        { episode_id: latest.id },
        { sessionId: DEFAULT_SESSION_ID, origin: "autonomous" },
      ),
    );
    expect(read.episode?.annotations).toEqual(expectedCorrections);
    const fixture = createRecordEvidenceFixture();
    const retrievedEpisodes = [{ ...fixture.episodes[0]!, episode: latest }];
    const recalled = await withRetrievedRecordEvidence(h, { episodes: retrievedEpisodes });
    expect(recalled.episodes[0]?.episode).toMatchObject({
      evidence_context: { annotations: expectedCorrections },
    });
    const ledger = await buildRecordEvidenceLedger({ ...fixture.input, retrievedEpisodes }, h);
    const entry = ledger.sections
      .flatMap((section) => section.entries)
      .find((entry) => entry.id === `episode:${latest.id}`);
    expect(entry?.evidence_context).toMatchObject({
      annotations: [
        { original_record: target, text: correctionNote, target_changed: false },
        { original_record: versionTarget, text: versionAnnotation },
      ],
      annotations_omitted: 1,
    });
    expect(
      h.identityEventRepository.listAnnotationsForTargets([{ ...target, record_id: latest.id }])[0]
        ?.annotations,
    ).toEqual([]);
  });

  it("creates a new current version with all raw family members as evidence", async () => {
    const firstTitle = "Merged family v1";
    const firstNarrative = "The first two planning notes became the initial family version.";
    const secondTitle = "Merged family v2";
    const secondNarrative = "A new planning note extended the existing family version.";
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse(firstTitle, firstNarrative),
        createConsolidationResponse(secondTitle, secondNarrative),
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      embeddingClient: new TestEmbeddingClient(
        new Map([
          [consolidationEmbeddingText(firstTitle, firstNarrative), [1, 0, 0, 0]],
          [consolidationEmbeddingText(secondTitle, secondNarrative), [1, 0, 0, 0]],
        ]),
      ),
    });
    cleanup.push(harness.cleanup);
    const first = createEpisodeFixture(
      {
        title: "Planning raw one",
        narrative: "The team penciled in a Thursday release.",
        tags: ["planning"],
        created_at: 10_000,
        updated_at: 10_000,
      },
      [1, 0, 0, 0],
    );
    const second = createEpisodeFixture(
      {
        title: "Planning raw two",
        narrative: "QA reserved the staging environment for the release.",
        tags: ["planning"],
        created_at: 20_000,
        updated_at: 20_000,
      },
      [0.99, 0, 0, 0],
    );

    await harness.episodicRepository.createEpisode(first);
    await harness.episodicRepository.createEpisode(second);

    insertMalformedTestAnnotations(harness, first.id);
    recordTestAnnotation(
      harness.identityEventRepository,
      first.id,
      "更正：这是暂定观察。 Korekta audytowana.",
    );
    const process = createProcess(harness);
    const firstRun = await process.run(harness.createContext(), {
      dryRun: false,
    });
    const family = harness.episodicRepository.listConsolidationFamilies()[0]!;
    const firstVersionId = family.current_version_episode_id;
    const firstCoverageHash = family.coverage_hash;
    const firstPolicyVersion = family.policy_version;
    const third = createEpisodeFixture(
      {
        title: "Planning raw three",
        narrative: "The team assigned a release coordinator.",
        tags: ["planning"],
        created_at: 30_000,
        updated_at: 30_000,
      },
      [1, 0, 0, 0],
    );

    expect(firstRun.changes).toHaveLength(1);
    await harness.episodicRepository.createEpisode(third);

    recordTestAnnotation(
      harness.identityEventRepository,
      firstVersionId,
      "A correction targeting only this version.",
    );
    recordTestAnnotation(
      harness.identityEventRepository,
      third.id,
      "A correction targeting the new raw.",
    );
    const extensionPlan = await process.plan(harness.createContext());
    const prompt = String(llm.requests[1]?.messages[0]?.content ?? "");

    expect(extensionPlan.items).toHaveLength(1);
    expect(extensionPlan.items[0]).toMatchObject({
      family_id: family.family_id,
      previous_current_version_episode_id: firstVersionId,
      new_raw_episode_ids: [third.id],
    });
    expect(extensionPlan.items[0]?.source_episode_ids.sort()).toEqual(
      [first.id, second.id, third.id].sort(),
    );
    expect(extensionPlan.items[0]?.source_episode_ids).not.toContain(firstVersionId);
    expect(prompt).toContain("Previous current consolidation context");
    const [context, evidence] = prompt.split(RAW_FAMILY_HEADING);
    const [previous, ...corrections] = promptRows(context!);
    const rawRows = promptRows(evidence!);
    expect(rawRows).toMatchObject([
      {
        id: first.id,
        narrative: first.narrative,
        lifecycle: "inactive",
      },
      { id: second.id, narrative: second.narrative, lifecycle: "inactive" },
      {
        id: third.id,
        narrative: third.narrative,
      },
    ]);
    expect(previous).toMatchObject({
      id: firstVersionId,
      narrative: firstNarrative,
    });
    expect(corrections).toMatchObject([
      {
        original_record: { record_id: first.id },
        annotations: [{ text: "更正：这是暂定观察。 Korekta audytowana." }],
      },
      {
        original_record: { record_id: third.id },
        annotations: [{ text: "A correction targeting the new raw." }],
      },
      {
        original_record: { record_id: firstVersionId },
        annotations: [{ text: "A correction targeting only this version." }],
      },
    ]);
    const initialPrompt = String(llm.requests[0]?.messages[0]?.content ?? "");
    const initialRows = initialPrompt
      .split("\n")
      .filter((line) => line.startsWith("{"))
      .map((line) => JSON.parse(line));
    expect(initialRows.find((row) => row.id === first.id)).toMatchObject({
      narrative: first.narrative,
      annotations: [{ text: "更正：这是暂定观察。 Korekta audytowana." }],
    });
    expect(initialRows.find((row) => row.id === second.id)).not.toHaveProperty("annotations");
    expect((await harness.episodicRepository.getMany([first.id]))[0]!.narrative).toBe(
      first.narrative,
    );

    const extensionResult = await process.apply(harness.createContext(), extensionPlan);
    const updatedFamily = harness.episodicRepository.listConsolidationFamilies()[0]!;
    const members = harness.episodicRepository.listConsolidationMembers(family.family_id);
    const secondVersion = await harness.episodicRepository.get(
      updatedFamily.current_version_episode_id,
    );

    expect(extensionResult.changes).toHaveLength(1);
    expect(harness.episodicRepository.listConsolidationFamilies()).toHaveLength(1);
    expect(updatedFamily.current_version_episode_id).not.toBe(firstVersionId);
    expect(updatedFamily.coverage_hash).not.toBe(firstCoverageHash);
    expect(secondVersion).toMatchObject({
      title: secondTitle,
      episode_kind: "consolidation_version",
      consolidation_family_id: family.family_id,
      consolidation_coverage_hash: updatedFamily.coverage_hash,
    });
    expect(members.map((member) => member.raw_episode_id).sort()).toEqual(
      [first.id, second.id, third.id].sort(),
    );
    expect(
      members.find((member) => member.raw_episode_id === third.id)?.added_by_version_episode_id,
    ).toBe(secondVersion!.id);
    expect(harness.episodicRepository.getStats(first.id)?.archived).toBe(false);
    expect(harness.episodicRepository.getStats(second.id)?.archived).toBe(false);
    expect(harness.episodicRepository.getStats(third.id)?.archived).toBe(false);
    expect(await harness.episodicRepository.get(first.id)).toBeNull();
    expect(await harness.episodicRepository.get(second.id)).toBeNull();
    expect(await harness.episodicRepository.get(third.id)).toBeNull();
    expect(await harness.episodicRepository.get(firstVersionId)).toBeNull();
    expect(harness.episodicRepository.getStats(firstVersionId)?.archived).toBe(false);
    expect((await harness.episodicRepository.get(secondVersion!.id))?.id).toBe(secondVersion!.id);

    const postExtensionPlan = await process.plan(harness.createContext());
    expect(postExtensionPlan.items).toEqual([]);
    expect(llm.requests).toHaveLength(2);

    const extensionAudit = harness.auditLog
      .list({ process: "consolidator" })
      .find((entry) => entry.reversal.versionEpisodeId === secondVersion!.id);
    expect(extensionAudit?.reversal).toMatchObject({
      previousCoverageHash: firstCoverageHash,
      previousPolicyVersion: firstPolicyVersion,
    });

    await harness.auditLog.revert(extensionAudit!.id, "test");

    const restoredFamily = harness.episodicRepository.listConsolidationFamilies()[0]!;
    expect(restoredFamily.current_version_episode_id).toBe(firstVersionId);
    expect(restoredFamily.coverage_hash).toBe(firstCoverageHash);
    expect(restoredFamily.policy_version).toBe(firstPolicyVersion);
    expect(await harness.episodicRepository.get(secondVersion!.id)).toBeNull();
  });

  it("does not attach a raw that only matches the family summary outside raw-member diameter", async () => {
    const summaryTitle = "Summary-shaped anchor";
    const summaryNarrative = "The summary embedding points away from one raw member.";
    const llm = new FakeLLMClient({
      responses: [createConsolidationResponse(summaryTitle, summaryNarrative)],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      embeddingClient: new TestEmbeddingClient(
        new Map([[consolidationEmbeddingText(summaryTitle, summaryNarrative), [0, 1, 0, 0]]]),
      ),
      configOverrides: {
        similarity: { overrides: { consolidationSimilarity: 0.8, consolidationDiameter: 0.05 } },
        offline: {
          consolidator: {
            maxClustersPerRun: 10,
          },
        },
      },
    });
    cleanup.push(harness.cleanup);
    const first = createEpisodeFixture(
      {
        title: "Raw member one",
        created_at: 10_000,
        updated_at: 10_000,
      },
      [1, 0, 0, 0],
    );
    const second = createEpisodeFixture(
      {
        title: "Raw member two",
        created_at: 20_000,
        updated_at: 20_000,
      },
      [0.99, 0, 0, 0],
    );
    const later = createEpisodeFixture(
      {
        title: "Summary-near raw",
        created_at: 30_000,
        updated_at: 30_000,
      },
      [0, 1, 0, 0],
    );

    await harness.episodicRepository.createEpisode(first);
    await harness.episodicRepository.createEpisode(second);

    const process = createProcess(harness);
    const firstRun = await process.run(harness.createContext(), {
      dryRun: false,
    });

    expect(firstRun.changes).toHaveLength(1);

    await harness.episodicRepository.createEpisode(later);

    const plan = await process.plan(harness.createContext());

    expect(plan.items).toEqual([]);
    expect(llm.requests).toHaveLength(1);
    expect((await harness.episodicRepository.get(later.id))?.id).toBe(later.id);
  });

  it.each([false, true])(
    "keeps different private audiences in separate families (shared bridge: %s)",
    async (withShared) => {
      const llm = new FakeLLMClient({
        responses: [createConsolidationResponse("Merged architecture", "A summary.")],
      });
      const h = await createOfflineTestHarness({ llmClient: llm });
      cleanup.push(h.cleanup);
      const repo = h.episodicRepository;
      const alice = h.entityRepository.add({ canonicalName: "Alice" }).id;
      const bob = h.entityRepository.add({ canonicalName: "Bob" }).id;
      const older = 10_000;
      const privateRows = [
        await repo.createEpisode(
          createEpisodeFixture({ audience_entity_id: alice, created_at: older }, firstVector),
        ),
        await repo.createEpisode(
          createEpisodeFixture({ audience_entity_id: bob, created_at: older }, firstVector),
        ),
      ];
      const publicRow = withShared
        ? await repo.createEpisode(
            createEpisodeFixture({ shared: true, created_at: older + 1 }, firstVector),
          )
        : null;

      const result = await createProcess(h).run(h.createContext(), {});
      expect(result.errors).toEqual([]);
      expect(result.changes).toHaveLength(Number(withShared));
      expect(llm.requests).toHaveLength(Number(withShared));

      if (publicRow !== null) {
        const [family] = repo.listConsolidationFamilies();
        const version = (await repo.get(family!.current_version_episode_id))!;
        expect(version.lineage.derived_from).toHaveLength(2);
        expect(version.lineage.derived_from).toContain(publicRow.id);
        const privateMember = privateRows.find((row) =>
          version.lineage.derived_from.includes(row.id),
        );
        expect(privateMember).toBeDefined();
        expect(memoryDisclosureLabelFromEpisodeAccess(version)).toEqual(
          memoryDisclosureLabelFromEpisodeAccess(privateMember!),
        );
        const prompt = String(llm.requests[0]?.messages[0]?.content);
        expect(prompt).toContain("disclosure_class=relationship_private");
        expect(prompt).toContain("I can use this internally");
        expect(prompt).toContain(SELF_REFERENTIAL_MEMORY_VOICE_GUIDANCE);
        expect(prompt).toContain(MEMORY_SOURCE_LANGUAGE_GUIDANCE);
      }
    },
  );

  it("attaches shared raws and matching private audience sets to a family", async () => {
    const llm = new FakeLLMClient({
      responses: [
        createConsolidationResponse("Initial version", "A summary."),
        createConsolidationResponse("Extended version", "An extended summary."),
      ],
    });
    const h = await createOfflineTestHarness({ llmClient: llm });
    cleanup.push(h.cleanup);
    const repo = h.episodicRepository;
    const alice = h.entityRepository.add({ canonicalName: "Alice" }).id;
    const bob = h.entityRepository.add({ canonicalName: "Bob" }).id;
    const matchingAccess = { origin_audience_entity_ids: [alice, bob], shared: false };
    for (let i = 0; i < 2; i++) {
      await repo.createEpisode(createEpisodeFixture(matchingAccess, firstVector));
    }
    const process = createProcess(h);
    expect((await process.run(h.createContext(), {})).changes).toHaveLength(1);
    const [family] = repo.listConsolidationFamilies();
    const publicRow = await repo.createEpisode(createEpisodeFixture({ shared: true }, firstVector));
    const sameSet = await repo.createEpisode(
      createEpisodeFixture(
        { ...matchingAccess, origin_audience_entity_ids: [bob, alice] },
        firstVector,
      ),
    );
    const oneAudience = await repo.createEpisode(
      createEpisodeFixture({ audience_entity_id: alice }, firstVector),
    );

    const result = await process.run(h.createContext(), {});
    expect(result.errors).toEqual([]);
    expect(result.changes).toMatchObject([
      {
        targets: {
          family_id: family!.family_id,
          new_raw_episode_ids: expect.arrayContaining([publicRow.id, sameSet.id]),
        },
      },
    ]);
    const members = repo.listConsolidationMembers(family!.family_id);
    expect(members).toHaveLength(4);
    expect(members.map((member) => member.raw_episode_id)).not.toContain(oneAudience.id);
    expect(await repo.get(oneAudience.id)).not.toBeNull();
  });

  it("blocks attachments to a legacy mixed family and re-merges it with unknown disclosure", async () => {
    const {
      h,
      process,
      families: [family],
      remergeOptions,
    } = await seedFamilies();
    const repo = h.episodicRepository;
    const audiences = [
      h.entityRepository.add({ canonicalName: "Alice" }).id,
      h.entityRepository.add({ canonicalName: "Bob" }).id,
    ];
    const members = repo.listConsolidationMembers(family!.family_id);
    for (const [index, member] of members.entries()) {
      await repo.update(member.raw_episode_id, {
        audience_entity_id: audiences[index],
        shared: false,
      });
    }
    const oldAccess = { origin_audience_entity_ids: audiences, shared: false };
    await repo.update(family!.current_version_episode_id, oldAccess);
    const publicRow = await repo.createEpisode(createEpisodeFixture({ shared: true }, firstVector));

    expect((await process.plan(h.createContext())).items).toEqual([]);
    const plan = await process.plan(h.createContext(), remergeOptions);
    expect(plan.errors).toEqual([]);
    expect(plan.items).toHaveLength(1);
    expect(
      memoryDisclosureLabelFromEpisodeAccess(plan.items[0]!.merged_episode).disclosureClass,
    ).toBe("unknown");
    // Previously saved re-merge plans can still carry the unsafe union.
    Object.assign(plan.items[0]!.merged_episode, oldAccess);

    const result = await process.apply(h.createContext(), plan);
    expect(result.errors).toEqual([]);
    expect(result.changes).toHaveLength(1);
    const current = repo.getConsolidationFamily(family!.family_id)!;
    const merged = (await repo.get(current.current_version_episode_id))!;
    expect(memoryDisclosureLabelFromEpisodeAccess(merged)).toMatchObject({
      disclosureClass: "unknown",
      originAudienceEntityIds: [],
      privateToEntityIds: [],
    });
    expect(merged.lineage.derived_from).toEqual(
      expect.arrayContaining(members.map((member) => member.raw_episode_id)),
    );
    for (const audience of audiences) {
      expect(isEpisodeAccessVisible(merged, audience)).toBe(false);
    }
    expect(repo.listConsolidationMembers(family!.family_id)).toEqual(members);
    expect(await repo.get(publicRow.id)).not.toBeNull();
    const recall = await repo.recallByTimeRangeForCognition({
      start: merged.start_time,
      end: merged.end_time,
    });
    expect(recall.map(({ episode }) => episode.id)).toContain(merged.id);
  });

  it("names the self entity in the voice anchor, so a named participant is not read as the self", async () => {
    // Raws narrated wholly about another participant carry no first-person anchor;
    // an id-only self anchor left the merger unable to tell that participant from itself.
    const llm = new FakeLLMClient({
      responses: [createConsolidationResponse("Merged audit", "Alice audited the pages.")],
    });
    const selfReferenceNote = "I refer to myself by my given name.";
    const harness = await createOfflineTestHarness({
      llmClient: llm,
      configOverrides: { selfReferenceNote },
    });
    cleanup.push(harness.cleanup);
    const selfEntityId = harness.entityRepository.resolve("Nova", {
      kind: "self",
      provenance: "assistant_seeded",
    });
    const raws = [
      ["ep_dddddddddddddddd", [1, 0, 0, 0]],
      ["ep_eeeeeeeeeeeeeeee", [0.99, 0, 0, 0]],
      ["ep_ffffffffffffffff", [0.98, 0, 0, 0]],
    ] as const;

    for (const [id, vector] of raws) {
      await harness.episodicRepository.createEpisode(
        createEpisodeFixture(
          {
            id: parseEpisodeId(id),
            title: "Page audit",
            narrative: `Alice answered the message and audited page ${id}.`,
            participants: ["Alice"],
            tags: ["audit"],
            audience_entity_id: null,
            shared: true,
            created_at: 10_000,
            updated_at: 10_000,
          },
          [...vector],
        ),
      );
    }

    const result = await createProcess(harness).run(harness.createContext(), {
      dryRun: false,
    });
    const prompt = String(llm.requests[0]?.messages[0]?.content ?? "");

    expect(result.changes).toHaveLength(1);
    expect(harness.entityRepository.getSelf()?.canonical_name).toBe("Nova");
    const lines = prompt.split("\n");
    const selfAnchor = `I am Nova (${selfEntityId});`;
    const selfIndex = lines.findIndex((line) => line.startsWith(selfAnchor));
    expect(selfIndex).toBeGreaterThanOrEqual(0);
    const [noteLine] = renderSelfReferenceNoteLines(selfReferenceNote);
    expect(lines[selfIndex + 1]).toBe(noteLine);
    expect(lines.filter((line) => line === noteLine)).toHaveLength(1);
    expect(prompt).toContain(
      "I treat first-person references inside another participant's message as referring to that participant. When I retell what they said about themselves, I name that participant and preserve who did or experienced what. I preserve the subject of every source statement when merging episodes.",
    );
    expect(prompt).toContain(
      "When a raw episode gives my own private reasoning for a choice of mine, such as why I chose not to reply to a message, everything I take from that reasoning, including a plan or a decision it contains, stays marked in the merged narrative as private reasoning that was never sent or said to anyone, as the raw episode marks it. I never restate it as a plain event, a plain reason or something I said.",
    );
    expect(prompt).not.toContain("I am the self entity");
    expect(prompt).toContain('"participants":["Alice"]');
  });

  it("halts further llm work after budget exhaustion", async () => {
    const llm = new FakeLLMClient({
      responses: [
        {
          ...createConsolidationResponse("Merged cluster A", "Merged cluster A."),
          input_tokens: 40,
          output_tokens: 30,
        },
        {
          ...createConsolidationResponse("Merged cluster B", "Merged cluster B."),
          input_tokens: 40,
          output_tokens: 30,
        },
        {
          ...createConsolidationResponse("Merged cluster C", "Merged cluster C."),
          input_tokens: 40,
          output_tokens: 30,
        },
      ],
    });
    const harness = await createOfflineTestHarness({
      llmClient: llm,
    });
    cleanup.push(harness.cleanup);

    const episodes = [
      createEpisodeFixture(
        {
          title: "Alpha one",
          tags: ["alpha"],
          created_at: 1_000,
          updated_at: 1_000,
        },
        [1, 0, 0, 0],
      ),
      createEpisodeFixture(
        {
          title: "Alpha two",
          tags: ["alpha"],
          created_at: 2_000,
          updated_at: 2_000,
        },
        [1, 0, 0, 0],
      ),
      createEpisodeFixture(
        {
          title: "Beta one",
          tags: ["beta"],
          created_at: 3_000,
          updated_at: 3_000,
        },
        [0, 1, 0, 0],
      ),
      createEpisodeFixture(
        {
          title: "Beta two",
          tags: ["beta"],
          created_at: 4_000,
          updated_at: 4_000,
        },
        [0, 1, 0, 0],
      ),
      createEpisodeFixture(
        {
          title: "Gamma one",
          tags: ["gamma"],
          created_at: 5_000,
          updated_at: 5_000,
        },
        [0, 0, 1, 0],
      ),
      createEpisodeFixture(
        {
          title: "Gamma two",
          tags: ["gamma"],
          created_at: 6_000,
          updated_at: 6_000,
        },
        [0, 0, 1, 0],
      ),
    ];

    for (const episode of episodes) {
      await harness.episodicRepository.createEpisode(episode);
    }

    const process = createProcess(harness);
    const result = await process.run(harness.createContext(), {
      dryRun: false,
      budget: 100,
    });

    expect(result.budget_exhausted).toBe(true);
    expect(llm.requests).toHaveLength(2);
    expect(result.changes).toHaveLength(1);
  });
});
