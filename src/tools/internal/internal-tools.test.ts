import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it, vi } from "vitest";

import { Borg, DEFAULT_SESSION_ID } from "../../index.js";
import { ScheduledWakesRepository } from "../../autonomy/index.js";
import { DEFAULT_RETRIEVAL_CONTEXT_TOKEN_BUDGET } from "../../cognition/deliberation/constants.js";
import { PromptSurfaceHistoryRepository } from "../../cognition/prompts/prompt-surface-history.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import { buildToolDispatcher } from "../../borg/tools-setup.js";
import { deriveProceduralContextKey } from "../../memory/procedural/index.js";
import { SemanticGraph } from "../../memory/semantic/index.js";
import { TrainOfThoughtRepository } from "../../memory/train-of-thought/index.js";
import {
  createEpisodeFixture,
  createOfflineTestHarness,
  createSemanticEdgeFixture,
  createSemanticNodeFixture,
  createTestConfig,
  TestEmbeddingClient,
} from "../../offline/test-support.js";
import {
  QUARANTINED_USER_ENTRY_EVENT,
  StreamEntryIndexRepository,
  StreamReader,
  StreamWatermarkRepository,
  StreamWriter,
  type StreamCursor,
} from "../../stream/index.js";
import { SourceStreamAudienceDisclosureResolver } from "../../memory/common/index.js";
import {
  actionMemoryDisclosureLabel,
  memoryDisclosurePayloadFields,
} from "../../memory/common/disclosure-serializers.js";
import type { ActionRecord } from "../../memory/actions/index.js";
import { makeActionRecord } from "../../test-support/factories/memory.js";
import { archiveStaleAction } from "../../memory/lifecycle-ops/index.js";
import {
  combineMemoryDisclosureLabels,
  memoryDisclosureLabelMetadata,
  relationshipPrivateMemoryDisclosureLabel,
  selfPrivateMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { resolveFinalizerNonTerminalTools } from "../../cognition/deliberation/autonomous-finalizer-tools.js";
import { toWellFormedUtf16 } from "../../util/utf16-boundary.js";
import {
  ToolDispatcher,
  createCommitmentsListTool,
  createEpisodicSearchTool,
  createIdentityEventsListForCognitionTool,
  createOpenQuestionsCreateTool,
  createSemanticWalkTool,
  createSkillsListTool,
  createStreamSearchTool,
} from "../../tools/index.js";
import { ManualClock } from "../../util/clock.js";
import { SessionsRepository } from "../../sessions/index.js";
import { AutonomousOutboundPolicy } from "../../outbound/index.js";
import { createOutboundPostTool } from "./outbound-post.js";
import { ACTION_GET_TOOL_NAME } from "./actions-get.js";
import { GOAL_GET_TOOL_NAME, GOAL_PROGRESS_NOTES_PAGE_CHARS } from "./goals-get.js";
import { OPEN_QUESTION_GET_TOOL_NAME } from "./open-questions-get.js";
import { RESOLUTION_CORRECTION_TOOL_NAME } from "../../memory/self/resolution-corrections.js";
import { createOpenQuestionDormantTrigger } from "../../autonomy/triggers/open-question-dormant.js";
import { annotateEpochFields, epochMsToIso } from "../../util/iso-instant.js";
import { SEMANTIC_GET_TOOL_NAME } from "./semantic-get.js";
import { STREAM_LIST_TOOL_NAME } from "./stream-list.js";
import { STREAM_SEARCH_TOOL_NAME } from "./stream-search.js";
import type { ToolDispatchCall } from "../dispatcher.js";
import { estimatePromptTokens } from "../../util/token-estimate.js";
import {
  createActionId,
  createAttachmentId,
  createConsolidationFamilyId,
  createEntityId,
  createEpisodeId,
  createGoalId,
  createMaintenanceRunId,
  createOpenQuestionId,
  createScheduledWakeId,
  createSemanticNodeId,
  createSessionId,
  createStreamEntryId,
  type OpenQuestionId,
  type SessionId,
  type StreamEntryId,
} from "../../util/ids.js";

const TYPESCRIPT_DEBUG_CONTEXT_KEY = deriveProceduralContextKey({
  problem_kind: "code_debugging",
  domain_tags: ["typescript"],
  audience_scope: "self",
});

async function openTestBorg(tempDir: string, llm = new FakeLLMClient()) {
  return Borg.open({
    config: createTestConfig({
      dataDir: tempDir,
      perception: {
        llmEnabled: false,
      },
      embedding: {
        baseUrl: "http://localhost:1234/v1",
        apiKey: "test",
        model: "test-embed",
        dims: 4,
      },
      anthropic: {
        auth: "api-key",
        apiKey: "test",
        models: {
          cognition: "test-cognition",
          background: "test-background",
          extraction: "test-extraction",
        },
      },
    }),
    clock: new ManualClock(1_000_000),
    embeddingDimensions: 4,
    embeddingClient: new TestEmbeddingClient(),
    llmClient: llm,
    liveExtraction: false,
  });
}

function createHarnessToolDispatcher(
  harness: Awaited<ReturnType<typeof createOfflineTestHarness>>,
) {
  const clock = new ManualClock(1_000_100);
  const semanticGraph = new SemanticGraph({
    nodeRepository: harness.semanticNodeRepository,
    edgeRepository: harness.semanticEdgeRepository,
  });
  const promptSurfaceHistoryRepository = new PromptSurfaceHistoryRepository({
    db: harness.db,
    clock,
  });
  promptSurfaceHistoryRepository.observeCurrent();
  const entryIndex = new StreamEntryIndexRepository({
    db: harness.db,
    dataDir: harness.tempDir,
  });

  return buildToolDispatcher({
    db: harness.db,
    dataDir: harness.tempDir,
    entryIndex,
    sessionsRepository: new SessionsRepository({ db: harness.db, clock }),
    sourceStreamAudienceDisclosureResolver: new SourceStreamAudienceDisclosureResolver({
      dataDir: harness.tempDir,
      entryIndex,
      sessionsRepository: { getMany: () => [] },
      entityRepository: harness.entityRepository,
    }),
    retrievalPipeline: harness.retrievalPipeline,
    episodicRepository: harness.episodicRepository,
    semanticNodeRepository: harness.semanticNodeRepository,
    semanticEdgeRepository: harness.semanticEdgeRepository,
    semanticGraph,
    commitmentRepository: harness.commitmentRepository,
    entityRepository: harness.entityRepository,
    observedEventRepository: { get: () => null },
    selfDecisionRepository: harness.selfDecisionRepository,
    goalsRepository: harness.goalsRepository,
    executiveStepsRepository: harness.executiveStepsRepository,
    openQuestionsRepository: harness.openQuestionsRepository,
    actionRepository: harness.actionRepository,
    identityService: harness.identityService,
    skillRepository: harness.skillRepository,
    trainOfThoughtRepository: new TrainOfThoughtRepository({ db: harness.db, clock }),
    scheduledWakesRepository: new ScheduledWakesRepository({ db: harness.db, clock }),
    promptSurfaceHistoryRepository,
    createStreamWriter: (sessionId) =>
      new StreamWriter({
        dataDir: harness.tempDir,
        sessionId,
        clock,
        entryIndex,
      }),
    clock,
  });
}

describe("internal tools", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop() as string, { recursive: true, force: true });
    }
  });

  it("matches unmatched handles to full-ID outcomes and compound-failure order through the dispatcher", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const sessionsRepository = new SessionsRepository({ db: harness.db, clock: harness.clock });
      const postOutbound = vi.fn();
      dispatcher.register(
        createOutboundPostTool({
          sessionsRepository,
          connectorRegistry: { has: () => true },
          actionRepository: harness.actionRepository,
          postOutbound,
        }),
      );
      const episode = await harness.episodicRepository.createEpisode(createEpisodeFixture());
      const question = harness.openQuestionsRepository.add({
        question: "Synthetic reference audit",
        urgency: 0.5,
        source: "reflection",
        provenance: { kind: "manual" },
      });
      const resolved = harness.openQuestionsRepository.resolve(question.id, {
        resolution_note: "Synthetic resolution",
        resolution_evidence_episode_ids: [episode.id],
      });
      const unresolved = harness.openQuestionsRepository.add({
        question: "Synthetic unresolved correction target",
        urgency: 0.5,
        source: "reflection",
        provenance: { kind: "manual" },
      });
      const goal = harness.goalsRepository.add({
        description: "Synthetic active goal",
        priority: 5,
        provenance: { kind: "manual" },
      });
      const goalBefore = harness.goalsRepository.get(goal.id);
      const retired = harness.goalsRepository.add({
        description: "Synthetic global disposition",
        priority: 5,
        provenance: { kind: "manual" },
      });
      expect(
        await dispatcher.dispatch({
          toolName: "tool.goals.retire",
          origin: "autonomous",
          input: {
            goal_id: retired.id,
            disposition: "done",
            reason: "Synthetic disposition",
          },
        }),
      ).toMatchObject({ ok: true });
      await harness.streamWriter.append({
        kind: "thought",
        content: "Synthetic thought in a different session",
      });
      expect(
        await dispatcher.dispatch({
          toolName: "tool.journal.append",
          origin: "autonomous",
          input: { text: "Synthetic journal" },
        }),
      ).toMatchObject({ ok: true });
      const range = { since: new Date(0).toISOString(), until: new Date(2_000_000).toISOString() };
      const block = {
        goal_id: goal.id,
        blocker: { kind: "until", until: 2_000_000 },
        attempt_status: "attempted_unavailable",
        reason: "Synthetic attempt",
      };
      const resolve = {
        open_question_id: question.id,
        resolution_note: "Synthetic conclusion",
        resolution_evidence_episode_ids: [episode.id],
      };
      const correct = {
        open_question_id: resolved.id,
        correction_note: "Synthetic correction",
        evidence: [{ id: episode.id, basis: "own_read" }],
      };
      const streamListName = STREAM_LIST_TOOL_NAME.slice("tool.".length);
      const streamSearchName = STREAM_SEARCH_TOOL_NAME.slice("tool.".length);
      const cases: Array<{
        name: string;
        prefix: string;
        input: (id: string) => unknown;
        errorCode?: string;
        compound?: string;
        context?: Partial<ToolDispatchCall>;
      }> = [
        { name: "episodic.get", prefix: "ep_", input: (id) => ({ episode_id: id }) },
        { name: "stream.get", prefix: "strm_", input: (id) => ({ stream_entry_id: id }) },
        {
          name: streamListName,
          prefix: "sess_",
          input: (id) => ({ session_id: id }),
          errorCode: "SESSION_NOT_FOUND",
        },
        {
          name: streamSearchName,
          prefix: "sess_",
          input: (id) => ({ query: "Synthetic", session_id: id }),
          errorCode: "SESSION_NOT_FOUND",
        },
        { name: "semantic.get", prefix: "semn_", input: (id) => ({ node_id: id }) },
        {
          name: "semantic.walk",
          prefix: "semn_",
          input: (id) => ({ node_id: id, relation: "supports" }),
        },
        ...["related_episode_ids", "related_semantic_node_ids"].map((field, i) => ({
          name: "openQuestions.create",
          prefix: i === 0 ? "ep_" : "semn_",
          input: (id: string) => ({ question: "Synthetic missing reference", [field]: [id] }),
          errorCode: "TOOL_INPUT_INVALID",
        })),
        {
          name: "openQuestions.resolve",
          prefix: "oq_",
          input: (id) => ({ ...resolve, open_question_id: id }),
          errorCode: "OPEN_QUESTION_NOT_FOUND",
        },
        ...["resolution_evidence_episode_ids", "resolution_evidence_stream_entry_ids"].map(
          (field, i) => ({
            name: "openQuestions.resolve",
            prefix: i === 0 ? "ep_" : "strm_",
            input: (id: string) => ({ ...resolve, [field]: [id] }),
            errorCode: "OPEN_QUESTION_CITATION_NOT_FOUND",
          }),
        ),
        {
          name: "openQuestions.correctResolution",
          prefix: "oq_",
          input: (id) => ({ ...correct, open_question_id: id }),
          errorCode: "OPEN_QUESTION_NOT_FOUND",
        },
        ...["ep_", "strm_"].map((prefix) => ({
          name: "openQuestions.correctResolution",
          prefix,
          input: (id: string) => ({ ...correct, evidence: [{ id, basis: "own_read" }] }),
          errorCode: "OPEN_QUESTION_CITATION_NOT_FOUND",
        })),
        {
          name: "openQuestions.ruminations",
          prefix: "oq_",
          input: (id) => ({ ...range, open_question_id: id }),
        },
        {
          name: "goals.retire",
          prefix: "goal_",
          input: (id) => ({ goal_id: id, disposition: "abandoned", reason: "Synthetic reason" }),
        },
        {
          name: "goals.block",
          prefix: "goal_",
          input: (id) => ({ ...block, goal_id: id }),
          errorCode: "GOAL_NOT_ACTIVE",
        },
        {
          name: "goals.block",
          prefix: "goal_",
          input: (id) => ({ ...block, blocker: { kind: "goal", goal_id: id } }),
          errorCode: "GOAL_BLOCKER_INVALID",
        },
        {
          name: "goals.block",
          prefix: "ent_",
          input: (id) => ({ ...block, blocker: { kind: "entity", entity_id: id } }),
          errorCode: "GOAL_BLOCKER_INVALID",
        },
        ...(
          [
            ["oq_", "resolved_open_question"],
            ["swake_", "scheduled_wake"],
            ["exstep_", "executive_step_outcome"],
            ["strm_", "stream_entry"],
          ] as const
        ).map(([prefix, kind]) => ({
          name: "goals.block",
          prefix,
          input: (id: string) => ({ ...block, attempt_evidence: { kind, id } }),
          errorCode: "GOAL_ATTEMPT_EVIDENCE_INVALID",
        })),
        {
          name: "goals.unblock",
          prefix: "goal_",
          input: (id) => ({ goal_id: id, reason: "Synthetic reason" }),
          errorCode: "GOAL_NOT_FOUND",
        },
        {
          name: "scheduledWakes.cancel",
          prefix: "swake_",
          input: (id) => ({ scheduled_wake_id: id }),
        },
        {
          name: "identityEvents.listForCognition",
          prefix: "seme_",
          input: (id) => ({ recordType: "semantic_edge", recordId: id }),
        },
        { name: "ownRecords.list", prefix: "sess_", input: (id) => ({ ...range, session_id: id }) },
        {
          name: "outbound.post",
          prefix: "sess_",
          input: (id) => ({ target_session_id: id, instruction: "Synthetic outbound" }),
          errorCode: "OUTBOUND_POST_TARGET_NOT_FOUND",
        },
        // These targets are valid IDs in incompatible states. The native tools
        // order state/existence checks differently; neither field order nor the
        // representation of a missing reference may decide which error wins.
        ...["goal", "entity"].map((kind) => ({
          name: "goals.block",
          prefix: kind === "goal" ? "goal_" : "ent_",
          input: (id: string) => ({
            ...block,
            goal_id: retired.id,
            blocker: { kind, [kind === "goal" ? "goal_id" : "entity_id"]: id },
          }),
          compound: "done target + missing blocker",
          errorCode: "GOAL_NOT_ACTIVE",
        })),
        ...(
          [
            ["oq_", "resolved_open_question"],
            ["swake_", "scheduled_wake"],
            ["exstep_", "executive_step_outcome"],
            ["strm_", "stream_entry"],
          ] as const
        ).flatMap(([prefix, kind]) => [
          {
            name: "goals.block",
            prefix,
            input: (id: string) => ({
              ...block,
              goal_id: retired.id,
              attempt_evidence: { kind, id },
            }),
            compound: "done target + missing evidence",
            errorCode: "GOAL_NOT_ACTIVE",
          },
          {
            name: "goals.block",
            prefix,
            input: (id: string) => ({
              ...block,
              blocker: { kind: "goal", goal_id: "goal_none000000000000" },
              attempt_evidence: { kind, id },
            }),
            compound: "missing blocker + missing evidence",
            errorCode: "GOAL_BLOCKER_INVALID",
          },
        ]),
        ...["ep_", "strm_"].map((prefix) => ({
          name: "openQuestions.correctResolution",
          prefix,
          input: (id: string) => ({
            ...correct,
            open_question_id: unresolved.id,
            evidence: [{ id, basis: "own_read" }],
          }),
          compound: "unresolved target + missing evidence",
          errorCode: "OPEN_QUESTION_CORRECTION_NOT_RESOLVED",
        })),
        ...["ep_", "strm_"].flatMap((prefix) => [
          {
            name: "openQuestions.resolve",
            prefix,
            input: (id: string) => ({
              ...resolve,
              open_question_id: resolved.id,
              [prefix === "ep_"
                ? "resolution_evidence_episode_ids"
                : "resolution_evidence_stream_entry_ids"]: [id],
            }),
            compound: "resolved target + missing evidence",
            errorCode: "OPEN_QUESTION_CITATION_NOT_FOUND",
          },
          {
            name: "openQuestions.resolve",
            prefix: "oq_",
            input: (id: string) => ({
              ...resolve,
              open_question_id: id,
              [prefix === "ep_"
                ? "resolution_evidence_episode_ids"
                : "resolution_evidence_stream_entry_ids"]: [prefix + "none000000000000"],
            }),
            compound: "missing target + missing evidence (evidence checked first)",
            errorCode: "OPEN_QUESTION_CITATION_NOT_FOUND",
          },
          {
            name: "openQuestions.correctResolution",
            prefix,
            input: (id: string) => ({
              ...correct,
              open_question_id: "oq_none000000000000",
              evidence: [{ id, basis: "own_read" }],
            }),
            compound: "missing target + missing evidence (target checked first)",
            errorCode: "OPEN_QUESTION_NOT_FOUND",
          },
        ]),
        {
          name: "openQuestions.create",
          prefix: "semn_",
          input: (id) => ({
            question: "Synthetic missing references",
            related_episode_ids: ["ep_none000000000000"],
            related_semantic_node_ids: [id],
          }),
          compound: "both reference collections missing",
          errorCode: "TOOL_INPUT_INVALID",
        },
        {
          name: "outbound.post",
          prefix: "sess_",
          input: (id) => ({ target_session_id: id, instruction: "Synthetic outbound" }),
          context: { sessionId: "sess_none000000000000" as SessionId },
          compound: "current session + missing target (current checked first)",
          errorCode: "OUTBOUND_POST_TARGET_IS_CURRENT_SESSION",
        },
      ];
      expect(new Set(cases.map((test) => test.name)).size).toBe(17);
      const questionCount = harness.db.prepare("SELECT COUNT(*) AS n FROM open_questions").get()!.n;
      for (const test of cases) {
        const label = `${test.name}: ${test.compound ?? "single failure"}`;
        const handle = test.prefix + "none";
        const fullId = handle + "000000000000";
        const results = [];
        for (const id of [fullId, handle]) {
          const result = await dispatcher.dispatch({
            toolName: `tool.${test.name}`,
            input: test.input(id),
            origin: "autonomous",
            ...test.context,
          });
          expect(result, `${label}: ${id}`).toMatchObject(
            test.errorCode === undefined ? { ok: true } : { ok: false, errorCode: test.errorCode },
          );
          results.push(
            result.ok
              ? { ok: true, output: result.output }
              : { ok: false, errorCode: result.errorCode, error: result.error },
          );
        }
        expect(results[1], label).toEqual(results[0]);
        if (test.name === "openQuestions.ruminations")
          expect(results[0]).toEqual({ ok: true, output: { ruminations: [], has_more: false } });
        if (test.name === "ownRecords.list")
          expect(results[0]).toMatchObject({
            ok: true,
            output: { records: [{ kind: "goal_disposition" }], has_more: false },
          });
      }
      expect(postOutbound).not.toHaveBeenCalled();
      expect(harness.openQuestionsRepository.get(question.id)).toEqual(resolved);
      expect(harness.openQuestionsRepository.get(unresolved.id)).toEqual(unresolved);
      expect(harness.goalsRepository.get(goal.id)).toEqual(goalBefore);
      expect(harness.db.prepare("SELECT COUNT(*) AS n FROM open_questions").get()!.n).toBe(
        questionCount,
      );
    } finally {
      await harness.cleanup();
    }
  });

  it("persists a mixed exact/prefix reference array and echoes only the resolved elements", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const first = await harness.episodicRepository.createEpisode(createEpisodeFixture());
      const second = await harness.episodicRepository.createEpisode(createEpisodeFixture());
      const node = await harness.semanticNodeRepository.insert(createSemanticNodeFixture());
      const handle = second.id.slice(0, 7);
      const result = await dispatcher.dispatch({
        toolName: "tool.openQuestions.create",
        origin: "autonomous",
        input: {
          question: "Synthetic mixed references",
          related_episode_ids: [first.id, handle],
          related_semantic_node_ids: [node.id],
        },
      });
      expect(result).toMatchObject({
        ok: true,
        output: {
          openQuestion: {
            related_episode_ids: [first.id, second.id],
            related_semantic_node_ids: [node.id],
          },
          id_resolutions: [
            { field: "related_episode_ids.1", input: handle, resolved_id: second.id },
          ],
        },
      });
      if (!result.ok) throw new Error(result.error);
      const output = result.output as {
        openQuestion: { id: Parameters<typeof harness.openQuestionsRepository.get>[0] };
      };
      expect(
        harness.openQuestionsRepository.get(output.openQuestion.id)?.related_episode_ids,
      ).toEqual([first.id, second.id]);
    } finally {
      await harness.cleanup();
    }
  });

  it("keeps short-handle outbound target authorization identical to full IDs", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const sessionsRepository = new SessionsRepository({ db: harness.db, clock: harness.clock });
      const ensure = (suffix: string, status: "active" | "archived" = "active") =>
        sessionsRepository.ensure({
          session_id: `sess_${suffix}000000000000` as SessionId,
          source_type: "demo",
          label: "Synthetic session",
          audience_label: "Synthetic audience",
          conversation_kind: "demo",
          audience_role: "operator",
          status,
        });
      const current = ensure("here");
      const target = ensure("dest");
      const archived = ensure("arch", "archived");
      const denied = ensure("deny");
      const policy = new AutonomousOutboundPolicy({
        config: {
          ...harness.config.autonomy.proactiveOutbound,
          enabled: true,
          allowByCreatorDirective: false,
          allowByConfig: { sessionIds: [target.session_id], sourceTypes: [] },
          maxPostsPerWindow: 100,
          maxPostsPerTargetPerWindow: 100,
        },
        sessionsRepository,
        creatorDirectiveRepository: harness.creatorDirectiveRepository,
        createStreamReader: (sessionId) =>
          new StreamReader({ dataDir: harness.tempDir, sessionId }),
        transportSourceTypes: ["demo"],
        clock: harness.clock,
      });
      const postOutbound = vi.fn(async ({ targetSession }: { targetSession: typeof target }) => ({
        targetSessionId: targetSession.session_id,
        status: "target_busy" as const,
        emitted: false,
        response: "",
        deliveryOutcome: { state: "target_busy" as const, reason: "target_session_busy" as const },
      }));
      const dispatcher = createHarnessToolDispatcher(harness);
      dispatcher.register(
        createOutboundPostTool({
          sessionsRepository,
          actionRepository: harness.actionRepository,
          connectorRegistry: { has: () => true },
          autonomousOutboundPolicy: policy,
          postOutbound,
          clock: harness.clock,
        }),
      );
      const cases: Array<{
        target: typeof target;
        context: Partial<ToolDispatchCall>;
        errorCode?: string;
      }> = [
        { target: current, context: {}, errorCode: "OUTBOUND_POST_TARGET_IS_CURRENT_SESSION" },
        { target: archived, context: {}, errorCode: "OUTBOUND_POST_TARGET_ARCHIVED" },
        {
          target,
          context: { currentSenderBorgRole: null },
          errorCode: "OUTBOUND_POST_UNAUTHORIZED",
        },
        {
          target,
          context: { sessionAudienceRole: "participant" },
          errorCode: "OUTBOUND_POST_UNAUTHORIZED",
        },
        { target, context: {} },
        {
          target: denied,
          context: { origin: "autonomous" },
          errorCode: "AUTONOMOUS_OUTBOUND_TARGET_NOT_AUTHORIZED",
        },
        { target, context: { origin: "autonomous" } },
      ];
      let turn = 0;
      for (const test of cases) {
        const results = [];
        const handle = test.target.session_id.slice(0, 9);
        const before = postOutbound.mock.calls.length;
        for (const id of [test.target.session_id, handle]) {
          const result = await dispatcher.dispatch({
            toolName: "tool.outbound.post",
            sessionId: current.session_id,
            origin: "deliberator",
            currentSenderBorgRole: "creator",
            turnId: `synthetic-outbound-${turn++}`,
            ...test.context,
            input: { target_session_id: id, instruction: "Synthetic outbound instruction" },
          });
          expect(result).toMatchObject(
            test.errorCode === undefined ? { ok: true } : { ok: false, errorCode: test.errorCode },
          );
          if (result.ok) {
            const { id_resolutions, ...output } = result.output as Record<string, unknown>;
            expect(id_resolutions).toEqual(
              id === handle
                ? [
                    {
                      field: "target_session_id",
                      input: handle,
                      resolved_id: test.target.session_id,
                    },
                  ]
                : undefined,
            );
            results.push({ ok: true, output });
          } else {
            if (id === handle)
              expect(result.error).toContain(`"resolved_id":"${test.target.session_id}"`);
            results.push({
              ok: false,
              errorCode: result.errorCode,
              error: result.error.split("\n")[0],
            });
          }
        }
        expect(results[1]).toEqual(results[0]);
        expect(postOutbound.mock.calls.length - before).toBe(test.errorCode === undefined ? 2 : 0);
      }
      expect(
        postOutbound.mock.calls.every(
          ([input]) => input.targetSession.session_id === target.session_id,
        ),
      ).toBe(true);
    } finally {
      await harness.cleanup();
    }
  });

  it.each([false, true])(
    "counts outbound target caps identically when the first attempt uses a handle: %s",
    async (useHandle) => {
      const harness = await createOfflineTestHarness();
      try {
        const sessionsRepository = new SessionsRepository({ db: harness.db, clock: harness.clock });
        const current = sessionsRepository.ensure({
          session_id: createSessionId(),
          source_type: "demo",
          label: "Synthetic current",
          audience_label: "Synthetic current audience",
          conversation_kind: "demo",
        });
        const target = sessionsRepository.ensure({
          session_id: createSessionId(),
          source_type: "demo",
          label: "Synthetic target",
          audience_label: "Synthetic target audience",
          conversation_kind: "demo",
        });
        const createStreamReader = (sessionId: SessionId) =>
          new StreamReader({ dataDir: harness.tempDir, sessionId });
        const policy = new AutonomousOutboundPolicy({
          config: {
            ...harness.config.autonomy.proactiveOutbound,
            enabled: true,
            allowByCreatorDirective: false,
            allowByConfig: { sessionIds: [target.session_id], sourceTypes: [] },
            maxPostsPerWindow: 100,
            maxPostsPerTargetPerWindow: 1,
          },
          sessionsRepository,
          creatorDirectiveRepository: harness.creatorDirectiveRepository,
          createStreamReader,
          transportSourceTypes: ["demo"],
          clock: harness.clock,
        });
        const postOutbound = vi.fn(async () => ({
          targetSessionId: target.session_id,
          status: "target_busy" as const,
          emitted: false,
          response: "",
          deliveryOutcome: {
            state: "target_busy" as const,
            reason: "target_session_busy" as const,
          },
        }));
        const dispatcher = createHarnessToolDispatcher(harness);
        dispatcher.register(
          createOutboundPostTool({
            sessionsRepository,
            actionRepository: harness.actionRepository,
            connectorRegistry: { has: () => true },
            autonomousOutboundPolicy: policy,
            postOutbound,
            clock: harness.clock,
          }),
        );
        const handle = target.session_id.slice(0, 9);
        const first = await dispatcher.dispatch({
          toolName: "tool.outbound.post",
          sessionId: current.session_id,
          turnId: "synthetic-cap-first",
          origin: "autonomous",
          input: {
            target_session_id: useHandle ? handle : target.session_id,
            instruction: "Synthetic instruction",
          },
        });
        expect(first).toMatchObject({ ok: true });
        const calls = createStreamReader(current.session_id)
          .tail(2)
          .filter((entry) => entry.kind === "tool_call");
        expect(calls[0]!.content).toMatchObject({
          input: { target_session_id: target.session_id },
          ...(useHandle
            ? {
                id_resolutions: [
                  { field: "target_session_id", input: handle, resolved_id: target.session_id },
                ],
              }
            : {}),
        });
        for (const [index, id] of [target.session_id, handle].entries()) {
          const next = await dispatcher.dispatch({
            toolName: "tool.outbound.post",
            sessionId: current.session_id,
            turnId: `synthetic-cap-next-${index}`,
            origin: "autonomous",
            input: { target_session_id: id, instruction: "Synthetic retry" },
          });
          expect(next).toMatchObject({
            ok: false,
            errorCode: "AUTONOMOUS_OUTBOUND_TARGET_CAP_EXCEEDED",
          });
        }
        expect(postOutbound).toHaveBeenCalledTimes(1);
      } finally {
        await harness.cleanup();
      }
    },
  );

  it("searches episodic memory", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const llm = new FakeLLMClient();
    const borg = await openTestBorg(tempDir, llm);

    try {
      const entry = await borg.stream.append({
        kind: "user_msg",
        content: "planning sync for sprint follow-up",
      });
      llm.pushResponse({
        text: "",
        input_tokens: 10,
        output_tokens: 5,
        stop_reason: "tool_use",
        tool_calls: [
          {
            id: "toolu_extract_2",
            name: "EmitEpisodeCandidates",
            input: {
              episodes: [
                {
                  title: "Planning sync",
                  narrative: "The team aligned on the sprint plan and next steps.",
                  source_stream_ids: [entry.id],
                  participants: ["team"],
                  location: null,
                  tags: ["planning"],
                  confidence: 0.8,
                  significance: 0.8,
                },
              ],
            },
          },
        ],
      });
      await borg.episodic.extract({
        session: DEFAULT_SESSION_ID,
      });

      const tool = createEpisodicSearchTool({
        searchEpisodes: (query, limit, context) =>
          borg.episodic.search(query, {
            limit,
            audienceEntityId: context.audienceEntityId,
          }),
      });
      const result = await tool.invoke(
        {
          query: "planning",
        },
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "autonomous",
        },
      );

      expect(result.episodes[0]?.title).toBe("Planning sync");
    } finally {
      await borg.close();
    }
  });

  it("returns usable episodic evidence from search results", async () => {
    const longNarrative = `${"The team traced the retrieval path and compared the tool payload to the prompt evidence. ".repeat(
      8,
    )}The final sentence should be truncated.`;
    const citationAudience = createEntityId();
    const episode = createEpisodeFixture({
      title: "Retrieval evidence review",
      narrative: longNarrative,
      participants: ["Ari", "Sam"],
      tags: ["retrieval", "tools"],
      start_time: 1_700_000,
      end_time: 1_701_000,
      audience_entity_id: citationAudience,
      shared: false,
    });
    const tool = createEpisodicSearchTool({
      searchEpisodes: async (_query, limit, _context) => {
        expect(limit).toBe(5);

        return [
          {
            episode,
            score: 0.82,
            rawScore: 0.82,
            scoreBreakdown: {
              similarity: 0.91,
              decayedSalience: 0.73,
              heat: 2,
              goalRelevance: 0,
              valueAlignment: 0,
              timeRelevance: 0.44,
              moodBoost: 0,
              socialRelevance: 0,
              entityRelevance: 0,
              suppressionPenalty: 0,
            },
            citationChain: [
              {
                id: episode.source_stream_ids[0]!,
                timestamp: 1_699_990,
                kind: "user_msg",
                content: "We need the search tool to return evidence, not only ids.",
                session_id: DEFAULT_SESSION_ID,
                compressed: false,
                sender_entity_id: null,
                reply_target_entity_id: null,
              },
            ],
          },
        ];
      },
    });

    const result = await tool.invoke(
      {
        query: "retrieval evidence",
      },
      {
        sessionId: DEFAULT_SESSION_ID,
        origin: "deliberator",
      },
    );

    expect(result.episodes).toHaveLength(1);
    expect(result.episodes[0]).toMatchObject({
      id: episode.id,
      title: "Retrieval evidence review",
      participants: ["Ari", "Sam"],
      tags: ["retrieval", "tools"],
      start_time: 1_700_000,
      end_time: 1_701_000,
      source_stream_ids: episode.source_stream_ids,
      score: 0.82,
      score_breakdown: {
        similarity: 0.91,
        decayed_salience: 0.73,
        time_relevance: 0.44,
      },
      citation_chain: [
        expect.objectContaining({
          id: episode.source_stream_ids[0],
          kind: "user_msg",
          content: "We need the search tool to return evidence, not only ids.",
          disclosure: expect.stringContaining("disclosure_class=relationship_private"),
          disclosure_label: expect.objectContaining({
            disclosure_class: "relationship_private",
            private_to_entity_ids: [citationAudience],
          }),
        }),
      ],
    });
    expect(result.episodes[0]?.narrative.length).toBeLessThanOrEqual(400);
    expect(result.episodes[0]?.narrative).toContain("The team traced the retrieval path");
  });

  it("marks a degraded search structurally and identifies search timing explicitly", async () => {
    const tool = createEpisodicSearchTool({
      searchEpisodes: async () => ({
        episodes: [],
        degradations: [{ subsystem: "recall_expansion", reason: "internal transport detail" }],
      }),
    });
    expect(tool.timeoutClass).toBe("search");
    const output = await tool.invoke(
      { query: "input" },
      { sessionId: DEFAULT_SESSION_ID, origin: "deliberator" },
    );
    expect(output).toMatchObject({
      retrieval_status: { degraded: true, subsystems: ["recall_expansion"] },
    });
    expect(JSON.stringify(output)).not.toContain("internal transport detail");
  });

  it("reads one full episode or indexed stream record across sessions with disclosure labels", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const alice = harness.entityRepository.resolve("Alice");
      const bob = harness.entityRepository.resolve("Bob");
      const sessionId = createSessionId();
      const fullText = "条件と具体例。".repeat(150) + "最後の例外も保持する。";
      const entryIndex = new StreamEntryIndexRepository({
        db: harness.db,
        dataDir: harness.tempDir,
      });
      const writer = new StreamWriter({
        dataDir: harness.tempDir,
        sessionId,
        entryIndex,
        clock: harness.clock,
      });
      const entry = await writer.append({ kind: "user_msg", content: fullText, audience: "Bob" });
      const episode = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          narrative: fullText,
          audience_entity_id: bob,
          shared: false,
          source_stream_ids: [entry.id],
        }),
      );
      const dispatcher = createHarnessToolDispatcher(harness);
      const readEpisode = await dispatcher.dispatch({
        toolName: "tool.episodic.get",
        input: { episode_id: episode.id },
        origin: "autonomous",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: alice,
      });
      expect(readEpisode).toMatchObject({
        ok: true,
        output: {
          episode: {
            id: episode.id,
            narrative: fullText,
            source_stream_ids: [entry.id],
            lineage: episode.lineage,
            archived: false,
            lifecycle_status: "active",
            disclosure: expect.stringContaining("relationship_private"),
            disclosure_label: { private_to_entity_ids: [bob] },
          },
        },
      });
      const readStream = await dispatcher.dispatch({
        toolName: "tool.stream.get",
        input: { stream_entry_id: entry.id },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: alice,
      });
      expect(readStream).toMatchObject({
        ok: true,
        output: {
          entry: {
            id: entry.id,
            session_id: sessionId,
            timestamp: entry.timestamp,
            timestamp_iso: new Date(entry.timestamp).toISOString(),
            text: fullText,
            active: true,
            disclosure: expect.stringContaining("relationship_private"),
            disclosure_label: { private_to_entity_ids: [bob] },
          },
        },
      });
      const familyId = createConsolidationFamilyId();
      const summary = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          episode_kind: "consolidation_version",
          consolidation_family_id: familyId,
          consolidation_coverage_hash: "fixture-coverage",
          audience_entity_id: bob,
          shared: false,
        }),
      );
      harness.db
        .prepare(
          `INSERT INTO consolidation_families
        (family_id, current_version_episode_id, coverage_hash, policy_version, created_at, updated_at)
        VALUES (?, ?, ?, 1, ?, ?)`,
        )
        .run(familyId, summary.id, "fixture-coverage", harness.clock.now(), harness.clock.now());
      harness.db
        .prepare(
          `INSERT INTO consolidation_members
        (family_id, raw_episode_id, source_stream_ids_json, added_by_version_episode_id)
        VALUES (?, ?, ?, ?)`,
        )
        .run(familyId, episode.id, JSON.stringify(episode.source_stream_ids), summary.id);
      expect(await harness.episodicRepository.get(episode.id)).toBeNull();
      expect(
        await dispatcher.dispatch({
          toolName: "tool.episodic.get",
          input: { episode_id: episode.id },
          origin: "autonomous",
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: alice,
        }),
      ).toMatchObject({
        ok: true,
        output: {
          episode: {
            narrative: fullText,
            archived: false,
            lifecycle_status: "inactive",
            disclosure_label: { private_to_entity_ids: [bob] },
          },
        },
      });
      harness.episodicRepository.archiveEpisode(episode.id, {
        caller: "internal-tools.test",
        reason: "lifecycle fixture",
        process: "curator",
      });
      const episodeHandle = episode.id.slice(0, 7);
      expect(
        await dispatcher.dispatch({
          toolName: "tool.episodic.get",
          input: { episode_id: episodeHandle },
          origin: "autonomous",
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: alice,
        }),
      ).toMatchObject({
        ok: true,
        output: {
          id_resolutions: [{ field: "episode_id", input: episodeHandle, resolved_id: episode.id }],
          episode: {
            narrative: fullText,
            archived: true,
            lifecycle_status: "archived",
          },
        },
      });
      const streamHandle = entry.id.slice(0, 9);
      expect(
        await dispatcher.dispatch({
          toolName: "tool.stream.get",
          input: { stream_entry_id: streamHandle },
          origin: "autonomous",
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: alice,
        }),
      ).toMatchObject({
        ok: true,
        output: {
          entry: { id: entry.id, session_id: sessionId, text: fullText },
          id_resolutions: [
            { field: "stream_entry_id", input: streamHandle, resolved_id: entry.id },
          ],
        },
      });
      for (const [toolName, input, field] of [
        ["tool.episodic.get", { episode_id: createEpisodeId() }, "episode"],
        ["tool.stream.get", { stream_entry_id: createStreamEntryId() }, "entry"],
        [SEMANTIC_GET_TOOL_NAME, { node_id: createSemanticNodeId() }, "node"],
      ] as const) {
        expect(
          await dispatcher.dispatch({
            toolName,
            input,
            origin: "autonomous",
            sessionId: DEFAULT_SESSION_ID,
          }),
        ).toMatchObject({ ok: true, output: { [field]: null } });
      }
    } finally {
      await harness.cleanup();
    }
  });

  it("reads a private semantic node globally and counts edges by relation, direction and validity", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const sourceAudience = createEntityId();
      const source = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({ audience_entity_id: sourceAudience, shared: false }),
      );
      const { semanticNodeRepository, semanticEdgeRepository } = harness;
      const evidenceEpisodeIds = [source.id];
      const node = await semanticNodeRepository.insert(
        createSemanticNodeFixture({
          description: "合成の記録。 السجل التجريبي.",
          source_episode_ids: evidenceEpisodeIds,
        }),
      );
      const supporter = await semanticNodeRepository.insert(
        createSemanticNodeFixture({ source_episode_ids: evidenceEpisodeIds }),
      );
      const now = harness.clock.now();
      const supports = "supports";
      const relatedTo = "related_to";
      const inbound = {
        from_node_id: supporter.id,
        to_node_id: node.id,
        relation: supports,
        evidence_episode_ids: evidenceEpisodeIds,
      } as const;
      const supportingEdge = semanticEdgeRepository.addEdge(
        createSemanticEdgeFixture({ ...inbound, valid_from: now }),
      );
      semanticEdgeRepository.addEdge(
        createSemanticEdgeFixture({ ...inbound, valid_from: now - 1, valid_to: now }),
      );
      const outbound = {
        from_node_id: node.id,
        to_node_id: supporter.id,
        evidence_episode_ids: evidenceEpisodeIds,
      };
      semanticEdgeRepository.addEdge(
        createSemanticEdgeFixture({ ...outbound, relation: supports, valid_from: now + 1 }),
      );
      semanticEdgeRepository.addEdge(
        createSemanticEdgeFixture({ ...outbound, relation: relatedTo }),
      );

      const dispatcher = createHarnessToolDispatcher(harness);
      const turn = {
        sessionId: createSessionId(),
        origin: "deliberator" as const,
        audienceEntityId: createEntityId(),
      };
      const input = { node_id: node.id };
      const read = await dispatcher.dispatch({
        ...turn,
        toolName: SEMANTIC_GET_TOOL_NAME,
        input,
      });
      expect(read.ok ? read.output : read).toEqual({
        node: expect.objectContaining({
          id: node.id,
          description: node.description,
          status: node.status,
          created_at: node.created_at,
          created_at_iso: new Date(node.created_at).toISOString(),
          disclosure_label: {
            disclosure_class: "relationship_private",
            origin_audience_entity_ids: [sourceAudience],
            private_to_entity_ids: [sourceAudience],
            public_to_entity_ids: [],
          },
        }),
        edge_counts: [
          { relation: relatedTo, direction: "out", total_count: 1, valid_count: 1 },
          { relation: supports, direction: "in", total_count: 2, valid_count: 1 },
          { relation: supports, direction: "out", total_count: 1, valid_count: 0 },
        ],
      });
      const walk = {
        ...turn,
        toolName: "tool.semantic.walk",
        input: { ...input, relation: supports },
      };
      expect(await dispatcher.dispatch(walk)).toMatchObject({ ok: true, output: { steps: [] } });
      expect(
        await dispatcher.dispatch({ ...walk, input: { ...walk.input, direction: "in" } }),
      ).toMatchObject({
        ok: true,
        output: { steps: [{ node: { id: supporter.id }, edgePath: [{ id: supportingEdge.id }] }] },
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("reads a goal in any status by id with its full row, sources, block state, next step and disclosure label", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const { goalsRepository, executiveStepsRepository, clock } = harness;
      const provenance = { kind: "manual" } as const;
      const audience = createEntityId();
      const counterparty = createEntityId();
      const description = "合成の目標。".repeat(60) + " هدف تجريبي.";
      const terminalCondition = "完了の条件。".repeat(60);
      const progressNotes = "最初の記録。";
      const targetAt = clock.now() + 86_400_000;
      const sourceText = "目標の出所となった発言。";
      const source = await new StreamWriter({
        dataDir: harness.tempDir,
        sessionId: createSessionId(),
        entryIndex: new StreamEntryIndexRepository({ db: harness.db, dataDir: harness.tempDir }),
        clock,
      }).append({ kind: "user_msg", content: sourceText });
      const addGoal = (text: string, sourceStreamEntryIds?: readonly StreamEntryId[]) =>
        goalsRepository.add({
          description: text,
          terminalCondition,
          priority: 7,
          targetAt,
          audienceEntityId: audience,
          counterpartyEntityId: counterparty,
          progressNotes,
          provenance,
          sourceStreamEntryIds,
        });
      const goal = addGoal(description, [source.id]);
      executiveStepsRepository.add({
        goalId: goal.id,
        description: "待機中の手順。",
        kind: "think",
        dueAt: clock.now() + 1_000,
        provenance,
      });
      const doing = executiveStepsRepository.add({
        goalId: goal.id,
        description: "進行中の手順。".repeat(50),
        kind: "act",
        status: "doing",
        provenance,
      });
      const blockReason = "試しましたが、まだ利用できません。";
      const blocked = goalsRepository.block(
        addGoal("止まった目標。").id,
        {
          blocker: { kind: "until", until: clock.now() + 3_600_000 },
          attempt_status: "attempted_unavailable",
          reason: blockReason,
        },
        provenance,
      );
      const retired = (["done", "abandoned", "superseded"] as const).map((disposition) => {
        const result = goalsRepository.retire(
          addGoal(`${disposition} の目標。`).id,
          "合成の理由",
          provenance,
          disposition,
        );
        if (result.status !== "applied") throw new Error("fixture goal was not retired");
        return result.goal;
      });
      const label = memoryDisclosureLabelMetadata(
        relationshipPrivateMemoryDisclosureLabel([audience]),
      );
      const createdAt = new Date(goal.created_at).toISOString();
      const dispatcher = createHarnessToolDispatcher(harness);
      const read = async (input: unknown, origin: ToolDispatchCall["origin"]) => {
        const result = await dispatcher.dispatch({
          toolName: GOAL_GET_TOOL_NAME,
          input,
          origin,
          sessionId: createSessionId(),
          audienceEntityId: createEntityId(),
        });
        expect(result.ok, JSON.stringify(result)).toBe(true);
        return (result as { output: unknown }).output;
      };

      expect(await read({ goal_id: goal.id }, "deliberator")).toEqual({
        goal: {
          id: goal.id,
          record_version: 1,
          status: "active",
          description,
          terminal_condition: terminalCondition,
          priority: 7,
          created_at: createdAt,
          last_progress_ts: createdAt,
          target_at: new Date(targetAt).toISOString(),
          target_assigned_at: createdAt,
          counterparty_entity_id: counterparty,
          owner_entity_id: null,
          audience_entity_id: audience,
          source_stream_entry_ids: [source.id],
          block: null,
          block_history: [],
          next_step: {
            id: doing.id,
            kind: "act",
            status: "doing",
            description: doing.description,
            due_at: null,
            last_attempt_ts: null,
            disclosure: expect.stringContaining("relationship_private"),
            disclosure_label: label,
          },
          progress_notes: progressNotes,
          progress_notes_total_chars: progressNotes.length,
          progress_notes_next_cursor: null,
          disclosure: expect.stringContaining("relationship_private"),
          disclosure_label: label,
        },
      });
      expect(await read({ goal_id: blocked.id }, "autonomous")).toMatchObject({
        goal: {
          status: "blocked",
          block: { reason: blockReason, unblocked_at: null },
          block_history: [{ reason: blockReason, unblocked_at: null }],
          disclosure_label: label,
        },
      });
      for (const [index, goalRecord] of retired.entries()) {
        expect(
          await read({ goal_id: goalRecord.id }, index % 2 === 0 ? "autonomous" : "deliberator"),
        ).toMatchObject({
          goal: {
            id: goalRecord.id,
            record_version: goalRecord.record_version,
            status: goalRecord.status,
            terminal_condition: terminalCondition,
            source_stream_entry_ids: [],
            progress_notes: goalRecord.progress_notes,
            next_step: null,
            disclosure_label: label,
          },
        });
      }
      expect(
        await dispatcher.dispatch({
          toolName: "tool.stream.get",
          input: { stream_entry_id: source.id },
          origin: "deliberator",
          sessionId: createSessionId(),
        }),
      ).toMatchObject({ ok: true, output: { entry: { id: source.id, text: sourceText } } });
      for (const origin of ["autonomous", "deliberator"] as const) {
        expect(await read({ goal_id: createGoalId() }, origin)).toEqual({ goal: null });
      }
      for (const turnOrigin of ["user", "autonomous"] as const) {
        expect(
          resolveFinalizerNonTerminalTools({ dispatcher, turnOrigin }).map((tool) => tool.name),
        ).toContain(GOAL_GET_TOOL_NAME);
      }
    } finally {
      await harness.cleanup();
    }
  });

  it("pages a goal's progress notes from the newest part back", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const provenance = { kind: "manual" } as const;
      const addGoal = (progressNotes: string | null) =>
        harness.goalsRepository.add({
          description: "記録の目標。",
          priority: 1,
          progressNotes,
          provenance,
        });
      const dispatcher = createHarnessToolDispatcher(harness);
      type NotesPage = {
        progress_notes: string | null;
        progress_notes_total_chars: number;
        progress_notes_next_cursor: number | null;
      };
      const readNotes = async (goalId: string, cursor?: number): Promise<NotesPage> => {
        const result = await dispatcher.dispatch({
          toolName: GOAL_GET_TOOL_NAME,
          input: {
            goal_id: goalId,
            ...(cursor === undefined ? {} : { progress_notes_cursor: cursor }),
          },
          origin: "autonomous",
          sessionId: DEFAULT_SESSION_ID,
        });
        expect(result.ok, JSON.stringify(result)).toBe(true);
        return (result as { output: { goal: NotesPage } }).output.goal;
      };
      const readAll = async (goalId: string, notes: string) => {
        const pages: NotesPage[] = [];
        let cursor: number | undefined;
        do {
          const page = await readNotes(goalId, cursor);
          expect(page.progress_notes_total_chars).toBe(notes.length);
          expect(page.progress_notes!.length).toBeLessThanOrEqual(GOAL_PROGRESS_NOTES_PAGE_CHARS);
          expect(page.progress_notes).toBe(
            notes.slice(page.progress_notes_next_cursor ?? 0, cursor ?? notes.length),
          );
          expect(page.progress_notes).toBe(toWellFormedUtf16(page.progress_notes!));
          pages.push(page);
          cursor = page.progress_notes_next_cursor ?? undefined;
        } while (cursor !== undefined);
        expect(
          pages
            .map((page) => page.progress_notes)
            .reverse()
            .join(""),
        ).toBe(notes);
        return pages;
      };

      const log = Array.from(
        { length: 900 },
        (_, index) => `[${index}] 進捗の記録 تقدم ${index} 🧭`,
      ).join("\n");
      const logPages = await readAll(addGoal(log).id, log);
      expect(logPages.length).toBeGreaterThan(2);
      expect(logPages[0]!.progress_notes).toBe(log.slice(-GOAL_PROGRESS_NOTES_PAGE_CHARS));

      // The first page's start falls inside an astral character and moves past it.
      const astral = "🧭".repeat(3_000) + "x";
      const astralPages = await readAll(addGoal(astral).id, astral);
      expect(astralPages.map((page) => page.progress_notes_next_cursor)).toEqual([2_002, null]);

      expect(await readNotes(addGoal(null).id)).toMatchObject({
        progress_notes: null,
        progress_notes_total_chars: 0,
        progress_notes_next_cursor: null,
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("reads an open question in any status by id with its full note, corrections, closing write, review and refusal state", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const { openQuestionsRepository: questions, identityService } = harness;
      const episode = await harness.episodicRepository.createEpisode(createEpisodeFixture());
      const goal = harness.goalsRepository.add({
        description: "問いの目標。",
        priority: 1,
        provenance: { kind: "manual" },
      });
      // A review link whose item is not in the queue: the repository labels it missing.
      const reviewId = 4_242;
      const audience = createEntityId();
      const nodeId = createSemanticNodeId();
      const offline = { kind: "offline", process: "ruminator" } as const;
      // The offline pass writes its own decisions this way.
      const ownPass = { throughReview: true };
      const text = "合成の長い問い。".repeat(200) + " سؤال تجريبي؟";
      const held = questions.add({
        question: text,
        urgency: 0.7,
        source: "contradiction",
        review_id: reviewId,
        goal_id: goal.id,
        audience_entity_id: audience,
        related_episode_ids: [episode.id],
        related_semantic_node_ids: [nodeId],
        provenance: { kind: "system" },
        last_touched: clock.now() - 100_000,
      });
      questions.recordRumination({
        open_question_id: held.id,
        note: "合成の反芻。",
        source_process: "ruminator",
        provenance: offline,
      });
      const refusedAt = clock.now() - 10_000;
      const backoffMs = 60_000;
      questions.recordRuminationAttemptForRun({
        open_question_id: held.id,
        source_run_id: createMaintenanceRunId(),
        outcome: "refused",
        attempted_at: refusedAt,
        maxConsecutiveRefusals: 1,
        refusalBackoffMs: backoffMs,
      });

      const addQuestion = (question: string) =>
        questions.add({ question, urgency: 0.5, source: "ruminator", provenance: offline });
      const resolve = (id: OpenQuestionId, note: string) => {
        const result = identityService.resolveOpenQuestion(
          id,
          {
            resolution_note: note,
            resolution_evidence_episode_ids: [episode.id],
            resolution_disclosure_label: relationshipPrivateMemoryDisclosureLabel([audience]),
          },
          offline,
          ownPass,
        );
        if (result.status !== "applied") throw new Error("fixture resolution was not applied");
        return result.record;
      };
      // Over 4,000 characters, as the longest live notes are: returned whole.
      const note = "解決の記録。".repeat(700) + " ملاحظة.";
      const answered = resolve(addQuestion("答えられた問い。").id, note);
      const dispatcher = createHarnessToolDispatcher(harness);
      const correction = {
        correction_note: "訂正の内容。",
        corrects_span: "解決の記録。",
        evidence: [{ id: episode.id, basis: "own_read" }],
      } as const;
      const corrected = await dispatcher.dispatch({
        toolName: RESOLUTION_CORRECTION_TOOL_NAME,
        input: { open_question_id: answered.id, ...correction },
        origin: "autonomous",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: createEntityId(),
      });
      expect(corrected.ok, JSON.stringify(corrected)).toBe(true);

      // Resolved once with an audited write, reopened, then resolved by a write that logs nothing:
      // the earlier write is not the one behind the current resolution.
      const reopenedId = resolve(addQuestion("再び開かれた問い。").id, "最初の答え。").id;
      clock.advance(1_000);
      questions.reopenForReversal(reopenedId);
      clock.advance(1_000);
      questions.resolve(reopenedId, {
        resolution_note: "記録のない答え。",
        resolution_evidence_episode_ids: [episode.id],
      });

      const primary = addQuestion("主な問い。");
      const duplicate = addQuestion("重複した問い。");
      questions.recordRumination({
        open_question_id: duplicate.id,
        note: "重複の反芻。",
        source_process: "ruminator",
        provenance: offline,
      });
      const mergeReason = "duplicate_merge";
      identityService.mergeOpenQuestionDuplicate(
        primary.id,
        duplicate.id,
        {},
        mergeReason,
        offline,
        ownPass,
      );

      const read = async (id: string, origin: ToolDispatchCall["origin"]) => {
        const result = await dispatcher.dispatch({
          toolName: OPEN_QUESTION_GET_TOOL_NAME,
          input: { open_question_id: id },
          origin,
          sessionId: createSessionId(),
          audienceEntityId: createEntityId(),
        });
        expect(result.ok, JSON.stringify(result)).toBe(true);
        return (result as { output: { open_question: Record<string, unknown> | null } }).output
          .open_question;
      };
      const label = memoryDisclosureLabelMetadata(
        relationshipPrivateMemoryDisclosureLabel([audience]),
      );
      const current = questions.get(held.id)!;

      const openRead = await read(held.id, "deliberator");
      expect(openRead).toEqual({
        id: held.id,
        record_version: current.record_version,
        status: "open",
        source: "contradiction",
        urgency: 0.7,
        question: text,
        review: { id: reviewId, kind: null, status: "missing" },
        goal_id: goal.id,
        audience_entity_id: audience,
        related_episode_ids: [episode.id],
        related_semantic_node_ids: [nodeId],
        provenance: { kind: "system" },
        created_at: new Date(held.created_at).toISOString(),
        last_touched: new Date(held.last_touched).toISOString(),
        resolved_at: null,
        resolution_version: null,
        resolution_note: null,
        resolution_evidence_episode_ids: [],
        resolution_evidence_stream_entry_ids: [],
        resolution_disclosure: null,
        resolution_disclosure_label: null,
        resolved_by_artifact_entry_id: null,
        abandoned_at: null,
        abandoned_reason: null,
        merged_into: null,
        closing_event: null,
        unresolved_rumination_ticks: 0,
        last_ruminated_at: null,
        recorded_rumination_notes: 1,
        refusal_state: {
          consecutive_refusals: 1,
          last_rumination_attempt_outcome: "refused",
          last_rumination_attempt_at: refusedAt,
          last_rumination_attempt_at_iso: new Date(refusedAt).toISOString(),
          refusal_backoff_until: refusedAt + backoffMs,
          refusal_backoff_until_iso: new Date(refusedAt + backoffMs).toISOString(),
        },
        disclosure: expect.stringContaining("relationship_private"),
        disclosure_label: label,
      });

      // review and refusal_state are the dormant-question wake's own objects.
      const [wake] = await createOpenQuestionDormantTrigger({
        openQuestionsRepository: questions,
        watermarkRepository: new StreamWatermarkRepository({ db: harness.db, clock }),
        dormantMs: 50_000,
        clock,
      }).scan();
      const wakeRow = annotateEpochFields(wake!.payload) as Record<string, unknown>;
      expect(wakeRow.open_question_id).toBe(held.id);
      expect(openRead!.review).toEqual(wakeRow.review);
      expect(openRead!.refusal_state).toEqual(wakeRow.refusal_state);

      const answeredRead = await read(answered.id, "autonomous");
      const answeredRecord = questions.get(answered.id)!;
      expect(answeredRead).toMatchObject({
        status: "resolved",
        resolved_at: new Date(answeredRecord.resolved_at!).toISOString(),
        resolution_version: answeredRecord.resolution_version,
        resolution_note: note,
        resolution_evidence_episode_ids: [episode.id],
        resolution_disclosure: expect.stringContaining("relationship_private"),
        resolution_disclosure_label: label,
        resolution_correction_count: 1,
        resolution_corrections: [
          {
            seq: 1,
            text: correction.correction_note,
            corrects_span: correction.corrects_span,
            evidence: correction.evidence,
            writer: { path: "tool", turn_kind: "autonomous" },
            created_at_iso: expect.any(String),
            disclosure: expect.any(String),
          },
        ],
        closing_event: {
          action: "resolve",
          provenance: offline,
          review_item_id: null,
          occurred_at: new Date(answeredRecord.resolved_at!).toISOString(),
        },
        recorded_rumination_notes: 0,
      });
      expect(answeredRead).not.toHaveProperty("refusal_state");
      // The record's label combines the question's, the note's and the correction's; the note's
      // own label sits right after the note.
      expect(answeredRead!.disclosure_label).toEqual(
        memoryDisclosureLabelMetadata(
          combineMemoryDisclosureLabels([
            selfPrivateMemoryDisclosureLabel(),
            relationshipPrivateMemoryDisclosureLabel([audience]),
            answeredRecord.resolution_corrections![0]!.disclosure_label,
          ]),
        ),
      );
      const keys = Object.keys(answeredRead!);
      expect(
        keys.slice(keys.indexOf("resolution_note"), keys.indexOf("resolution_note") + 3),
      ).toEqual(["resolution_note", "resolution_disclosure", "resolution_disclosure_label"]);
      expect(await read(reopenedId, "deliberator")).toMatchObject({
        status: "resolved",
        resolution_note: "記録のない答え。",
        closing_event: null,
      });

      expect(await read(duplicate.id, "autonomous")).toMatchObject({
        status: "abandoned",
        abandoned_reason: mergeReason,
        abandoned_at: expect.any(String),
        resolution_note: null,
        resolution_disclosure: null,
        merged_into: primary.id,
        closing_event: { action: "abandon", provenance: offline },
        recorded_rumination_notes: 0,
      });
      expect(await read(primary.id, "autonomous")).toMatchObject({
        status: "open",
        recorded_rumination_notes: 1,
      });

      for (const origin of ["autonomous", "deliberator"] as const) {
        expect(await read(createOpenQuestionId(), origin)).toBeNull();
      }
      for (const turnOrigin of ["user", "autonomous"] as const) {
        expect(
          resolveFinalizerNonTerminalTools({ dispatcher, turnOrigin }).map((tool) => tool.name),
        ).toContain(OPEN_QUESTION_GET_TOOL_NAME);
      }
    } finally {
      await harness.cleanup();
    }
  });

  it("reads an action record by id with its stored fields, state times and updates in time order", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const actions = harness.actionRepository;
      const participantName = "合成の参加者";
      const audienceName = "合成の聞き手";
      const participant = harness.entityRepository.resolve(participantName);
      const audience = harness.entityRepository.resolve(audienceName);
      const goal = harness.goalsRepository.add({
        description: "行動の目標。",
        priority: 1,
        provenance: { kind: "manual" },
      });
      const createdAt = clock.now();
      const minute = 60_000;
      const continued = makeActionRecord({
        description: "合成の行動 — إجراء تجريبي",
        actor: participant,
        audience_entity_id: audience,
        goal_id: goal.id,
        goal_link_basis: "extractor",
        state: "considering",
        created_at: createdAt,
        origin_stream_entry_ids: [createStreamEntryId()],
      });
      actions.add(continued);
      const continueWith = (
        state: ActionRecord["state"],
        updatedAt: number,
        text: string,
        turnId: string,
      ) =>
        actions.appendExtractionUpdate(
          continued.id,
          {
            ...continued,
            description: text,
            state,
            updated_at: updatedAt,
            provenance_stream_entry_ids: [createStreamEntryId()],
            selection_audit: {
              turn_id: turnId,
              candidate_index: 0,
              candidate_ids: [continued.id],
              candidate_omitted_count: 0,
              chosen_action_id: continued.id,
              rejection_reason: null,
              supplied_goal_ids: [],
              chosen_goal_id: null,
              goal_rejection_reason: null,
            },
          },
          turnId,
        );
      expect(
        continueWith("committed_to_do", createdAt + minute, "合成の約束。", "turn-a"),
      ).toMatchObject({ status: "applied" });
      expect(
        continueWith("completed", createdAt + 2 * minute, "合成の完了。", "turn-b"),
      ).toMatchObject({ status: "applied" });

      const plain = makeActionRecord({ description: "更新のない行動。", created_at: createdAt });
      actions.add(plain);
      const archived = makeActionRecord({ description: "片付けた行動。", created_at: createdAt });
      actions.add(archived);
      clock.advance(3 * minute);
      expect(
        archiveStaleAction({ actionId: archived.id, repository: actions, nowMs: clock.now() }),
      ).toMatchObject({ status: "success" });

      const dispatcher = createHarnessToolDispatcher(harness);
      const dispatch = (input: unknown, origin: ToolDispatchCall["origin"]) =>
        dispatcher.dispatch({
          toolName: ACTION_GET_TOOL_NAME,
          input,
          origin,
          sessionId: createSessionId(),
          audienceEntityId: createEntityId(),
        });
      type ReadAction = Record<string, unknown> & { updates: Record<string, unknown>[] };
      const read = async (id: string, origin: ToolDispatchCall["origin"]) => {
        const result = await dispatch({ action_id: id }, origin);
        expect(result.ok, JSON.stringify(result)).toBe(true);
        return (result as { output: { action: ReadAction | null } }).output.action;
      };
      // Every ISO sibling names the same instant as the stored number beside it.
      const expectIsoSiblings = (action: ReadAction) => {
        const rows: Record<string, unknown>[] = [action, ...action.updates];
        for (const row of rows) {
          for (const [key, value] of Object.entries(row)) {
            if (!key.endsWith("_iso")) continue;
            const storedValue = row[key.slice(0, -"_iso".length)];
            expect(value, key).toBe(epochMsToIso(storedValue));
          }
        }
      };
      const storedLabel = (record: ActionRecord) =>
        memoryDisclosurePayloadFields(actionMemoryDisclosureLabel(record));

      const stored = actions.get(continued.id)!;
      const history = actions.readUpdateHistory(continued.id, 5).updates.reverse();
      const iso = (ms: number) => new Date(ms).toISOString();
      for (const origin of ["autonomous", "deliberator"] as const) {
        const action = (await read(continued.id, origin))!;
        expect(action).toEqual({
          id: continued.id,
          state: "completed",
          state_disposition: "closed by outcome",
          description: continued.description,
          actor: participant,
          actor_display_name: participantName,
          audience_entity_id: audience,
          audience_display_name: audienceName,
          confidence: continued.confidence,
          goal_id: goal.id,
          goal_link_basis: "extractor",
          open_question_id: null,
          session_scope: null,
          session_anchor_id: null,
          canonicalized_by_artifact_entry_id: null,
          provenance_episode_ids: [],
          provenance_stream_entry_ids: stored.provenance_stream_entry_ids,
          origin_stream_entry_ids: continued.origin_stream_entry_ids,
          created_at: createdAt,
          created_at_iso: iso(createdAt),
          updated_at: createdAt + 2 * minute,
          updated_at_iso: iso(createdAt + 2 * minute),
          considering_at: createdAt,
          considering_at_iso: iso(createdAt),
          committed_at: createdAt + minute,
          committed_at_iso: iso(createdAt + minute),
          scheduled_at: null,
          scheduled_at_iso: null,
          completed_at: createdAt + 2 * minute,
          completed_at_iso: iso(createdAt + 2 * minute),
          not_done_at: null,
          not_done_at_iso: null,
          declined_at: null,
          declined_at_iso: null,
          expired_at: null,
          expired_at_iso: null,
          archived_at: null,
          archived_at_iso: null,
          unknown_at: null,
          unknown_at_iso: null,
          last_referenced_at_ms: createdAt,
          last_referenced_at_ms_iso: iso(createdAt),
          ...storedLabel(stored),
          update_count: 2,
          updates_omitted: 0,
          updates: history.map((update, index) => ({
            timestamp: createdAt + (index + 1) * minute,
            timestamp_iso: iso(createdAt + (index + 1) * minute),
            from_state: index === 0 ? "considering" : "committed_to_do",
            to_state: index === 0 ? "committed_to_do" : "completed",
            text: index === 0 ? "合成の約束。" : "合成の完了。",
            turn_id: index === 0 ? "turn-a" : "turn-b",
            source_stream_entry_ids: update.source_stream_entry_ids,
            ...memoryDisclosurePayloadFields(update.disclosure_label),
          })),
        });
        expectIsoSiblings(action);
      }

      const plainRead = (await read(plain.id, "autonomous"))!;
      expect(plainRead).toMatchObject({
        id: plain.id,
        state: "scheduled",
        state_disposition: "open",
        description: plain.description,
        actor: "borg",
        actor_display_name: null,
        audience_entity_id: null,
        audience_display_name: null,
        origin_stream_entry_ids: null,
        ...storedLabel(plain),
        update_count: 0,
        updates_omitted: 0,
        updates: [],
      });
      expectIsoSiblings(plainRead);

      const archivedRead = (await read(archived.id, "deliberator"))!;
      expect(archivedRead).toMatchObject({
        id: archived.id,
        state: "archived",
        state_disposition: "closed without an outcome",
        archived_at: clock.now(),
        archived_at_iso: iso(clock.now()),
        update_count: 0,
        updates: [],
      });
      expectIsoSiblings(archivedRead);

      for (const origin of ["autonomous", "deliberator"] as const) {
        expect(await read(createActionId(), origin)).toBeNull();
      }
      expect(await dispatch({ action_id: "not-an-action-id" }, "autonomous")).toMatchObject({
        ok: false,
      });
      for (const turnOrigin of ["user", "autonomous"] as const) {
        expect(
          resolveFinalizerNonTerminalTools({ dispatcher, turnOrigin }).map((tool) => tool.name),
        ).toContain(ACTION_GET_TOOL_NAME);
      }
    } finally {
      await harness.cleanup();
    }
  });

  it("pages private stream records by session, time, sender and kind, including inactive records", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    const sessionId = createSessionId();
    const entryIndex = new StreamEntryIndexRepository({
      db: harness.db,
      dataDir: harness.tempDir,
    });
    const writer = new StreamWriter({
      dataDir: harness.tempDir,
      sessionId,
      entryIndex,
      clock,
    });

    try {
      const senderName = "合成送信者";
      const audience = "合成会話";
      const sender = harness.entityRepository.resolve(senderName);
      const privateTo = harness.entityRepository.resolve(audience);
      const otherSender = createEntityId();
      const matchingMessage = {
        kind: "user_msg",
        sender_entity_id: sender,
        audience,
      } as const;
      const kinds = [matchingMessage.kind, "agent_msg"];
      const dispatcher = createHarnessToolDispatcher(harness);
      const dispatch = (input: unknown) =>
        dispatcher.dispatch({
          toolName: STREAM_LIST_TOOL_NAME,
          origin: "deliberator",
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: otherSender,
          input,
        });

      await writer.append({ ...matchingMessage, content: "Vor dem Zeitraum" });
      clock.advance(1);
      const head = "界".repeat(159);
      const text = head + "🌙 Fin de l’extrait";
      const inactive = await writer.append({ ...matchingMessage, content: text });
      const tied = await writer.append({ ...matchingMessage, content: "En el mismo instante" });
      await writer.append({ ...matchingMessage, kind: "thought", content: "別の種類" });
      await writer.append({
        ...matchingMessage,
        sender_entity_id: otherSender,
        content: "別の送信者",
      });
      await harness.streamWriter.append({ ...matchingMessage, content: "別の会話" });
      clock.advance(1);
      const newest = await writer.append({
        ...matchingMessage,
        kind: "agent_msg",
        content: "الحد الأخير",
      });
      clock.advance(1);
      await writer.append({ ...matchingMessage, content: "Después del intervalo" });
      await writer.append({
        kind: "internal_event",
        content: {
          event: QUARANTINED_USER_ENTRY_EVENT,
          source_stream_entry_id: inactive.id,
        },
      });

      const localSince = "1970-01-01T02:16:40.001";
      const query = {
        session_id: sessionId,
        sender_entity_id: sender,
        kinds,
        since: `${localSince}+02:00`,
        until: new Date(newest.timestamp).toISOString(),
        limit: 2,
      };
      const [firstTied, secondTied] = [inactive.id, tied.id].sort().reverse();
      const firstPage = await dispatch(query);
      expect(firstPage).toMatchObject({
        ok: true,
        output: {
          records: [{ id: newest.id }, { id: firstTied }],
          remaining_count: 1,
          next_cursor: { ts: tied.timestamp, entryId: firstTied },
        },
      });
      if (!firstPage.ok) throw new Error(firstPage.error);
      const cursor = (firstPage.output as { next_cursor: StreamCursor }).next_cursor;
      const lastPage = await dispatch({ ...query, cursor });
      expect(lastPage).toMatchObject({
        ok: true,
        output: {
          records: [{ id: secondTied }],
          remaining_count: 0,
          next_cursor: null,
        },
      });
      expect(inactive.id === firstTied ? firstPage : lastPage).toMatchObject({
        output: {
          records: expect.arrayContaining([
            {
              id: inactive.id,
              kind: inactive.kind,
              timestamp: inactive.timestamp,
              timestamp_iso: new Date(inactive.timestamp).toISOString(),
              sender_entity_id: sender,
              sender_display_name: senderName,
              audience,
              active: false,
              content: head,
              content_total_chars: text.length,
              frame_anomaly_labels: [],
              disclosure: expect.stringContaining("relationship_private"),
              disclosure_label: {
                disclosure_class: "relationship_private",
                origin_audience_entity_ids: [privateTo],
                private_to_entity_ids: [privateTo],
                public_to_entity_ids: [],
              },
            },
          ]),
        },
      });
      expect(
        await dispatcher.dispatch({
          toolName: "tool.stream.get",
          input: { stream_entry_id: inactive.id },
          origin: "autonomous",
        }),
      ).toMatchObject({
        ok: true,
        output: { entry: { id: inactive.id, text, active: false } },
      });
      expect(await dispatch({ ...query, limit: 21 })).toMatchObject({
        ok: false,
        errorCode: "TOOL_INPUT_INVALID",
      });
      const offsetExample = "2026-01-31T09:30:00+02:00";
      expect(dispatcher.getDefinition(STREAM_LIST_TOOL_NAME)?.description).toContain(offsetExample);
      const invalidBound = await dispatch({ ...query, since: localSince });
      expect(invalidBound).toMatchObject({
        ok: false,
        errorCode: "TOOL_INPUT_INVALID",
        error: expect.stringContaining(offsetExample),
      });
      expect(invalidBound).not.toMatchObject({ error: expect.stringContaining('"pattern"') });

      const emptySession = new SessionsRepository({ db: harness.db, clock }).ensure({
        session_id: createSessionId(),
        source_type: "demo",
        label: "Synthetic empty session",
        audience_label: audience,
        conversation_kind: "demo",
      });
      const emptyPage = {
        ok: true,
        output: { records: [], remaining_count: 0, next_cursor: null },
      };
      expect(await dispatch({ session_id: emptySession.session_id })).toMatchObject(emptyPage);
      expect(
        await dispatch({ session_id: sessionId, until: new Date(0).toISOString() }),
      ).toMatchObject(emptyPage);
    } finally {
      writer.close();
      await harness.cleanup();
    }
  });

  it("reads a record's turn id and lists one turn's records by it", async () => {
    const harness = await createOfflineTestHarness();
    const sessionId = createSessionId();
    const entryIndex = new StreamEntryIndexRepository({
      db: harness.db,
      dataDir: harness.tempDir,
    });
    const writer = new StreamWriter({
      dataDir: harness.tempDir,
      sessionId,
      entryIndex,
      clock: harness.clock,
    });

    try {
      const turnId = "turn-synthetic-listed";
      const incoming = await writer.append({ kind: "user_msg", content: "Wiadomość przed turą." });
      const reply = await writer.append({
        kind: "agent_msg",
        content: "Odpowiedź.",
        turn_id: turnId,
      });
      const writing = await writer.append({
        kind: "internal_event",
        turn_id: turnId,
        content: { kind: "unsent_closing_step_writing", sent: false, text: "Niewysłany szkic." },
      });
      await writer.append({
        kind: "agent_msg",
        content: "Inna tura.",
        turn_id: "turn-synthetic-other",
      });
      const dispatcher = createHarnessToolDispatcher(harness);
      const dispatch = (toolName: string, input: unknown) =>
        dispatcher.dispatch({ toolName, input, origin: "deliberator", sessionId });

      expect(await dispatch("tool.stream.get", { stream_entry_id: writing.id })).toMatchObject({
        ok: true,
        output: { entry: { id: writing.id, turn_id: turnId } },
      });
      expect(await dispatch("tool.stream.get", { stream_entry_id: incoming.id })).toMatchObject({
        ok: true,
        output: { entry: { id: incoming.id, turn_id: null } },
      });
      const listed = await dispatch(STREAM_LIST_TOOL_NAME, {
        session_id: sessionId,
        turn_id: turnId,
      });
      expect(listed).toMatchObject({ ok: true, output: { remaining_count: 0 } });
      expect(
        (listed as { output: { records: { id: string }[] } }).output.records
          .map((record) => record.id)
          .sort(),
      ).toEqual([reply.id, writing.id].sort());
    } finally {
      writer.close();
      await harness.cleanup();
    }
  });

  describe("stream search", () => {
    async function openSearchFixture() {
      const clock = new ManualClock(1_000_000);
      const harness = await createOfflineTestHarness({ clock });
      const sessionId = createSessionId();
      const entryIndex = new StreamEntryIndexRepository({
        db: harness.db,
        dataDir: harness.tempDir,
      });
      const writer = new StreamWriter({ dataDir: harness.tempDir, sessionId, entryIndex, clock });
      const audience = "合成会話";
      const privateTo = harness.entityRepository.resolve(audience);
      const sender = harness.entityRepository.resolve("合成送信者");
      const message = { kind: "user_msg", sender_entity_id: sender, audience } as const;
      const append = async (
        input: Parameters<StreamWriter["append"]>[0],
        target: Pick<StreamWriter, "append"> = writer,
      ) => {
        clock.advance(1);
        return target.append(input);
      };
      const before = await append({ ...message, content: "ZAŻÓŁĆ GĘŚLĄ vor dem Zeitraum" });
      const lead = "Ω".repeat(200);
      const tail = " jaźń, sagte sie.";
      const quarantined = await append({ ...message, content: `${lead} Zażółć gęślą${tail}` });
      const thought = await append({ ...message, kind: "thought", content: "zażółć gęślą" });
      const elsewhere = await append(
        { ...message, content: "zażółć GĘŚLĄ in einem anderen Gespräch" },
        harness.streamWriter,
      );
      const literal = await append({
        ...message,
        kind: "agent_msg",
        content: 'Formel (a+b)*[c]? kostet $5, sie sagte "Hallo" in C:\\Temp\\neu',
      });
      const after = await append({ ...message, content: "zażółć gęślą nach dem Zeitraum" });
      await append({
        kind: "internal_event",
        content: { event: QUARANTINED_USER_ENTRY_EVENT, source_stream_entry_id: quarantined.id },
      });

      return {
        clock,
        harness,
        sessionId,
        entryIndex,
        writer,
        append,
        message,
        audience,
        privateTo,
        records: { before, quarantined, thought, elsewhere, literal, after },
        quarantinedText: { lead, tail },
      };
    }

    type SearchPage = {
      records: Array<{ id: string } & Record<string, unknown>>;
      next_cursor: StreamCursor | null;
      searched: { kinds: string[]; examined: number; complete: boolean } & Record<string, unknown>;
    };

    it("finds records by folded literal text in every session, inactive ones included, with disclosure labels", async () => {
      const {
        harness,
        sessionId,
        writer,
        append,
        message,
        audience,
        privateTo,
        records,
        quarantinedText,
      } = await openSearchFixture();
      const { before, quarantined, thought, elsewhere, literal, after } = records;

      try {
        const dispatcher = createHarnessToolDispatcher(harness);
        const search = async (input: Record<string, unknown>) => {
          const result = await dispatcher.dispatch({
            toolName: STREAM_SEARCH_TOOL_NAME,
            origin: "deliberator",
            sessionId: DEFAULT_SESSION_ID,
            input,
          });
          if (!result.ok) throw new Error(result.error);
          return result.output as SearchPage;
        };
        const ids = (page: SearchPage) => page.records.map((record) => record.id);
        const query = "zażółć gęślą";

        const everywhere = await search({ query });
        expect(ids(everywhere)).toEqual([after.id, elsewhere.id, quarantined.id, before.id]);
        expect(ids(await search({ query: query.toUpperCase() }))).toEqual(ids(everywhere));
        expect(everywhere).toMatchObject({
          next_cursor: null,
          searched: {
            kinds: ["user_msg", "agent_msg"],
            since: null,
            until: null,
            examined: 5,
            complete: true,
          },
        });

        const row = everywhere.records.find((record) => record.id === quarantined.id)!;
        const text = `${quarantinedText.lead} Zażółć gęślą${quarantinedText.tail}`;
        const matchStart = quarantinedText.lead.length + 1;
        expect(row).toMatchObject({
          session_id: sessionId,
          kind: "user_msg",
          active: false,
          audience,
          match_start: matchStart,
          content_total_chars: text.length,
          disclosure_label: {
            disclosure_class: "relationship_private",
            private_to_entity_ids: [privateTo],
          },
        });
        expect(text.slice(matchStart, matchStart + query.length)).toBe("Zażółć gęślą");
        expect(row.content).toBe(text.slice(row.content_start as number).slice(0, 160));
        expect(row.content).toHaveLength(160);
        expect(row.content).toContain("Zażółć gęślą");
        const read = await dispatcher.dispatch({
          toolName: "tool.stream.get",
          origin: "autonomous",
          input: { stream_entry_id: quarantined.id },
        });
        expect(read).toMatchObject({
          ok: true,
          output: {
            entry: { disclosure: row.disclosure, disclosure_label: row.disclosure_label },
          },
        });
        expect(everywhere.records.find((record) => record.id === elsewhere.id)?.session_id).toBe(
          DEFAULT_SESSION_ID,
        );

        expect(ids(await search({ query, session_id: sessionId }))).toEqual([
          after.id,
          quarantined.id,
          before.id,
        ]);
        // Both bounds are inclusive: each lands exactly on a matching record.
        const bounds = {
          since: new Date(quarantined.timestamp).toISOString(),
          until: new Date(elsewhere.timestamp).toISOString(),
        };
        const bounded = await search({ query, ...bounds });
        expect(ids(bounded)).toEqual([elsewhere.id, quarantined.id]);
        expect(bounded.searched).toMatchObject(bounds);
        expect(ids(await search({ query, kinds: ["thought"] }))).toEqual([thought.id]);
        expect(ids(await search({ query, kinds: ["thought", "user_msg"] }))).toEqual([
          after.id,
          elsewhere.id,
          thought.id,
          quarantined.id,
          before.id,
        ]);

        for (const literalQuery of ["(a+b)*[c]?", '"hallo"', "c:\\temp\\", "$5", "$"]) {
          expect(ids(await search({ query: literalQuery })), literalQuery).toEqual([literal.id]);
        }
        expect(ids(await search({ query: "a.b" }))).toEqual([]);

        // A tool_call search does not find the call that is running it.
        expect(
          ids(await search({ query: "synthetischer Suchbegriff", kinds: ["tool_call"] })),
        ).toEqual([]);

        expect(
          await dispatcher.dispatch({
            toolName: STREAM_SEARCH_TOOL_NAME,
            origin: "autonomous",
            input: { query: "   " },
          }),
        ).toMatchObject({ ok: false, errorCode: "TOOL_INPUT_INVALID" });

        // İ lower-cases to two UTF-16 units; positions still count the original text.
        const dottedText = `${"İ".repeat(150)} zażółć gęślą ${"ж".repeat(150)}`;
        const dotted = await append({ ...message, content: dottedText });
        const [dottedRow] = (
          await search({ query, since: new Date(dotted.timestamp).toISOString() })
        ).records;
        expect(dottedRow).toMatchObject({ id: dotted.id, match_start: 151, content_start: 77 });
        expect(dottedRow!.content).toBe(dottedText.slice(77, 237));
      } finally {
        writer.close();
        await harness.cleanup();
      }
    });

    it("pages matches without repeats or gaps and says when a capped call left records unexamined", async () => {
      const { clock, harness, entryIndex, writer, records } = await openSearchFixture();
      const { before, quarantined, elsewhere, after } = records;
      const query = "ZAŻÓŁĆ GĘŚLĄ";
      const expected = [after.id, elsewhere.id, quarantined.id, before.id];

      try {
        const dispatcher = createHarnessToolDispatcher(harness);
        const pages: SearchPage[] = [];
        let cursor: StreamCursor | null = null;
        do {
          const result = await dispatcher.dispatch({
            toolName: STREAM_SEARCH_TOOL_NAME,
            origin: "autonomous",
            input: { query, limit: 1, ...(cursor === null ? {} : { cursor }) },
          });
          if (!result.ok) throw new Error(result.error);
          const page = result.output as SearchPage;
          pages.push(page);
          cursor = page.next_cursor;
        } while (cursor !== null);
        expect(pages.flatMap((page) => page.records.map((record) => record.id))).toEqual(expected);
        expect(pages.at(-1)?.searched.complete).toBe(true);

        const capped = createStreamSearchTool({
          dataDir: harness.tempDir,
          entryIndex,
          sessionsRepository: new SessionsRepository({ db: harness.db, clock }),
          entityRepository: harness.entityRepository,
          sourceStreamAudienceDisclosureResolver: new SourceStreamAudienceDisclosureResolver({
            dataDir: harness.tempDir,
            entryIndex,
            sessionsRepository: { getMany: () => [] },
            entityRepository: harness.entityRepository,
          }),
          maxExaminedRecordsPerCall: 2,
        });
        const searchCapped = (cursorInput?: StreamCursor) =>
          capped.invoke(
            capped.inputSchema.parse({
              query,
              ...(cursorInput === undefined ? {} : { cursor: cursorInput }),
            }),
            { sessionId: DEFAULT_SESSION_ID, origin: "autonomous" },
          );
        const first = await searchCapped();
        expect(first.records.map((record) => record.id)).toEqual([after.id]);
        expect(first.searched).toMatchObject({ examined: 2, complete: false });
        expect(first.next_cursor).not.toBeNull();
        const second = await searchCapped(first.next_cursor!);
        expect(second.records.map((record) => record.id)).toEqual([elsewhere.id, quarantined.id]);
        expect(second.searched).toMatchObject({ examined: 2, complete: false });
        const last = await searchCapped(second.next_cursor!);
        expect(last).toMatchObject({
          records: [{ id: before.id }],
          next_cursor: null,
          searched: { examined: 1, complete: true },
        });
      } finally {
        writer.close();
        await harness.cleanup();
      }
    });
  });

  it("returns a message's recorded tool calls without their outputs through the dispatcher", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const sessionId = createSessionId();
      const entryIndex = new StreamEntryIndexRepository({
        db: harness.db,
        dataDir: harness.tempDir,
      });
      const writer = new StreamWriter({
        dataDir: harness.tempDir,
        sessionId,
        entryIndex,
        clock: harness.clock,
      });
      const source = await writer.append({
        kind: "user_msg",
        content: "wróciłam z trzema rodzajami chipsów",
      });
      const bulkyOutput = "recorded output body ".repeat(20_000);
      const withCalls = await writer.append({
        kind: "agent_msg",
        content: "Otworzyłem surowy wpis.",
        tool_calls: [
          {
            callId: "toolu_read",
            name: "tool.stream.get",
            input: { stream_entry_id: source.id },
            output: { entry: { id: source.id, text: bulkyOutput } },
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
          "not a call record",
        ],
      });
      const withoutCalls = await writer.append({
        kind: "agent_msg",
        content: "Answered from the page alone.",
        tool_calls: [],
      });
      const dispatcher = createHarnessToolDispatcher(harness);
      const read = (streamEntryId: typeof source.id) =>
        dispatcher.dispatch({
          toolName: "tool.stream.get",
          input: { stream_entry_id: streamEntryId },
          origin: "autonomous",
          sessionId: DEFAULT_SESSION_ID,
        });

      const readWithCalls = await read(withCalls.id);
      expect(readWithCalls).toMatchObject({ ok: true });
      expect(
        (readWithCalls as { output: { entry: { tool_calls: unknown } } }).output.entry.tool_calls,
      ).toEqual([
        { name: "tool.stream.get", input: { stream_entry_id: source.id }, ok: true },
        {
          name: "tool.episodic.search",
          input: { query: "zakupy na głodniaka", limit: 5 },
          ok: false,
        },
        { name: null, input: null, ok: null },
      ]);
      expect(JSON.stringify(readWithCalls)).not.toContain("recorded output body");

      expect(await read(withoutCalls.id)).toMatchObject({
        ok: true,
        output: { entry: { id: withoutCalls.id, tool_calls: [] } },
      });

      const readSource = await read(source.id);
      expect(readSource).toMatchObject({ ok: true, output: { entry: { id: source.id } } });
      expect(
        (readSource as { output: { entry: Record<string, unknown> } }).output.entry,
      ).not.toHaveProperty("tool_calls");
    } finally {
      await harness.cleanup();
    }
  });

  it("recalls episodic search globally with disclosure labels", async () => {
    const harness = await createOfflineTestHarness({
      embeddingClient: new TestEmbeddingClient(new Map([["planning roadmap", [0, 1, 0, 0]]])),
    });

    try {
      const alice = harness.entityRepository.resolve("Alice");
      const bob = harness.entityRepository.resolve("Bob");
      await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          title: "Alice private planning",
          narrative: "Alice discussed a private roadmap planning note.",
          participants: ["Alice"],
          tags: ["planning", "roadmap"],
          audience_entity_id: alice,
          shared: false,
        }),
      );
      await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          title: "Bob private planning",
          narrative: "Bob discussed a private roadmap planning note.",
          participants: ["Bob"],
          tags: ["planning", "roadmap"],
          audience_entity_id: bob,
          shared: false,
        }),
      );

      const dispatcher = createHarnessToolDispatcher(harness);
      const result = await dispatcher.dispatch({
        toolName: "tool.episodic.search",
        input: {
          query: "planning roadmap",
          limit: 5,
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: alice,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }
      const output = result.output as {
        episodes: Array<{
          title: string;
          disclosure: string;
          disclosure_label: {
            disclosure_class: string;
            private_to_entity_ids: string[];
          };
        }>;
      };
      const byTitle = new Map(output.episodes.map((episode) => [episode.title, episode]));
      expect(byTitle.get("Alice private planning")?.disclosure_label).toMatchObject({
        disclosure_class: "relationship_private",
        private_to_entity_ids: [alice],
      });
      expect(byTitle.get("Alice private planning")?.disclosure).toContain(
        "disclosure_class=relationship_private",
      );
      expect(byTitle.get("Bob private planning")?.disclosure_label).toMatchObject({
        disclosure_class: "relationship_private",
        private_to_entity_ids: [bob],
      });
      expect(byTitle.get("Bob private planning")?.disclosure).toContain(
        "disclosure_class=relationship_private",
      );
    } finally {
      await harness.cleanup();
    }
  });

  it("walks the semantic graph", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      const root = await borg.semantic.nodes.add({
        kind: "concept",
        label: "Planning",
        description: "Planning work",
        domain: "process",
        sourceEpisodeIds: [createEpisodeId()],
      });
      const child = await borg.semantic.nodes.add({
        kind: "concept",
        label: "Sprint 10",
        description: "Autonomy work",
        sourceEpisodeIds: [createEpisodeId()],
      });
      expect(root.domain).toBe("process");
      borg.semantic.edges.add({
        from_node_id: root.id,
        to_node_id: child.id,
        relation: "supports",
        confidence: 0.8,
        evidence_episode_ids: [createEpisodeId()],
        created_at: 1_000_000,
        last_verified_at: 1_000_000,
      });

      const tool = createSemanticWalkTool({
        walkGraph: (fromId, options) => borg.semantic.walk(fromId, options),
      });
      const result = await tool.invoke(
        {
          node_id: root.id,
          relation: "supports",
        },
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "autonomous",
        },
      );

      expect(result.steps[0]?.node.id).toBe(child.id);
    } finally {
      await borg.close();
    }
  });

  it("carries corrected_by on semantic walk node output", async () => {
    const rootId = createSemanticNodeId();
    const correctedBy = createSemanticNodeId();
    const node = createSemanticNodeFixture({
      status: "superseded",
      corrected_by: correctedBy,
      superseded_at: 1_250,
    });
    const edge = createSemanticEdgeFixture({
      from_node_id: rootId,
      to_node_id: node.id,
    });
    const tool = createSemanticWalkTool({
      walkGraph: async () => [
        {
          node,
          edgePath: [edge],
        },
      ],
    });

    const result = await tool.invoke(
      {
        node_id: rootId,
        relation: "supports",
      },
      {
        sessionId: DEFAULT_SESSION_ID,
        origin: "deliberator",
      },
    );

    expect(result.steps[0]?.node.status).toBe("superseded");
    expect(result.steps[0]?.node.superseded_at).toBe(1_250);
    expect(result.steps[0]?.node.corrected_by).toBe(correctedBy);
    expect(result.steps[0]?.node.disclosure_label).toEqual({
      disclosure_class: "unknown",
      origin_audience_entity_ids: [],
      private_to_entity_ids: [],
      public_to_entity_ids: [],
    });
    expect(result.steps[0]?.edgePath[0]?.disclosure_label).toEqual({
      disclosure_class: "unknown",
      origin_audience_entity_ids: [],
      private_to_entity_ids: [],
      public_to_entity_ids: [],
    });
  });

  it("forwards semantic walk as-of to the graph", async () => {
    let receivedOptions: Parameters<Parameters<typeof createSemanticWalkTool>[0]["walkGraph"]>[1];
    const nodeId = createSemanticNodeId();
    const tool = createSemanticWalkTool({
      walkGraph: async (_fromId, options) => {
        receivedOptions = options;
        return [];
      },
    });

    const result = await tool.invoke(
      {
        node_id: nodeId,
        relation: "supports",
        asOf: 1_250,
      },
      {
        sessionId: DEFAULT_SESSION_ID,
        origin: "autonomous",
      },
    );

    expect(result.steps).toEqual([]);
    expect(receivedOptions).toMatchObject({
      asOf: 1_250,
      depth: 2,
      maxNodes: 16,
      relations: ["supports"],
    });
  });

  it("walks semantic graph globally with disclosure labels", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const alice = harness.entityRepository.resolve("Alice");
      const bob = harness.entityRepository.resolve("Bob");
      const publicEpisode = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          id: "ep_aaaaaaaaaaaaaaaa" as never,
          title: "Public semantic root",
          narrative: "Public evidence anchors the root node.",
        }),
      );
      const aliceEpisode = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          id: "ep_bbbbbbbbbbbbbbbb" as never,
          title: "Alice semantic support",
          narrative: "Alice-only evidence supports the root node.",
          audience_entity_id: alice,
          shared: false,
        }),
      );
      const bobEpisode = await harness.episodicRepository.createEpisode(
        createEpisodeFixture({
          id: "ep_cccccccccccccccc" as never,
          title: "Bob semantic support",
          narrative: "Bob-only evidence supports the root node.",
          audience_entity_id: bob,
          shared: false,
        }),
      );
      const root = await harness.semanticNodeRepository.insert(
        createSemanticNodeFixture({
          label: "Planning root",
          source_episode_ids: [publicEpisode.id],
        }),
      );
      const aliceNode = await harness.semanticNodeRepository.insert(
        createSemanticNodeFixture({
          label: "Alice support",
          source_episode_ids: [aliceEpisode.id],
        }),
      );
      const bobNode = await harness.semanticNodeRepository.insert(
        createSemanticNodeFixture({
          label: "Bob support",
          source_episode_ids: [bobEpisode.id],
        }),
      );
      harness.semanticEdgeRepository.addEdge({
        from_node_id: root.id,
        to_node_id: aliceNode.id,
        relation: "supports",
        confidence: 0.8,
        evidence_episode_ids: [aliceEpisode.id],
        created_at: 1_000_000,
        last_verified_at: 1_000_000,
      });
      harness.semanticEdgeRepository.addEdge({
        from_node_id: root.id,
        to_node_id: bobNode.id,
        relation: "supports",
        confidence: 0.8,
        evidence_episode_ids: [bobEpisode.id],
        created_at: 1_000_000,
        last_verified_at: 1_000_000,
      });

      const dispatcher = createHarnessToolDispatcher(harness);
      const result = await dispatcher.dispatch({
        toolName: "tool.semantic.walk",
        input: {
          node_id: root.id,
          relation: "supports",
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: alice,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }

      const output = result.output as {
        steps: Array<{
          node: {
            id: string;
            label: string;
            disclosure_label?: unknown;
          };
          edgePath: Array<{ disclosure_label?: unknown }>;
        }>;
      };
      const stepsByNodeId = new Map(output.steps.map((step) => [step.node.id, step]));
      expect(stepsByNodeId.has(aliceNode.id)).toBe(true);
      expect(stepsByNodeId.has(bobNode.id)).toBe(true);
      expect(stepsByNodeId.get(aliceNode.id)?.node.disclosure_label).toEqual({
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: [alice],
        private_to_entity_ids: [alice],
        public_to_entity_ids: [],
      });
      expect(stepsByNodeId.get(aliceNode.id)?.edgePath.at(-1)?.disclosure_label).toEqual({
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: [alice],
        private_to_entity_ids: [alice],
        public_to_entity_ids: [],
      });
      expect(stepsByNodeId.get(bobNode.id)?.node.disclosure_label).toEqual({
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: [bob],
        private_to_entity_ids: [bob],
        public_to_entity_ids: [],
      });
      expect(stepsByNodeId.get(bobNode.id)?.edgePath.at(-1)?.disclosure_label).toEqual({
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: [bob],
        private_to_entity_ids: [bob],
        public_to_entity_ids: [],
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("returns structural prompt-surface changes for autonomous reflection", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const result = await dispatcher.dispatch({
        toolName: "tool.promptSurface.changes",
        input: {},
        origin: "autonomous",
        sessionId: DEFAULT_SESSION_ID,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }

      const output = result.output as {
        current: Record<string, unknown>;
        changes: Array<Record<string, unknown>>;
      };
      expect(Object.keys(output).sort()).toEqual(["changes", "current"]);
      expect(Object.keys(output.current).sort()).toEqual([
        "block_ids",
        "hash",
        "observed_at",
        "surface_placements",
      ]);
      expect(output.current.block_ids).toContain("borg_autonomous_reflection");
      expect(output.current.surface_placements).toContainEqual({
        block_id: "borg_autonomous_reflection",
        surface: "base_trusted_guidance_sections",
        order: 50,
      });
      expect(output.changes).toHaveLength(1);
      expect(Object.keys(output.changes[0] ?? {}).sort()).toEqual([
        "added_block_ids",
        "added_surface_placements",
        "from_hash",
        "observed_at",
        "removed_block_ids",
        "removed_surface_placements",
        "to_hash",
      ]);
      expect(output.changes[0]).toMatchObject({
        from_hash: null,
        to_hash: output.current.hash,
        added_block_ids: [],
        removed_block_ids: [],
        added_surface_placements: [],
        removed_surface_placements: [],
      });
      expect(JSON.stringify(output)).not.toContain("renderCondition");
      expect(JSON.stringify(output)).not.toContain("purpose");
    } finally {
      await harness.cleanup();
    }
  });

  // Pins the claim tool.journal.append's description makes about the registry,
  // so adding a journal mutator later fails here instead of leaving the surface
  // asserting something the tool list no longer supports.
  it("composes exactly one journal tool, the append that calls itself immutable", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const journalTools = createHarnessToolDispatcher(harness)
        .listTools("autonomous")
        .filter((tool) => tool.name.startsWith("tool.journal."));

      expect(journalTools.map((tool) => tool.name)).toEqual(["tool.journal.append"]);
      expect(journalTools[0]?.description).toContain("no tool amends or deletes one");
    } finally {
      await harness.cleanup();
    }
  });

  it("lists exact thought and journal records globally through the composed dispatcher", async () => {
    const harness = await createOfflineTestHarness();
    const otherSessionId = createSessionId();
    const sharedEntryIndex = new StreamEntryIndexRepository({
      db: harness.db,
      dataDir: harness.tempDir,
    });
    const otherWriter = new StreamWriter({
      dataDir: harness.tempDir,
      sessionId: otherSessionId,
      clock: new ManualClock(1_000_050),
      entryIndex: sharedEntryIndex,
    });

    try {
      const localThought = await harness.streamWriter.append({
        kind: "thought",
        content: "本地 thought — dokładnie",
        turn_id: "turn-local-thought",
      });
      const crossSessionThought = await otherWriter.append({
        kind: "thought",
        content: "عبر جلسة أخرى",
        turn_id: "turn-cross-session-thought",
      });
      const dispatcher = createHarnessToolDispatcher(harness);
      const journalResult = await dispatcher.dispatch({
        toolName: "tool.journal.append",
        input: { text: "Private journal exact payload" },
        origin: "autonomous",
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-journal-anchor",
      });

      expect(journalResult.ok).toBe(true);

      const globalResult = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: {
          since: new Date(999_000).toISOString(),
          until: new Date(1_001_000).toISOString(),
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
      });

      expect(globalResult.ok).toBe(true);
      if (!globalResult.ok) {
        throw new Error(globalResult.error);
      }

      const globalRecords = (
        globalResult.output as {
          records: Array<{
            kind: string;
            content: string | null;
            session_id: string | null;
            stream_entry_id: string | null;
            disclosure_label: { disclosure_class: string };
          }>;
        }
      ).records;

      expect(globalRecords.map((record) => record.kind)).toEqual(["journal", "thought", "thought"]);
      expect(globalRecords.map((record) => record.content)).toEqual([
        "Private journal exact payload",
        "عبر جلسة أخرى",
        "本地 thought — dokładnie",
      ]);
      expect(globalRecords.map((record) => record.disclosure_label.disclosure_class)).toEqual([
        "self_private",
        "self_private",
        "self_private",
      ]);
      expect(globalRecords.map((record) => record.stream_entry_id)).toEqual([
        null,
        crossSessionThought.id,
        localThought.id,
      ]);

      const filteredResult = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: {
          since: new Date(999_000).toISOString(),
          until: new Date(1_001_000).toISOString(),
          session_id: otherSessionId,
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
      });

      expect(filteredResult.ok).toBe(true);
      if (!filteredResult.ok) {
        throw new Error(filteredResult.error);
      }
      expect(
        (
          filteredResult.output as {
            records: Array<{ stream_entry_id: string | null; session_id: string | null }>;
          }
        ).records,
      ).toEqual([
        expect.objectContaining({
          stream_entry_id: crossSessionThought.id,
          session_id: otherSessionId,
        }),
      ]);
    } finally {
      otherWriter.close();
      await harness.cleanup();
    }
  });

  // Replaces the old repository regression that accepted dangling citations.
  // The composed tool owns reference validation before identity governance writes.
  it.each(["episode", "stream"] as const)(
    "returns an unresolvable %s citation as a structural tool error",
    async (kind) => {
      const harness = await createOfflineTestHarness();
      try {
        const question = harness.openQuestionsRepository.add({
          question: "What does the record establish?",
          urgency: 0.4,
          source: "reflection",
          provenance: { kind: "manual" },
        });
        const missingId = kind === "episode" ? createEpisodeId() : createStreamEntryId();
        const evidence =
          kind === "episode"
            ? { resolution_evidence_episode_ids: [missingId] }
            : { resolution_evidence_stream_entry_ids: [missingId] };
        const dispatcher = createHarnessToolDispatcher(harness);
        const result = await dispatcher.dispatch({
          toolName: "tool.openQuestions.resolve",
          input: { open_question_id: question.id, resolution_note: "My conclusion.", ...evidence },
          origin: "autonomous",
        });

        expect(result).toMatchObject({ ok: false, error: expect.stringContaining(missingId) });
        expect(result).toMatchObject({
          error: expect.stringContaining("do not name stored records"),
        });
        expect(harness.openQuestionsRepository.get(question.id)).toEqual(question);
      } finally {
        await harness.cleanup();
      }
    },
  );

  it("accepts archived episodes and inactive stream references without treating existence as disclosure permission", async () => {
    const harness = await createOfflineTestHarness();
    try {
      const audience = createEntityId();
      const episode = createEpisodeFixture({
        audience_entity_id: audience,
        origin_audience_entity_ids: [audience],
        shared: false,
      });
      await harness.episodicRepository.createEpisode(episode);
      harness.episodicRepository.archiveEpisode(episode.id, {
        caller: "internal-tools.test",
        reason: "Archived references still exist.",
        process: "curator",
      });
      expect(await harness.episodicRepository.get(episode.id)).toBeNull();
      const entry = await harness.streamWriter.append({
        kind: "thought",
        content: "An earlier thought.",
      });
      harness.db
        .prepare("UPDATE stream_entry_index SET active = 0 WHERE entry_id = ?")
        .run(entry.id);
      const dispatcher = createHarnessToolDispatcher(harness);

      for (const [evidence, disclosureClass] of [
        [{ resolution_evidence_episode_ids: [episode.id] }, "relationship_private"],
        [{ resolution_evidence_stream_entry_ids: [entry.id] }, "unknown"],
      ] as const) {
        const question = harness.openQuestionsRepository.add({
          question: `Can I cite the ${disclosureClass} record?`,
          urgency: 0.4,
          source: "reflection",
          provenance: { kind: "manual" },
        });
        const missingId = createEpisodeId();
        const rejected = await dispatcher.dispatch({
          toolName: "tool.openQuestions.resolve",
          input: {
            open_question_id: question.id,
            resolution_note: "A mixed set of references.",
            ...evidence,
            resolution_evidence_episode_ids: [episode.id, missingId],
          },
          origin: "autonomous",
        });
        expect(rejected).toMatchObject({ ok: false, error: expect.stringContaining(missingId) });
        expect(harness.openQuestionsRepository.get(question.id)?.status).toBe("open");

        const result = await dispatcher.dispatch({
          toolName: "tool.openQuestions.resolve",
          input: {
            open_question_id: question.id,
            resolution_note: "Re-cited from the stored record.",
            ...evidence,
          },
          origin: "autonomous",
          audienceEntityId: createEntityId(),
        });
        expect(result).toMatchObject({
          ok: true,
          output: {
            status: "applied",
            openQuestion: {
              status: "resolved",
              resolution_disclosure_label: { disclosureClass },
            },
          },
        });
      }
    } finally {
      await harness.cleanup();
    }
  });

  it("rereads goal dispositions in prose alongside thoughts and journal with stable tied-time pagination", async () => {
    const clock = new ManualClock(1_000_100);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const goal = harness.goalsRepository.add({
        description: "检查计划 — sprawdzić plan",
        priority: 5,
        audienceEntityId: createEntityId(),
        provenance: { kind: "manual" },
      });
      await harness.streamWriter.append({ kind: "thought", content: "Earlier thought." });
      expect(
        await dispatcher.dispatch({
          toolName: "tool.journal.append",
          input: { text: "A separate journal entry." },
          origin: "autonomous",
        }),
      ).toMatchObject({ ok: true });

      const reasons = ["试过了，还不可用。", "Dostęp przywrócony.", `Zakończone: ${goal.id}`];
      for (const [toolName, input] of [
        [
          "tool.goals.block",
          {
            goal_id: goal.id,
            blocker: { kind: "until", until: clock.now() + 50_000 },
            attempt_status: "attempted_unavailable",
            reason: reasons[0],
          },
        ],
        ["tool.goals.unblock", { goal_id: goal.id, reason: reasons[1] }],
        ["tool.goals.retire", { goal_id: goal.id, disposition: "abandoned", reason: reasons[2] }],
      ] as const) {
        expect(await dispatcher.dispatch({ toolName, input, origin: "autonomous" })).toMatchObject({
          ok: true,
        });
      }
      // A no-op and unrelated same-status update must not masquerade as dispositions.
      await dispatcher.dispatch({
        toolName: "tool.goals.retire",
        input: { goal_id: goal.id, disposition: "abandoned", reason: "No-op." },
        origin: "autonomous",
      });
      harness.goalsRepository.update(
        goal.id,
        { description: "Later description" },
        { kind: "manual" },
      );
      const range = {
        since: new Date(clock.now()).toISOString(),
        until: new Date(clock.now()).toISOString(),
      };
      const records: Array<{
        kind: string;
        content: string;
        occurred_at: number;
        origin_time_basis: string;
        disclosure_label: { disclosure_class: string };
      }> = [];
      let cursor: string | undefined;
      for (let pageNumber = 0; pageNumber < 6; pageNumber += 1) {
        const page = await dispatcher.dispatch({
          toolName: "tool.ownRecords.list",
          input: { ...range, limit: 1, ...(cursor === undefined ? {} : { cursor }) },
          origin: "deliberator",
          audienceEntityId: createEntityId(),
        });
        if (!page.ok) throw new Error(page.error);
        const output = page.output as {
          records: typeof records;
          has_more: boolean;
          next_cursor: string | null;
        };
        records.push(...output.records);
        cursor = output.next_cursor ?? undefined;
        if (!output.has_more) break;
      }
      expect(cursor).toBeUndefined();
      expect(records.map((record) => record.kind)).toEqual([
        "thought",
        "journal",
        "goal_disposition",
        "goal_disposition",
        "goal_disposition",
      ]);
      const dispositions = records.filter((record) => record.kind === "goal_disposition");
      expect(dispositions.map((record) => record.content)).toEqual([
        `At ${range.since}, the goal “${goal.description}” was abandoned. Reason: Zakończone: [internal_id]`,
        `At ${range.since}, the goal “${goal.description}” was unblocked. Reason: ${reasons[1]}`,
        `At ${range.since}, the goal “${goal.description}” was blocked. Reason: ${reasons[0]}`,
      ]);
      expect(JSON.stringify(dispositions)).not.toContain(goal.id);
      expect(
        dispositions.every(
          (record) =>
            record.occurred_at === clock.now() &&
            record.origin_time_basis === "identity_event_timestamp",
        ),
      ).toBe(true);
      expect(
        dispositions.every((record) => record.disclosure_label.disclosure_class !== "public"),
      ).toBe(true);
      expect(
        harness.db.prepare("SELECT COUNT(*) AS count FROM train_of_thought_journal_entries").get(),
      ).toMatchObject({ count: 1 });

      const onlyDispositions = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: { ...range, kinds: ["goal_disposition"], session_id: createSessionId() },
        origin: "deliberator",
      });
      expect(onlyDispositions).toMatchObject({
        ok: true,
        output: { records: dispositions, has_more: false },
      });
      const outsideRange = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: {
          since: new Date(clock.now() + 1).toISOString(),
          until: new Date(clock.now() + 10).toISOString(),
          kinds: ["goal_disposition"],
        },
        origin: "deliberator",
      });
      expect(outsideRange).toMatchObject({ ok: true, output: { records: [], has_more: false } });
    } finally {
      await harness.cleanup();
    }
  });

  it("rereads an automatic unblock with both its effective and recorded time", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const goal = harness.goalsRepository.add({
        description: "Wait for the scheduled opening",
        priority: 5,
        provenance: { kind: "manual" },
      });
      const dispatcher = createHarnessToolDispatcher(harness);
      const effectiveAt = clock.now() + 50;
      expect(
        await dispatcher.dispatch({
          toolName: "tool.goals.block",
          input: {
            goal_id: goal.id,
            blocker: { kind: "until", until: effectiveAt },
            attempt_status: "attempted_unavailable",
            reason: "Not available yet.",
          },
          origin: "autonomous",
        }),
      ).toMatchObject({ ok: true });
      clock.advance(100);
      harness.goalsRepository.reconcileBlocks();

      const result = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: {
          since: new Date(clock.now()).toISOString(),
          until: new Date(clock.now()).toISOString(),
          kinds: ["goal_disposition"],
        },
        origin: "deliberator",
      });
      expect(result).toMatchObject({
        ok: true,
        output: {
          has_more: false,
          records: [
            {
              kind: "goal_disposition",
              occurred_at: clock.now(),
              content: `At ${new Date(clock.now()).toISOString()}, the goal “${goal.description}” was unblocked. Effective at ${new Date(effectiveAt).toISOString()}. Reason: until timestamp ${effectiveAt} passed; observed at ${clock.now()}`,
              disclosure_label: { disclosure_class: "unknown" },
            },
          ],
        },
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("bounds oversized disposition disclosure labels and still advances the cursor", async () => {
    const clock = new ManualClock(1_000_100);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const earlier = harness.goalsRepository.add({
        description: "Earlier goal",
        priority: 5,
        provenance: { kind: "manual" },
      });
      harness.goalsRepository.retire(earlier.id, "Finished earlier.", { kind: "manual" });
      const audience = Array.from({ length: 2_000 }, () => createEntityId());
      const episode = createEpisodeFixture({
        audience_entity_id: audience[0]!,
        origin_audience_entity_ids: audience,
        shared: false,
      });
      await harness.episodicRepository.createEpisode(episode);
      const goal = harness.goalsRepository.add({
        description: "Goal with a large source audience",
        priority: 5,
        provenance: { kind: "episodes", episode_ids: [episode.id] },
      });
      expect(
        await dispatcher.dispatch({
          toolName: "tool.goals.retire",
          input: { goal_id: goal.id, disposition: "done", reason: "Finished." },
          origin: "autonomous",
        }),
      ).toMatchObject({ ok: true });
      const range = {
        since: new Date(clock.now()).toISOString(),
        until: new Date(clock.now()).toISOString(),
        kinds: ["goal_disposition"],
        limit: 1,
      };
      const first = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: range,
        origin: "deliberator",
      });
      if (!first.ok) throw new Error(first.error);
      expect(estimatePromptTokens(JSON.stringify(first.output))).toBeLessThanOrEqual(
        DEFAULT_RETRIEVAL_CONTEXT_TOKEN_BUDGET,
      );
      expect(first.output).toMatchObject({
        records: [
          {
            kind: "goal_disposition",
            content: null,
            payload_status: "check_not_completed_budget",
            oversized_anchors_omitted: true,
            disclosure_label: {
              disclosure_class: "unknown",
              origin_audience_entity_ids: [],
              private_to_entity_ids: [],
            },
          },
        ],
        has_more: true,
        page_end_reason: "context_budget",
        next_cursor: expect.any(String),
      });
      expect(JSON.stringify(first.output)).not.toContain(audience[0]);
      const second = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: { ...range, cursor: (first.output as { next_cursor: string }).next_cursor },
        origin: "deliberator",
      });
      expect(second).toMatchObject({
        ok: true,
        output: {
          records: [
            { content: expect.stringContaining(earlier.description), payload_status: "exact" },
          ],
          has_more: false,
          next_cursor: null,
        },
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("scrubs scheduled-wake, attachment, and Unicode-adjacent goal ids from disposition prose", async () => {
    const clock = new ManualClock(1_000_100);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const attachmentId = createAttachmentId();
      const wakeId = createScheduledWakeId();
      const goal = harness.goalsRepository.add({
        description: `检查${attachmentId}文档`,
        priority: 5,
        provenance: { kind: "manual" },
      });
      expect(
        await dispatcher.dispatch({
          toolName: "tool.goals.retire",
          input: {
            goal_id: goal.id,
            disposition: "superseded",
            reason: `已完成${goal.id}，无需继续；${wakeId}已处理。保留8和1000100。`,
          },
          origin: "autonomous",
        }),
      ).toMatchObject({ ok: true });
      const result = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: {
          since: new Date(clock.now()).toISOString(),
          until: new Date(clock.now()).toISOString(),
          kinds: ["goal_disposition"],
        },
        origin: "deliberator",
      });
      expect(result).toMatchObject({
        ok: true,
        output: {
          records: [
            {
              content: `At ${new Date(clock.now()).toISOString()}, the goal “检查[internal_id]文档” was superseded. Reason: 已完成[internal_id]，无需继续；[internal_id]已处理。保留8和1000100。`,
            },
          ],
        },
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("renders automatic dependency audit references without hiding ordinary numbers or times", async () => {
    const clock = new ManualClock(1_000_000);
    const harness = await createOfflineTestHarness({ clock });
    try {
      const dispatcher = createHarnessToolDispatcher(harness);
      const dependency = harness.goalsRepository.add({
        description: "Prepare 8 checks",
        priority: 5,
        provenance: { kind: "manual" },
      });
      const goal = harness.goalsRepository.add({
        description: "Complete 8 checks at 1000100",
        priority: 5,
        provenance: { kind: "manual" },
      });
      harness.goalsRepository.block(
        goal.id,
        {
          blocker: { kind: "goal", goal_id: dependency.id },
          attempt_status: "attempted_unavailable",
          reason: "Tried 8 times at 1000000.",
        },
        { kind: "manual" },
      );
      clock.advance(100);
      harness.goalsRepository.retire(dependency.id, "After 8 checks at 1000100.", {
        kind: "manual",
      });
      const event = harness.identityEventRepository
        .listGoalDispositionsInRange({
          sinceMs: clock.now(),
          untilMs: clock.now(),
          limit: 10,
        })
        .find((entry) => entry.action === "unblock");
      expect(event?.reason).toMatch(/identity event \d+ at 1000100/);
      const result = await dispatcher.dispatch({
        toolName: "tool.ownRecords.list",
        input: {
          since: new Date(clock.now()).toISOString(),
          until: new Date(clock.now()).toISOString(),
          kinds: ["goal_disposition"],
        },
        origin: "deliberator",
      });
      expect(result).toMatchObject({
        ok: true,
        output: {
          records: [
            {
              content: `At ${new Date(clock.now()).toISOString()}, the goal “${goal.description}” was unblocked. Reason: blocker goal [internal_id] is abandoned; identity event [internal_id] at 1000100; observed at 1000100`,
            },
            {
              content: `At ${new Date(clock.now()).toISOString()}, the goal “${dependency.description}” was abandoned. Reason: After 8 checks at 1000100.`,
            },
          ],
        },
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("lists active commitments", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      const commitment = borg.commitments.add({
        type: "promise",
        directiveFamily: "sprint10_autonomy_followup",
        directive: "Follow up on Sprint 10 autonomy work",
        priority: 8,
        provenance: { kind: "manual" },
      });

      const tool = createCommitmentsListTool({
        listCommitments: () =>
          borg.commitments.list({
            activeOnly: true,
          }),
      });
      const result = await tool.invoke(
        {},
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "autonomous",
        },
      );

      expect(result.commitments.map((item) => item.id)).toContain(commitment.id);
      expect(result.commitments[0]?.disclosure_label).toMatchObject({
        disclosure_class: "unknown",
      });
    } finally {
      await borg.close();
    }
  });

  it("lists active commitments globally for cognition with disclosure labels", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const sam = harness.entityRepository.resolve("Sam");
      const alex = harness.entityRepository.resolve("Alex");
      const publicCommitment = harness.commitmentRepository.add({
        type: "promise",
        directiveFamily: "public_planning_followup",
        directive: "Follow up on public planning",
        priority: 5,
        provenance: { kind: "manual" },
      });
      const samCommitment = harness.commitmentRepository.add({
        type: "boundary",
        directiveFamily: "sam_planning_scope",
        directive: "Keep Sam planning details scoped to Sam",
        priority: 10,
        restrictedAudience: sam,
        provenance: { kind: "manual" },
      });
      const alexCommitment = harness.commitmentRepository.add({
        type: "boundary",
        directiveFamily: "alex_planning_scope",
        directive: "Keep Alex planning details scoped to Alex",
        priority: 10,
        restrictedAudience: alex,
        provenance: { kind: "manual" },
      });
      const dispatcher = createHarnessToolDispatcher(harness);

      const defaultResult = await dispatcher.dispatch({
        toolName: "tool.commitments.list",
        input: {},
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: null,
      });

      expect(defaultResult.ok).toBe(true);
      if (!defaultResult.ok) {
        throw new Error(defaultResult.error);
      }
      expect(
        (defaultResult.output as { commitments: Array<{ id: string }> }).commitments.map(
          (item) => item.id,
        ),
      ).toEqual([samCommitment.id, alexCommitment.id, publicCommitment.id]);

      const samResult = await dispatcher.dispatch({
        toolName: "tool.commitments.list",
        input: {},
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: sam,
      });

      expect(samResult.ok).toBe(true);
      if (!samResult.ok) {
        throw new Error(samResult.error);
      }

      const samIds = (samResult.output as { commitments: Array<{ id: string }> }).commitments.map(
        (item) => item.id,
      );
      expect(samIds).toContain(publicCommitment.id);
      expect(samIds).toContain(samCommitment.id);
      expect(samIds).toContain(alexCommitment.id);
      expect(
        (
          samResult.output as {
            commitments: Array<{
              id: string;
              disclosure_label: {
                disclosure_class: string;
                private_to_entity_ids: string[];
              };
            }>;
          }
        ).commitments.find((item) => item.id === alexCommitment.id)?.disclosure_label,
      ).toMatchObject({
        disclosure_class: "relationship_private",
        private_to_entity_ids: [alex],
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("creates open questions with autonomy provenance", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      const tool = createOpenQuestionsCreateTool({
        createOpenQuestion: (input) => borg.self.openQuestions.add(input),
      });
      const result = await tool.invoke(
        {
          question: "Should I revisit the autonomy scheduler cadence?",
        },
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "autonomous",
        },
      );

      expect(result.openQuestion.source).toBe("autonomy");
      expect(result.openQuestion.question).toContain("scheduler cadence");
      expect(result.openQuestion).toMatchObject({
        disclosure: expect.stringContaining("disclosure_class=self_private"),
        disclosure_label: {
          disclosure_class: "self_private",
        },
      });
    } finally {
      await borg.close();
    }
  });

  it("creates open questions with deliberator provenance", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      const tool = createOpenQuestionsCreateTool({
        createOpenQuestion: (input) => borg.self.openQuestions.add(input),
      });
      const result = await tool.invoke(
        {
          question: "What should I clarify before answering the user?",
        },
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "deliberator",
        },
      );

      expect(result.openQuestion.source).toBe("deliberator");
      expect(result.openQuestion.question).toContain("clarify before answering");
    } finally {
      await borg.close();
    }
  });

  it("lists identity events for cognition with disclosure labels", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      borg.self.values.add({
        label: "clarity",
        description: "Prefer explicit state.",
        priority: 5,
        provenance: {
          kind: "manual",
        },
      });

      const tool = createIdentityEventsListForCognitionTool({
        listEvents: (options) => borg.identity.listEvents(options),
      });
      const result = await tool.invoke(
        {
          limit: 5,
        },
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "autonomous",
        },
      );

      const valueEvent = result.events.find((event) => event.record_type === "value");

      expect(valueEvent).toBeDefined();
      expect(valueEvent?.disclosure_label).toMatchObject({
        disclosure_class: "unknown",
      });
    } finally {
      await borg.close();
    }
  });

  it("lists private commitment identity events for cognition with disclosure labels", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const sam = harness.entityRepository.resolve("Sam");
      const alex = harness.entityRepository.resolve("Alex");
      const samCommitment = harness.commitmentRepository.add({
        type: "boundary",
        directiveFamily: "sam_identity_event",
        directive: "Sam identity event",
        priority: 8,
        restrictedAudience: sam,
        provenance: { kind: "manual" },
      });
      const dispatcher = createHarnessToolDispatcher(harness);

      const result = await dispatcher.dispatch({
        toolName: "tool.identityEvents.listForCognition",
        input: {
          recordType: "commitment",
          limit: 10,
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: alex,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }

      const returnedEvent = (
        result.output as {
          events: Array<{
            record_id: string;
            disclosure_label?: {
              disclosure_class?: string;
              origin_audience_entity_ids?: string[];
              private_to_entity_ids?: string[];
            };
          }>;
        }
      ).events.find((event) => event.record_id === samCommitment.id);

      expect(returnedEvent).toBeDefined();
      expect(returnedEvent?.disclosure_label).toMatchObject({
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: [sam],
        private_to_entity_ids: [sam],
      });
    } finally {
      await harness.cleanup();
    }
  });

  it("labels source-backed value and trait identity events for cognition without failing open", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const sam = harness.entityRepository.resolve("Sam");
      const alex = harness.entityRepository.resolve("Alex");
      const privateEpisode = createEpisodeFixture({
        title: "Sam private identity event evidence",
        audience_entity_id: sam,
        origin_audience_entity_ids: [sam],
        shared: false,
      });
      await harness.episodicRepository.createEpisode(privateEpisode);
      const missingEpisodeId = createEpisodeId();

      harness.identityEventRepository.record({
        record_type: "value",
        record_id: "val_private_evidence",
        action: "create",
        old_value: null,
        new_value: {
          id: "val_private_evidence",
          label: "protected value",
          evidence_episode_ids: [privateEpisode.id],
        },
        reason: "private source label fixture",
        provenance: { kind: "manual" },
      });
      harness.identityEventRepository.record({
        record_type: "trait",
        record_id: "trait_unresolved_evidence",
        action: "create",
        old_value: null,
        new_value: {
          id: "trait_unresolved_evidence",
          label: "unresolved source trait",
          evidence_episode_ids: [missingEpisodeId],
        },
        reason: "unresolved source label fixture",
        provenance: { kind: "manual" },
      });
      harness.identityEventRepository.record({
        record_type: "value",
        record_id: "val_shared_evidence_ids",
        action: "create",
        old_value: null,
        new_value: {
          id: "val_shared_evidence_ids",
          label: "shared evidence id fixture",
          evidence_episode_ids: [privateEpisode.id, missingEpisodeId],
        },
        reason: "deduplicated source label fixture",
        provenance: { kind: "manual" },
      });
      const getMany = vi.spyOn(harness.episodicRepository, "getMany");
      const dispatcher = createHarnessToolDispatcher(harness);

      const result = await dispatcher.dispatch({
        toolName: "tool.identityEvents.listForCognition",
        input: {
          limit: 10,
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: alex,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }

      const eventsByRecordId = new Map(
        (
          result.output as {
            events: Array<{
              record_id: string;
              disclosure_label?: {
                disclosure_class?: string;
                origin_audience_entity_ids?: string[];
                private_to_entity_ids?: string[];
              };
            }>;
          }
        ).events.map((event) => [event.record_id, event]),
      );
      const valueEvent = eventsByRecordId.get("val_private_evidence");
      const traitEvent = eventsByRecordId.get("trait_unresolved_evidence");

      expect(valueEvent?.disclosure_label).toMatchObject({
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: [sam],
        private_to_entity_ids: [sam],
      });
      expect(valueEvent?.disclosure_label?.disclosure_class).not.toBe("public");
      expect(traitEvent?.disclosure_label).toMatchObject({
        disclosure_class: "unknown",
      });
      expect(traitEvent?.disclosure_label?.disclosure_class).not.toBe("public");
      expect(getMany).toHaveBeenCalledTimes(1);
      const lookedUpEpisodeIds = getMany.mock.calls[0]?.[0] ?? [];
      expect(lookedUpEpisodeIds).toHaveLength(2);
      expect(new Set(lookedUpEpisodeIds)).toEqual(new Set([privateEpisode.id, missingEpisodeId]));
    } finally {
      await harness.cleanup();
    }
  });

  it("scopes commitment identity events on the disclosure path", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const sam = harness.entityRepository.resolve("Sam");
      const alex = harness.entityRepository.resolve("Alex");
      const publicCommitment = harness.commitmentRepository.add({
        type: "promise",
        directiveFamily: "public_identity_event",
        directive: "Public identity event",
        priority: 5,
        provenance: { kind: "manual" },
      });
      const samCommitment = harness.commitmentRepository.add({
        type: "boundary",
        directiveFamily: "sam_identity_event",
        directive: "Sam identity event",
        priority: 8,
        restrictedAudience: sam,
        provenance: { kind: "manual" },
      });
      const alexCommitment = harness.commitmentRepository.add({
        type: "boundary",
        directiveFamily: "alex_identity_event",
        directive: "Alex identity event",
        priority: 8,
        restrictedAudience: alex,
        provenance: { kind: "manual" },
      });
      const events = harness.identityService.listEventsForDisclosure(
        {
          recordType: "commitment",
          limit: 10,
        },
        sam,
      );

      const recordIds = events.map((event) => event.record_id);
      expect(recordIds).toContain(publicCommitment.id);
      expect(recordIds).toContain(samCommitment.id);
      expect(recordIds).not.toContain(alexCommitment.id);
    } finally {
      await harness.cleanup();
    }
  });

  it("does not expose multi-origin private episode identity-event values on the disclosure path", async () => {
    const harness = await createOfflineTestHarness();

    try {
      const alice = createEntityId();
      const bob = createEntityId();
      const carol = createEntityId();
      const episode = createEpisodeFixture({
        title: "Alice Bob private correction target",
        audience_entity_id: null,
        origin_audience_entity_ids: [alice, bob],
        shared: false,
      });
      const nestedEpisode = createEpisodeFixture({
        title: "Nested Alice Bob private correction target",
        audience_entity_id: null,
        origin_audience_entity_ids: [alice, bob],
        shared: false,
      });

      harness.identityEventRepository.record({
        record_type: "episode",
        record_id: episode.id,
        action: "correction_apply",
        old_value: null,
        new_value: {
          id: episode.id,
          title: episode.title,
          audience_entity_id: episode.audience_entity_id ?? null,
          origin_audience_entity_ids: episode.origin_audience_entity_ids ?? [],
          shared: episode.shared ?? false,
        },
        reason: "test correction",
        provenance: { kind: "manual" },
      });
      harness.identityEventRepository.record({
        record_type: "episode",
        record_id: nestedEpisode.id,
        action: "forget",
        old_value: {
          episode: {
            id: nestedEpisode.id,
            title: nestedEpisode.title,
            audience_entity_id: nestedEpisode.audience_entity_id ?? null,
            origin_audience_entity_ids: nestedEpisode.origin_audience_entity_ids ?? [],
            shared: nestedEpisode.shared ?? false,
          },
          stats: {
            archived: false,
          },
        },
        new_value: {
          episode: {
            id: nestedEpisode.id,
            title: nestedEpisode.title,
            audience_entity_id: nestedEpisode.audience_entity_id ?? null,
            origin_audience_entity_ids: nestedEpisode.origin_audience_entity_ids ?? [],
            shared: nestedEpisode.shared ?? false,
          },
          stats: {
            archived: true,
          },
        },
        reason: "test nested correction",
        provenance: { kind: "manual" },
      });

      const carolEvents = harness.identityService.listEventsForDisclosure(
        {
          recordType: "episode",
          limit: 10,
        },
        carol,
      );
      const aliceEvents = harness.identityService.listEventsForDisclosure(
        {
          recordType: "episode",
          limit: 10,
        },
        alice,
      );

      const carolRecordIds = carolEvents.map((event) => event.record_id);
      const aliceRecordIds = aliceEvents.map((event) => event.record_id);

      expect(carolRecordIds).not.toContain(episode.id);
      expect(carolRecordIds).not.toContain(nestedEpisode.id);
      expect(aliceRecordIds).toContain(episode.id);
      expect(aliceRecordIds).toContain(nestedEpisode.id);
    } finally {
      await harness.cleanup();
    }
  });

  it("lists procedural skills", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      const sourceEpisode = createEpisodeId();
      const skill = await borg.skills.add({
        applies_when: "debugging pgvector similarity drift after rollback",
        approach: "Verify dimensions, compare operator class, then rebuild the index safely.",
        sourceEpisodes: [sourceEpisode],
      });

      const tool = createSkillsListTool({
        listSkills: (limit) => borg.skills.list(limit),
        listContextStatsForSkill: (skillId) =>
          skillId === skill.id
            ? [
                {
                  skill_id: skill.id,
                  context_key: TYPESCRIPT_DEBUG_CONTEXT_KEY,
                  alpha: 3,
                  beta: 1,
                  attempts: 2,
                  successes: 2,
                  failures: 0,
                  last_used: 1_000,
                  last_successful: 1_000,
                  updated_at: 1_000,
                },
              ]
            : [],
      });
      const result = await tool.invoke(
        {
          limit: 5,
        },
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "deliberator",
        },
      );

      expect(result.skills.map((item) => item.id)).toContain(skill.id);
      expect(result.skills.find((item) => item.id === skill.id)).not.toHaveProperty(
        "source_episode_ids",
      );
      expect(result.skills.find((item) => item.id === skill.id)).toMatchObject({
        disclosure: expect.stringContaining("disclosure_class=unknown"),
        disclosure_label: {
          disclosure_class: "unknown",
          origin_audience_entity_ids: [],
          private_to_entity_ids: [],
          public_to_entity_ids: [],
        },
      });
      expect(result.context_stats_by_skill_id?.[skill.id]).toEqual([
        expect.objectContaining({
          context_key: TYPESCRIPT_DEBUG_CONTEXT_KEY,
          attempts: 2,
        }),
      ]);
    } finally {
      await borg.close();
    }
  });

  it("returns an empty skills list when the registry is empty", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const borg = await openTestBorg(tempDir);

    try {
      const tool = createSkillsListTool({
        listSkills: (limit) => borg.skills.list(limit),
      });
      const result = await tool.invoke(
        {},
        {
          sessionId: DEFAULT_SESSION_ID,
          origin: "deliberator",
        },
      );

      expect(result.skills).toEqual([]);
    } finally {
      await borg.close();
    }
  });
});
