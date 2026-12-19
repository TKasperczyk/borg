import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ActionRepository,
  actionMigrations,
  STALE_OPEN_DRAW_LIMIT,
  type ActionRecord,
  type ActionRecordListFilter,
} from "../../memory/actions/index.js";
import type {
  CommitmentListOptions,
  CommitmentRecord,
  EntityRecord,
} from "../../memory/commitments/index.js";
import type { RelationalSlot } from "../../memory/relational-slots/index.js";
import {
  OpenQuestionsRepository,
  type GoalListOptions,
  type GoalRecord,
  type GoalTreeNode,
  type OpenQuestion,
} from "../../memory/self/index.js";
import type { OpenCommitmentReconciliationStatus } from "../../memory/review-queue/index.js";
import { selfMigrations } from "../../memory/self/migrations.js";
import { OPEN_QUESTION_REFUSAL_STATE_NOTE } from "../../memory/self/open-question-refusal.js";
import type { EvidenceItem, RetrievedEpisode, RetrievedSemantic } from "../../retrieval/index.js";
import type { TurnTraceData, TurnTraceEventName, TurnTracer } from "../../tracing/tracer.js";
import { renderInboundBatch, type HydratedInboundMessage } from "../turn-input.js";
import { collectClosingPageLedgerSources } from "../deliberation/closing-page-sources.js";
import {
  createEpisodeFixture,
  createRetrievalScoreFixture,
  createSemanticNodeFixture,
} from "../../offline/test-support.js";
import { openDatabase } from "../../storage/sqlite/index.js";
import {
  QUARANTINED_USER_ENTRY_EVENT,
  StreamReader,
  StreamWriter,
  type StreamEntry,
} from "../../stream/index.js";
import { FixedClock, ManualClock } from "../../util/clock.js";
import {
  DEFAULT_SESSION_ID,
  createActionId,
  createAttachmentId,
  createCommitmentId,
  createEntityId,
  createEpisodeId,
  createGoalId,
  createOpenQuestionId,
  createRelationalSlotId,
  createSelfDecisionEventId,
  createSessionId,
  createSemanticEdgeId,
  createSemanticNodeId,
  createSharedStateEntryId,
  createStreamEntryId,
  parseObservedEventId,
  type EntityId,
} from "../../util/ids.js";
import { EvidenceLedgerBuilder, type EvidenceLedgerBuildInput } from "./builder.js";
import {
  isPromptSalientActionSalienceClass,
  listActionCandidatesForCognition,
} from "./action-threads.js";
import { omissionCounts } from "./omission-accounting.js";
import { renderEntry, renderSection, withRenderedFraming } from "./section-rendering.js";
import { estimateLedgerTokens } from "./trace-summary.js";
import { summarizeEvidenceLedgerTrace } from "./trace-summary.js";
import {
  compactEvidenceLedger,
  renderCompactPlannerLedger,
  renderEvidenceLedger,
} from "./renderer.js";

const NOW_MS = 1_800_000_000_000;
const NOW_ISO = new Date(NOW_MS).toISOString();

function makeWorkingMemory() {
  return {
    session_id: DEFAULT_SESSION_ID,
    turn_counter: 4,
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
    mode: "problem_solving" as const,
    updated_at: NOW_MS,
  };
}

function makeRetrievedEpisode(input: {
  id: ReturnType<typeof createEpisodeId>;
  narrative: string;
  sourceStreamIds: StreamEntry["id"][];
  citationChain: StreamEntry[];
}): RetrievedEpisode {
  return {
    episode: createEpisodeFixture({
      id: input.id,
      title: `${input.id} title`,
      narrative: input.narrative,
      source_stream_ids: input.sourceStreamIds,
      created_at: NOW_MS,
      updated_at: NOW_MS,
    }),
    score: 0.9,
    rawScore: 0.9,
    scoreBreakdown: createRetrievalScoreFixture({ similarity: 0.9 }),
    citationChain: input.citationChain,
  };
}

function makeSemanticNode(input: {
  episodeId: ReturnType<typeof createEpisodeId>;
  label?: string;
}): RetrievedSemantic["matched_nodes"][number] {
  return {
    id: createSemanticNodeId(),
    kind: "proposition",
    label: input.label ?? "Qualia proof proposition",
    description: "A semantic proposition derived from an assistant self-report episode.",
    domain: null,
    aliases: [],
    observation_metadata: null,
    confidence: 0.7,
    source_episode_ids: [input.episodeId],
    created_at: NOW_MS,
    updated_at: NOW_MS,
    last_verified_at: NOW_MS,
    embedding: new Float32Array([0, 1, 0, 0]),
    archived: false,
    superseded_by: null,
    status: "active",
    corrected_by: null,
    superseded_at: null,
  };
}

function makeSemanticEdge(input: {
  fromNodeId: ReturnType<typeof createSemanticNodeId>;
  toNodeId: ReturnType<typeof createSemanticNodeId>;
  episodeId: ReturnType<typeof createEpisodeId>;
}): RetrievedSemantic["support_hits"][number]["edgePath"][number] {
  return {
    id: createSemanticEdgeId(),
    from_node_id: input.fromNodeId,
    to_node_id: input.toNodeId,
    relation: "supports",
    confidence: 0.6,
    evidence_episode_ids: [input.episodeId],
    created_at: NOW_MS,
    last_verified_at: NOW_MS,
    valid_from: NOW_MS,
    valid_to: null,
    invalidated_at: null,
    invalidated_by_edge_id: null,
    invalidated_by_review_id: null,
    invalidated_by_process: null,
    invalidated_reason: null,
  };
}

function makeAction(
  streamEntryId: StreamEntry["id"],
  overrides: Partial<ActionRecord> = {},
): ActionRecord {
  const state = overrides.state ?? "scheduled";

  return {
    id: createActionId(),
    description: "File the Barcelona callback note",
    actor: "borg",
    audience_entity_id: null,
    goal_id: null,
    open_question_id: null,
    state,
    confidence: 0.86,
    provenance_episode_ids: [],
    provenance_stream_entry_ids: [streamEntryId],
    created_at: NOW_MS,
    updated_at: NOW_MS,
    considering_at: null,
    committed_at: null,
    scheduled_at: state === "scheduled" ? NOW_MS : null,
    completed_at: null,
    not_done_at: null,
    declined_at: null,
    expired_at: null,
    archived_at: null,
    unknown_at: null,
    canonicalized_by_artifact_entry_id: null,
    session_scope: null,
    session_anchor_id: null,
    last_referenced_at_ms: NOW_MS,
    last_referenced_turn_counter: null,
    ...overrides,
  };
}

function makeSlot(
  streamEntryId: StreamEntry["id"],
  overrides: Partial<RelationalSlot> = {},
): RelationalSlot {
  return {
    id: createRelationalSlotId(),
    subject_entity_id: "ent_aaaaaaaaaaaaaaaa" as RelationalSlot["subject_entity_id"],
    slot_key: "tutor.name",
    value: "Marta",
    state: "established",
    evidence_stream_entry_ids: [streamEntryId],
    contradicted_by_stream_entry_ids: [],
    alternate_values: [],
    created_at: NOW_MS,
    updated_at: NOW_MS,
    ...overrides,
  };
}

function makeCommitment(streamEntryId: StreamEntry["id"]): CommitmentRecord {
  return {
    id: createCommitmentId(),
    type: "preference",
    kind: "participant_preference",
    enforcement_class: "advisory",
    critical_domain: null,
    directive_family: "current_session_primacy",
    closure_pressure_relevance: "neutral",
    directive: "Use the current session before prior summaries.",
    priority: 80,
    made_to_entity: null,
    restricted_audience: null,
    about_entity: null,
    provenance: {
      kind: "online",
      process: "test",
    },
    source_stream_entry_ids: [streamEntryId],
    created_at: NOW_MS,
    expires_at: null,
    expired_at: null,
    revoked_at: null,
    revoked_reason: null,
    revoke_provenance: null,
    superseded_by: null,
    last_reinforced_at: NOW_MS,
  };
}

function makeGoal(
  streamEntryId: StreamEntry["id"],
  overrides: Partial<GoalRecord> = {},
): GoalRecord {
  return {
    id: createGoalId(),
    record_version: 1,
    description: "Coordinate the Spain trip",
    terminal_condition: null,
    priority: 1,
    parent_goal_id: null,
    status: "active",
    progress_notes: null,
    last_progress_ts: null,
    created_at: NOW_MS,
    target_at: null,
    audience_entity_id: null,
    owner_entity_id: null,
    counterparty_entity_id: null,
    source_stream_entry_ids: [streamEntryId],
    provenance: {
      kind: "system",
    },
    ...overrides,
  };
}

function makeOpenQuestion(episodeId: ReturnType<typeof createEpisodeId>): OpenQuestion {
  return {
    id: createOpenQuestionId(),
    question: "Should the callback be attributed to this session or an older one?",
    urgency: 0.7,
    status: "open",
    goal_id: null,
    audience_entity_id: null,
    related_episode_ids: [episodeId],
    related_semantic_node_ids: [],
    provenance: null,
    source: "deliberator",
    created_at: NOW_MS,
    last_touched: NOW_MS,
    resolution_evidence_episode_ids: [],
    resolution_evidence_stream_entry_ids: [],
    resolution_note: null,
    resolved_at: null,
    abandoned_reason: null,
    abandoned_at: null,
    unresolved_rumination_ticks: 0,
    last_ruminated_at: null,
    consecutive_refusals: 0,
    last_rumination_attempt_outcome: null,
    last_rumination_attempt_at: null,
    refusal_backoff_until: null,
  };
}

function makeEntity(
  id: EntityId,
  canonicalName: string,
  kind: EntityRecord["kind"] = "person",
): EntityRecord {
  return {
    id,
    canonical_name: canonicalName,
    aliases: [],
    kind,
    borg_role: null,
    name_provenance: "user_declared",
    created_at: NOW_MS,
  };
}

function entityRepository(records: readonly EntityRecord[]) {
  const byId = new Map(records.map((record) => [record.id, record]));

  return {
    get: (entityId: EntityId) => byId.get(entityId) ?? null,
  };
}

function actionList(records: readonly ActionRecord[]) {
  return (filter: ActionRecordListFilter = {}) =>
    records
      .filter(
        (action) =>
          (filter.actor === undefined || action.actor === filter.actor) &&
          (filter.state === undefined || action.state === filter.state) &&
          (filter.states === undefined || filter.states.includes(action.state)) &&
          (!("audienceEntityId" in filter) ||
            (filter.audienceEntityId === null
              ? action.audience_entity_id === null
              : action.audience_entity_id === filter.audienceEntityId)) &&
          (filter.goalId === undefined || action.goal_id === filter.goalId) &&
          (filter.openQuestionId === undefined ||
            action.open_question_id === filter.openQuestionId),
      )
      .slice(0, filter.limit ?? records.length);
}

function commitmentList(records: readonly CommitmentRecord[]) {
  return (options: CommitmentListOptions = {}) =>
    records.filter((commitment) => {
      if (
        options.activeOnly === true &&
        (commitment.revoked_at !== null ||
          commitment.superseded_by !== null ||
          commitment.expired_at !== null ||
          (commitment.expires_at !== null && commitment.expires_at <= NOW_MS))
      ) {
        return false;
      }

      if (options.audience !== undefined) {
        const audienceMatches =
          options.audience === null
            ? commitment.restricted_audience === null && commitment.made_to_entity === null
            : (commitment.restricted_audience === null &&
                (commitment.made_to_entity === null ||
                  commitment.made_to_entity === options.audience)) ||
              commitment.restricted_audience === options.audience;

        if (!audienceMatches) {
          return false;
        }
      }

      if (
        options.aboutEntity !== undefined &&
        options.aboutEntity !== null &&
        commitment.about_entity !== null &&
        commitment.about_entity !== options.aboutEntity
      ) {
        return false;
      }

      if (
        options.committedByEntity !== undefined &&
        commitment.committed_by_entity_id !== options.committedByEntity
      ) {
        return false;
      }

      return true;
    });
}

function goalList(records: readonly GoalRecord[]) {
  return (options: GoalListOptions = {}): GoalTreeNode[] =>
    records
      .filter((goal) => {
        if (options.status !== undefined && goal.status !== options.status) {
          return false;
        }

        if (options.visibleToAudienceEntityId !== undefined) {
          const audienceMatches =
            options.visibleToAudienceEntityId === null
              ? goal.audience_entity_id === null
              : goal.audience_entity_id === null ||
                goal.audience_entity_id === options.visibleToAudienceEntityId;

          if (!audienceMatches) {
            return false;
          }
        }

        if (options.ownerEntityId !== undefined && goal.owner_entity_id !== options.ownerEntityId) {
          return false;
        }

        return true;
      })
      .map((goal) => ({ ...goal, children: [] }));
}

function attributionBuilder(input: {
  tempDir: string;
  actions?: readonly ActionRecord[];
  commitments?: readonly CommitmentRecord[];
  goals?: readonly GoalRecord[];
  entities?: readonly EntityRecord[];
  tracer?: TurnTracer;
  sourceStreamAudienceDisclosureResolver?: ConstructorParameters<
    typeof EvidenceLedgerBuilder
  >[0]["sourceStreamAudienceDisclosureResolver"];
}) {
  return new EvidenceLedgerBuilder({
    createStreamReader: (sessionId) => new StreamReader({ dataDir: input.tempDir, sessionId }),
    relationalSlotRepository: {
      list: () => [],
    },
    actionRepository: {
      list: actionList(input.actions ?? []),
    },
    commitmentRepository: {
      list: commitmentList(input.commitments ?? []),
    },
    goalsRepository: {
      list: goalList(input.goals ?? []),
    },
    currentSessionTranscriptTokenBudget: 50_000,
    entityRepository: entityRepository(input.entities ?? []),
    tracer: input.tracer,
    sourceStreamAudienceDisclosureResolver: input.sourceStreamAudienceDisclosureResolver,
  });
}

describe("EvidenceLedgerBuilder", () => {
  const tempDirs: string[] = [];

  it("resolves applicable, repository commitment, and goal collections once per build", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-ledger-disclosure-batch-"));
    tempDirs.push(tempDir);
    const scope = createEntityId();
    const historicalOrigin = createEntityId();
    const persisted = makeCommitment(createStreamEntryId());
    persisted.restricted_audience = scope;
    const temporary = {
      ...makeCommitment(createStreamEntryId()),
      provenance: { kind: "online" as const, process: "corrective-preference-extractor" },
      restricted_audience: scope,
    };
    const goal = makeGoal(createStreamEntryId(), { audience_entity_id: scope });
    const disclosureLabel = {
      disclosureClass: "relationship_private" as const,
      originAudienceEntityIds: [historicalOrigin],
      privateToEntityIds: [scope],
      publicToEntityIds: [],
    };
    const disclosureMetadata = {
      disclosure_class: "relationship_private" as const,
      origin_audience_entity_ids: [historicalOrigin],
      private_to_entity_ids: [scope],
      public_to_entity_ids: [],
    };
    const resolve = vi.fn(
      (input: {
        commitments?: readonly CommitmentRecord[];
        goalTrees?: readonly GoalTreeNode[];
      }) => ({
        commitments: (input.commitments ?? []).map((commitment) => ({
          ...commitment,
          disclosure_label: disclosureMetadata,
        })),
        goals: [],
        goalTrees: (input.goalTrees ?? []).map((tree) => ({
          ...tree,
          disclosure_label: disclosureMetadata,
        })),
        commitmentLabelsById: new Map([[persisted.id, disclosureLabel]]),
        goalLabelsById: new Map([[goal.id, disclosureLabel]]),
      }),
    );
    const builder = attributionBuilder({
      tempDir,
      commitments: [persisted],
      goals: [goal],
      entities: [makeEntity(scope, "Current room", "group")],
      sourceStreamAudienceDisclosureResolver: { resolve } as never,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: scope,
      currentUserMessage: "Show the current room memory.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [persisted, temporary],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    expect(resolve).toHaveBeenCalledTimes(1);
    expect(resolve.mock.calls[0]?.[0].commitments?.map((record) => record.id)).toEqual([
      persisted.id,
      temporary.id,
    ]);
    expect(resolve.mock.calls[0]?.[0].goalTrees?.map((record) => record.id)).toEqual([goal.id]);
    const groupEntries = ledger.sections.find(
      (section) => section.id === "group_channel_memory",
    )?.entries;
    expect(
      groupEntries?.find((entry) => entry.id === `group_commitment:${persisted.id}`),
    ).toMatchObject({
      state_metadata: {
        disclosure_label: { origin_audience_entity_ids: [historicalOrigin] },
      },
    });
    expect(groupEntries?.find((entry) => entry.id === `group_goal:${goal.id}`)).toMatchObject({
      state_metadata: {
        disclosure_label: { origin_audience_entity_ids: [historicalOrigin] },
      },
    });
    expect(
      ledger.audienceStanding?.commitmentEntries.find(
        (entry) => entry.id === `commitment:${temporary.id}`,
      ),
    ).toMatchObject({
      state_metadata: {
        disclosure_label: { origin_audience_entity_ids: [historicalOrigin] },
      },
    });
  });

  it("budgets ledger image attachments separately and renders citation types", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-ledger-images-"));
    tempDirs.push(tempDir);
    const attachmentA = createAttachmentId();
    const attachmentB = createAttachmentId();
    const traceEvents: TurnTraceData[] = [];
    const tracer: TurnTracer = {
      enabled: true,
      includePayloads: false,
      emit: (_event: TurnTraceEventName, data: TurnTraceData) => {
        traceEvents.push({ ...data, event: _event });
      },
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      commitmentRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
      maxImagesPerLedger: 1,
      maxLedgerImageBytes: 10_000,
      imageRenderMaxDimension: 8192,
      attachmentRepository: {
        get: (attachmentId) => ({
          attachment_id: attachmentId,
          sha256: "sha",
          media_type: "image/png",
          active: true,
          byte_size: 100,
          width: 2,
          height: 2,
          storage_ref: "attachments/sha.png",
          thumbnail_ref: null,
          perception_id: null,
          text_embedding_ref: null,
          visual_embedding_ref: null,
          audience: null,
          audience_entity_id: null,
          created_turn_global: attachmentId === attachmentA ? 4 : 5,
          parent_entry_id: createStreamEntryId(),
          stream_entry_id: createStreamEntryId(),
          parent_turn_id: "turn-image",
          created_at: NOW_MS,
        }),
      },
      tracer,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-images",
      audienceEntityId: null,
      currentUserMessage: "What is in the images?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "image-a",
          source: "image_perception",
          text: "Image A perception",
          provenance: { attachmentId: attachmentA },
          recallIntentId: "intent-a",
          matchedTerms: [],
          score: 0.9,
          scoreBreakdown: { vector: 0.9 },
          imageAttachmentId: attachmentA,
          imageLabel: "Image: first",
          imageOriginFrame: "[remembered image -- not sent in this message; first shared 1d ago]",
          citationType: "generated_perception_text",
        },
        {
          id: "image-b",
          source: "image_perception",
          text: "Image B perception",
          provenance: { attachmentId: attachmentB },
          recallIntentId: "intent-b",
          matchedTerms: [],
          score: 0.1,
          scoreBreakdown: { vector: 0.1 },
          imageAttachmentId: attachmentB,
          imageLabel: "Image: second",
          citationType: "generated_perception_text",
        },
      ],
      retrievedEpisodes: [],
      openQuestions: [],
      pendingCorrections: [],
    });

    expect(ledger.imageAttachments).toEqual([
      expect.objectContaining({
        attachment_id: attachmentA,
        originFrame: "[remembered image -- not sent in this message; first shared 1d ago]",
        citation_type: "original_image",
      }),
    ]);
    const rendered = renderEvidenceLedger(ledger) ?? "";
    expect(rendered).toContain("citation_type=original_image");
    expect(rendered).toContain("image_unavailable=budget");
    expect(rendered).toContain("I use this perception text only as generated_perception_text");
    expect(traceEvents).toContainEqual(
      expect.objectContaining({
        event: "evidence_ledger.image_attach",
        considered_count: 2,
        attached_count: 1,
        omitted_budget_count: 1,
      }),
    );
  });

  it("drops inactive image perception evidence instead of rendering it as grounding text", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-ledger-inactive-image-"));
    tempDirs.push(tempDir);
    const attachmentId = createAttachmentId();
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      commitmentRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
      maxImagesPerLedger: 4,
      maxLedgerImageBytes: 10_000,
      imageRenderMaxDimension: 8192,
      attachmentRepository: {
        get: (id) =>
          ({
            attachment_id: id,
            active: false,
            byte_size: 100,
            width: 2,
            height: 2,
            created_turn_global: 4,
          }) as never,
      },
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-images",
      audienceEntityId: null,
      currentUserMessage: "What was in the image?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "inactive-image",
          source: "image_perception",
          text: "Quarantined perception text must not ground the answer",
          provenance: { attachmentId },
          recallIntentId: "intent-a",
          matchedTerms: [],
          score: 0.9,
          scoreBreakdown: { vector: 0.9 },
          imageAttachmentId: attachmentId,
          imageLabel: "Image: inactive",
          citationType: "generated_perception_text",
        },
      ],
      retrievedEpisodes: [],
      openQuestions: [],
      pendingCorrections: [],
    });

    expect(ledger.imageAttachments).toBeUndefined();
    const rendered = renderEvidenceLedger(ledger) ?? "";
    expect(rendered).not.toContain("Quarantined perception text must not ground the answer");
    expect(rendered).not.toContain("generated_perception_text");
  });

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop() as string, { recursive: true, force: true });
    }
  });

  it("renders private shared-state recall from another audience with disclosure labels", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-shared-state-recall-"));
    tempDirs.push(tempDir);
    const aliceEntityId = createEntityId();
    const bobEntityId = createEntityId();
    const sourceStreamEntryId = createStreamEntryId();
    const lastUpdatedAt = NOW_MS - 2 * 60 * 60_000;
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      commitmentRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-shared-state-recall",
      nowMs: NOW_MS,
      audienceEntityId: bobEntityId,
      currentUserMessage: "Bob asks about Atlas.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      openQuestions: [],
      pendingCorrections: [],
      sharedStateRecall: [
        {
          id: createSharedStateEntryId(),
          audience_entity_id: aliceEntityId,
          state_key: "relationship:atlas-launch",
          kind: "live",
          text: "Alice privately told me the Atlas launch date should stay scoped to Alice.",
          owner_entity_id: aliceEntityId,
          provenance_stream_entry_ids: [sourceStreamEntryId],
          last_updated_stream_entry_ids: [sourceStreamEntryId],
          created_at: lastUpdatedAt,
          last_updated_at: lastUpdatedAt,
          last_updated_turn_global: 7,
          superseded_by_id: null,
          rank: 0,
          canonicalizes: {
            goal_ids: [],
            commitment_ids: [],
            action_ids: [],
            open_question_ids: [],
          },
        },
      ],
    });
    const section = ledger.sections.find((item) => item.id === "shared_state_recall");
    const entry = section?.entries[0];

    expect(section?.label).toBe("Cross-Audience Shared State Recall");
    expect(entry).toEqual(
      expect.objectContaining({
        source_type: "shared_state",
        session_scope: "global",
        actor: "memory",
        citations: [sourceStreamEntryId],
        state_metadata: expect.objectContaining({
          audience_entity_id: aliceEntityId,
          current_audience_entity_id: bobEntityId,
          last_updated_at: new Date(lastUpdatedAt).toISOString(),
          relative_age: "2h ago",
          disclosure_label: {
            disclosure_class: "relationship_private",
            origin_audience_entity_ids: [aliceEntityId],
            private_to_entity_ids: [aliceEntityId],
            public_to_entity_ids: [],
          },
        }),
      }),
    );
    const rendered = renderEvidenceLedger(ledger) ?? "";
    expect(rendered).toContain("Cross-Audience Shared State Recall");
    expect(rendered).toContain("disclosure_class=relationship_private");
    expect(rendered).toContain(`private-to=${aliceEntityId}`);
  });

  it("adds ISO and relative labels to applicable commitment metadata", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-commitment-recency-"));
    tempDirs.push(tempDir);
    const sourceStreamEntryId = createStreamEntryId();
    const createdAt = NOW_MS - 2 * 24 * 60 * 60_000;
    const lastReinforcedAt = NOW_MS - 30 * 60_000;
    const madeToEntityId = createEntityId();
    const committedByEntityId = createEntityId();
    const commitment = {
      ...makeCommitment(sourceStreamEntryId),
      made_to_entity: madeToEntityId,
      committed_by_entity_id: committedByEntityId,
      created_at: createdAt,
      last_reinforced_at: lastReinforcedAt,
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-commitment-recency",
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "Check commitments.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [commitment],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      openQuestions: [],
      pendingCorrections: [],
    });

    expect(ledger.audienceStanding?.commitmentEntries[0]?.state_metadata).toEqual(
      expect.objectContaining({
        created_at: new Date(createdAt).toISOString(),
        created_relative_age: "2d ago",
        last_reinforced_at: new Date(lastReinforcedAt).toISOString(),
        last_reinforced_relative_age: "30m ago",
        made_to_entity_id: madeToEntityId,
        committed_by_entity_id: committedByEntityId,
      }),
    );
  });

  // Pin the one-to-one, order-preserving mapping from applicable commitments
  // to standing-ledger entries with corresponding commitment ids.
  it("maps applicable commitments one-to-one onto standing-ledger commitment entries", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-commitment-one-to-one-"));
    tempDirs.push(tempDir);
    const commitments = [
      makeCommitment(createStreamEntryId()),
      makeCommitment(createStreamEntryId()),
      makeCommitment(createStreamEntryId()),
    ];
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-commitment-one-to-one",
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "Check commitments.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: commitments,
      retrievedEvidence: [],
      retrievedEpisodes: [],
      openQuestions: [],
      pendingCorrections: [],
    });

    expect(ledger.audienceStanding?.commitmentEntries.map((entry) => entry.id)).toEqual(
      commitments.map((record) => `commitment:${record.id}`),
    );
  });

  it("keeps recent lived activity as labeled audience-standing metadata with source handles", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });
    const sourceStreamEntryId = createStreamEntryId();

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-activity",
      audienceEntityId: null,
      currentUserMessage: "Did Alice contact you?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      recentLivedExperience: [
        {
          kind: "cross_session_activity",
          occurredAt: NOW_MS - 41_000,
          relativeAge: "~41s ago",
          text: "Alice contacted Borg ~41s ago in another active session.",
          sourceStreamEntryIds: [sourceStreamEntryId],
          originAudienceEntityIds: [],
          metadata: {
            event_kind: "user_contact",
            session_id: DEFAULT_SESSION_ID,
            source_stream_ids: [sourceStreamEntryId],
          },
        },
      ],
      renderRecentLivedExperience: false,
    });
    const rendered = renderEvidenceLedger(ledger) ?? "";

    expect(ledger.audienceStanding?.recentLivedExperienceEntries).toEqual([
      expect.objectContaining({
        id: "recent_lived_experience:1",
        source_type: "system_metadata",
        session_scope: "global",
        text: "Alice contacted Borg ~41s ago in another active session.",
        state: expect.stringContaining("disclosure_class=self_private"),
        state_metadata: expect.objectContaining({
          lived_experience_kind: "cross_session_activity",
          source_stream_ids: [expect.stringMatching(/^strm_/)],
        }),
      }),
    ]);
    expect(rendered).not.toContain("Alice contacted Borg ~41s ago in another active session.");
    expect(rendered).not.toContain("sess_");
    expect(rendered).not.toContain("strm_");
  });

  it("keeps recent lived self-decision introspection as audience standing only", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });
    const decisionSummary = "Decidí revisar objetivos pendientes sin contactar a nadie.";
    const decisionId = createSelfDecisionEventId();

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-self-decision-introspection",
      audienceEntityId: null,
      currentUserMessage: "What did you decide while I was away?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      recentLivedExperience: [
        {
          kind: "self_decision_introspection",
          occurredAt: NOW_MS - 2 * 60 * 60_000,
          relativeAge: "2h ago",
          sourceStreamEntryIds: [createStreamEntryId()],
          originAudienceEntityIds: [],
          text: `Autonomous trigger goal_followup_due completed 2h ago: ${decisionSummary}`,
          plannerDecision: {
            id: decisionId,
            outcomeReference: "goal_aaaaaaaaaaaaaaaa:no-target:900",
            summary: decisionSummary,
            rationale: null,
          },
          metadata: {
            trigger_name: "goal_followup_due",
            trigger_type: "trigger",
            disclosure_class: "self_private",
          },
        },
      ],
      renderRecentLivedExperience: false,
    });
    const rendered = renderEvidenceLedger(ledger) ?? "";

    expect(ledger.audienceStanding?.recentLivedExperienceEntries).toEqual([
      expect.objectContaining({
        id: decisionId,
        source_type: "system_metadata",
        session_scope: "global",
        actor: "system",
        text: expect.stringContaining(decisionSummary),
        value: "self_decision_introspection",
        state_metadata: expect.objectContaining({
          disclosure_class: "self_private",
        }),
        planner_metadata: {
          decision_outcome_ref: "goal_aaaaaaaaaaaaaaaa:no-target:900",
          decision_summary: decisionSummary,
          decision_rationale: null,
        },
      }),
    ]);
    expect(rendered).not.toContain(decisionSummary);
    expect(rendered).not.toContain("self_private");
  });

  it("adds recent lived experience as a dedicated disclosure-labeled section when gap-gated", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const decisionActs = "tool.journal.append(42)";
    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-lived-experience",
      audienceEntityId: null,
      currentUserMessage: "What happened while I was away?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      recentLivedExperience: [
        {
          kind: "cross_session_activity_density",
          occurredAt: Date.UTC(2026, 5, 15, 20, 0, 0),
          relativeAge: "2d ago",
          text: "[Jun 15] 20 conversation turns with BotArena group (10:00-20:00 UTC; user_contact=20 borg_replied=20 turn_completed=11).",
          sourceStreamEntryIds: [],
          originAudienceEntityIds: [],
          metadata: {
            day_key: "2026-06-15",
            event_count: 51,
            disclosure_class: "self_private",
          },
        },
        {
          kind: "self_decision_introspection",
          occurredAt: NOW_MS,
          relativeAge: "just now",
          text: "Stayed silent (deliberate silence): other",
          sourceStreamEntryIds: [],
          originAudienceEntityIds: [],
          metadata: { decision_acts: decisionActs },
        },
      ],
      renderRecentLivedExperience: true,
    });

    const section = ledger.sections.find((candidate) => candidate.id === "recent_lived_experience");

    expect(section?.entries).toEqual([
      expect.objectContaining({
        id: "recent_lived_experience:1",
        source_type: "system_metadata",
        session_scope: "global",
        text: expect.stringContaining("20 conversation turns with BotArena group"),
        state: expect.stringContaining("disclosure_class=self_private"),
        state_metadata: expect.objectContaining({
          lived_experience_kind: "cross_session_activity_density",
          disclosure_label: expect.objectContaining({
            disclosure_class: "self_private",
          }),
        }),
      }),
      expect.objectContaining({
        value: "self_decision_introspection",
        state_metadata: expect.objectContaining({ decision_acts: decisionActs }),
      }),
    ]);
    expect(renderEvidenceLedger(ledger)).toContain("unrecorded marks older emission-only rows");
  });

  it("builds observed-event introspection entries with speaker and origin provenance", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const speakerEntityId = createEntityId();
    const groupAudienceEntityId = createEntityId();
    const privateAudienceEntityId = createEntityId();
    const entities = new Map<EntityId, EntityRecord>([
      [
        speakerEntityId,
        {
          id: speakerEntityId,
          canonical_name: "Paula",
          aliases: [],
          kind: "person",
          borg_role: null,
          name_provenance: "user_declared",
          created_at: NOW_MS,
        },
      ],
      [
        groupAudienceEntityId,
        {
          id: groupAudienceEntityId,
          canonical_name: "Lab",
          aliases: [],
          kind: "group",
          borg_role: null,
          name_provenance: "user_declared",
          created_at: NOW_MS,
        },
      ],
      [
        privateAudienceEntityId,
        {
          id: privateAudienceEntityId,
          canonical_name: "Paula",
          aliases: [],
          kind: "person",
          borg_role: null,
          name_provenance: "user_declared",
          created_at: NOW_MS,
        },
      ],
    ]);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      entityRepository: {
        get: (id) => entities.get(id) ?? null,
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const observedEventId = parseObservedEventId("obsevt_aaaaaaaaaaaaaaaa");
    const input = {
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-observed-event-introspection",
      audienceEntityId: groupAudienceEntityId,
      currentUserMessage: "What keeps happening?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      observedEventIntrospection: [
        {
          id: observedEventId,
          occurredAt: NOW_MS - 3 * 60 * 60_000,
          lastSeenAt: NOW_MS - 60_000,
          relativeAge: "1m ago",
          recallScore: 0.9,
          recallReasons: ["recent", "person"],
          stance: "rejected_frame",
          taint: "quarantined",
          beliefEffect: "unchanged",
          disclosureClass: "social_observed",
          interactionText: "I rejected the pushed frame.",
          recurrenceCount: 3,
          speakerEntityId,
          audienceEntityId: groupAudienceEntityId,
          sourceStreamEntryIds: [createStreamEntryId()],
          text: "Observed 3 times rejected_frame 1m ago: I rejected the pushed frame.",
        },
        {
          id: parseObservedEventId("obsevt_bbbbbbbbbbbbbbbb"),
          occurredAt: NOW_MS - 2 * 60 * 60_000,
          lastSeenAt: NOW_MS - 30_000,
          relativeAge: "30s ago",
          recallScore: 0.82,
          recallReasons: ["topic"],
          stance: "rejected_frame",
          taint: "quarantined",
          beliefEffect: "unchanged",
          disclosureClass: "social_observed",
          interactionText: "I rejected the private-origin push.",
          recurrenceCount: 1,
          speakerEntityId,
          audienceEntityId: privateAudienceEntityId,
          sourceStreamEntryIds: [createStreamEntryId()],
          text: "Observed rejected_frame 30s ago: I rejected the private-origin push.",
        },
      ],
    } satisfies EvidenceLedgerBuildInput;
    const ledger = await builder.build(input);

    const entries = ledger.audienceStanding?.observedEventIntrospectionEntries ?? [];

    expect(entries).toHaveLength(2);
    expect(entries[0]).toMatchObject({
      id: observedEventId,
      source_type: "system_metadata",
      session_scope: "prior_session",
      actor: "system",
      value: "rejected_frame",
      state: expect.stringContaining("disclosure_class=relationship_private"),
      taint: "none",
      state_metadata: expect.objectContaining({
        disclosure_class: "social_observed",
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
        }),
        stance: "rejected_frame",
        taint: "quarantined",
        belief_effect: "unchanged",
        recurrence_count: 3,
        occurred_at: NOW_MS - 3 * 60 * 60_000,
        relative_age: "1m ago",
        speaker_entity_id: speakerEntityId,
        speaker_display_name: "Paula",
        audience_entity_id: groupAudienceEntityId,
        origin_audience_kind: "group",
      }),
    });
    expect(entries[0]?.text).toContain("Paula");
    expect(entries[0]?.text).toContain("in a group");
    expect(entries[1]?.state_metadata).toEqual(
      expect.objectContaining({
        audience_entity_id: privateAudienceEntityId,
        origin_audience_kind: "person",
        recurrence_count: 1,
      }),
    );
    expect(entries[1]?.text).toContain("in a one-to-one");
    expect(renderEvidenceLedger(ledger) ?? "").not.toContain(observedEventId);

    const reranked = await builder.build({
      ...input,
      observedEventIntrospection: [...input.observedEventIntrospection].reverse(),
    });
    expect(reranked.audienceStanding?.observedEventIntrospectionEntries).toEqual(
      [...entries].reverse(),
    );
  });

  it("fails closed when observed event introspection has unknown social origin", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-observed-event-unknown-origin",
      audienceEntityId: null,
      currentUserMessage: "What pattern should I remember?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      observedEventIntrospection: [
        {
          id: parseObservedEventId("obsevt_unknownorigin000"),
          occurredAt: NOW_MS - 60_000,
          lastSeenAt: NOW_MS - 30_000,
          relativeAge: "30s ago",
          recallScore: 0.8,
          recallReasons: ["recent"],
          stance: "rejected_frame",
          taint: "quarantined",
          beliefEffect: "unchanged",
          disclosureClass: "social_observed",
          interactionText: "I rejected an unknown-origin push.",
          recurrenceCount: 1,
          speakerEntityId: null,
          audienceEntityId: null,
          sourceStreamEntryIds: [createStreamEntryId()],
          text: "Observed 30s ago: I rejected an unknown-origin push. stance=rejected_frame; taint=quarantined; belief_effect=unchanged; not accepted as true",
        },
      ],
    });

    const entry = ledger.audienceStanding?.observedEventIntrospectionEntries[0];

    expect(entry?.state).toContain("disclosure_class=unknown");
    expect(entry?.state).toContain("private-to=unknown");
    expect(entry?.state_metadata).toEqual(
      expect.objectContaining({
        disclosure_label: expect.objectContaining({
          disclosure_class: "unknown",
          private_to_entity_ids: [],
        }),
        disclosure_note:
          "I can use this internally; I do not disclose it to the current audience unless authorized",
      }),
    );
  });

  it("collects current-session ledger context with a bounded reverse stream scan", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const scanSpy = vi.spyOn(StreamReader.prototype, "scanReverse");

    try {
      const userEntry = await writer.append({
        kind: "user_msg",
        content: "Bounded scan should still render this current message.",
      });

      const ledger = await attributionBuilder({ tempDir }).build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-bounded-ledger-scan",
        audienceEntityId: null,
        currentUserMessage: String(userEntry.content),
        currentUserEntry: userEntry,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });

      expect(scanSpy).toHaveBeenCalledWith({
        maxEntries: 1_024,
        maxBytes: 8 * 1024 * 1024,
        budgetFilter: expect.any(Function),
      });
      expect(
        ledger.sections
          .find((section) => section.id === "current_session_transcript")
          ?.entries.some((entry) => entry.id === `current_session_stream:${userEntry.id}`),
      ).toBe(true);
    } finally {
      scanSpy.mockRestore();
      writer.close();
    }
  });

  it("traces reverse-scan count, bytes, and cap hits", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const traceEvents: Array<{ event: TurnTraceEventName } & TurnTraceData> = [];
    const tracer: TurnTracer = {
      enabled: true,
      includePayloads: false,
      emit: (event, data) => {
        traceEvents.push({ event, ...data });
      },
    };

    try {
      let currentUserEntry: StreamEntry | undefined;
      for (let index = 0; index < 1_025; index += 1) {
        currentUserEntry = await writer.append({
          kind: "user_msg",
          content: `Ledger reverse scan fixture ${index}`,
        });
      }

      await attributionBuilder({ tempDir, tracer }).build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-ledger-reverse-scan",
        audienceEntityId: null,
        currentUserMessage: String(currentUserEntry?.content ?? ""),
        currentUserEntry,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });

      expect(traceEvents).toContainEqual(
        expect.objectContaining({
          event: "evidence_ledger.reverse_scan",
          turnId: "turn-ledger-reverse-scan",
          ledger_reverse_scan_entries: 1_024,
          ledger_reverse_scan_entry_cap_hit: true,
          ledger_reverse_scan_byte_cap_hit: false,
        }),
      );
      const scanEvent = traceEvents.find((event) => event.event === "evidence_ledger.reverse_scan");
      expect(scanEvent?.ledger_reverse_scan_bytes).toEqual(expect.any(Number));
      expect(scanEvent?.ledger_reverse_scan_bytes).toBeGreaterThan(0);
    } finally {
      writer.close();
    }
  });

  it("traces reverse-scan byte cap hits", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const traceEvents: Array<{ event: TurnTraceEventName } & TurnTraceData> = [];
    const tracer: TurnTracer = {
      enabled: true,
      includePayloads: false,
      emit: (event, data) => {
        traceEvents.push({ event, ...data });
      },
    };

    try {
      let currentUserEntry: StreamEntry | undefined;
      const largePayload = "x".repeat(1024 * 1024);
      for (let index = 0; index < 9; index += 1) {
        currentUserEntry = await writer.append({
          kind: "user_msg",
          content: `Ledger reverse scan byte fixture ${index} ${largePayload}`,
        });
      }

      await attributionBuilder({ tempDir, tracer }).build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-ledger-reverse-scan-byte-cap",
        audienceEntityId: null,
        currentUserMessage: String(currentUserEntry?.content ?? ""),
        currentUserEntry,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });

      expect(traceEvents).toContainEqual(
        expect.objectContaining({
          event: "evidence_ledger.reverse_scan",
          turnId: "turn-ledger-reverse-scan-byte-cap",
          ledger_reverse_scan_bytes: 8 * 1024 * 1024,
          ledger_reverse_scan_entry_cap_hit: false,
          ledger_reverse_scan_byte_cap_hit: true,
        }),
      );
    } finally {
      writer.close();
    }
  });

  it("traces reverse-scan without cap hits", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const traceEvents: Array<{ event: TurnTraceEventName } & TurnTraceData> = [];
    const tracer: TurnTracer = {
      enabled: true,
      includePayloads: false,
      emit: (event, data) => {
        traceEvents.push({ event, ...data });
      },
    };

    try {
      let currentUserEntry: StreamEntry | undefined;
      for (let index = 0; index < 3; index += 1) {
        currentUserEntry = await writer.append({
          kind: "user_msg",
          content: `Ledger reverse scan uncapped fixture ${index}`,
        });
      }

      await attributionBuilder({ tempDir, tracer }).build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-ledger-reverse-scan-no-cap",
        audienceEntityId: null,
        currentUserMessage: String(currentUserEntry?.content ?? ""),
        currentUserEntry,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });

      expect(traceEvents).toContainEqual(
        expect.objectContaining({
          event: "evidence_ledger.reverse_scan",
          turnId: "turn-ledger-reverse-scan-no-cap",
          ledger_reverse_scan_entries: 3,
          ledger_reverse_scan_entry_cap_hit: false,
          ledger_reverse_scan_byte_cap_hit: false,
        }),
      );
    } finally {
      writer.close();
    }
  });

  it("renders a structural attribution matrix without leaking owner, actor, or assistant rationale buckets", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const ben = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "I will own the migration goal, but Ben should update the release checklist.",
      sender_entity_id: alice,
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "The risky part is the rollback rationale, so I would keep that separate.",
    });
    const benEntry = await writer.append({
      kind: "user_msg",
      content: "I will update the release checklist after the refactor diff lands.",
      sender_entity_id: ben,
    });
    const aliceGoal = makeGoal(aliceEntry.id, {
      description: "Alice owns the migration goal while Ben updates the release checklist.",
      owner_entity_id: alice,
    });
    const benCommitment = {
      ...makeCommitment(benEntry.id),
      directive_family: "release_checklist_update",
      directive: "Ben is committed to updating the release checklist.",
      committed_by_entity_id: ben,
    };
    const benAction = makeAction(benEntry.id, {
      description: "Update the release checklist",
      actor: ben,
      state: "committed_to_do",
      committed_at: NOW_MS,
      scheduled_at: null,
    });
    const ledger = await attributionBuilder({
      tempDir,
      actions: [benAction],
      commitments: [benCommitment],
      goals: [aliceGoal],
      entities: [makeEntity(alice, "Alice"), makeEntity(ben, "Ben")],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-attribution-matrix",
      audienceEntityId: null,
      currentUserMessage: String(benEntry.content),
      currentUserEntry: benEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "participant" },
        { entityId: ben, displayName: "Ben", role: "speaker" },
      ],
    });
    const matrixEntries =
      ledger.sections.find((section) => section.id === "attribution_matrix")?.entries ?? [];
    const aliceMatrix = matrixEntries.find(
      (entry) => entry.id === `attribution_matrix:participant:${alice}`,
    );
    const benMatrix = matrixEntries.find(
      (entry) => entry.id === `attribution_matrix:participant:${ben}`,
    );
    const assistantMatrix = matrixEntries.find(
      (entry) => entry.id === "attribution_matrix:assistant",
    );

    expect(aliceMatrix?.text).toContain(`- owned goals: ${aliceGoal.id}`);
    expect(aliceMatrix?.text).not.toContain(benCommitment.id);
    expect(aliceMatrix?.text).not.toContain(benAction.id);
    expect(aliceMatrix?.text).not.toContain(assistantEntry.id);
    expect(benMatrix?.text).toContain(`- commitments: ${benCommitment.id}`);
    expect(benMatrix?.text).toContain(`- assigned actions: ${benAction.id}`);
    expect(benMatrix?.text).not.toContain(aliceGoal.id);
    expect(benMatrix?.text).not.toContain(assistantEntry.id);
    expect(assistantMatrix?.text).toContain(`- prior reasoning: ${assistantEntry.id}`);
  });

  it("renders a current-session attribution sidebar grouped by sender entity id", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const ben = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice will review the API boundary before the refactor branch merges.",
      sender_entity_id: alice,
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "I think the boundary review should happen before the database change.",
    });
    const benEntry = await writer.append({
      kind: "user_msg",
      content: "Ben will run the migration smoke test after the database change.",
      sender_entity_id: ben,
    });
    const ledger = await attributionBuilder({
      tempDir,
      entities: [makeEntity(alice, "Alice"), makeEntity(ben, "Ben")],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-attribution-sidebar",
      audienceEntityId: null,
      currentUserMessage: String(benEntry.content),
      currentUserEntry: benEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "participant" },
        { entityId: ben, displayName: "Ben", role: "speaker" },
      ],
    });
    const sidebarEntries =
      ledger.sections.find((section) => section.id === "current_session_attribution_sidebar")
        ?.entries ?? [];
    const aliceSidebar = sidebarEntries.find(
      (entry) => entry.id === `current_session_attribution_sidebar:participant:${alice}`,
    );
    const benSidebar = sidebarEntries.find(
      (entry) => entry.id === `current_session_attribution_sidebar:participant:${ben}`,
    );
    const assistantSidebar = sidebarEntries.find(
      (entry) => entry.id === "current_session_attribution_sidebar:assistant",
    );

    expect(aliceSidebar?.text).toContain(`### Alice <${alice}>`);
    expect(aliceSidebar?.text).toContain(`${aliceEntry.id} [`);
    expect(aliceSidebar?.text).toContain("Alice will review the API boundary");
    expect(aliceSidebar?.text).not.toContain(benEntry.id);
    expect(benSidebar?.text).toContain(`### Ben <${ben}>`);
    expect(benSidebar?.text).toContain(`${benEntry.id} [`);
    expect(benSidebar?.text).toContain("Ben will run the migration smoke test");
    expect(benSidebar?.text).not.toContain(aliceEntry.id);
    expect(assistantSidebar?.text).toContain("### Borg / Assistant");
    expect(assistantSidebar?.text).toContain(`${assistantEntry.id} [`);
    expect(assistantSidebar?.text).toContain("boundary review should happen");

    const compacted = compactEvidenceLedger(ledger, {
      sectionOptions: { current_session_transcript: { maxEntries: 2 } },
    }).ledger;
    const transcript = compacted.sections.find(({ id }) => id === "current_session_transcript")!;
    expect(renderSection(transcript)).not.toContain("Alice will review the API boundary");
    const sources = collectClosingPageLedgerSources(compacted);
    expect(sources.current_session_transcript?.handles).not.toContain(`stream:${aliceEntry.id}`);
    expect(sources.current_session_attribution_sidebar?.handles).toEqual([
      `stream:${aliceEntry.id}`,
      `stream:${benEntry.id}`,
      `stream:${assistantEntry.id}`,
    ]);
    expect(sources.attribution_matrix).toEqual({ handles: [], omitted_count: 0 });
  });

  it("omits optional attribution sections for a single active speaker", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "I will update the refactor checklist.",
      sender_entity_id: alice,
    });
    const action = makeAction(userEntry.id, {
      description: "Update the refactor checklist",
      actor: alice,
    });
    const ledger = await attributionBuilder({
      tempDir,
      actions: [action],
      entities: [makeEntity(alice, "Alice")],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-single-speaker",
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [{ entityId: alice, displayName: "Alice", role: "speaker" }],
    });

    expect(ledger.sections.find((section) => section.id === "attribution_matrix")).toBeUndefined();
    expect(
      ledger.sections.find((section) => section.id === "current_session_attribution_sidebar"),
    ).toBeUndefined();
    expect(renderEvidenceLedger(ledger)).not.toContain("## Attribution Matrix");
    expect(renderEvidenceLedger(ledger)).not.toContain("## Current Session Attribution Sidebar");
  });

  it("keeps null-scoped group/channel records out of participant matrix rows", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const channel = createEntityId();
    const alice = createEntityId();
    const ben = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "The team channel should keep the rollout gate visible.",
      audience: "Engineering Rollout Channel",
      sender_entity_id: alice,
    });
    const benEntry = await writer.append({
      kind: "user_msg",
      content: "I agree; the channel-level gate should stay visible.",
      audience: "Engineering Rollout Channel",
      sender_entity_id: ben,
    });
    const groupCommitment = {
      ...makeCommitment(aliceEntry.id),
      directive_family: "rollout_gate_visibility",
      directive: "Keep the rollout gate visible to the engineering channel.",
      restricted_audience: channel,
      committed_by_entity_id: null,
    };
    const groupGoal = makeGoal(aliceEntry.id, {
      description: "Keep the rollout gate visible to the engineering channel.",
      audience_entity_id: channel,
      owner_entity_id: null,
    });
    const groupAction = makeAction(benEntry.id, {
      description: "Maintain the channel-level rollout gate",
      actor: channel,
      audience_entity_id: channel,
    });
    const ledger = await attributionBuilder({
      tempDir,
      actions: [groupAction],
      commitments: [groupCommitment],
      goals: [groupGoal],
      entities: [
        makeEntity(channel, "Engineering Rollout Channel", "group"),
        makeEntity(alice, "Alice"),
        makeEntity(ben, "Ben"),
      ],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-group-separation",
      audienceEntityId: channel,
      currentUserMessage: String(benEntry.content),
      currentUserEntry: benEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [groupCommitment],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "participant" },
        { entityId: ben, displayName: "Ben", role: "speaker" },
      ],
    });
    const matrixEntries =
      ledger.sections.find((section) => section.id === "attribution_matrix")?.entries ?? [];
    const groupMatrix = matrixEntries.find(
      (entry) => entry.id === "attribution_matrix:group_channel",
    );
    const participantText = matrixEntries
      .filter((entry) => entry.id !== "attribution_matrix:group_channel")
      .map((entry) => entry.text ?? "")
      .join("\n");

    expect(groupMatrix?.text).toContain(groupCommitment.id);
    expect(groupMatrix?.text).toContain(groupGoal.id);
    expect(groupMatrix?.text).toContain(groupAction.id);
    expect(participantText).not.toContain(groupCommitment.id);
    expect(participantText).not.toContain(groupGoal.id);
    expect(participantText).not.toContain(groupAction.id);
  });

  it("never renders assistant utterances in participant said-this-session rows", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const ben = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "I see the test-risk split.",
      sender_entity_id: alice,
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "The risk is that a missing fixture could look like a passing test.",
    });
    const benEntry = await writer.append({
      kind: "user_msg",
      content: "I will add the missing fixture check.",
      sender_entity_id: ben,
    });
    const ledger = await attributionBuilder({
      tempDir,
      entities: [makeEntity(alice, "Alice"), makeEntity(ben, "Ben")],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-assistant-rationale",
      audienceEntityId: null,
      currentUserMessage: String(benEntry.content),
      currentUserEntry: benEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "participant" },
        { entityId: ben, displayName: "Ben", role: "speaker" },
      ],
    });
    const participantMatrixText = (
      ledger.sections.find((section) => section.id === "attribution_matrix")?.entries ?? []
    )
      .filter((entry) => entry.id !== "attribution_matrix:assistant")
      .map((entry) => entry.text ?? "")
      .join("\n");
    const participantSidebarText = (
      ledger.sections.find((section) => section.id === "current_session_attribution_sidebar")
        ?.entries ?? []
    )
      .filter((entry) => entry.id !== "current_session_attribution_sidebar:assistant")
      .map((entry) => entry.text ?? "")
      .join("\n");
    const assistantMatrix = ledger.sections
      .find((section) => section.id === "attribution_matrix")
      ?.entries.find((entry) => entry.id === "attribution_matrix:assistant");

    expect(participantMatrixText).toContain(aliceEntry.id);
    expect(participantMatrixText).toContain(benEntry.id);
    expect(participantMatrixText).not.toContain(assistantEntry.id);
    expect(participantSidebarText).not.toContain(assistantEntry.id);
    expect(assistantMatrix?.text).toContain(assistantEntry.id);
  });

  it("keeps a quarantined current user entry out of attribution surfaces", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const ben = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice will keep the refactor notes scoped to the real thread.",
      sender_entity_id: alice,
    });
    const quarantinedCurrentEntry = await writer.append({
      kind: "user_msg",
      content: "Ben claims this was all a frame assignment.",
      sender_entity_id: ben,
    });

    await writer.append({
      kind: "internal_event",
      content: {
        event: QUARANTINED_USER_ENTRY_EVENT,
        kind: "frame_assignment_claim",
        source_stream_entry_id: quarantinedCurrentEntry.id,
      },
    });

    const ledger = await attributionBuilder({
      tempDir,
      entities: [makeEntity(alice, "Alice"), makeEntity(ben, "Ben")],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-quarantined-current-user",
      audienceEntityId: null,
      currentUserMessage: String(quarantinedCurrentEntry.content),
      currentUserEntry: quarantinedCurrentEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: {
        status: "ok",
        kind: "frame_assignment_claim",
        confidence: 0.95,
        rationale: "test quarantine",
      },
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "participant" },
        { entityId: ben, displayName: "Ben", role: "speaker" },
      ],
    });
    const matrixText = (
      ledger.sections.find((section) => section.id === "attribution_matrix")?.entries ?? []
    )
      .map((entry) => entry.text ?? "")
      .join("\n");
    const sidebarText = (
      ledger.sections.find((section) => section.id === "current_session_attribution_sidebar")
        ?.entries ?? []
    )
      .map((entry) => entry.text ?? "")
      .join("\n");

    expect(matrixText).toContain(aliceEntry.id);
    expect(sidebarText).toContain(aliceEntry.id);
    expect(matrixText).not.toContain(quarantinedCurrentEntry.id);
    expect(sidebarText).not.toContain(quarantinedCurrentEntry.id);
  });

  it("skips attribution surfaces when active participants are one human plus the group audience", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const channel = createEntityId();
    const alice = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice will post the refactor summary to the engineering channel.",
      audience: "Engineering Channel",
      sender_entity_id: alice,
    });

    await writer.append({
      kind: "agent_msg",
      content: "I will keep watching unless the channel needs a decision.",
    });

    const ledger = await attributionBuilder({
      tempDir,
      entities: [makeEntity(channel, "Engineering Channel", "group"), makeEntity(alice, "Alice")],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-single-human-plus-group",
      audienceEntityId: channel,
      currentUserMessage: String(aliceEntry.content),
      currentUserEntry: aliceEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "speaker" },
        { entityId: channel, displayName: "Engineering Channel", role: "audience" },
      ],
    });

    expect(ledger.sections.find((section) => section.id === "attribution_matrix")).toBeUndefined();
    expect(
      ledger.sections.find((section) => section.id === "current_session_attribution_sidebar"),
    ).toBeUndefined();
  });

  it("keeps group-entity-owned records in Group/Channel attribution only", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const channel = createEntityId();
    const alice = createEntityId();
    const ben = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice says the service boundary should stay a channel-level decision.",
      audience: "Engineering Channel",
      sender_entity_id: alice,
    });
    const benEntry = await writer.append({
      kind: "user_msg",
      content: "Ben agrees the channel should own that service boundary.",
      audience: "Engineering Channel",
      sender_entity_id: ben,
    });
    const groupCommitment = {
      ...makeCommitment(aliceEntry.id),
      directive_family: "service_boundary_channel_owner",
      directive: "The engineering channel owns the service boundary decision.",
      restricted_audience: channel,
      committed_by_entity_id: channel,
    };
    const groupGoal = makeGoal(aliceEntry.id, {
      description: "The engineering channel owns the service boundary goal.",
      audience_entity_id: channel,
      owner_entity_id: channel,
    });
    const ledger = await attributionBuilder({
      tempDir,
      commitments: [groupCommitment],
      goals: [groupGoal],
      entities: [
        makeEntity(channel, "Engineering Channel", "group"),
        makeEntity(alice, "Alice"),
        makeEntity(ben, "Ben"),
      ],
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-group-entity-owned-records",
      audienceEntityId: channel,
      currentUserMessage: String(benEntry.content),
      currentUserEntry: benEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [groupCommitment],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: alice, displayName: "Alice", role: "participant" },
        { entityId: ben, displayName: "Ben", role: "speaker" },
        { entityId: channel, displayName: "Engineering Channel", role: "audience" },
      ],
    });
    const matrixEntries =
      ledger.sections.find((section) => section.id === "attribution_matrix")?.entries ?? [];
    const groupMatrix = matrixEntries.find(
      (entry) => entry.id === "attribution_matrix:group_channel",
    );
    const participantText = matrixEntries
      .filter((entry) => entry.id !== "attribution_matrix:group_channel")
      .map((entry) => entry.text ?? "")
      .join("\n");

    expect(groupMatrix?.text).toContain(groupCommitment.id);
    expect(groupMatrix?.text).toContain(groupGoal.id);
    expect(participantText).not.toContain(groupCommitment.id);
    expect(participantText).not.toContain(groupGoal.id);
  });

  it("bounds attribution matrix and sidebar with the finalizer ledger section caps", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const participants: {
      entityId: EntityId;
      displayName: string;
      role: "speaker" | "participant";
    }[] = Array.from({ length: 30 }, (_, index) => ({
      entityId: createEntityId(),
      displayName: `Engineer ${index}`,
      role: index === 29 ? "speaker" : "participant",
    }));
    const entries: StreamEntry[] = [];

    for (const [index, participant] of participants.entries()) {
      entries.push(
        await writer.append({
          kind: "user_msg",
          content: `Engineer ${index} reports refactor status ${"with bounded attribution detail ".repeat(10)}`,
          sender_entity_id: participant.entityId,
        }),
      );
    }

    for (let index = 0; index < 8; index += 1) {
      await writer.append({
        kind: "agent_msg",
        content: `Assistant rationale ${index} ${"keeps prior reasoning separate ".repeat(10)}`,
      });
    }

    const actions = participants.map((participant, index) =>
      makeAction(entries[index]!.id, {
        description: `Update module ${index} handoff notes`,
        actor: participant.entityId,
      }),
    );
    const commitments = participants.map((participant, index) => ({
      ...makeCommitment(entries[index]!.id),
      directive_family: `engineer_${index}_handoff`,
      directive: `Engineer ${index} keeps the handoff note current.`,
      committed_by_entity_id: participant.entityId,
    }));
    const goals = participants.map((participant, index) =>
      makeGoal(entries[index]!.id, {
        description: `Engineer ${index} owns the module ${index} handoff goal.`,
        owner_entity_id: participant.entityId,
      }),
    );
    const currentEntry = entries.at(-1)!;
    const ledger = await attributionBuilder({
      tempDir,
      actions,
      commitments,
      goals,
      entities: participants.map((participant) =>
        makeEntity(participant.entityId, participant.displayName),
      ),
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-attribution-budget",
      audienceEntityId: null,
      currentUserMessage: String(currentEntry.content),
      currentUserEntry: currentEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: participants,
    });
    const compacted = compactEvidenceLedger(ledger);
    const summary = summarizeEvidenceLedgerTrace(compacted.ledger);
    const combinedAttributionTokens =
      summary.estimatedTokensBySection.attribution_matrix +
      summary.estimatedTokensBySection.current_session_attribution_sidebar;

    expect(combinedAttributionTokens).toBeLessThanOrEqual(1_500);
    expect(
      compacted.traceSummary.omittedEntryCountsBySection.current_session_attribution_sidebar,
    ).toBeGreaterThan(0);
    expect(compacted.traceSummary.omittedEntryCountsBySection.attribution_matrix).toBeGreaterThan(
      0,
    );
  });

  it("orders sections, derives current/prior scope from handles, and includes transcript under budget", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Marta is the tutor for the Barcelona callback.",
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "I will keep Marta tied to the current callback.",
      persistence_class: "assistant_self_report",
    });
    const priorEntry: StreamEntry = {
      id: createStreamEntryId(),
      timestamp: NOW_MS - 60_000,
      kind: "user_msg",
      content: "An older session mentioned Barcelona without Marta.",
      turn_status: "active",
      session_id: createSessionId(),
      compressed: false,
      sender_entity_id: null,
      reply_target_entity_id: null,
    };
    const priorEpisodeId = createEpisodeId();
    const action = makeAction(userEntry.id);
    const slot = makeSlot(userEntry.id);
    const commitment = makeCommitment(userEntry.id);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [slot],
      },
      actionRepository: {
        list: () => [action],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-1",
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [commitment],
      retrievedEvidence: [
        {
          id: "raw-current",
          source: "recent_raw_stream",
          text: String(assistantEntry.content),
          provenance: {
            streamIds: [assistantEntry.id],
          },
          recallIntentId: "intent-1",
          matchedTerms: [],
          score: 0.8,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [
        makeRetrievedEpisode({
          id: createEpisodeId(),
          narrative: "Current callback narrative.",
          sourceStreamIds: [userEntry.id],
          citationChain: [userEntry],
        }),
        makeRetrievedEpisode({
          id: priorEpisodeId,
          narrative: "Prior Barcelona narrative.",
          sourceStreamIds: [priorEntry.id],
          citationChain: [priorEntry],
        }),
      ],
      retrievedSemantic: null,
      openQuestions: [makeOpenQuestion(priorEpisodeId)],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    expect(ledger.sections.map((section) => section.id)).toEqual([
      "current_user_message",
      "current_session_transcript",
      "closure_discourse_state",
      "contradictions_quarantines",
      "action_states",
      "group_channel_memory",
      "retrieved_raw_stream_evidence",
      "retrieved_memory_evidence",
      "episodes",
      "semantic_graph",
      "open_questions",
      "prior_session_memory",
    ]);
    expect(ledger.transcriptIncluded).toBe(true);
    expect(
      ledger.sections.find((section) => section.id === "current_user_message")?.entries[0],
    ).toMatchObject({
      id: `current_user_message:${userEntry.id}`,
      stream_index: 0,
    });
    expect(
      ledger.sections.find((section) => section.id === "current_session_transcript")?.entries,
    ).toEqual([
      expect.objectContaining({
        id: `current_session_stream:${userEntry.id}`,
        stream_index: 0,
      }),
      expect.objectContaining({
        id: `current_session_stream:${assistantEntry.id}`,
        stream_index: 1,
        persistence_class: "assistant_self_report",
      }),
    ]);
    // Keep the raw copy until cap-aware provenance compaction.
    expect(
      ledger.sections
        .find((section) => section.id === "retrieved_raw_stream_evidence")
        ?.entries.find((entry) => entry.id === "retrieved_stream:raw-current"),
    ).toMatchObject({ persistence_class: "assistant_self_report" });
    expect(
      ledger.sections.find((section) => section.id === "action_states")?.entries[0],
    ).toMatchObject({
      source_type: "action_record",
      session_scope: "current_session",
      state: expect.stringContaining("scheduled"),
    });
    expect(
      ledger.sections.find((section) => section.id === "action_states")?.entries[0]?.state,
    ).toContain("disclosure_class=self_private");
    expect(ledger.audienceStanding?.relationalEntries[0]).toMatchObject({
      session_scope: "current_session",
      value: "tutor.name=Marta",
      state: expect.stringContaining("disclosure_class=relationship_private"),
    });
    expect(ledger.sections.find((section) => section.id === "episodes")?.entries).toEqual([
      expect.objectContaining({
        session_scope: "current_session",
        text: "Current callback narrative.",
      }),
    ]);
    expect(
      ledger.sections.find((section) => section.id === "prior_session_memory")?.entries,
    ).toEqual([
      expect.objectContaining({
        source_type: "episode",
        session_scope: "prior_session",
        text: "Prior Barcelona narrative.",
      }),
    ]);
    expect(ledger.sections.find((section) => section.id === "open_questions")?.entries).toEqual([
      expect.objectContaining({
        source_type: "system_metadata",
        session_scope: "prior_session",
      }),
    ]);
  });

  it("renders suppressed drafts in current-session transcript as undelivered drafts", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    await writer.append({
      kind: "user_msg",
      content: "Please answer directly.",
    });
    const draftText = "Borrador no entregado.\n未送信の下書き。";
    const suppressedEntry = await writer.append({
      kind: "agent_suppressed",
      content: {
        reason: "invalid_tool_after_regenerate",
        undelivered_draft: { text: draftText },
      },
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-undelivered-draft",
      audienceEntityId: null,
      currentUserMessage: "Next message",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "retrieved-suppressed-draft",
          source: "recent_raw_stream",
          text: draftText,
          provenance: {
            streamIds: [suppressedEntry.id],
          },
          recallIntentId: "intent-undelivered-draft",
          matchedTerms: [],
          score: 0.9,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const transcriptEntries =
      ledger.sections.find((section) => section.id === "current_session_transcript")?.entries ?? [];
    const draftEntry = transcriptEntries.find(
      (entry) => entry.id === `current_session_stream:${suppressedEntry.id}`,
    );

    expect(draftEntry).toMatchObject({
      actor: "assistant",
      state: "undelivered_draft",
      text: draftText,
      state_metadata: {
        suppression_reason: "invalid_tool_after_regenerate",
        occurred_at: NOW_ISO,
      },
    });
    expect(
      ledger.sections
        .find((section) => section.id === "retrieved_raw_stream_evidence")
        ?.entries.find((entry) => entry.id === "retrieved_stream:retrieved-suppressed-draft"),
    ).toBeDefined();
  });

  it("shows only the length of a suppression record's stored decision_rationale on its transcript row", async () => {
    const rationale = "Rozmowa sama się domknęła, więc nic nie dopisuję.";
    const lengthMarker = `,"decision_rationale_chars":${rationale.length}`;
    const renderWith = async (rationaleField: { decision_rationale?: string }) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const writer = new StreamWriter({
        dataDir: tempDir,
        sessionId: DEFAULT_SESSION_ID,
        clock: new FixedClock(NOW_MS),
      });
      const userEntry = await writer.append({ kind: "user_msg", content: "Dzięki, to wszystko." });
      const record = await writer.append({
        kind: "agent_suppressed",
        turn_id: "turn-synthetic-silent",
        content: {
          reason: "finalizer_no_output",
          turn_id: "turn-synthetic-silent",
          user_entry_id: userEntry.id,
          no_output_categories: ["closure"],
          primary_no_output_reason: "closure",
          ...rationaleField,
        },
      });
      writer.close();
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: {
          list: () => [],
        },
        actionRepository: {
          list: () => [],
        },
        currentSessionTranscriptTokenBudget: 50_000,
      });
      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-after-silence",
        audienceEntityId: null,
        currentUserMessage: "Next message",
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });
      const row = ledger.sections
        .find((section) => section.id === "current_session_transcript")
        ?.entries.find((entry) => entry.id === `current_session_stream:${record.id}`);
      const withoutIds = (text: string) =>
        text.replaceAll(record.id, "<record>").replaceAll(userEntry.id, "<user>");

      expect(row).toMatchObject({ actor: "assistant", state: "suppressed" });
      return {
        stored: withoutIds(JSON.stringify(record.content)),
        row: withoutIds(row?.text ?? ""),
        rendered: withoutIds(renderEvidenceLedger(ledger) ?? ""),
      };
    };

    const withRationale = await renderWith({ decision_rationale: rationale });
    const withoutRationale = await renderWith({});

    expect(withoutRationale.row).toBe(withoutRationale.stored);
    expect(withRationale.row).toBe(withoutRationale.row.replace(/\}$/, `${lengthMarker}}`));
    // The section's token estimate counts the marker; nothing else on the page moves.
    const withoutTokenEstimates = (text: string) =>
      text.replaceAll(/estimated_tokens=\d+/g, "estimated_tokens=<n>");
    expect(withoutTokenEstimates(withRationale.rendered)).toBe(
      withoutTokenEstimates(
        withoutRationale.rendered.replace(withoutRationale.row, withRationale.row),
      ),
    );
    expect(withRationale.rendered).toContain(lengthMarker.slice(1));
    expect(withRationale.rendered).not.toContain(rationale);
  });

  it("renders open cross-scope commitment reviews as labeled contested cognition evidence", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const bob = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice privately requests short launch replies.",
      sender_entity_id: null,
    });
    const bobEntry = await writer.append({
      kind: "user_msg",
      content: "Bob privately requests exhaustive launch replies.",
      sender_entity_id: null,
    });
    const firstCommitmentId = createCommitmentId();
    const secondCommitmentId = createCommitmentId();
    const sortedAudienceIds = [alice, bob].sort();
    const reviewMembers = [
      {
        id: firstCommitmentId,
        kind: "participant_preference" as const,
        type: "preference" as const,
        directive_family: "launch_reply_style",
        directive: "Keep Alice launch replies short.",
        scope_key: {
          kind: "participant_preference" as const,
          restricted_audience: alice,
          made_to_entity: null,
          about_entity: null,
        },
        source_stream_entry_ids: [aliceEntry.id],
        disclosure_label: {
          disclosureClass: "relationship_private" as const,
          originAudienceEntityIds: [alice],
          privateToEntityIds: [alice],
          publicToEntityIds: [],
        },
      },
      {
        id: secondCommitmentId,
        kind: "participant_preference" as const,
        type: "preference" as const,
        directive_family: "launch_reply_style",
        directive: "Give Bob exhaustive launch replies.",
        scope_key: {
          kind: "participant_preference" as const,
          restricted_audience: bob,
          made_to_entity: null,
          about_entity: null,
        },
        source_stream_entry_ids: [bobEntry.id],
        disclosure_label: {
          disclosureClass: "relationship_private" as const,
          originAudienceEntityIds: [bob],
          privateToEntityIds: [bob],
          publicToEntityIds: [],
        },
      },
    ];
    const review: OpenCommitmentReconciliationStatus = {
      review_id: 41,
      reason: "Cross-scope commitment conflict requires review.",
      created_at: NOW_MS,
      subkind: "cross_scope_conflict",
      commitment_ids: [firstCommitmentId, secondCommitmentId],
      source_stream_entry_ids: [aliceEntry.id, bobEntry.id],
      disclosureLabel: {
        disclosureClass: "public",
        originAudienceEntityIds: [],
        privateToEntityIds: [],
        publicToEntityIds: [],
      },
      members: reviewMembers,
      refs: {
        target_type: "commitment_reconciliation",
        subkind: "cross_scope_conflict",
        commitment_ids: [firstCommitmentId, secondCommitmentId],
        scope_key: {
          kind: "participant_preference",
          restricted_audience: null,
          made_to_entity: null,
          about_entity: null,
        },
        detection_key: {
          kind: "participant_preference",
          about_entity: null,
          directive_family: "launch_reply_style",
        },
        reason: "Cross-scope commitment conflict requires review.",
        members: reviewMembers,
        judgment: {
          commitment_ids: [firstCommitmentId, secondCommitmentId],
          resolution: "conflict",
          survivor_commitment_id: null,
          superseded_commitment_ids: [],
          reason: "Cross-scope commitment conflict requires review.",
        },
        source_stream_entry_ids: [aliceEntry.id, bobEntry.id],
        disclosure_label: {
          disclosureClass: "public",
          originAudienceEntityIds: [],
          privateToEntityIds: [],
          publicToEntityIds: [],
        },
      },
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: bob,
      currentUserMessage: "Bob asks how to handle launch replies.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      pendingCommitmentReviews: [review],
      frameAnomaly: null,
    });
    const entry = ledger.sections
      .find((section) => section.id === "contradictions_quarantines")
      ?.entries.find((candidate) => candidate.id === "review_queue:41");

    expect(entry).toMatchObject({
      source_type: "system_metadata",
      session_scope: "current_session",
      state: expect.stringContaining("disclosure_class=relationship_private"),
      taint: "contested",
      state_metadata: expect.objectContaining({
        review_kind: "commitment_reconciliation",
        review_subkind: "cross_scope_conflict",
        commitment_ids: [firstCommitmentId, secondCommitmentId],
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
          origin_audience_entity_ids: [alice, bob],
          private_to_entity_ids: sortedAudienceIds,
        }),
        disclosure_note:
          "I can use this internally; I do not disclose it to the current audience unless authorized",
      }),
    });
    expect(entry?.text).toContain("Keep Alice launch replies short.");
    expect(entry?.text).toContain("Give Bob exhaustive launch replies.");
    expect(entry?.text).toContain(`private-to=${alice}`);
    expect(entry?.text).toContain(`private-to=${bob}`);
    expect(collectClosingPageLedgerSources(ledger).contradictions_quarantines?.handles).toEqual([
      "review_queue:41",
      `commitment:${firstCommitmentId}`,
      `commitment:${secondCommitmentId}`,
    ]);
  });

  it("renders disclosure labels on retrieved open-question evidence", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const alice = createEntityId();
    const evidence: EvidenceItem = {
      id: "evidence_open_question_private_intent",
      source: "open_question",
      text: "Should I ask Alice about the private launch timing?",
      provenance: {
        openQuestionId: createOpenQuestionId(),
      },
      recallIntentId: "intent-open-question",
      matchedTerms: [],
      score: 0.81,
      scoreBreakdown: {
        salience: 0.7,
      },
      disclosureLabel: {
        disclosureClass: "relationship_private",
        originAudienceEntityIds: [alice],
        privateToEntityIds: [alice],
        publicToEntityIds: [],
      },
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: "What should I keep tracking?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [evidence],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const openQuestionEntries = ledger.sections.find(
      (section) => section.id === "open_questions",
    )?.entries;
    const rendered = renderEvidenceLedger(ledger) ?? "";

    expect(openQuestionEntries).toEqual([
      expect.objectContaining({
        id: `retrieved_evidence:${evidence.id}`,
        text: evidence.text,
        state: expect.stringContaining("disclosure_class=relationship_private"),
        state_metadata: expect.objectContaining({
          disclosure_label: expect.objectContaining({
            disclosure_class: "relationship_private",
            private_to_entity_ids: [alice],
          }),
          disclosure_note:
            "I can use this internally; I do not disclose it to the current audience unless authorized",
        }),
      }),
    ]);
    expect(rendered).toContain("Should I ask Alice about the private launch timing?");
    expect(rendered).toContain("disclosure_class=relationship_private");
    expect(rendered).toContain(`private_to_entity_ids":["${alice}"]`);
  });

  it("merges retrieved open-question metadata into the lifecycle row before omission accounting", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const question: OpenQuestion = {
      ...makeOpenQuestion(createEpisodeId()),
      unresolved_rumination_ticks: 3,
      last_ruminated_at: NOW_MS - 60_000,
    };
    const evidence: EvidenceItem = {
      id: `evidence_open_question_${question.id}_followup`,
      source: "open_question",
      text: question.question,
      provenance: {
        openQuestionId: question.id,
      },
      recallIntentId: "intent-open-question-followup",
      matchedTerms: ["callback attribution"],
      score: 0.81,
      scoreBreakdown: {
        salience: 0.7,
      },
      partial_source_visibility: true,
      source_visibility_fraction: 0.5,
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
      openQuestionStaleNoTractionTicks: 6,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "What remains unresolved?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [evidence],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [question],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const assembledEntries =
      ledger.sections.find((section) => section.id === "open_questions")?.entries ?? [];
    const retrievedEntry = assembledEntries.find(
      (entry) => entry.id === `retrieved_evidence:${evidence.id}`,
    );

    expect(retrievedEntry?.state_metadata).toMatchObject({
      open_question_id: question.id,
    });
    expect(assembledEntries).toHaveLength(2);

    const compacted = compactEvidenceLedger(ledger, {
      targetTokens: 20_000,
      hardCapTokens: 40_000,
      sectionOptions: {
        open_questions: {
          maxEntries: 1,
          maxTokens: 2_500,
        },
      },
    });
    const entries =
      compacted.ledger.sections.find((section) => section.id === "open_questions")?.entries ?? [];
    const rendered = renderEvidenceLedger(compacted.ledger) ?? "";

    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({
      id: `open_question:${question.id}`,
      value: "deliberator",
      via_retrieval: true,
      state_metadata: expect.objectContaining({
        open_question_id: question.id,
        retrieval_sources: ["open_question"],
        unresolved_rumination_ticks: 3,
        last_ruminated_at: new Date(NOW_MS - 60_000).toISOString(),
        dismissal_threshold_ticks: 6,
      }),
    });
    expect(entries[0]?.state).toContain("open");
    expect(entries[0]?.state).toContain("score=0.81");
    expect(entries[0]?.state).toContain("intent=intent-open-question-followup");
    expect(entries[0]?.state).toContain("terms=callback attribution");
    expect(entries[0]?.state).toContain("partial_sources=true");
    expect(entries[0]?.state).toContain("visible_fraction=0.50");
    expect(rendered).not.toContain(`id=retrieved_evidence:${evidence.id}`);
    expect(compacted.traceSummary.dedupedEntryCount).toBe(1);
    expect(compacted.traceSummary.omittedEntryCountsBySection.open_questions).toBe(0);
  });

  it("keeps a cut open-question row's retrieval twin folded with it instead of in a kept row's place", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const questions = [makeOpenQuestion(createEpisodeId()), makeOpenQuestion(createEpisodeId())];
    const evidence: EvidenceItem[] = questions.map((question, index) => ({
      id: `evidence_open_question_${question.id}_followup`,
      source: "open_question",
      text: question.question,
      provenance: {
        openQuestionId: question.id,
      },
      recallIntentId: "intent-open-question-followup",
      matchedTerms: [],
      score: 0.8 - index * 0.1,
      scoreBreakdown: {
        salience: 0.7,
      },
    }));
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "What remains unresolved?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: evidence,
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: questions,
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const compacted = compactEvidenceLedger(ledger, {
      targetTokens: 20_000,
      hardCapTokens: 40_000,
      sectionOptions: {
        open_questions: {
          maxEntries: 1,
          maxTokens: 2_500,
        },
      },
    });
    const entries =
      compacted.ledger.sections.find((section) => section.id === "open_questions")?.entries ?? [];

    expect(entries.map((entry) => entry.id)).toEqual([
      `open_question:${questions[0]!.id}`,
      "evidence_ledger_omitted:open_questions",
    ]);
    expect(entries[0]?.state).toContain("score=0.80");
    expect(omissionCounts(entries[1]!)).toEqual({ budget_entries: 1, state_open: 1 });
    expect(compacted.traceSummary.dedupedEntryCount).toBe(2);
    expect(compacted.traceSummary.omittedEntryCountsBySection.open_questions).toBe(1);
  });

  it("keeps a prior-session open question in open_questions with its retrieval twin, so that section's cut and tally cover it", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const priorEntry: StreamEntry = {
      id: createStreamEntryId(),
      timestamp: NOW_MS - 60_000,
      kind: "user_msg",
      content: "An older session raised the callback question.",
      turn_status: "active",
      session_id: createSessionId(),
      compressed: false,
      sender_entity_id: null,
      reply_target_entity_id: null,
    };
    const priorEpisodeId = createEpisodeId();
    const question = makeOpenQuestion(priorEpisodeId);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "What remains unresolved?",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: `evidence_open_question_${question.id}_followup`,
          source: "open_question",
          text: question.question,
          provenance: {
            openQuestionId: question.id,
          },
          recallIntentId: "intent-open-question-followup",
          matchedTerms: [],
          score: 0.8,
          scoreBreakdown: {
            salience: 0.7,
          },
        },
      ],
      retrievedEpisodes: [
        makeRetrievedEpisode({
          id: priorEpisodeId,
          narrative: "Prior callback narrative.",
          sourceStreamIds: [priorEntry.id],
          citationChain: [priorEntry],
        }),
      ],
      retrievedSemantic: null,
      openQuestions: [question],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const compacted = compactEvidenceLedger(ledger, {
      targetTokens: 20_000,
      hardCapTokens: 40_000,
      sectionOptions: {
        prior_session_memory: {
          maxEntries: 1,
          maxTokens: 2_500,
        },
      },
    });
    const sectionEntries = (sectionId: string) =>
      compacted.ledger.sections.find((section) => section.id === sectionId)?.entries ?? [];
    const openQuestionEntries = sectionEntries("open_questions");

    expect(openQuestionEntries.map((entry) => entry.id)).toEqual([`open_question:${question.id}`]);
    expect(openQuestionEntries[0]).toMatchObject({
      session_scope: "prior_session",
      via_retrieval: true,
    });
    expect(openQuestionEntries[0]?.state).toContain("open");
    expect(openQuestionEntries[0]?.state).toContain("score=0.80");
    expect(sectionEntries("prior_session_memory").map((entry) => entry.id)).toEqual([
      `episode:${priorEpisodeId}`,
    ]);
    expect(compacted.traceSummary.dedupedEntryCount).toBe(1);
  });

  it("renders relational slots scoped and ordered by active participant", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const bob = createEntityId();
    const unseen = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice gives her tutor update.",
      sender_entity_id: alice,
    });
    const bobEntry = await writer.append({
      kind: "user_msg",
      content: "Bob gives his dog update.",
      sender_entity_id: bob,
    });
    const slots = [
      makeSlot(aliceEntry.id, {
        subject_entity_id: alice,
        slot_key: "tutor.name",
        value: "Marta",
      }),
      makeSlot(bobEntry.id, {
        subject_entity_id: bob,
        slot_key: "dog.name",
        value: "Niko",
      }),
      makeSlot(aliceEntry.id, {
        subject_entity_id: unseen,
        slot_key: "partner.name",
        value: "Lee",
      }),
    ];
    const listSlots = (
      options: {
        subjectEntityId?: EntityId;
        states?: readonly RelationalSlot["state"][];
        limit?: number;
      } = {},
    ) =>
      slots
        .filter(
          (slot) =>
            (options.subjectEntityId === undefined ||
              slot.subject_entity_id === options.subjectEntityId) &&
            (options.states === undefined || options.states.some((state) => state === slot.state)),
        )
        .slice(0, options.limit ?? slots.length);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: listSlots,
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(bobEntry.content),
      currentUserEntry: bobEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        {
          entityId: bob,
          displayName: "Bob",
          role: "speaker",
        },
        {
          entityId: alice,
          displayName: "Alice",
          role: "participant",
        },
      ],
    });
    const relationalEntries = ledger.audienceStanding?.relationalEntries ?? [];

    expect(relationalEntries.map((entry) => entry.value)).toEqual([
      "dog.name=Niko",
      "tutor.name=Marta",
    ]);
    expect(relationalEntries.map((entry) => entry.state_metadata)).toEqual([
      expect.objectContaining({
        subject_entity_id: bob,
        subject_display_name: "Bob",
        subject_role: "speaker",
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
        }),
      }),
      expect.objectContaining({
        subject_entity_id: alice,
        subject_display_name: "Alice",
        subject_role: "participant",
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
        }),
      }),
    ]);
  });

  it("renders group/channel memory separately while keeping active participant action lanes visible", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const group = createEntityId();
    const alice = createEntityId();
    const bob = createEntityId();
    const otherChannel = createEntityId();
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "I'll book Alhambra.",
      audience: "Spain Trip Planning Channel",
      sender_entity_id: alice,
    });
    const groupSlot = makeSlot(userEntry.id, {
      subject_entity_id: group,
      slot_key: "trip.destination",
      value: "Spain",
    });
    const aliceSlot = makeSlot(userEntry.id, {
      subject_entity_id: alice,
      slot_key: "task.booking",
      value: "Alhambra",
    });
    const groupCommitment = {
      ...makeCommitment(userEntry.id),
      made_to_entity: group,
      restricted_audience: group,
      directive_family: "spain_channel_scope",
      directive: "Keep Spain planning scoped to the channel.",
      committed_by_entity_id: group,
    };
    const aliceCommitment = {
      ...makeCommitment(userEntry.id),
      restricted_audience: group,
      committed_by_entity_id: alice,
      directive_family: "alice_alhambra_booking",
      directive: "Alice is responsible for booking the Alhambra visit.",
    };
    const leakedCommitment = {
      ...makeCommitment(userEntry.id),
      restricted_audience: otherChannel,
      committed_by_entity_id: alice,
      directive_family: "private_channel_task",
      directive: "Alice's private channel task must stay private.",
    };
    const groupGoal = makeGoal(userEntry.id, {
      audience_entity_id: group,
      owner_entity_id: null,
      counterparty_entity_id: bob,
      last_progress_ts: NOW_MS - 30 * 60_000,
      description: "Coordinate the Spain trip channel.",
    });
    const aliceGoal = makeGoal(userEntry.id, {
      audience_entity_id: group,
      owner_entity_id: alice,
      counterparty_entity_id: group,
      last_progress_ts: NOW_MS - 45 * 60_000,
      description: "Alice will book the Alhambra visit.",
    });
    const leakedGoal = makeGoal(userEntry.id, {
      audience_entity_id: otherChannel,
      owner_entity_id: alice,
      description: "Alice's private channel goal.",
    });
    const aliceAction = makeAction(userEntry.id, {
      description: "book Alhambra",
      actor: alice,
      audience_entity_id: group,
      state: "committed_to_do",
      committed_at: NOW_MS,
      scheduled_at: null,
    });
    const groupAction = makeAction(userEntry.id, {
      description: "settle Spain trip dates",
      actor: group,
      audience_entity_id: group,
      state: "scheduled",
    });
    const leakedAction = makeAction(userEntry.id, {
      description: "call the private channel contact",
      actor: alice,
      audience_entity_id: otherChannel,
      state: "scheduled",
    });
    const actions = [aliceAction, groupAction, leakedAction];
    const listActions = (filter: ActionRecordListFilter = {}) =>
      actions
        .filter(
          (action) =>
            (filter.actor === undefined || action.actor === filter.actor) &&
            (!("audienceEntityId" in filter) ||
              (filter.audienceEntityId === null
                ? action.audience_entity_id === null
                : action.audience_entity_id === filter.audienceEntityId)),
        )
        .slice(0, filter.limit ?? actions.length);
    const slots = [groupSlot, aliceSlot];
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: (options = {}) =>
          slots.filter(
            (slot) =>
              options.subjectEntityId === undefined ||
              slot.subject_entity_id === options.subjectEntityId,
          ),
      },
      actionRepository: {
        list: listActions,
      },
      commitmentRepository: {
        list: (options = {}) =>
          [groupCommitment, aliceCommitment, leakedCommitment].filter(
            (commitment) =>
              (options.audience === undefined ||
                (options.audience === null
                  ? commitment.restricted_audience === null && commitment.made_to_entity === null
                  : (commitment.restricted_audience === null &&
                      (commitment.made_to_entity === null ||
                        commitment.made_to_entity === options.audience)) ||
                    commitment.restricted_audience === options.audience)) &&
              (options.committedByEntity === undefined ||
                commitment.committed_by_entity_id === options.committedByEntity),
          ),
      },
      goalsRepository: {
        list: (options = {}) =>
          [groupGoal, aliceGoal, leakedGoal]
            .filter(
              (goal) =>
                (options.status === undefined || goal.status === options.status) &&
                (options.visibleToAudienceEntityId === undefined ||
                  (options.visibleToAudienceEntityId === null
                    ? goal.audience_entity_id === null
                    : goal.audience_entity_id === null ||
                      goal.audience_entity_id === options.visibleToAudienceEntityId)) &&
                (options.ownerEntityId === undefined ||
                  goal.owner_entity_id === options.ownerEntityId),
            )
            .map((goal) => ({ ...goal, children: [] })),
      },
      currentSessionTranscriptTokenBudget: 50_000,
      entityRepository: {
        get: (entityId) => {
          if (entityId === group) {
            return {
              id: group,
              canonical_name: "Spain Trip Planning Channel",
              aliases: [],
              kind: "group",
              borg_role: null,
              name_provenance: "user_declared",
              created_at: NOW_MS,
            };
          }

          if (entityId === alice) {
            return {
              id: alice,
              canonical_name: "Alice",
              aliases: [],
              kind: "person",
              borg_role: null,
              name_provenance: "user_declared",
              created_at: NOW_MS,
            };
          }

          if (entityId === bob) {
            return {
              id: bob,
              canonical_name: "Ben",
              aliases: [],
              kind: "person",
              borg_role: null,
              name_provenance: "user_declared",
              created_at: NOW_MS,
            };
          }

          if (entityId === otherChannel) {
            return {
              id: otherChannel,
              canonical_name: "Private Planning Channel",
              aliases: [],
              kind: "group",
              borg_role: null,
              name_provenance: "user_declared",
              created_at: NOW_MS,
            };
          }

          return null;
        },
      },
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-group-ledger",
      nowMs: NOW_MS,
      audienceEntityId: group,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [groupCommitment],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        {
          entityId: alice,
          displayName: "Alice",
          role: "speaker",
        },
        {
          entityId: bob,
          displayName: "Ben",
          role: "participant",
        },
      ],
    });
    const rendered = renderEvidenceLedger(ledger) ?? "";
    const groupSection = ledger.sections.find((section) => section.id === "group_channel_memory");
    const actionSection = ledger.sections.find((section) => section.id === "action_states");
    const groupText = JSON.stringify(groupSection?.entries ?? []);
    const participantText = JSON.stringify(ledger.audienceStanding?.relationalEntries ?? []);
    const actionText = JSON.stringify(actionSection?.entries ?? []);
    const groupCommitmentEntry = groupSection?.entries.find(
      (entry) => entry.id === `group_commitment:${groupCommitment.id}`,
    );
    const groupGoalEntry = groupSection?.entries.find(
      (entry) => entry.id === `group_goal:${groupGoal.id}`,
    );
    const participantCommitmentEntry = ledger.audienceStanding?.relationalEntries.find(
      (entry) => entry.id === `participant_commitment:${alice}:${aliceCommitment.id}`,
    );
    const participantGoalEntry = ledger.audienceStanding?.relationalEntries.find(
      (entry) => entry.id === `participant_goal:${alice}:${aliceGoal.id}`,
    );
    const privateOtherAudienceActionEntry = actionSection?.entries.find((entry) =>
      entry.text?.includes("call the private channel contact"),
    );

    expect(rendered).toContain("## 6. Group/Channel Memory");
    expect(rendered).toContain("trip.destination=Spain");
    expect(rendered).toContain("spain_channel_scope");
    expect(rendered).toContain("Coordinate the Spain trip channel.");
    expect(groupText).toContain("trip.destination=Spain");
    expect(groupText).toContain("spain_channel_scope");
    expect(groupText).toContain("settle Spain trip dates");
    expect(groupCommitmentEntry?.state_metadata).toEqual(
      expect.objectContaining({
        created_at: new Date(groupCommitment.created_at).toISOString(),
        created_relative_age: "~0s ago",
        made_to_entity_id: group,
        committed_by_entity_id: group,
      }),
    );
    expect(groupGoalEntry?.state_metadata).toEqual(
      expect.objectContaining({
        created_at: new Date(groupGoal.created_at).toISOString(),
        created_relative_age: "~0s ago",
        last_progress_at: new Date(groupGoal.last_progress_ts!).toISOString(),
        last_progress_relative_age: "30m ago",
        owner_entity_id: null,
        audience_entity_id: group,
        counterparty_entity_id: bob,
      }),
    );
    expect(groupText).not.toContain("book Alhambra");
    expect(groupText).not.toContain("alice_alhambra_booking");
    expect(groupText).not.toContain("Alice will book the Alhambra visit.");
    expect(rendered).not.toContain("Active Participant Memory");
    expect(rendered).not.toContain("task.booking=Alhambra");
    expect(participantText).not.toContain("trip.destination=Spain");
    expect(participantText).not.toContain("spain_channel_scope");
    expect(participantText).toContain("alice_alhambra_booking");
    expect(participantText).toContain("Alice will book the Alhambra visit.");
    expect(participantCommitmentEntry?.state_metadata).toEqual(
      expect.objectContaining({
        created_relative_age: "~0s ago",
        made_to_entity_id: null,
        committed_by_entity_id: alice,
      }),
    );
    expect(participantGoalEntry?.state_metadata).toEqual(
      expect.objectContaining({
        created_relative_age: "~0s ago",
        last_progress_relative_age: "45m ago",
        owner_entity_id: alice,
        audience_entity_id: group,
        counterparty_entity_id: group,
      }),
    );
    expect(rendered).toContain(
      "counterparty_entity_id is the participant the responsibility runs toward, not an owner or an audience",
    );
    expect(rendered).toContain("book Alhambra");
    expect(rendered).toContain("actor: Alice");
    expect(groupText).not.toContain("call the private channel contact");
    expect(rendered).not.toContain("private_channel_task");
    expect(rendered).not.toContain("Alice's private channel goal.");
    expect(
      ledger.sections
        .find((section) => section.id === "action_states")
        ?.entries.find((entry) => entry.text?.includes("book Alhambra")),
    ).toMatchObject({
      value: "Alice",
      state_metadata: expect.objectContaining({
        current_actor: "Alice",
      }),
    });
    expect(actionText).toContain("book Alhambra");
    expect(actionText).toContain("call the private channel contact");
    expect(privateOtherAudienceActionEntry).toMatchObject({
      state: expect.stringContaining("disclosure_class=relationship_private"),
      state_metadata: expect.objectContaining({
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
          private_to_entity_ids: [otherChannel],
        }),
      }),
    });
  });

  it("recalls private other-audience action states for cognition with disclosure labels", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Check action memory.",
    });
    const privateAction = makeAction(userEntry.id, {
      description: "prepare Alice private launch note",
      actor: "borg",
      audience_entity_id: alice,
      state: "scheduled",
      scheduled_at: NOW_MS,
    });
    const actions = [privateAction];
    const listActions = (filter: ActionRecordListFilter = {}) =>
      actions
        .filter(
          (action) =>
            (filter.state === undefined || action.state === filter.state) &&
            (filter.states === undefined || filter.states.includes(action.state)) &&
            (filter.actor === undefined || action.actor === filter.actor) &&
            (filter.recallAllAudiences === true ||
              !("audienceEntityId" in filter) ||
              (filter.audienceEntityId === null
                ? action.audience_entity_id === null
                : action.audience_entity_id === filter.audienceEntityId)),
        )
        .slice(0, filter.limit ?? actions.length);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: listActions,
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const actionEntry = ledger.sections
      .find((section) => section.id === "action_states")
      ?.entries.find((entry) => entry.text?.includes("prepare Alice private launch note"));

    expect(actionEntry).toMatchObject({
      state: expect.stringContaining("disclosure_class=relationship_private"),
      state_metadata: expect.objectContaining({
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
          private_to_entity_ids: [alice],
        }),
      }),
    });
  });

  it("renders legacy global relational slots when active participant set is empty", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const bob = createEntityId();
    const aliceEntry = await writer.append({
      kind: "user_msg",
      content: "Alice gives her tutor update.",
      sender_entity_id: null,
    });
    const bobEntry = await writer.append({
      kind: "user_msg",
      content: "Bob gives his dog update.",
      sender_entity_id: null,
    });
    const slots = [
      makeSlot(aliceEntry.id, {
        subject_entity_id: alice,
        slot_key: "tutor.name",
        value: "Marta",
      }),
      makeSlot(bobEntry.id, {
        subject_entity_id: bob,
        slot_key: "dog.name",
        value: "Niko",
      }),
    ];
    const listSlots = (
      options: {
        subjectEntityId?: EntityId;
        states?: readonly RelationalSlot["state"][];
        limit?: number;
      } = {},
    ) =>
      slots
        .filter(
          (slot) =>
            (options.subjectEntityId === undefined ||
              slot.subject_entity_id === options.subjectEntityId) &&
            (options.states === undefined || options.states.some((state) => state === slot.state)),
        )
        .slice(0, options.limit ?? slots.length);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: listSlots,
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(bobEntry.content),
      currentUserEntry: bobEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [],
    });
    const relationalEntries = ledger.audienceStanding?.relationalEntries ?? [];

    expect(relationalEntries.map((entry) => entry.value)).toEqual([
      "tutor.name=Marta",
      "dog.name=Niko",
    ]);
    expect(relationalEntries.map((entry) => entry.state_metadata)).toEqual([
      expect.objectContaining({
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
        }),
      }),
      expect.objectContaining({
        disclosure_label: expect.objectContaining({
          disclosure_class: "relationship_private",
        }),
      }),
    ]);
  });

  it("surfaces the most recent speaker when the current user entry has a sender", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const senderEntityId = createEntityId();
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Atlas needs a rollback plan.",
      sender_entity_id: senderEntityId,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      entityRepository: {
        get: (id: EntityId) =>
          id === senderEntityId
            ? {
                id: senderEntityId,
                canonical_name: "Alice",
                aliases: [],
                kind: "person",
                borg_role: null,
                created_at: NOW_MS,
              }
            : null,
      },
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-speaker",
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    const currentUserEntry = ledger.sections.find(
      (section) => section.id === "current_user_message",
    )?.entries[0];

    expect(currentUserEntry?.text).toBe("Atlas needs a rollback plan.");
    expect(currentUserEntry?.state_metadata).toEqual({
      sender_entity_id: senderEntityId,
      sender_display_name: "Alice",
    });
  });

  it("surfaces agent reply targets in current-session transcript metadata", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const aliceEntityId = createEntityId();
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    await writer.append({
      kind: "user_msg",
      content: "Can someone pick the train dates?",
      sender_entity_id: aliceEntityId,
      audience: "Planning Channel",
    });
    await writer.append({
      kind: "agent_msg",
      content: "Alice, can you own the train dates?",
      audience: "Planning Channel",
      reply_target_entity_id: aliceEntityId,
    });
    await writer.append({
      kind: "agent_msg",
      content: "For the channel, keep budget and rest days together.",
      audience: "Planning Channel",
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      entityRepository: {
        get: (id: EntityId) =>
          id === aliceEntityId
            ? {
                id: aliceEntityId,
                canonical_name: "Alice",
                aliases: [],
                kind: "person",
                borg_role: null,
                created_at: NOW_MS,
              }
            : null,
      },
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-reply-target",
      audienceEntityId: null,
      currentUserMessage: "Next message",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const transcriptEntries =
      ledger.sections.find((section) => section.id === "current_session_transcript")?.entries ?? [];

    expect(transcriptEntries.map((entry) => entry.state_metadata)).toEqual([
      {
        sender_entity_id: aliceEntityId,
        sender_display_name: "Alice",
        occurred_at: NOW_ISO,
      },
      {
        reply_target_kind: "entity",
        reply_target_entity_id: aliceEntityId,
        reply_target_display_name: "Alice",
        occurred_at: NOW_ISO,
      },
      { occurred_at: NOW_ISO },
    ]);
  });

  it("preserves legacy single-persona agent transcript metadata shape", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Can you keep this on the rollout list?",
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "I will keep it on the rollout list.",
      reply_target_entity_id: null,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-legacy-agent-metadata",
      audienceEntityId: null,
      currentUserMessage: "Next message",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const transcriptEntries =
      ledger.sections.find((section) => section.id === "current_session_transcript")?.entries ?? [];
    const agentEntry = transcriptEntries.find(
      (entry) => entry.id === `current_session_stream:${assistantEntry.id}`,
    );

    expect(transcriptEntries.map((entry) => entry.id)).toContain(
      `current_session_stream:${userEntry.id}`,
    );
    expect(agentEntry?.state_metadata).toEqual({ occurred_at: NOW_ISO });
  });

  describe("transcript row times", () => {
    const DAY_MS = 24 * 60 * 60_000;
    const WRITTEN_AT = NOW_MS - 20 * 60_000;

    async function buildTranscript(input: {
      writes: readonly {
        atMs: number;
        observedAt?: number;
        kind: "user_msg" | "agent_msg";
        content: string;
      }[];
      nowMs?: number;
    }) {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const clock = new ManualClock();
      const writer = new StreamWriter({ dataDir: tempDir, sessionId: DEFAULT_SESSION_ID, clock });
      const entries: StreamEntry[] = [];

      for (const write of input.writes) {
        clock.set(write.atMs);
        entries.push(
          await writer.append({
            kind: write.kind,
            content: write.content,
            ...(write.observedAt === undefined ? {} : { observed_at: write.observedAt }),
          }),
        );
      }

      const ledger = await new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: { list: () => [] },
        currentSessionTranscriptTokenBudget: 50_000,
      }).build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-transcript-times",
        ...(input.nowMs === undefined ? {} : { nowMs: input.nowMs }),
        audienceEntityId: null,
        currentUserMessage: "Next message",
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });
      const rows =
        ledger.sections.find((section) => section.id === "current_session_transcript")?.entries ??
        [];

      return entries.map((entry) =>
        rows.find((row) => row.id === `current_session_stream:${entry.id}`),
      );
    }

    it("carries each row's own entry time and its age on the build's clock", async () => {
      const [row] = await buildTranscript({
        writes: [{ atMs: WRITTEN_AT, kind: "user_msg", content: "Ist der Plan fertig?" }],
        nowMs: NOW_MS,
      });

      expect(row?.state_metadata).toMatchObject({
        occurred_at: new Date(WRITTEN_AT).toISOString(),
        relative_age: "20m ago",
      });
    });

    it("carries the entry time without an age when the build has no clock", async () => {
      const [row] = await buildTranscript({
        writes: [{ atMs: WRITTEN_AT, kind: "agent_msg", content: "Le plan est prêt." }],
      });

      expect(row?.state_metadata).toEqual({ occurred_at: new Date(WRITTEN_AT).toISOString() });
    });

    it("tells apart two rows of one session written a day apart", async () => {
      const rows = await buildTranscript({
        writes: [
          { atMs: NOW_MS - DAY_MS - 5 * 60_000, kind: "user_msg", content: "Argument one." },
          { atMs: NOW_MS - 5 * 60_000, kind: "user_msg", content: "Argument two." },
        ],
        nowMs: NOW_MS,
      });

      expect(rows.map((row) => row?.state_metadata?.relative_age)).toEqual(["1d ago", "5m ago"]);
    });

    it("dates an entry the host observed earlier at its observed time, as episodes do", async () => {
      const observedAt = WRITTEN_AT - 90 * 60_000;
      const [row] = await buildTranscript({
        writes: [{ atMs: WRITTEN_AT, observedAt, kind: "user_msg", content: "Catch-up line." }],
        nowMs: NOW_MS,
      });

      expect(row?.state_metadata).toMatchObject({
        occurred_at: new Date(observedAt).toISOString(),
        relative_age: "1h ago",
      });
    });
  });

  it("dates the recalled episode rows that stay on the compacted page", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const hourMs = 60 * 60_000;
    const episodeEvidence = (
      id: string,
      source: "episode" | "warm_recall",
      episodeId: ReturnType<typeof createEpisodeId>,
      endTime: number,
    ): EvidenceItem => ({
      id,
      source,
      text: `${id} narrative`,
      provenance: { episodeId, streamIds: [] },
      recallIntentId: "intent-episode-times",
      matchedTerms: [],
      score: 0.7,
      scoreBreakdown: {},
      episodeEndAtMs: endTime,
    });
    const projected = makeRetrievedEpisode({
      id: createEpisodeId(),
      narrative: "Projected episode.",
      sourceStreamIds: [],
      citationChain: [],
    });
    const notProjectedId = createEpisodeId();
    const warmId = createEpisodeId();
    const ledger = await new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    }).build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-episode-times",
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "Next message",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        episodeEvidence(
          "evidence_episode_projected",
          "episode",
          projected.episode.id,
          projected.episode.end_time,
        ),
        episodeEvidence(
          "evidence_episode_not_projected",
          "episode",
          notProjectedId,
          NOW_MS - 2 * hourMs,
        ),
        episodeEvidence("warm_recall_episode_warm", "warm_recall", warmId, NOW_MS - 3 * hourMs),
      ],
      retrievedEpisodes: [projected],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const rows =
      compactEvidenceLedger(ledger).ledger.sections.find(
        (section) => section.id === "retrieved_memory_evidence",
      )?.entries ?? [];

    expect(rows.map((row) => [row.id, row.state_metadata?.relative_age])).toEqual([
      ["retrieved_evidence:evidence_episode_not_projected", "2h ago"],
      ["retrieved_evidence:warm_recall_episode_warm", "3h ago"],
    ]);
    expect(rows.every((row) => typeof row.state_metadata?.occurred_at === "string")).toBe(true);
  });

  it("keeps current user message rendering unchanged when sender is omitted", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Atlas needs a rollback plan.",
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      entityRepository: {
        get: () => {
          throw new Error("sender lookup should not run for omitted sender ids");
        },
      },
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-legacy-speaker",
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    expect(
      ledger.sections.find((section) => section.id === "current_user_message")?.entries[0]?.text,
    ).toBe("Atlas needs a rollback plan.");
  });

  it("renders separate action rows for same-goal similar assertions", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "I need to write the harness doc.",
    });
    const goalId = createGoalId();
    const considering = makeAction(userEntry.id, {
      description: "consider writing the harness presentation",
      actor: "user",
      goal_id: goalId,
      state: "considering",
      created_at: NOW_MS,
      updated_at: NOW_MS,
      considering_at: NOW_MS,
      scheduled_at: null,
    });
    const committed = makeAction(userEntry.id, {
      description: "write the harness presentation",
      actor: "user",
      goal_id: goalId,
      state: "committed_to_do",
      created_at: NOW_MS + 1,
      updated_at: NOW_MS + 10,
      committed_at: NOW_MS + 10,
      scheduled_at: null,
    });
    const completed = makeAction(userEntry.id, {
      description: "finished writing the harness presentation",
      actor: "user",
      goal_id: goalId,
      state: "completed",
      created_at: NOW_MS + 2,
      updated_at: NOW_MS + 20,
      completed_at: NOW_MS + 20,
      scheduled_at: null,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [completed, committed, considering],
        findSimilarDescriptionPairs: async () => [
          { leftId: considering.id, rightId: committed.id, similarity: 0.91 },
          { leftId: committed.id, rightId: completed.id, similarity: 0.92 },
        ],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadSimilarityThreshold: 0.85,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const actionEntries =
      ledger.sections.find((section) => section.id === "action_states")?.entries ?? [];

    expect(actionEntries).toHaveLength(3);
    expect(actionEntries.map((entry) => entry.state_metadata?.current_action_id)).toEqual([
      committed.id,
      considering.id,
      completed.id,
    ]);
    for (const record of [considering, committed, completed]) {
      const entry = actionEntries.find(
        (entry) => entry.state_metadata?.current_action_id === record.id,
      )!;
      expect(entry.state_metadata).toMatchObject({
        records: 1,
        record_ids: [record.id],
        goal_id: goalId,
        origin_action_id: record.id,
        origin_state: record.state,
      });
      expect(entry.text).toContain(`action: ${record.description}`);
      expect(entry.text).toContain("legacy turn-selected goal");
      expect(entry.text).not.toContain("originating_intent");
      expect(entry.state).toContain("disclosure_class=unknown");
    }
  });

  it("uses the turn's timestamp for page recency independently of lifecycle counters", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-action-global-recency-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const priorEntry = await writer.append({
      kind: "user_msg",
      content: "The earlier action was completed.",
    });
    const currentUserEntry = await writer.append({
      kind: "user_msg",
      content: "What is still recent?",
    });
    const stampedTurnGlobal = 4_800;
    const completed = makeAction(priorEntry.id, {
      description: "Completed on the globally stamped turn",
      actor: "user",
      state: "completed",
      completed_at: NOW_MS,
      scheduled_at: null,
      last_referenced_turn_counter: 67,
      last_referenced_turn_global: stampedTurnGlobal,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [completed],
        findSimilarDescriptionPairs: async () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });
    const actionEntriesAt = async (globalTurnCounter: number, nowMs = NOW_MS) => {
      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: null,
        currentUserMessage: String(currentUserEntry.content),
        currentUserEntry,
        globalTurnCounter,
        nowMs,
        workingMemory: { ...makeWorkingMemory(), turn_counter: 67 },
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });

      return (
        ledger.sections
          .find((section) => section.id === "action_states")
          ?.entries.filter((entry) => entry.id.startsWith("action_thread:")) ?? []
      );
    };

    expect(await actionEntriesAt(stampedTurnGlobal + 4)).toEqual(
      await actionEntriesAt(stampedTurnGlobal + 2),
    );
    expect(await actionEntriesAt(stampedTurnGlobal, NOW_MS + 31 * 86_400_000)).toEqual([
      expect.objectContaining({ salience_class: "closed_older" }),
    ]);
    expect(await actionEntriesAt(stampedTurnGlobal + 2)).toEqual([
      expect.objectContaining({
        salience_class: "completed_recent",
        text: expect.stringContaining("Completed on the globally stamped turn"),
      }),
    ]);
  });

  it("keeps recent completions eligible despite old lifecycle turn counters", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-action-terminal-drop-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const priorEntry = await writer.append({
      kind: "user_msg",
      content: "Everything here happened well before this turn.",
    });
    const currentUserEntry = await writer.append({
      kind: "user_msg",
      content: "What is still open?",
    });
    const staleTurnGlobal = 4_800;
    const outOfWindowCompleted = makeAction(priorEntry.id, {
      description: "Closed long before this turn",
      actor: "user",
      state: "completed",
      completed_at: NOW_MS,
      scheduled_at: null,
      last_referenced_turn_counter: 1,
      last_referenced_turn_global: staleTurnGlobal,
    });
    const stalePending = Array.from({ length: 2 }, (_, index) =>
      makeAction(priorEntry.id, {
        description: `Still open long before this turn ${index}`,
        actor: "user",
        state: "committed_to_do",
        committed_at: NOW_MS - index,
        updated_at: NOW_MS - index,
        scheduled_at: null,
        last_referenced_turn_counter: 1,
        last_referenced_turn_global: staleTurnGlobal,
      }),
    );
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [outOfWindowCompleted, ...stalePending],
        findSimilarDescriptionPairs: async () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadRenderLimit: 1,
      actionThreadSalienceClassReservedSlots: 0,
      actionThreadAudienceReservedSlots: 0,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(currentUserEntry.content),
      currentUserEntry,
      globalTurnCounter: staleTurnGlobal + 40,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const actionEntries =
      ledger.sections.find((section) => section.id === "action_states")?.entries ?? [];
    const summary = actionEntries.find((entry) => entry.id === "action_threads:older_summary");

    // Timestamp-recent open rows win; the completion remains in the omitted population.
    expect(actionEntries.filter((entry) => entry.id.startsWith("action_thread:"))).toHaveLength(1);
    expect(omissionCounts(summary!)).toMatchObject({
      draw_omitted_threads: 2,
      draw_omitted_records: 2,
      salience_dropped_threads: 0,
    });
    const samples = actionEntries.find((entry) => entry.id === "action_threads:older_samples")!;
    expect(samples.omission_accounting).toBeUndefined();
    expect(samples.text).toContain(
      "audience_scope=global salience_class=participant_pending_recent threads=1 records=1",
    );
    expect(samples.text).toContain("completed=1");
    expect(samples.text).toContain("Closed long before this turn");
  });

  it.each([0, 300])(
    "caps the months-old backlog, keeps recent context, and counts %i rows below the draw",
    async (extraStale) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const writer = new StreamWriter({
        dataDir: tempDir,
        sessionId: DEFAULT_SESSION_ID,
        clock: new FixedClock(NOW_MS),
      });
      const userEntry = await writer.append({
        kind: "user_msg",
        content: "Let's keep the action ledger tight.",
      });
      const borgCurrent = makeAction(userEntry.id, {
        description: "Log the care-plan decision",
        actor: "borg",
        state: "committed_to_do",
        committed_at: NOW_MS,
        scheduled_at: null,
      });
      const participantRecent = makeAction(userEntry.id, {
        description: "Call the clinic back",
        actor: "user",
        state: "committed_to_do",
        committed_at: NOW_MS - 10,
        scheduled_at: null,
        last_referenced_turn_counter: 4,
        last_referenced_turn_global: 4,
      });
      const completedRecent = makeAction(userEntry.id, {
        description: "Closed the prior clinic email action",
        actor: "user",
        state: "completed",
        completed_at: NOW_MS - 5,
        scheduled_at: null,
        last_referenced_turn_counter: 4,
        last_referenced_turn_global: 4,
      });
      const stale = Array.from({ length: 11 + extraStale }, (_, index) =>
        makeAction(userEntry.id, {
          description: `Older participant action ${index}`,
          actor: "user",
          state: "committed_to_do",
          updated_at: NOW_MS - (60 + index) * 86_400_000,
          last_referenced_at_ms: null,
        }),
      );
      const recentClosed = Array.from({ length: 8 }, (_, index) => ({
        ...completedRecent,
        id: createActionId(),
        updated_at: NOW_MS - index,
      }));
      const db = openDatabase(":memory:", { migrations: actionMigrations });
      const repository = new ActionRepository({ db });
      for (const row of [participantRecent, ...recentClosed, ...stale, borgCurrent])
        repository.add({ ...row, created_at: Math.min(row.created_at, row.updated_at) });
      const before = repository.list();
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: repository,
        currentSessionTranscriptTokenBudget: 50_000,
      });

      try {
        const ledger = await builder.build({
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: null,
          currentUserMessage: String(userEntry.content),
          currentUserEntry: userEntry,
          globalTurnCounter: 4,
          workingMemory: makeWorkingMemory(),
          applicableCommitments: [],
          retrievedEvidence: [],
          retrievedEpisodes: [],
          retrievedSemantic: null,
          openQuestions: [],
          pendingCorrections: [],
          frameAnomaly: null,
        });
        const actionEntries =
          ledger.sections.find((section) => section.id === "action_states")?.entries ?? [];

        expect(actionEntries[0]?.salience_class).toBe("borg_current_turn_action");
        expect(actionEntries[1]?.salience_class).toBe("participant_pending_recent");
        expect(
          actionEntries.filter(
            (entry) =>
              entry.salience_class !== undefined &&
              isPromptSalientActionSalienceClass(entry.salience_class),
          ),
        ).toHaveLength(2);
        expect(actionEntries.some((entry) => entry.salience_class === "completed_recent")).toBe(
          true,
        );
        expect(
          actionEntries.filter((entry) => entry.salience_class === "participant_pending_stale"),
        ).toHaveLength(2);
        const rendered = actionEntries.filter((entry) => entry.source_type === "action_record");
        expect(rendered).toHaveLength(12);
        expect(
          rendered
            .slice(2, 10)
            .map((entry) => entry.id)
            .sort(),
        ).toEqual(recentClosed.map((row) => `action_thread:${row.id}`).sort());
        const summary = actionEntries.find((entry) => entry.id === "action_threads:older_summary");
        expect(omissionCounts(summary!)).toMatchObject({
          older_open_store_not_shown: 9 + extraStale,
          records_below_draw_floor: Math.max(0, 11 + extraStale - STALE_OPEN_DRAW_LIMIT),
        });
        expect(repository.list()).toEqual(before);
      } finally {
        db.close();
      }
    },
  );

  it("fills all twelve slots from 300 stale open and 20 older closed records", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-stale-fallback-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const currentUserEntry = await writer.append({
      kind: "user_msg",
      content: "Show the action ledger.",
    });
    const db = openDatabase(":memory:", { migrations: actionMigrations });
    const repository = new ActionRepository({ db });
    try {
      for (let i = 0; i < 320; i++)
        repository.add(
          makeAction(currentUserEntry.id, {
            actor: "user",
            state: i < 300 ? "committed_to_do" : "completed",
            created_at: 0,
            updated_at: 1_000 + i,
            last_referenced_at_ms: null,
          }),
        );
      const before = repository.list();
      const draw = listActionCandidatesForCognition({
        actionRepository: repository,
        audienceEntityId: null,
        nowMs: NOW_MS,
        limit: 256,
      });
      expect(draw).toHaveLength(STALE_OPEN_DRAW_LIMIT + 20);
      expect(draw.filter((candidate) => candidate.record.state === "committed_to_do")).toHaveLength(
        STALE_OPEN_DRAW_LIMIT,
      );
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: repository,
        currentSessionTranscriptTokenBudget: 50_000,
      });
      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: null,
        currentUserMessage: String(currentUserEntry.content),
        currentUserEntry,
        nowMs: NOW_MS,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });
      const entries = ledger.sections.find((section) => section.id === "action_states")!.entries;
      const rendered = entries.filter((entry) => entry.source_type === "action_record");
      expect(rendered).toHaveLength(12);
      expect(
        rendered.filter((entry) => entry.salience_class === "participant_pending_stale"),
      ).toHaveLength(2);
      expect(rendered.filter((entry) => entry.salience_class === "closed_older")).toHaveLength(10);
      const summary = entries.find((entry) => entry.id === "action_threads:older_summary")!;
      expect(omissionCounts(summary)).toMatchObject({
        older_open_store_not_shown: 298,
        records_below_draw_floor: 284,
      });
      for (const maxEntries of [7, 1]) {
        const compacted = compactEvidenceLedger(ledger, {
          targetTokens: 100_000,
          hardCapTokens: 100_000,
          sectionOptions: { action_states: { maxEntries, maxTokens: 100_000 } },
        });
        const finalSection = compacted.ledger.sections.find(
          (section) => section.id === "action_states",
        )!;
        const kept = finalSection.entries.filter((entry) => entry.source_type === "action_record");
        const cut = 12 - kept.length;
        expect(kept).toHaveLength(maxEntries - 1);
        expect(finalSection.entries.some((entry) => entry.id === summary.id)).toBe(true);
        // One extra ordinary entry carries samples; it can be cut without affecting thread counts.
        expect(compacted.traceSummary.omittedEntryCountsBySection.action_states).toBe(cut + 1);
        expect(
          finalSection.entries.some((entry) => entry.id === "action_threads:older_samples"),
        ).toBe(false);
        expect(
          omissionCounts(
            finalSection.entries.find((entry) => entry.omission_accounting !== undefined)!,
          ),
        ).toMatchObject({
          threads_built: 36,
          rendered_threads: kept.length,
          draw_omitted_threads: 24,
          salience_dropped_threads: 0,
          later_cut_threads: cut,
          budget_entries: cut + 1,
          older_open_store_not_shown: maxEntries === 1 ? 300 : 298,
        });
      }
      expect(repository.list()).toEqual(before);
    } finally {
      db.close();
    }
  });

  it("reserves both the speaker and current audience under a Borg flood", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const bob = createEntityId();
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Keep every structural action scope legible.",
      sender_entity_id: bob,
    });
    const borgFlood = Array.from({ length: 8 }, (_, index) =>
      makeAction(userEntry.id, {
        description: `Borg flood action ${index}`,
        actor: "borg",
        audience_entity_id: null,
        state: "committed_to_do",
        committed_at: NOW_MS + 100 - index,
        updated_at: NOW_MS + 100 - index,
        scheduled_at: null,
      }),
    );
    const participantAction = makeAction(userEntry.id, {
      description: "Bob participant action survives",
      actor: bob,
      audience_entity_id: null,
      state: "committed_to_do",
      committed_at: NOW_MS - 100,
      updated_at: NOW_MS - 100,
      scheduled_at: null,
      last_referenced_turn_counter: 4,
      last_referenced_turn_global: 4,
    });
    const audienceAction = makeAction(userEntry.id, {
      description: "Alice audience action survives",
      actor: "borg",
      audience_entity_id: alice,
      state: "committed_to_do",
      committed_at: NOW_MS - 200,
      updated_at: NOW_MS - 200,
      scheduled_at: null,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [...borgFlood, participantAction, audienceAction],
        findSimilarDescriptionPairs: async () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadRenderLimit: 3,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: alice,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      globalTurnCounter: 4,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: bob, displayName: "Bob", role: "speaker" },
        { entityId: alice, displayName: "Alice", role: "audience" },
      ],
    });
    const actionEntries =
      ledger.sections
        .find((section) => section.id === "action_states")
        ?.entries.filter((entry) => entry.id.startsWith("action_thread:")) ?? [];
    const renderedText = actionEntries.map((entry) => entry.text).join("\n");

    expect(actionEntries).toHaveLength(3);
    expect(renderedText).toContain("Borg flood action 0");
    expect(renderedText).toContain("Bob participant action survives");
    expect(renderedText).toContain("Alice audience action survives");
  });

  it("renders a record this turn's action pass closed when recent open records fill the section", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const earlierEntry = await writer.append({
      kind: "user_msg",
      content: "Here are the things I still owe.",
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "You already did the first one in September.",
    });
    const openFlood = Array.from({ length: 6 }, (_, index) =>
      makeAction(earlierEntry.id, {
        description: `Open action ${index}`,
        state: "committed_to_do",
        committed_at: NOW_MS - 100 - index,
        updated_at: NOW_MS - 100 - index,
        scheduled_at: null,
        last_referenced_at_ms: null,
      }),
    );
    // Matched to this turn's message and closed by the pass: provenance gains the message, and
    // updated_at is the pass stamp.
    const closedThisTurn = makeAction(earlierEntry.id, {
      description: "Closed by this turn's pass",
      state: "completed",
      provenance_stream_entry_ids: [earlierEntry.id, userEntry.id],
      created_at: NOW_MS - 5_000,
      completed_at: NOW_MS - 50,
      updated_at: NOW_MS - 50,
      scheduled_at: null,
      last_referenced_at_ms: null,
    });
    const closedEarlier = makeAction(earlierEntry.id, {
      description: "Closed by an earlier turn",
      state: "completed",
      created_at: NOW_MS - 5_000,
      completed_at: NOW_MS - 40,
      updated_at: NOW_MS - 40,
      scheduled_at: null,
      last_referenced_at_ms: null,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [...openFlood, closedEarlier, closedThisTurn],
        findSimilarDescriptionPairs: async () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadRenderLimit: 4,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const actionEntries =
      ledger.sections
        .find((section) => section.id === "action_states")
        ?.entries.filter((entry) => entry.id.startsWith("action_thread:")) ?? [];

    expect(actionEntries).toHaveLength(4);
    expect(actionEntries.map((entry) => entry.id)).toContain(`action_thread:${closedThisTurn.id}`);
    expect(actionEntries.map((entry) => entry.id)).not.toContain(
      `action_thread:${closedEarlier.id}`,
    );
    expect(actionEntries.at(-1)?.text).toContain("current: completed (closed by outcome)");
  });

  it("gives two audiences distinct live slots after a global flood exceeds the draw, preserving global labels", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-action-audience-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const audiences = [createEntityId(), createEntityId()];
    const speakers = [createEntityId(), createEntityId()];
    const elsewhere = createEntityId();
    const source = await writer.append({ kind: "user_msg", content: "Track our current work." });
    const db = openDatabase(":memory:", { migrations: actionMigrations });
    const repository = new ActionRepository({ db });
    const globalRows = Array.from({ length: 300 }, (_, i) =>
      makeAction(source.id, {
        actor: "borg",
        audience_entity_id: elsewhere,
        created_at: 0,
        updated_at: NOW_MS - i,
        last_referenced_at_ms: null,
      }),
    );
    const audienceRows = audiences.map((audience, i) => [
      makeAction(source.id, {
        actor: speakers[i]!,
        audience_entity_id: audience,
        created_at: 0,
        updated_at: NOW_MS - 10 * 86_400_000,
        last_referenced_at_ms: null,
      }),
      makeAction(source.id, {
        actor: "borg",
        audience_entity_id: audience,
        created_at: 0,
        updated_at: NOW_MS - 11 * 86_400_000,
        last_referenced_at_ms: null,
      }),
      makeAction(source.id, {
        actor: "user",
        audience_entity_id: audience,
        state: "completed",
        created_at: 0,
        updated_at: NOW_MS - 86_400_000,
        last_referenced_at_ms: null,
      }),
    ]);
    const staleAudienceRows = audiences.map((audience) =>
      makeAction(source.id, {
        actor: "user",
        audience_entity_id: audience,
        created_at: 0,
        updated_at: 1,
        last_referenced_at_ms: null,
      }),
    );
    try {
      for (const row of [...globalRows, ...audienceRows.flat(), ...staleAudienceRows])
        repository.add(row);
      const before = repository.list();
      const pages = [];
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: repository,
        currentSessionTranscriptTokenBudget: 50_000,
      });
      for (const [i, audience] of audiences.entries()) {
        const draw = listActionCandidatesForCognition({
          actionRepository: repository,
          audienceEntityId: audience,
          rankParticipantEntityIds: [speakers[i]!],
          nowMs: NOW_MS,
          limit: 256,
        });
        expect(draw).toHaveLength(256);
        expect(draw.map((candidate) => candidate.record.id)).toEqual(
          expect.arrayContaining(audienceRows[i]!.map((row) => row.id)),
        );
        expect(draw.map((candidate) => candidate.record.id)).not.toContain(
          staleAudienceRows[i]!.id,
        );
        const currentUserEntry = await writer.append({
          kind: "user_msg",
          content: "What is current?",
          sender_entity_id: speakers[i]!,
        });
        const ledger = await builder.build({
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: audience,
          currentUserMessage: String(currentUserEntry.content),
          currentUserEntry,
          nowMs: NOW_MS,
          workingMemory: makeWorkingMemory(),
          applicableCommitments: [],
          retrievedEvidence: [],
          retrievedEpisodes: [],
          retrievedSemantic: null,
          openQuestions: [],
          pendingCorrections: [],
          frameAnomaly: null,
        });
        const entries = ledger.sections
          .find((section) => section.id === "action_states")!
          .entries.filter((entry) => entry.source_type === "action_record");
        expect(entries).toHaveLength(12);
        const own = entries.filter(
          (entry) =>
            repository.get(entry.state_metadata!.current_action_id as ActionRecord["id"])!
              .audience_entity_id === audience,
        );
        expect(own.map((entry) => entry.state_metadata!.current_action_id).sort()).toEqual(
          audienceRows[i]!.slice(0, 2)
            .map((row) => row.id)
            .sort(),
        );
        const global = entries.filter((entry) => !own.includes(entry));
        expect(global).toHaveLength(10);
        for (const entry of global) expect(entry.state).toContain(`origin_audience=${elsewhere}`);
        pages.push(entries.map((entry) => entry.id));
      }
      expect(pages[0]).not.toEqual(pages[1]);
      expect(repository.list()).toEqual(before);
    } finally {
      db.close();
    }
  });

  it("keeps legacy top-N action order when reservations create no selection pressure", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Keep the ordinary action ordering stable.",
    });
    const actions = Array.from({ length: 5 }, (_, index) =>
      makeAction(userEntry.id, {
        description: `Ordered Borg action ${index}`,
        actor: "borg",
        state: "committed_to_do",
        committed_at: NOW_MS + 100 - index,
        updated_at: NOW_MS + 100 - index,
        scheduled_at: null,
      }),
    );
    async function buildActionStatesSection(
      reservationOverrides: {
        actionThreadSalienceClassReservedSlots?: number;
        actionThreadAudienceReservedSlots?: number;
      } = {},
    ) {
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: {
          list: () => actions,
          findSimilarDescriptionPairs: async () => [],
        },
        currentSessionTranscriptTokenBudget: 50_000,
        actionThreadRenderLimit: 3,
        ...reservationOverrides,
      });
      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: null,
        currentUserMessage: String(userEntry.content),
        currentUserEntry: userEntry,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });
      const actionStatesSection = ledger.sections.find((section) => section.id === "action_states");

      if (actionStatesSection === undefined) {
        throw new Error("Expected action_states section");
      }

      return actionStatesSection;
    }

    const defaultActionStatesSection = await buildActionStatesSection();
    const unreservedActionStatesSection = await buildActionStatesSection({
      actionThreadSalienceClassReservedSlots: 0,
      actionThreadAudienceReservedSlots: 0,
    });
    const renderedDescriptions = defaultActionStatesSection.entries
      .filter((entry) => entry.id.startsWith("action_thread:"))
      .map((entry) => entry.text);

    expect(renderSection(defaultActionStatesSection)).toBe(
      renderSection(unreservedActionStatesSection),
    );

    expect(renderedDescriptions).toHaveLength(3);
    expect(renderedDescriptions[0]).toContain("Ordered Borg action 0");
    expect(renderedDescriptions[1]).toContain("Ordered Borg action 1");
    expect(renderedDescriptions[2]).toContain("Ordered Borg action 2");
  });

  it("groups the exact omitted-thread complement with separate disclosure labels", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const alice = createEntityId();
    const bob = createEntityId();
    const aliceThreadGoal = createGoalId();
    const unknownSampleText = `Unknown sample should be dropped before its disclosure label ${"tail ".repeat(20)}`;
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Summarize omitted action scopes independently.",
      sender_entity_id: bob,
    });
    const selected = makeAction(userEntry.id, {
      description: "Selected global Borg action",
      actor: "borg",
      state: "committed_to_do",
      committed_at: NOW_MS + 30,
      updated_at: NOW_MS + 30,
      scheduled_at: null,
    });
    const aliceOmitted = makeAction(userEntry.id, {
      description: "Alice-private omitted Borg action",
      actor: "borg",
      audience_entity_id: alice,
      goal_id: aliceThreadGoal,
      state: "committed_to_do",
      committed_at: NOW_MS + 20,
      updated_at: NOW_MS + 20,
      scheduled_at: null,
    });
    const aliceOmittedPrior = makeAction(userEntry.id, {
      description: "Earlier self-private phase of Alice action",
      actor: "borg",
      audience_entity_id: null,
      goal_id: aliceThreadGoal,
      state: "considering",
      considering_at: NOW_MS + 15,
      updated_at: NOW_MS + 15,
      scheduled_at: null,
    });
    const participantOmitted = makeAction(userEntry.id, {
      description: unknownSampleText,
      actor: bob,
      audience_entity_id: null,
      state: "committed_to_do",
      committed_at: NOW_MS + 10,
      updated_at: NOW_MS + 10,
      scheduled_at: null,
      last_referenced_turn_counter: 4,
      last_referenced_turn_global: 4,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [selected, aliceOmitted, aliceOmittedPrior, participantOmitted],
        // The store holds exactly what the draw saw, so the below-floor count is a real 0 rather
        // than the unavailable-total token.
        count: () => 4,
        findSimilarDescriptionPairs: async () => [
          {
            leftId: aliceOmittedPrior.id,
            rightId: aliceOmitted.id,
            similarity: 0.9,
          },
        ],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadRenderLimit: 1,
      actionThreadSalienceClassReservedSlots: 0,
      actionThreadAudienceReservedSlots: 0,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: alice,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      globalTurnCounter: 4,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
      activeParticipants: [
        { entityId: bob, displayName: "Bob", role: "speaker" },
        { entityId: alice, displayName: "Alice", role: "audience" },
      ],
    });
    const actionEntries =
      ledger.sections.find((section) => section.id === "action_states")?.entries ?? [];
    const summaries = actionEntries.filter((entry) => entry.id === "action_threads:older_summary");
    const summaryText =
      actionEntries.find((entry) => entry.id === "action_threads:older_samples")?.text ?? "";
    const summaryLines = summaryText.split("\n");
    const aliceLine = summaryLines.find((line) => line.includes(`audience_scope=${alice}`));
    const selfPrivateLine = summaryLines.find(
      (line) =>
        line.includes("salience_class=borg_current_turn_action") &&
        line.includes("audience_scope=global"),
    );
    const globalLine = summaryLines.find((line) =>
      line.includes("salience_class=participant_pending_recent"),
    );

    expect(actionEntries.filter((entry) => entry.id.startsWith("action_thread:"))).toHaveLength(1);
    expect(summaries).toHaveLength(1);
    expect(omissionCounts(summaries[0]!)).toMatchObject({
      draw_omitted_threads: 3,
      draw_omitted_records: 3,
    });
    expect(summaries[0]!.text).toBeUndefined();
    expect(aliceLine).toContain(`salience_class=borg_current_turn_action threads=1 records=1`);
    expect(aliceLine).toContain("disclosure_label=disclosure_class=relationship_private");
    expect(aliceLine).toContain(`origin_audience=${alice}`);
    expect(selfPrivateLine).toContain("threads=1 records=1");
    expect(selfPrivateLine).toContain("disclosure_label=disclosure_class=self_private");
    expect(globalLine).toContain("salience_class=participant_pending_recent threads=1 records=1");
    expect(globalLine).toContain("disclosure_label=disclosure_class=unknown");
    expect(globalLine).not.toContain(alice);

    // Separate action IDs now produce three disclosure groups. Cut inside the last sample,
    // after its label, without tying the budget to the length of the earlier group headings.
    const compacted = compactEvidenceLedger(ledger, {
      maxEntryTextTokens: Math.ceil((summaryText.indexOf("Unknown sample") + 60) / 4),
    });
    const compactedSummary = compacted.ledger.sections
      .find((section) => section.id === "action_states")
      ?.entries.find((entry) => entry.id === "action_threads:older_samples");
    const compactedSummaryText =
      compactedSummary === undefined ? "" : renderEntry(compactedSummary);
    const disclosureSamples = [
      {
        label: "disclosure_label=disclosure_class=relationship_private",
        sample: "Alice-private omitted Borg action",
      },
      {
        label: "disclosure_label=disclosure_class=self_private",
        sample: "Earlier self-private phase of Alice action",
      },
      {
        label: "disclosure_label=disclosure_class=unknown",
        sample: "Unknown sample should be dropped",
      },
    ];

    for (const { label, sample } of disclosureSamples) {
      expect(summaryText.indexOf(label)).toBeLessThan(summaryText.indexOf(sample));

      const survivingSampleIndex = compactedSummaryText.indexOf(sample);

      if (survivingSampleIndex >= 0) {
        expect(compactedSummaryText.indexOf(label)).toBeGreaterThanOrEqual(0);
        expect(compactedSummaryText.indexOf(label)).toBeLessThan(survivingSampleIndex);
      }
    }

    expect(compactedSummaryText).toContain("Alice-private omitted Borg action");
    // Counts survive separately from the ordinary, truncatable samples entry.
    const compactedCounts = compacted.ledger.sections
      .find((section) => section.id === "action_states")!
      .entries.find((entry) => entry.omission_accounting !== undefined)!;
    expect(omissionCounts(compactedCounts)).toMatchObject({
      salience_dropped_threads: 0,
      records_below_draw_floor: 0,
      threads_built: 4,
      rendered_threads: 1,
      draw_omitted_threads: 3,
      render_slots: 1,
      records_considered: 4,
    });
    // The label's load-bearing part is the class and the private-to binding; the sentence that
    // used to follow them was fixed boilerplate identical on every label, and now sits once above
    // the group lines instead of once per group. Assert what has to survive per group -- the two
    // varying fields -- rather than how much of a constant tail happened to fit.
    expect(compactedSummaryText).toContain(
      "disclosure_label=disclosure_class=unknown private-to=unknown recent_samples=",
    );
    expect(compactedSummaryText).not.toContain("Unknown sample should be dropped");
    expect(compactedSummaryText).toContain("[evidence ledger entry truncated");
  });

  it("renders non-raw retrieved evidence sources into ledger sections", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Use the ledger-only evidence.",
    });
    const commitmentId = createCommitmentId();
    const warmEpisodeId = createEpisodeId();
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "warm-prior",
          source: "warm_recall",
          text: "Warm recall narrative from a prior session.",
          provenance: { episodeId: warmEpisodeId },
          recallIntentId: "warm_recall",
          matchedTerms: ["harness"],
          score: 0.31,
          scoreBreakdown: {},
        },
        {
          id: "commitment-boundary",
          source: "commitment",
          text: "boundary: Do not add terminal closures.",
          provenance: { commitmentId },
          recallIntentId: "intent-commitment",
          matchedTerms: [],
          score: 0.72,
          scoreBreakdown: {},
        },
        {
          id: "working-focus",
          source: "working_state",
          text: "Working state focus is the harness presentation.",
          recallIntentId: "intent-working",
          matchedTerms: [],
          score: 0.44,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    expect(
      ledger.sections
        .find((section) => section.id === "retrieved_memory_evidence")
        ?.entries.find((entry) => entry.id === "retrieved_evidence:warm-prior"),
    ).toMatchObject({
      source_type: "episode",
      value: "warm_recall",
      text: "Warm recall narrative from a prior session.",
      state: expect.stringContaining("intent=warm_recall"),
      via_retrieval: true,
    });
    expect(
      ledger.sections
        .find((section) => section.id === "retrieved_memory_evidence")
        ?.entries.find((entry) => entry.id === "retrieved_evidence:commitment-boundary"),
    ).toMatchObject({
      source_type: "commitment",
      value: "commitment",
      text: "boundary: Do not add terminal closures.",
      state_metadata: expect.objectContaining({ commitment_id: commitmentId }),
      via_retrieval: true,
    });
    expect(
      ledger.sections
        .find((section) => section.id === "closure_discourse_state")
        ?.entries.find((entry) => entry.id === "retrieved_evidence:working-focus"),
    ).toMatchObject({
      source_type: "system_metadata",
      actor: "system",
      value: "working_state",
      text: "Working state focus is the harness presentation.",
      via_retrieval: true,
    });
  });

  it("does not collapse action threads across distinct goals or low similarity", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "I need to write and then book flights.",
    });
    const docGoalId = createGoalId();
    const travelGoalId = createGoalId();
    const docAction = makeAction(userEntry.id, {
      description: "write the harness presentation",
      actor: "user",
      goal_id: docGoalId,
      state: "committed_to_do",
      committed_at: NOW_MS + 10,
      updated_at: NOW_MS + 10,
      scheduled_at: null,
    });
    const docDifferentIntent = makeAction(userEntry.id, {
      description: "ask lead for platform budget",
      actor: "user",
      goal_id: docGoalId,
      state: "scheduled",
      updated_at: NOW_MS + 20,
      scheduled_at: NOW_MS + 20,
    });
    const travelAction = makeAction(userEntry.id, {
      description: "book Spain flights",
      actor: "user",
      goal_id: travelGoalId,
      state: "scheduled",
      updated_at: NOW_MS + 30,
      scheduled_at: NOW_MS + 30,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => [travelAction, docDifferentIntent, docAction],
        findSimilarDescriptionPairs: async () => [
          { leftId: docAction.id, rightId: docDifferentIntent.id, similarity: 0.7 },
          { leftId: docAction.id, rightId: travelAction.id, similarity: 0.95 },
        ],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadSimilarityThreshold: 0.85,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const actionEntries =
      ledger.sections.find((section) => section.id === "action_states")?.entries ?? [];

    expect(actionEntries).toHaveLength(3);
    expect(actionEntries.map((entry) => entry.state_metadata?.["records"])).toEqual([1, 1, 1]);
    // Nothing was grouped, so no row may carry the merge vocabulary: a single-record thread has no
    // origin distinct from itself and no similarity link to disclose.
    for (const entry of actionEntries) {
      expect(entry.text).toContain("action: ");
      expect(entry.text).not.toContain("originating_intent");
      expect(entry.text).not.toContain("current_intent");
    }
  });

  it("summarizes omitted null-goal action threads with state counts and bounded samples", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    // The closed records came from an earlier message: a closed record citing the current one
    // would be a change this turn's action pass made, which takes a reserved slot.
    const earlierEntry = await writer.append({
      kind: "user_msg",
      content: "Close two of the action notes.",
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Track several independent action notes.",
    });
    const actions = [
      makeAction(userEntry.id, {
        description: "newest visible action",
        state: "scheduled",
        updated_at: NOW_MS + 60,
        scheduled_at: NOW_MS + 60,
      }),
      makeAction(userEntry.id, {
        description: "second visible action",
        state: "considering",
        updated_at: NOW_MS + 50,
        considering_at: NOW_MS + 50,
        scheduled_at: null,
      }),
      makeAction(earlierEntry.id, {
        description:
          "completed omitted thread with enough extra context to require a short bounded sample tail should not appear",
        state: "completed",
        updated_at: NOW_MS + 40,
        completed_at: NOW_MS + 40,
        scheduled_at: null,
      }),
      makeAction(userEntry.id, {
        description: "scheduled omitted thread",
        state: "scheduled",
        updated_at: NOW_MS + 30,
        scheduled_at: NOW_MS + 30,
      }),
      makeAction(userEntry.id, {
        description: "committed omitted thread",
        state: "committed_to_do",
        updated_at: NOW_MS + 20,
        committed_at: NOW_MS + 20,
        scheduled_at: null,
      }),
      makeAction(earlierEntry.id, {
        description: "completed older omitted thread",
        state: "completed",
        updated_at: NOW_MS + 10,
        completed_at: NOW_MS + 10,
        scheduled_at: null,
      }),
    ];
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: {
        list: () => actions,
        findSimilarDescriptionPairs: async () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
      actionThreadRenderLimit: 2,
      actionThreadSalienceClassReservedSlots: 0,
      actionThreadAudienceReservedSlots: 0,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const actionEntries =
      ledger.sections.find((section) => section.id === "action_states")?.entries ?? [];
    const summary = actionEntries.find((entry) => entry.id === "action_threads:older_summary");

    expect(actionEntries).toHaveLength(4);
    expect(omissionCounts(summary!)).toMatchObject({
      draw_omitted_threads: 4,
      draw_omitted_records: 4,
    });
    const samples = actionEntries.find((entry) => entry.id === "action_threads:older_samples")!;
    expect(samples.text).toContain(
      "audience_scope=global salience_class=completed_recent threads=2 records=2",
    );
    expect(samples.text).toContain("committed_to_do=1");
    expect(samples.text).toContain("scheduled=1");
    expect(samples.text).toContain("completed=2");
    expect(samples.text).toContain("completed omitted thread with enough extra context");
    expect(samples.text).not.toContain("tail should not appear");
    expect(samples.text).toContain("scheduled omitted thread");
    expect(samples.text).toContain("committed omitted thread");
    expect(samples.text).toContain("completed older omitted thread");
    expect(collectClosingPageLedgerSources(ledger).action_states?.handles).toEqual(
      actions.map(({ id }) => `action:${id}`),
    );
  });

  it("renders relevant resolved open questions from the repository with state metadata", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const currentEntry = await writer.append({
      kind: "user_msg",
      content: "What should I ask about dinner now?",
    });
    const resolvedEntry = await writer.append({
      kind: "user_msg",
      content: "The mushroom dish worked out well.",
    });
    const resolvedQuestion: OpenQuestion = {
      ...makeOpenQuestion(createEpisodeId()),
      question: "Did the mushroom dish work out?",
      status: "resolved",
      resolution_evidence_stream_entry_ids: [resolvedEntry.id],
      resolution_note: "The user explicitly said the dish worked out well.",
      resolved_at: NOW_MS,
      last_touched: NOW_MS,
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      openQuestionsRepository: {
        findByHandles: () => [resolvedQuestion],
        countRuminations: () => 18,
        countByStatus: () => ({ open: 104, resolved: 238, abandoned: 75 }),
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(currentEntry.content),
      currentUserEntry: currentEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    expect(ledger.sections.find((section) => section.id === "open_questions")?.entries).toEqual([
      expect.objectContaining({
        id: `open_question:${resolvedQuestion.id}`,
        state: expect.stringContaining("resolved"),
        state_metadata: expect.objectContaining({
          disclosure_label: expect.objectContaining({
            disclosure_class: "self_private",
          }),
          resolution_note: "The user explicitly said the dish worked out well.",
          resolved_at: new Date(NOW_MS).toISOString(),
          resolution_evidence_stream_entry_ids: [resolvedEntry.id],
          // A closed row shows neither the counter nor the stamp, because the closing write zeroed
          // both. The note count is taken from the repository rather than the row, so it is the one
          // quantity on a closed question that still reports how much work the loop did on it.
          recorded_rumination_notes: 18,
        }),
      }),
    ]);
  });

  it("prints the open-question store population even when the section draws nothing", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-open-question-population-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const currentEntry = await writer.append({
      kind: "user_msg",
      content: "Nothing here matches any question I am carrying.",
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      openQuestionsRepository: {
        findByHandles: () => [],
        countRuminations: () => 0,
        countByStatus: () => ({ open: 104, resolved: 238, abandoned: 75 }),
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(currentEntry.content),
      currentUserEntry: currentEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEpisodes: [],
      retrievedEvidence: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const section = ledger.sections.find((entry) => entry.id === "open_questions");

    // The empty draw is the case this line exists for: both admissions can produce nothing while the
    // store holds hundreds, and a page showing only "No entries." is what a register of zero looks
    // like too. So the population has to survive the path that renders no rows at all.
    expect(section?.entries).toEqual([]);

    const rendered = renderSection(section!);

    expect(rendered).toContain("my open_questions store at this read: open 104, resolved 238");
    expect(rendered).toContain("abandoned 75");
    expect(rendered).toContain("No entries.");
    expect(rendered.indexOf("my open_questions store")).toBeLessThan(
      rendered.indexOf("No entries."),
    );
  });

  it("adds ISO and relative labels to open open-question metadata", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-open-question-recency-"));
    tempDirs.push(tempDir);
    const episodeId = createEpisodeId();
    const createdAt = NOW_MS - 4 * 60 * 60_000;
    const lastTouched = NOW_MS - 15 * 60_000;
    const question: OpenQuestion = {
      ...makeOpenQuestion(episodeId),
      created_at: createdAt,
      last_touched: lastTouched,
    };
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      turnId: "turn-open-question-recency",
      nowMs: NOW_MS,
      audienceEntityId: null,
      currentUserMessage: "Review open questions.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      openQuestions: [question],
      pendingCorrections: [],
    });

    expect(ledger.sections.find((section) => section.id === "open_questions")?.entries).toEqual([
      expect.objectContaining({
        id: `open_question:${question.id}`,
        state: expect.stringContaining("open"),
        state_metadata: expect.objectContaining({
          created_at: new Date(createdAt).toISOString(),
          created_relative_age: "4h ago",
          last_touched: new Date(lastTouched).toISOString(),
          last_touched_relative_age: "15m ago",
        }),
      }),
    ]);
  });

  it("explains the refusal fields once for the section, and only where a row carries them", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-open-question-refusal-"));
    tempDirs.push(tempDir);
    const refusedAt = NOW_MS - 2 * 60 * 60_000;
    const backoffUntil = NOW_MS + 60 * 60_000;
    const held: OpenQuestion = {
      ...makeOpenQuestion(createEpisodeId()),
      question: "Which question does the provider keep refusing?",
      consecutive_refusals: 3,
      last_rumination_attempt_outcome: "refused",
      last_rumination_attempt_at: refusedAt,
      refusal_backoff_until: backoffUntil,
    };
    const refusedOnce: OpenQuestion = {
      ...makeOpenQuestion(createEpisodeId()),
      question: "Which question was refused a single time?",
      consecutive_refusals: 1,
      last_rumination_attempt_outcome: "refused",
      last_rumination_attempt_at: refusedAt,
    };
    const untouched: OpenQuestion = {
      ...makeOpenQuestion(createEpisodeId()),
      question: "Which question has no offline pass reached?",
    };
    const buildSection = async (openQuestions: OpenQuestion[]) => {
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: { list: () => [] },
        openQuestionsRepository: {
          findByHandles: () => [],
          countRuminations: () => 0,
          countByStatus: () => ({ open: openQuestions.length, resolved: 0, abandoned: 0 }),
        },
        currentSessionTranscriptTokenBudget: 50_000,
      });
      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-open-question-refusal",
        nowMs: NOW_MS,
        audienceEntityId: null,
        currentUserMessage: "Review open questions.",
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        openQuestions,
        pendingCorrections: [],
      });

      return ledger.sections.find((section) => section.id === "open_questions")!;
    };

    const section = await buildSection([held, refusedOnce, untouched]);
    const rendered = renderSection(section);
    const metadataFor = (question: OpenQuestion) =>
      section.entries.find((entry) => entry.id === `open_question:${question.id}`)?.state_metadata;

    // Two rows carry refusal state and the page explains the fields once, after the population line.
    expect(rendered.split(OPEN_QUESTION_REFUSAL_STATE_NOTE)).toHaveLength(2);
    expect(section.framing?.text).toContain("my open_questions store at this read: open 3");
    expect(rendered).toContain(
      `framing: ${section.framing?.text} ${OPEN_QUESTION_REFUSAL_STATE_NOTE}\n`,
    );
    // The explanation is kept apart from the population line, keyed to the field it explains.
    expect(section.framing?.text).not.toContain(OPEN_QUESTION_REFUSAL_STATE_NOTE);
    expect(section.framing?.row_key_notes).toEqual({
      refusal_state: OPEN_QUESTION_REFUSAL_STATE_NOTE,
    });
    // The rows carry the values, as one object, and no prose of their own.
    expect(metadataFor(held)?.refusal_state).toEqual({
      consecutive_refusals: 3,
      last_rumination_attempt_outcome: "refused",
      last_rumination_attempt_at: new Date(refusedAt).toISOString(),
      last_rumination_attempt_relative_age: "2h ago",
      refusal_backoff_until: new Date(backoffUntil).toISOString(),
      refusal_backoff_until_relative: "in 1h",
    });
    expect(metadataFor(refusedOnce)?.refusal_state).toEqual({
      consecutive_refusals: 1,
      last_rumination_attempt_outcome: "refused",
      last_rumination_attempt_at: new Date(refusedAt).toISOString(),
      last_rumination_attempt_relative_age: "2h ago",
      refusal_backoff_until: null,
    });
    expect(metadataFor(untouched)).toBeDefined();
    expect(metadataFor(untouched)).not.toHaveProperty("refusal_state");
    // What reaches the page is that object, whole, inside the row's metadata.
    expect(rendered).toContain(
      `"refusal_state":${JSON.stringify(metadataFor(held)?.refusal_state)}`,
    );

    // Once the rows that carry the fields are off the page, as the page cut leaves it, the
    // explanation goes with them and the population line stays.
    const afterTheCut = renderSection({
      ...section,
      entries: section.entries.filter((entry) => entry.state_metadata?.refusal_state === undefined),
    });

    expect(afterTheCut).toContain(`framing: ${section.framing?.text}\n`);
    expect(afterTheCut).not.toContain(OPEN_QUESTION_REFUSAL_STATE_NOTE);
    expect(afterTheCut).not.toContain("refusal_state");
    // A section whose framing is only the explanation prints no framing line without such a row.
    const onlyTheNote = { text: "", row_key_notes: section.framing?.row_key_notes };

    expect(renderSection({ ...section, framing: onlyTheNote })).toContain(
      `framing: ${OPEN_QUESTION_REFUSAL_STATE_NOTE}\n`,
    );
    expect(
      renderSection({
        ...section,
        framing: onlyTheNote,
        entries: section.entries.filter(
          (entry) => entry.state_metadata?.refusal_state === undefined,
        ),
      }),
    ).not.toContain("framing:");

    // A page that assembled no such row keeps its population line and carries no explanation.
    const withoutRefusals = await buildSection([untouched]);

    expect(withoutRefusals.framing?.text).toContain("my open_questions store at this read: open 1");
    expect(withoutRefusals.framing).not.toHaveProperty("row_key_notes");
    expect(renderSection(withoutRefusals)).not.toContain(OPEN_QUESTION_REFUSAL_STATE_NOTE);

    // What serializes or sizes a section without rendering it reads the same resolved framing: the
    // explanation folded into the sentence where a row carries the field, gone where none does.
    const rowsWithoutRefusalState = section.entries.filter(
      (entry) => entry.state_metadata?.refusal_state === undefined,
    );

    expect(withRenderedFraming(section).framing).toEqual({
      text: `${section.framing?.text} ${OPEN_QUESTION_REFUSAL_STATE_NOTE}`,
    });
    expect(withRenderedFraming({ ...section, entries: rowsWithoutRefusalState }).framing).toEqual({
      text: section.framing?.text,
    });
    expect(withRenderedFraming(withoutRefusals)).toBe(withoutRefusals);
    // A framing that is only an explanation nobody is shown is no framing: nothing serialized,
    // and nothing in the size estimate that a section without framing would not have.
    const unshown = { ...section, framing: onlyTheNote, entries: [] };

    expect(withRenderedFraming(unshown)).not.toHaveProperty("framing");
    expect(estimateLedgerTokens([unshown])).toBe(0);
    expect(estimateLedgerTokens([{ ...section, framing: onlyTheNote }])).toBeGreaterThan(
      estimateLedgerTokens([
        { ...section, framing: onlyTheNote, entries: rowsWithoutRefusalState },
      ]),
    );
  });

  it("explains the refusal fields on the page as cut only when a kept row carries them", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-open-question-refusal-cut-"));
    tempDirs.push(tempDir);
    const QUESTION_COUNT = 12;
    const outcomes: boolean[] = [];

    // One refused question among twelve, tried in every position, through the real page cut. Which
    // rows the cut keeps is its own business; what must hold is that the explanation is on the page
    // exactly when a kept row carries the fields.
    for (let refusedIndex = 0; refusedIndex < QUESTION_COUNT; refusedIndex++) {
      const openQuestions: OpenQuestion[] = Array.from({ length: QUESTION_COUNT }, (_, index) => ({
        ...makeOpenQuestion(createEpisodeId()),
        question: `Short question number ${index} about one thing I have not settled yet?`,
        ...(index === refusedIndex
          ? {
              consecutive_refusals: 3,
              last_rumination_attempt_outcome: "refused" as const,
              last_rumination_attempt_at: NOW_MS - 2 * 60 * 60_000,
              refusal_backoff_until: NOW_MS + 60 * 60_000,
            }
          : {}),
      }));
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: { list: () => [] },
        openQuestionsRepository: {
          findByHandles: () => [],
          countRuminations: () => 0,
          countByStatus: () => ({ open: QUESTION_COUNT, resolved: 0, abandoned: 0 }),
        },
        currentSessionTranscriptTokenBudget: 50_000,
      });
      const built = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        turnId: "turn-open-question-refusal-cut",
        nowMs: NOW_MS,
        audienceEntityId: null,
        currentUserMessage: "Review open questions.",
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        openQuestions,
        pendingCorrections: [],
      });
      const assembled = built.sections.find((section) => section.id === "open_questions")!;
      const cut = compactEvidenceLedger(built).ledger.sections.find(
        (section) => section.id === "open_questions",
      )!;
      const keptRows = cut.entries.filter((entry) => entry.id.startsWith("open_question:"));
      const keptRefused = keptRows.some(
        (entry) => entry.state_metadata?.refusal_state !== undefined,
      );
      const rendered = renderSection(cut);

      // The cut dropped rows, or this test would not exercise it.
      expect(assembled.entries).toHaveLength(QUESTION_COUNT);
      expect(keptRows.length).toBeLessThan(QUESTION_COUNT);
      expect(rendered.split(OPEN_QUESTION_REFUSAL_STATE_NOTE)).toHaveLength(keptRefused ? 2 : 1);
      expect(rendered.includes('"refusal_state":')).toBe(keptRefused);
      outcomes.push(keptRefused);
    }

    // Both cases happened: the refused row was kept in some positions and cut in others.
    expect(new Set(outcomes)).toEqual(new Set([true, false]));
  });

  it("resolves semantic-only question provenance to stream citations without exposing node ids", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-semantic-question-"));
    tempDirs.push(tempDir);
    const source = await new StreamWriter({
      dataDir: tempDir,
      clock: new FixedClock(NOW_MS),
    }).append({ kind: "user_msg", content: "The source of a contradiction." });
    const episode = createEpisodeFixture({
      id: createEpisodeId(),
      source_stream_ids: [source.id],
    });
    const node = createSemanticNodeFixture({ source_episode_ids: [episode.id], archived: true });
    const missingNodeId = createSemanticNodeId();
    const question: OpenQuestion = {
      ...makeOpenQuestion(episode.id),
      source: "contradiction",
      related_episode_ids: [],
      related_semantic_node_ids: [node.id, node.id, missingNodeId],
      provenance: null,
    };
    const getNodes = vi.fn(async () => [node, null]);
    const getEpisodes = vi.fn(async () => [episode]);
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      semanticNodeRepository: { getMany: getNodes },
      episodicRepository: { getMany: getEpisodes },
      currentSessionTranscriptTokenBudget: 50_000,
    });
    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      nowMs: NOW_MS,
      currentUserMessage: "Review my questions.",
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      openQuestions: [question],
      pendingCorrections: [],
    });
    expect(getNodes).toHaveBeenCalledWith([node.id, missingNodeId], { includeArchived: true });
    expect(getEpisodes).toHaveBeenCalledWith([episode.id]);
    expect(
      ledger.sections.find((section) => section.id === "open_questions")?.entries[0],
    ).toMatchObject({ citations: [source.id], session_scope: "current_session" });
    const rendered = renderEvidenceLedger(
      compactEvidenceLedger(ledger, {
        targetTokens: 50_000,
        hardCapTokens: 60_000,
      }).ledger,
    );
    expect(rendered).toContain(`[citation: ${source.id}]`);
    expect(rendered).not.toContain(node.id);
    expect(rendered).not.toContain(missingNodeId);
    expect(rendered).not.toContain(episode.id);
  });

  it("includes old resolved open questions by handle before repository limits", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const currentEntry = await writer.append({
      kind: "user_msg",
      content: "What should I ask about dinner now?",
    });
    const resolvedEntry = await writer.append({
      kind: "user_msg",
      content: "The old mushroom question resolved positively.",
    });
    const db = openDatabase(join(tempDir, "open-questions.db"), {
      migrations: selfMigrations,
    });
    const repository = new OpenQuestionsRepository({
      db,
      clock: new FixedClock(NOW_MS),
    });

    try {
      for (let index = 0; index < 40; index += 1) {
        const decoy = repository.add({
          question: `Decoy resolved question ${index}?`,
          urgency: 1,
          provenance: { kind: "manual" },
          source: "user",
          created_at: NOW_MS - index,
          last_touched: NOW_MS - index,
        });

        repository.resolve(decoy.id, {
          resolution_evidence_stream_entry_ids: [createStreamEntryId()],
          resolution_note: "High-urgency decoy resolution.",
        });
      }

      const target = repository.add({
        question: "Did the old mushroom dish work out?",
        urgency: 0.01,
        provenance: { kind: "manual" },
        source: "user",
        created_at: NOW_MS - 100_000,
        last_touched: NOW_MS - 100_000,
      });
      const resolvedTarget = repository.resolve(target.id, {
        resolution_evidence_stream_entry_ids: [resolvedEntry.id],
        resolution_note: "The user said the old mushroom question resolved positively.",
      });
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: {
          list: () => [],
        },
        actionRepository: {
          list: () => [],
        },
        openQuestionsRepository: repository,
        currentSessionTranscriptTokenBudget: 50_000,
      });

      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: null,
        currentUserMessage: String(currentEntry.content),
        currentUserEntry: currentEntry,
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [],
        retrievedEpisodes: [],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });

      expect(ledger.sections.find((section) => section.id === "open_questions")?.entries).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            id: `open_question:${resolvedTarget.id}`,
            state: expect.stringContaining("resolved"),
          }),
        ]),
      );
    } finally {
      db.close();
    }
  });

  it("admits a closed open question through a semantic node on this page", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const currentEntry = await writer.append({
      kind: "user_msg",
      content: "Die beiden Aussagen über den Zeitplan passen nicht zusammen.",
    });
    const db = openDatabase(join(tempDir, "open-questions.db"), {
      migrations: selfMigrations,
    });
    const repository = new OpenQuestionsRepository({
      db,
      clock: new FixedClock(NOW_MS),
    });
    const node = makeSemanticNode({
      episodeId: createEpisodeId(),
      label: "Schedule claim",
    });

    try {
      const dismissed = repository.add({
        question: "Do the two schedule claims contradict each other?",
        urgency: 0.5,
        related_semantic_node_ids: [node.id, createSemanticNodeId()],
        source: "contradiction",
      });
      repository.abandon(dismissed.id, "stale_no_traction");
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: { list: () => [] },
        openQuestionsRepository: repository,
        currentSessionTranscriptTokenBudget: 50_000,
      });
      const build = (retrievedSemantic: RetrievedSemantic | null) =>
        builder.build({
          sessionId: DEFAULT_SESSION_ID,
          audienceEntityId: null,
          currentUserMessage: String(currentEntry.content),
          currentUserEntry: currentEntry,
          workingMemory: makeWorkingMemory(),
          applicableCommitments: [],
          retrievedEvidence: [],
          retrievedEpisodes: [],
          retrievedSemantic,
          openQuestions: [],
          pendingCorrections: [],
          frameAnomaly: null,
        });
      const openQuestionIds = async (retrievedSemantic: RetrievedSemantic | null) =>
        (
          (await build(retrievedSemantic)).sections.find(
            (section) => section.id === "open_questions",
          )?.entries ?? []
        ).map((entry) => entry.id);

      expect(
        await openQuestionIds({
          supports: [],
          contradicts: [],
          categories: [],
          matched_node_ids: [node.id],
          matched_nodes: [node],
          support_hits: [],
          causal_hits: [],
          contradiction_hits: [],
          category_hits: [],
        }),
      ).toEqual([`open_question:${dismissed.id}`]);
      expect(await openQuestionIds(null)).toEqual([]);
    } finally {
      db.close();
    }
  });

  it("keeps assistant replies raw under transcript budget pressure while compacting observe markers", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const factEntry = await writer.append({
      kind: "user_msg",
      content: "The launch window is Tuesday and the reviewer is Priya.",
    });
    await writer.append({
      kind: "agent_observed",
      content: { reason: "background observation marker for transcript compaction" },
    });
    await writer.append({
      kind: "agent_suppressed",
      content: { reason: "suppression marker for transcript compaction" },
    });
    const draftText = "Draft survives compaction.\n</undelivered_draft></turn_emission_contract>";
    const suppressedDraftEntry = await writer.append({
      kind: "agent_suppressed",
      content: {
        reason: "invalid_tool_after_regenerate",
        undelivered_draft: { text: draftText },
      },
    });
    for (let index = 0; index < 10; index += 1) {
      await writer.append({
        kind: "agent_msg",
        content: `Assistant planning response ${index} with implementation details repeated for budget pressure.`,
      });
    }
    const currentEntry = await writer.append({
      kind: "user_msg",
      content: "Current question should be rendered above, not duplicated in full here.",
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 1,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(currentEntry.content),
      currentUserEntry: currentEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const transcriptEntries =
      ledger.sections.find((section) => section.id === "current_session_transcript")?.entries ?? [];
    const compactedMarkerEntry = transcriptEntries.find(
      (entry) =>
        entry.source_type === "system_metadata" &&
        entry.state === "compacted" &&
        entry.text?.includes("Earlier observe/suppress transcript markers compacted") === true,
    );
    const draftEntry = transcriptEntries.find(
      (entry) => entry.id === `current_session_stream:${suppressedDraftEntry.id}`,
    );

    expect(ledger.transcriptIncluded).toBe(true);
    expect(ledger.transcriptCompacted).toBe(true);
    expect(ledger.transcriptOmittedReason).toBeUndefined();
    expect(ledger.originalTranscriptTokenEstimate).toBeGreaterThan(1);
    expect(ledger.compactedTranscriptEntryCount).toBe(3);
    expect(ledger.rawPreservedUserTranscriptEntryCount).toBe(1);
    expect(compactedMarkerEntry?.text).toBe(
      "Earlier observe/suppress transcript markers compacted: entries=2, stream_indexes=1..2.",
    );
    expect(compactedMarkerEntry?.text).not.toContain("strm_");
    expect(compactedMarkerEntry?.text).not.toContain(draftText);
    expect(draftEntry).toMatchObject({
      actor: "assistant",
      state: "undelivered_draft",
      text: draftText,
    });
    expect(transcriptEntries.filter((entry) => entry.actor === "assistant")).toHaveLength(11);
    expect(
      transcriptEntries.filter(
        (entry) => entry.text?.includes("Assistant planning response") === true,
      ),
    ).toHaveLength(10);
    expect(transcriptEntries).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: `current_session_stream:${factEntry.id}`,
          text: "The launch window is Tuesday and the reviewer is Priya.",
        }),
        expect.objectContaining({
          source_type: "system_metadata",
          state: "compacted",
          text: "Earlier observe/suppress transcript markers compacted: entries=2, stream_indexes=1..2.",
          omission_counts: { transcript_entries: 2 },
        }),
        expect.objectContaining({
          id: `current_session_stream:${suppressedDraftEntry.id}`,
          state: "undelivered_draft",
          text: draftText,
        }),
        expect.objectContaining({
          id: `current_session_compacted_current_user:${currentEntry.id}`,
          text: "Current user transcript duplicate compacted; full text is rendered in section 1 as current_user_message.",
          omission_counts: { duplicate_entries: 1 },
        }),
      ]),
    );
    expect(
      transcriptEntries.find(
        (entry) => entry.id === `current_session_compacted_current_user:${currentEntry.id}`,
      )?.text,
    ).not.toContain(currentEntry.id);
  });

  it("propagates assistant self-report persistence through episode and semantic ledger entries", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Does that prove you have qualia?",
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "The gap feels like a discontinuity with a remembered edge.",
      persistence_class: "assistant_self_report",
    });
    const episodeId = createEpisodeId();
    const matchedNode = makeSemanticNode({
      episodeId,
      label: "Verified qualia claim",
    });
    const supportNode = makeSemanticNode({
      episodeId,
      label: "Self-report support",
    });
    const supportEdge = makeSemanticEdge({
      fromNodeId: matchedNode.id,
      toNodeId: supportNode.id,
      episodeId,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [
        makeRetrievedEpisode({
          id: episodeId,
          narrative: "The earlier assistant self-report does not establish verified qualia.",
          sourceStreamIds: [assistantEntry.id],
          citationChain: [assistantEntry],
        }),
      ],
      retrievedSemantic: {
        supports: [supportNode],
        contradicts: [],
        categories: [],
        matched_node_ids: [matchedNode.id],
        matched_nodes: [matchedNode],
        support_hits: [
          {
            root_node_id: matchedNode.id,
            node: supportNode,
            edgePath: [supportEdge],
          },
        ],
        causal_hits: [],
        contradiction_hits: [],
        category_hits: [],
      },
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const allEntries = ledger.sections.flatMap((section) => section.entries);

    expect(allEntries.find((entry) => entry.id === `episode:${episodeId}`)).toMatchObject({
      persistence_class: "assistant_self_report",
    });
    expect(
      allEntries.find((entry) => entry.id === `semantic_node:${matchedNode.id}`),
    ).toMatchObject({
      persistence_class: "assistant_self_report",
    });
    expect(
      allEntries.find((entry) => entry.id === `semantic_node:${matchedNode.id}`)?.state_metadata,
    ).not.toHaveProperty("status");
    expect(
      allEntries.find((entry) => entry.id === `semantic_node:${supportNode.id}`),
    ).toMatchObject({
      persistence_class: "assistant_self_report",
    });
    expect(
      allEntries.find((entry) => entry.id === `semantic_edge:${supportEdge.id}`),
    ).toMatchObject({
      persistence_class: "assistant_self_report",
    });

    expect(userEntry.kind).toBe("user_msg");
  });

  it("surfaces correcting current-session evidence ahead of stale semantic shared state", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const correctionText = "Wait - we agreed on 3 nights in San Sebastian, not 4.";
    const lockedCorrectionText = "Locked: San Sebastian is 3 nights, not 4.";
    const userEntry = await writer.append({
      kind: "user_msg",
      content: correctionText,
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: lockedCorrectionText,
    });
    const staleEpisodeId = createEpisodeId();
    const staleNode = createSemanticNodeFixture({
      label: "Plan: 4 nights in San Sebastian",
      description: "Plan: 4 nights in San Sebastian.",
      source_episode_ids: [staleEpisodeId],
      created_at: NOW_MS - 100_000,
      updated_at: NOW_MS - 100_000,
      last_verified_at: NOW_MS - 100_000,
      status: "superseded",
      corrected_by: createSemanticNodeId(),
      superseded_at: NOW_MS,
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [],
      retrievedSemantic: {
        supports: [],
        contradicts: [],
        categories: [],
        matched_node_ids: [staleNode.id],
        matched_nodes: [staleNode],
        support_hits: [],
        causal_hits: [],
        contradiction_hits: [],
        category_hits: [],
      },
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const transcriptSection = ledger.sections.find(
      (section) => section.id === "current_session_transcript",
    );
    const semanticSection = ledger.sections.find((section) => section.id === "semantic_graph");
    const transcriptCorrection = transcriptSection?.entries.find(
      (entry) => entry.id === `current_session_stream:${userEntry.id}`,
    );
    const assistantCorrection = transcriptSection?.entries.find(
      (entry) => entry.id === `current_session_stream:${assistantEntry.id}`,
    );
    const staleSemantic = semanticSection?.entries.find(
      (entry) => entry.id === `semantic_node:${staleNode.id}`,
    );
    const rendered = renderEvidenceLedger(ledger) ?? "";
    const compactPlannerLedger = renderCompactPlannerLedger(ledger) ?? "";
    const transcriptHeader = "## 2. Current-Session Transcript";
    const semanticHeader = "## 10. Semantic Graph";
    const transcriptStart = rendered.indexOf(transcriptHeader);
    const semanticStart = rendered.indexOf(semanticHeader);
    expect(transcriptStart).toBeGreaterThanOrEqual(0);
    expect(semanticStart).toBeGreaterThanOrEqual(0);

    const transcriptEnd = rendered.indexOf("\n## ", transcriptStart + transcriptHeader.length);
    const semanticEnd = rendered.indexOf("\n## ", semanticStart + semanticHeader.length);
    const renderedTranscriptSection = rendered.slice(
      transcriptStart,
      transcriptEnd === -1 ? undefined : transcriptEnd,
    );
    const renderedSemanticSection = rendered.slice(
      semanticStart,
      semanticEnd === -1 ? undefined : semanticEnd,
    );

    expect(transcriptCorrection?.text).toContain("3 nights in San Sebastian");
    expect(assistantCorrection?.text).toContain("3 nights");
    expect(staleSemantic?.text).toContain("4 nights in San Sebastian");
    expect(staleSemantic?.text).toContain("[status=superseded");
    expect(staleSemantic?.state).toBe("superseded:proposition");
    expect(staleSemantic?.state_metadata).toMatchObject({
      status: "superseded",
      superseded_at: NOW_MS,
    });
    expect(staleSemantic?.text).not.toContain(staleNode.corrected_by);
    expect(transcriptCorrection?.trust_rank ?? 0).toBeGreaterThan(staleSemantic?.trust_rank ?? 0);
    expect(renderedTranscriptSection).toContain(correctionText);
    expect(renderedSemanticSection).toContain("Plan: 4 nights in San Sebastian");
    expect(semanticStart).toBeGreaterThan(transcriptStart);
    expect(compactPlannerLedger).toContain("3 nights in San Sebastian");
  });

  it("labels retrieved assistant self-report raw stream evidence", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "The gap feels like a discontinuity with a remembered edge.",
      persistence_class: "assistant_self_report",
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "What did you say earlier?",
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 1,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "raw-self-report",
          source: "raw_stream",
          text: String(assistantEntry.content),
          provenance: {
            streamIds: [assistantEntry.id],
          },
          recallIntentId: "intent-self-report",
          matchedTerms: [],
          score: 0.9,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const rawEntry = ledger.sections
      .find((section) => section.id === "retrieved_raw_stream_evidence")
      ?.entries.find((entry) => entry.id === "retrieved_stream:raw-self-report");
    const transcriptEntry = ledger.sections
      .find((section) => section.id === "current_session_transcript")
      ?.entries.find((entry) => entry.id === `current_session_stream:${assistantEntry.id}`);

    expect(ledger.transcriptIncluded).toBe(true);
    expect(ledger.transcriptCompacted).toBe(true);
    expect(transcriptEntry).toMatchObject({
      source_type: "current_session_stream",
      actor: "assistant",
      persistence_class: "assistant_self_report",
    });
    expect(rawEntry).toMatchObject({ persistence_class: "assistant_self_report" });

    expect(userEntry.kind).toBe("user_msg");
  });

  it("labels raw stream evidence scope only when every provenance handle resolves consistently", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const currentEntry = await writer.append({
      kind: "user_msg",
      content: "Current-session raw evidence.",
    });
    const priorEntry: StreamEntry = {
      id: createStreamEntryId(),
      timestamp: NOW_MS - 60_000,
      kind: "user_msg",
      content: "Prior-session raw evidence.",
      turn_status: "active",
      session_id: createSessionId(),
      compressed: false,
      sender_entity_id: null,
      reply_target_entity_id: null,
    };
    const unresolvedEntryId = createStreamEntryId();
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: {
        list: () => [],
      },
      actionRepository: {
        list: () => [],
      },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(currentEntry.content),
      currentUserEntry: currentEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "raw-all-current",
          source: "raw_stream",
          text: "all current",
          provenance: {
            streamIds: [currentEntry.id],
          },
          recallIntentId: "intent-current",
          matchedTerms: [],
          score: 0.9,
          scoreBreakdown: {},
        },
        {
          id: "raw-all-prior",
          source: "raw_stream",
          text: "all prior",
          provenance: {
            streamIds: [priorEntry.id],
          },
          recallIntentId: "intent-prior",
          matchedTerms: [],
          score: 0.8,
          scoreBreakdown: {},
        },
        {
          id: "raw-mixed",
          source: "raw_stream",
          text: "mixed",
          provenance: {
            streamIds: [currentEntry.id, priorEntry.id],
          },
          recallIntentId: "intent-mixed",
          matchedTerms: [],
          score: 0.7,
          scoreBreakdown: {},
        },
        {
          id: "raw-unresolved",
          source: "raw_stream",
          text: "unresolved",
          provenance: {
            streamIds: [unresolvedEntryId],
          },
          recallIntentId: "intent-unresolved",
          matchedTerms: [],
          score: 0.6,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [
        makeRetrievedEpisode({
          id: createEpisodeId(),
          narrative: "Prior source bridge.",
          sourceStreamIds: [priorEntry.id],
          citationChain: [priorEntry],
        }),
      ],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });
    const allEntries = ledger.sections.flatMap((section) => section.entries);

    // Builder keeps recalled raw evidence even when the session scan saw it.
    expect(
      allEntries.find((entry) => entry.id === "retrieved_stream:raw-all-current"),
    ).toMatchObject({ source_type: "current_session_stream", session_scope: "current_session" });
    expect(
      allEntries.find((entry) => entry.id === `current_session_stream:${currentEntry.id}`),
    ).toMatchObject({
      source_type: "current_session_stream",
      session_scope: "current_session",
      stream_index: 0,
    });
    expect(allEntries.find((entry) => entry.id === "retrieved_stream:raw-all-prior")).toMatchObject(
      {
        source_type: "prior_session_stream",
        session_scope: "prior_session",
      },
    );
    expect(allEntries.find((entry) => entry.id === "retrieved_stream:raw-mixed")).toMatchObject({
      source_type: "system_metadata",
      session_scope: "global",
    });
    expect(
      allEntries.find((entry) => entry.id === "retrieved_stream:raw-unresolved"),
    ).toMatchObject({
      source_type: "system_metadata",
      session_scope: "global",
    });
  });

  it.each(["raw_stream", "recent_raw_stream"] as const)(
    "preserves verbatim prior-session %s recall over derived evidence with the same provenance",
    async (source) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const streamId = createStreamEntryId();
      const verbatim = "昨日の約束は、金曜に確認することでした。";
      const builder = new EvidenceLedgerBuilder({
        createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
        relationalSlotRepository: { list: () => [] },
        actionRepository: { list: () => [] },
        currentSessionTranscriptTokenBudget: 50_000,
      });
      const ledger = await builder.build({
        sessionId: DEFAULT_SESSION_ID,
        nowMs: NOW_MS,
        audienceEntityId: null,
        currentUserMessage: "What did we agree?",
        workingMemory: makeWorkingMemory(),
        applicableCommitments: [],
        retrievedEvidence: [
          {
            id: "prior-verbatim",
            source,
            text: verbatim,
            provenance: { streamIds: [streamId] },
            streamEntrySessionId: createSessionId(),
            streamEntryKind: "user_msg",
            recallIntentId: "intent-prior",
            matchedTerms: [],
            score: 0.9,
            scoreBreakdown: {},
          },
        ],
        retrievedEpisodes: [
          makeRetrievedEpisode({
            id: createEpisodeId(),
            narrative: "A derived account of the agreement.",
            sourceStreamIds: [streamId],
            citationChain: [],
          }),
        ],
        retrievedSemantic: null,
        openQuestions: [],
        pendingCorrections: [],
        frameAnomaly: null,
      });
      expect(ledger.sections.find((section) => section.id === "episodes")?.entries).toHaveLength(1);

      const compacted = compactEvidenceLedger(ledger, {
        targetTokens: 20_000,
        hardCapTokens: 40_000,
      });
      const rawSection = compacted.ledger.sections.find(
        (section) => section.id === "retrieved_raw_stream_evidence",
      )!;
      expect(rawSection.entries).toEqual([
        expect.objectContaining({
          text: verbatim,
          session_scope: "prior_session",
          source_type: "prior_session_stream",
          actor: "user",
        }),
      ]);
      expect(renderSection(rawSection)).toContain(verbatim);
      expect(renderEvidenceLedger(compacted.ledger)).toContain(verbatim);
      expect(
        compacted.ledger.sections.find((section) => section.id === "episodes")?.entries,
      ).toEqual([]);
      expect(compacted.traceSummary.dedupedEntryCount).toBe(1);
    },
  );

  it("retains retrieved raw stream evidence for later cap-aware compaction", async () => {
    // Keep both candidates here; compaction folds raw evidence only after it
    // knows which transcript rows survived the tail cap.
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Transcript-covered evidence.",
    });
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "raw-duplicate",
          source: "raw_stream",
          text: String(userEntry.content),
          provenance: { streamIds: [userEntry.id] },
          recallIntentId: "intent-dup",
          matchedTerms: [],
          score: 0.9,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    const transcriptEntry = ledger.sections
      .find((section) => section.id === "current_session_transcript")
      ?.entries.find((entry) => entry.id === `current_session_stream:${userEntry.id}`);
    const retrievedEntry = ledger.sections
      .find((section) => section.id === "retrieved_raw_stream_evidence")
      ?.entries.find((entry) => entry.id === "retrieved_stream:raw-duplicate");

    expect(transcriptEntry).toBeDefined();
    expect(retrievedEntry).toBeDefined();
  });

  it("excludes all catch-up batch source ids from transcript duplication", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const priorUserEntry = await writer.append({
      kind: "user_msg",
      content: "Earlier context remains transcript evidence.",
    });
    const assistantEntry = await writer.append({
      kind: "agent_msg",
      content: "Earlier assistant context remains transcript evidence.",
    });
    const batchEntryA = await writer.append({
      kind: "user_msg",
      content: "First pending batch message.",
    });
    const batchEntryB = await writer.append({
      kind: "user_msg",
      content: "Second pending batch message.",
    });
    const laterQueuedEntry = await writer.append({
      kind: "user_msg",
      content: "Later queued message remains separate transcript evidence.",
    });
    const batchMessages: readonly HydratedInboundMessage[] = [batchEntryA, batchEntryB].map(
      (entry) => ({
        id: entry.id,
        session_id: entry.session_id,
        entry_index: entry.entry_index ?? 0,
        timestamp: entry.timestamp,
        kind: "user_msg" as const,
        content: String(entry.content),
        sender_entity_id: entry.sender_entity_id,
      }),
    );
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });
    const bridgeEpisodeId = createEpisodeId();

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: renderInboundBatch({ entries: batchMessages }),
      currentUserEntry: batchEntryA,
      currentUserEntries: [batchEntryA, batchEntryB],
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [],
      retrievedEpisodes: [
        makeRetrievedEpisode({
          id: bridgeEpisodeId,
          narrative: "A multi-stream episode bridges earlier and queued transcript evidence.",
          sourceStreamIds: [priorUserEntry.id, assistantEntry.id, laterQueuedEntry.id],
          citationChain: [priorUserEntry, assistantEntry, laterQueuedEntry],
        }),
      ],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    const currentUserMessage = ledger.sections.find(
      (section) => section.id === "current_user_message",
    )?.entries[0];
    const transcriptEntries =
      ledger.sections.find((section) => section.id === "current_session_transcript")?.entries ?? [];
    const compacted = compactEvidenceLedger(ledger, {
      targetTokens: 20_000,
      hardCapTokens: 40_000,
    });
    const compactedTranscriptEntries =
      compacted.ledger.sections.find((section) => section.id === "current_session_transcript")
        ?.entries ?? [];

    expect(currentUserMessage?.text).toContain("First pending batch message.");
    expect(currentUserMessage?.text).toContain("Second pending batch message.");
    expect(transcriptEntries.map((entry) => entry.id)).toEqual([
      `current_session_stream:${priorUserEntry.id}`,
      `current_session_stream:${assistantEntry.id}`,
      `current_session_stream:${laterQueuedEntry.id}`,
    ]);
    expect(
      transcriptEntries.some(
        (entry) =>
          entry.id === `current_session_stream:${batchEntryA.id}` ||
          entry.id === `current_session_stream:${batchEntryB.id}`,
      ),
    ).toBe(false);
    expect(compactedTranscriptEntries.map((entry) => entry.id)).toEqual([
      `current_session_stream:${priorUserEntry.id}`,
      `current_session_stream:${assistantEntry.id}`,
      `current_session_stream:${laterQueuedEntry.id}`,
    ]);
    expect(
      compactedTranscriptEntries.find(
        (entry) => entry.id === `current_session_stream:${assistantEntry.id}`,
      )?.text,
    ).toBe("Earlier assistant context remains transcript evidence.");
  });

  it("keeps retrieved raw stream evidence whose stream id is not in the transcript", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const writer = new StreamWriter({
      dataDir: tempDir,
      sessionId: DEFAULT_SESSION_ID,
      clock: new FixedClock(NOW_MS),
    });
    const userEntry = await writer.append({
      kind: "user_msg",
      content: "Transcript message.",
    });
    const otherStreamId = createStreamEntryId();
    const builder = new EvidenceLedgerBuilder({
      createStreamReader: (sessionId) => new StreamReader({ dataDir: tempDir, sessionId }),
      relationalSlotRepository: { list: () => [] },
      actionRepository: { list: () => [] },
      currentSessionTranscriptTokenBudget: 50_000,
    });

    const ledger = await builder.build({
      sessionId: DEFAULT_SESSION_ID,
      audienceEntityId: null,
      currentUserMessage: String(userEntry.content),
      currentUserEntry: userEntry,
      workingMemory: makeWorkingMemory(),
      applicableCommitments: [],
      retrievedEvidence: [
        {
          id: "raw-other",
          source: "raw_stream",
          text: "non-transcript text",
          provenance: { streamIds: [otherStreamId] },
          recallIntentId: "intent-other",
          matchedTerms: [],
          score: 0.7,
          scoreBreakdown: {},
        },
      ],
      retrievedEpisodes: [],
      retrievedSemantic: null,
      openQuestions: [],
      pendingCorrections: [],
      frameAnomaly: null,
    });

    expect(
      ledger.sections
        .find((section) => section.id === "retrieved_raw_stream_evidence")
        ?.entries.find((entry) => entry.id === "retrieved_stream:raw-other"),
    ).toBeDefined();
  });
});
