import { createOfflineTestHarness } from "../../../offline/test-support.js";
import { createIdentityEventsListForCognitionTool } from "../../../tools/internal/identity-events-list.js";
import { openQuestionResolutionIdentity } from "../../../memory/self/resolution-corrections.js";
import { publicMemoryDisclosureLabel } from "../../../memory/common/disclosure-label.js";
import { describe, expect, it } from "vitest";
import { makeAutobiographicalPeriod } from "../../../test-support/factories/memory.js";

import type { CommitmentRecord } from "../../../memory/commitments/index.js";
import { memoryDisclosurePayloadFields } from "../../../memory/common/disclosure-serializers.js";
import {
  memoryDisclosureLabelMetadata,
  selfPrivateMemoryDisclosureLabel,
} from "../../../memory/common/disclosure-label.js";
import {
  goalBlockStateFields,
  legacyUnknownGoalBlock,
  type GoalBlockRecord,
} from "../../../memory/self/goal-blocks.js";
import { pendingActionResolutionId } from "../../../memory/working/index.js";
import {
  buildCompactPlannerLedgerPrompt,
  type EvidenceLedger,
  type EvidenceLedgerEntry,
} from "../../evidence-ledger/index.js";
import {
  DEFAULT_SESSION_ID,
  createCommitmentId,
  createCreatorDirectiveId,
  createEntityId,
  createExecutiveStepId,
  createGoalId,
  createObservedEventId,
  createRelationalSlotId,
  createSelfDecisionEventId,
  createSessionId,
  createStreamEntryId,
  createTraitId,
  createValueId,
  entityIdHelpers,
  type EntityId,
} from "../../../util/ids.js";
import type { DeliberationContext, SelfSnapshotGoal } from "../types.js";
import { formatAutonomyTriggerContext } from "../../autonomy-trigger.js";
import { OUTBOUND_POST_TOOL_NAME } from "../../../tools/internal/outbound-post-name.js";
import {
  formatSelfDecisionActs,
  SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
} from "../../../memory/self-decisions/index.js";
import { buildBaseSystemPrompt } from "./system-prompt.js";
import {
  buildCompactPlannerSystemPrompt,
  COMPACT_PLANNER_TARGET_TOKENS,
  headTailPlannerExcerpt,
  PLANNER_GOAL_TARGET_TOKENS,
  PLANNER_LIVED_EXPERIENCE_TARGET_TOKENS,
  renderGoalDigest,
} from "./planner-context.js";

const NOW_MS = Date.UTC(2026, 7, 13, 0, 0, 0);
const GOAL_DIGEST_TAG = "borg_planner_goal_digest";
const GOAL_INDEX_TAG = "goal_index";
const GOAL_WAKE_EVENT_ID = "synthetic-goal-wake";

function goal(description: string, overrides: Partial<SelfSnapshotGoal> = {}): SelfSnapshotGoal {
  return {
    id: createGoalId(),
    description,
    terminal_condition: `Complete ${description}`,
    priority: 5,
    parent_goal_id: null,
    status: "active",
    progress_notes: "Initial progress",
    last_progress_ts: NOW_MS - 2 * 60 * 60_000,
    created_at: NOW_MS - 2 * 24 * 60 * 60_000,
    target_at: NOW_MS + 3 * 24 * 60 * 60_000,
    audience_entity_id: null,
    owner_entity_id: null,
    provenance: { kind: "manual" },
    ...overrides,
  };
}

function commitment(
  directive: string,
  overrides: Partial<CommitmentRecord> = {},
): CommitmentRecord {
  return {
    id: createCommitmentId(),
    type: "promise",
    kind: "assistant_commitment",
    enforcement_class: "advisory",
    critical_domain: null,
    directive_family: "planner_context_test",
    closure_pressure_relevance: "neutral",
    directive,
    priority: 5,
    made_to_entity: null,
    restricted_audience: null,
    about_entity: null,
    committed_by_entity_id: null,
    provenance: { kind: "manual" },
    source_stream_entry_ids: [createStreamEntryId()],
    created_at: NOW_MS - 24 * 60 * 60_000,
    updated_at: NOW_MS - 24 * 60 * 60_000,
    expires_at: null,
    expired_at: null,
    revoked_at: null,
    revoked_reason: null,
    revoke_provenance: null,
    superseded_by: null,
    canonicalized_by_artifact_entry_id: null,
    last_reinforced_at: NOW_MS - 60 * 60_000,
    ...overrides,
  };
}

function evidenceLedger(recentLivedExperienceEntries: EvidenceLedgerEntry[] = []): EvidenceLedger {
  return {
    sections: [],
    audienceStanding: {
      recentLivedExperienceEntries,
      renderRecentLivedExperience: false,
      observedEventIntrospectionEntries: [],
      commitmentEntries: [],
      relationalEntries: [],
    },
    transcriptIncluded: false,
    transcriptCompacted: false,
    originalTranscriptTokenEstimate: 0,
    compactedTranscriptEntryCount: 0,
    rawPreservedUserTranscriptEntryCount: 0,
    estimatedTokens: 0,
  };
}

function context(overrides: Partial<DeliberationContext> = {}): DeliberationContext {
  return {
    sessionId: DEFAULT_SESSION_ID,
    nowMs: NOW_MS,
    userMessage: "Please think this through.",
    perception: {
      entities: [],
      mode: "reflective",
      affectiveSignal: { valence: 0, arousal: 0, dominant_emotion: null },
      temporalCue: null,
    },
    retrievalResult: [],
    workingMemory: {
      session_id: DEFAULT_SESSION_ID,
      turn_counter: 4,
      hot_entities: [],
      pending_actions: [],
      pending_social_attribution: null,
      pending_trait_attribution: null,
      suppressed: [],
      mood: null,
      pending_procedural_attempts: [],
      discourse_state: { stop_until_substantive_content: null },
      mode: "reflective",
      updated_at: NOW_MS,
    },
    selfSnapshot: { values: [], goals: [], traits: [] },
    evidenceLedger: evidenceLedger(),
    ...overrides,
  };
}

function build(inputContext: DeliberationContext) {
  return buildCompactPlannerSystemPrompt({
    context: inputContext,
    staticPrefix: "STATIC_HEAD_SENTINEL",
    compactPlannerLedger: null,
  });
}

function allSystemText(result: ReturnType<typeof build>): string {
  return result.system.map((block) => block.text).join("\n\n");
}

it("renders structural degradation for the planner without changing retrieval confidence", () => {
  const input = context({
    retrievalDegradations: [{ subsystem: "recall_expansion", reason: "provider detail" }],
  });
  const before = structuredClone(input.retrievalConfidence);
  const prompt = allSystemText(build(input));
  expect(prompt).toContain(
    '<borg_retrieval_status>{"degraded":true,"subsystems":["recall_expansion"]}</borg_retrieval_status>',
  );
  expect(prompt).not.toContain("provider detail");
  expect(input.retrievalConfidence).toEqual(before);
  expect(allSystemText(build(context()))).not.toContain("<borg_retrieval_status>");
});

function contactRow(
  entityId: EntityId,
  displayName: string,
  occurredAt: number,
  overrides: Partial<NonNullable<DeliberationContext["counterpartLastContacts"]>[number]> = {},
): NonNullable<DeliberationContext["counterpartLastContacts"]>[number] {
  const sessionId = createSessionId();
  return {
    entityId,
    displayName,
    theirLastMessage: {
      occurredAt,
      sessionId,
      audienceEntityId: entityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    },
    myLastMessage: {
      occurredAt: occurredAt - 1_000,
      sessionId,
      audienceEntityId: entityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    },
    myLaterTurnWithoutReply: {
      occurredAt: occurredAt + 1_000,
      sessionId,
      audienceEntityId: entityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    },
    disclosureLabel: selfPrivateMemoryDisclosureLabel([entityId]),
    ...overrides,
  };
}

// More rows than the section's cap, each with a name at the excerpt limit: the section's high-water cost.
function highWaterContactRows(
  displayName: string,
): NonNullable<DeliberationContext["counterpartLastContacts"]> {
  return Array.from({ length: 22 }, (_, index) =>
    contactRow(createEntityId(), displayName, NOW_MS - index),
  );
}

function taggedBlock(text: string, tag: string): string {
  return text.match(new RegExp(`<${tag}(?:\\s[^>]*)?>[\\s\\S]*?</${tag}>`))?.[0] ?? "";
}

// The planner's autonomy_trigger block as the trigger bounding rendered it, before XML escaping.
function plannerAutonomyTriggerText(
  trigger: NonNullable<DeliberationContext["autonomyTrigger"]>,
): string {
  return taggedBlock(
    allSystemText(build(context({ turnOrigin: "autonomous", autonomyTrigger: trigger }))),
    "autonomy_trigger",
  )
    .replace(/^<autonomy_trigger[^>]*>/, "")
    .replace(/<\/autonomy_trigger>$/, "")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&amp;", "&");
}

// The block from its first domain note on; the anchor must be there for a comparison to mean anything.
function autonomyTriggerNotes(text: string): string {
  const start = text.indexOf("\nnote on");
  expect(start).toBeGreaterThan(0);
  return text.slice(start);
}

// The rendered payload object: it opens after "payload:" and closes at the first unindented brace.
function autonomyTriggerPayload(text: string) {
  const start = text.indexOf("payload:\n") + "payload:\n".length;
  return JSON.parse(text.slice(start, text.indexOf("\n}", start) + 2));
}

function goalBlockStateFromRow(row: string) {
  const encoded = / block_state="([^"]*)"/.exec(row)?.[1];
  expect(encoded).toBeDefined();
  return JSON.parse(
    encoded!
      .replaceAll("&quot;", '"')
      .replaceAll("&lt;", "<")
      .replaceAll("&gt;", ">")
      .replaceAll("&amp;", "&"),
  );
}

function entityMembership(text: string, entityIds: readonly string[]): string[] {
  return entityIds.filter((entityId) => text.includes(entityId)).sort();
}

function profileContext(
  entityId: ReturnType<typeof createEntityId>,
  index: number,
  freeText = `profile-${index}`,
): NonNullable<DeliberationContext["participantProfiles"]>[number] {
  return {
    entityId,
    displayName: freeText,
    role: index === 0 ? "speaker" : "participant",
    profile: {
      entity_id: entityId,
      trust: 0.5,
      attachment: 0.4,
      communication_style: freeText,
      shared_history_summary: freeText,
      last_interaction_at: NOW_MS - index * 60_000,
      interaction_count: index + 1,
      commitment_count: index,
      sentiment_history: [],
      notes: freeText,
      created_at: NOW_MS - 100_000,
      updated_at: NOW_MS,
    },
  };
}

function relationalSlot(
  entityId: ReturnType<typeof createEntityId>,
  freeText: string,
): NonNullable<DeliberationContext["relationalSlots"]>[number] {
  return {
    id: createRelationalSlotId(),
    subject_entity_id: entityId,
    slot_key: freeText,
    value: freeText,
    state: "contested",
    evidence_stream_entry_ids: [createStreamEntryId()],
    contradicted_by_stream_entry_ids: [createStreamEntryId()],
    alternate_values: [{ value: freeText, evidence_stream_entry_ids: [createStreamEntryId()] }],
    created_at: NOW_MS - 100_000,
    updated_at: NOW_MS,
  };
}

function creatorDirective(
  index: number,
  canonicalFact: string,
): NonNullable<DeliberationContext["creatorDirectiveBriefing"]>["directives"][number] {
  return {
    renderMode: "content",
    kind: "subject_fact",
    subjectKind: "entity",
    subjectLabel: `subject-${index}`,
    semanticSlot: null,
    semanticValue: null,
    canonicalFact,
    operationalDirective: null,
    mentionPolicy: "answer_if_asked",
    priority: 1_000 - index,
    createdAt: NOW_MS + index,
  };
}

function rowIds(text: string, tag: "goal" | "c"): string[] {
  return [...text.matchAll(new RegExp(`<${tag} i="([^"]+)"`, "g"))]
    .map((match) => match[1]!)
    .sort();
}

function selfClosingRows(text: string, tag: string): string[] {
  return [...text.matchAll(new RegExp(`<${tag} [^\n]*?/>`, "g"))].map((match) => match[0]);
}

function livedEntry(input: {
  id: string;
  kind: string;
  occurredAt: number;
  text: string;
  outcomeReference?: string;
  decisionActs?: string;
  disclosureClass?: "public" | "self_private" | "sensitive";
  originAudienceEntityIds?: readonly EntityId[];
  stance?: string;
  beliefEffect?: string;
}): EvidenceLedgerEntry {
  const disclosureClass = input.disclosureClass ?? "self_private";
  return {
    id: input.id,
    source_type: "system_metadata",
    session_scope: "global",
    actor: "system",
    trust_rank: 70,
    text: input.text,
    value: input.kind,
    state: "active",
    state_metadata: {
      lived_experience_kind: input.kind,
      occurred_at: input.occurredAt,
      ...(input.stance === undefined ? {} : { stance: input.stance }),
      ...(input.beliefEffect === undefined ? {} : { belief_effect: input.beliefEffect }),
      ...(input.decisionActs === undefined ? {} : { decision_acts: input.decisionActs }),
      disclosure_label: {
        disclosure_class: disclosureClass,
        origin_audience_entity_ids: [...(input.originAudienceEntityIds ?? [])],
        private_to_entity_ids: [],
        public_to_entity_ids: [],
      },
    },
    ...(input.outcomeReference === undefined
      ? {}
      : {
          planner_metadata: {
            decision_outcome_ref: input.outcomeReference,
            decision_summary: input.text,
            decision_rationale: null,
          },
        }),
    taint: "none",
  };
}

describe("compact planner context", () => {
  it.each([
    null,
    {
      shown_episodes: 3,
      omitted_episodes: 5,
      window_rule: "newest_contiguous_suffix" as const,
      limiting_bound: "maxPromptTokens" as const,
    },
  ])("preserves latest-pass coverage outside the planner narrative excerpt: %j", (coverage) => {
    const text = allSystemText(
      build(
        context({
          selfSnapshot: {
            values: [],
            goals: [],
            traits: [],
            currentPeriod: makeAutobiographicalPeriod({
              narrative: "Narrative. ".repeat(400),
              narrative_coverage: coverage,
            }),
          },
        }),
      ),
    );
    const period = taggedBlock(text, "current_period");
    expect(period).toContain(
      coverage === null
        ? "<coverage>Latest narration pass input: coverage unknown.</coverage>"
        : "<coverage>Latest narration pass input: newest 3 episodes shown (contiguous suffix, chronological order); 5 earlier episodes omitted; limiting bound: maxPromptTokens.</coverage>",
    );
    expect(period).not.toContain("Narrative. ".repeat(200));
    expect(period.indexOf("</narrative>")).toBeLessThan(period.indexOf("<coverage>"));
  });
  it("renders the structurally available outbound action in the turn-local autonomous surface", () => {
    const outboundContext = {
      maxPostsPerWindow: 3,
      maxPostsPerTargetPerWindow: 1,
      remainingPostsInWindow: 2,
      windowMs: 86_400_000,
      targets: [
        {
          session_id: createSessionId(),
          source_type: "peerlink",
          label: "Kira",
          audience_label: "Kira",
          audience_entity_id: null,
          conversation_kind: "dm" as const,
          participation_policy: "active" as const,
          authorization: "config" as const,
        },
      ],
    };
    const withAction = build(
      context({
        turnOrigin: "autonomous",
        autonomousOutbound: outboundContext,
        autonomousFinalizerToolMenu: [
          { name: OUTBOUND_POST_TOOL_NAME, menuSummary: "Structurally available." },
        ],
      }),
    );

    expect(withAction.system[2]?.text).toContain(
      '<borg_directed_outbound_instruction mode="action_available">',
    );
    expect(withAction.system[2]?.text).toContain("target_session_id");
    expect(withAction.system[0]?.text).not.toContain("borg_directed_outbound_instruction");
    expect(withAction.system[1]?.text).not.toContain("borg_directed_outbound_instruction");

    const withoutAction = build(
      context({
        turnOrigin: "autonomous",
        autonomousOutbound: outboundContext,
        autonomousFinalizerToolMenu: [],
      }),
    );
    expect(allSystemText(withoutAction)).not.toContain("borg_directed_outbound_instruction");
  });

  it("marks only the final static-head block for one-hour caching and preserves block order", () => {
    const planner = build(context());

    expect(planner.system).toHaveLength(3);
    expect(planner.system[0]?.cache_control).toEqual({ type: "ephemeral", ttl: "1h" });
    expect(planner.system[1]?.cache_control).toBeUndefined();
    expect(planner.system[2]?.cache_control).toBeUndefined();
    expect(planner.system[0]?.text).toContain("STATIC_HEAD_SENTINEL");
    expect(planner.system[0]?.text).toContain("<borg_planner_pass_contract>");
    expect(planner.system[1]?.text).toContain("<borg_planner_self_digest");
    expect(planner.system[2]?.text).toContain("<borg_planner_turn_state>");
    expect(planner.system.flatMap((block) => block.cache_control ?? [])).toHaveLength(1);

    expect(planner.traceSummary.variant).toBe("compact");
    expect(planner.traceSummary.sections.static_head?.chars).toBe(planner.system[0]?.text.length);
    expect(planner.traceSummary.totalChars).toBe(allSystemText(planner).length);
  });

  it("keeps global goal and commitment membership invariant when the audience changes", () => {
    const alice = createEntityId();
    const bob = createEntityId();
    const goals = [
      goal("Global goal\nwith a second source line"),
      goal("Alice-scoped goal", { audience_entity_id: alice }),
      goal("Bob-scoped goal", { audience_entity_id: bob }),
    ];
    const commitments = [
      commitment("Global promise."),
      commitment("Promise made to Alice.", { made_to_entity: alice }),
      commitment("Bob-private boundary.", { restricted_audience: bob }),
    ];
    const executiveFocus = {
      selected_goal: goals[2]!,
      selected_score: null,
      candidates: goals.map((candidate, index) => ({
        goal_id: candidate.id,
        goal: candidate,
        score: 10 - index,
        components: {
          priority: candidate.priority,
          deadline_pressure: 0,
          context_fit: 0,
          progress_debt: 0,
        },
        reason: "global executive ranking",
      })),
      threshold: 0,
      score_basis: {
        score_context: "turn_selection" as const,
        deadline_lookahead_ms: 1,
        progress_debt_stale_ms: 1,
      },
    };
    const throwingEntityRepository = {
      get: () => {
        throw new Error("compact planner builders must not read repositories");
      },
    } as unknown as DeliberationContext["entityRepository"];
    const shared = {
      selfSnapshot: { values: [], goals, traits: [] },
      applicableCommitments: commitments,
      executiveFocus,
      entityRepository: throwingEntityRepository,
    };
    const aliceText = allSystemText(
      build(context({ ...shared, audience: "Alice", audienceEntityId: alice })),
    );
    const bobText = allSystemText(
      build(context({ ...shared, audience: "Bob", audienceEntityId: bob })),
    );

    expect(rowIds(aliceText, "goal")).toEqual(goals.map((entry) => entry.id).sort());
    expect(rowIds(bobText, "goal")).toEqual(goals.map((entry) => entry.id).sort());
    expect(rowIds(aliceText, "c")).toEqual(commitments.map((entry) => entry.id).sort());
    expect(rowIds(bobText, "c")).toEqual(commitments.map((entry) => entry.id).sort());
    expect(aliceText).toContain('s="active"');
    expect(aliceText).toContain('ca="2d ago"');
    expect(aliceText).toContain('x="10.0000"');
    expect(aliceText).toContain('d="Global goal with a second source line" />');
  });

  it("renders goal and commitment fields as lightweight single-line rows", () => {
    const alice = createEntityId();
    const counterparty = createEntityId();
    const indexedGoal = goal("Keep the plan legible", {
      owner_entity_id: alice,
      counterparty_entity_id: counterparty,
      record_version: 7,
    });
    const executiveFocus = {
      selected_goal: indexedGoal,
      selected_score: null,
      candidates: [
        {
          goal_id: indexedGoal.id,
          goal: indexedGoal,
          score: 9,
          components: { priority: 5, deadline_pressure: 1, context_fit: 2, progress_debt: 3 },
          reason: "Highest global score",
        },
      ],
      threshold: 0,
      score_basis: {
        score_context: "turn_selection" as const,
        deadline_lookahead_ms: 1,
        progress_debt_stale_ms: 1,
      },
    };
    const rendered = allSystemText(
      build(
        context({
          selfSnapshot: { values: [], goals: [indexedGoal], traits: [] },
          executiveFocus,
          applicableCommitments: [
            commitment("Keep the first line.\nKeep the second line.", { made_to_entity: alice }),
          ],
        }),
      ),
    );
    const goalRow = selfClosingRows(rendered, "goal")[0]!;
    const detailRow = selfClosingRows(rendered, "goal_detail")[0]!;
    const commitmentRow = selfClosingRows(rendered, "c")[0]!;

    expect(goalRow.length).toBeLessThanOrEqual(250);
    expect(goalRow).toContain(`i="${indexedGoal.id}"`);
    expect(goalRow).toContain('s="active"');
    expect(goalRow).toContain('x="9.0000"');
    expect(goalRow).toContain(`cp="${counterparty}"`);
    expect(goalRow).toContain('dc="relationship_private"');
    expect(goalRow).toContain(`oa="${alice}"`);
    expect(goalRow).toContain(`pt="${alice}"`);
    expect(goalRow).toContain('pub="none"');
    expect(detailRow).toContain('tc="Complete Keep the plan legible"');
    expect(detailRow).toContain(`cp="${counterparty}"`);
    expect(detailRow).toContain('sp="5.0000"');
    expect(detailRow).not.toContain("\n");
    // The write counter is the only witness a goal row has: the table stores no
    // last-written stamp, so ca/pa cannot report that a stored field was edited.
    expect(detailRow).toContain('rv="7"');
    // Detail-only on purpose. The index carries one row per goal against a tight
    // section budget, so widening rv into it is a budget decision, not a rename.
    expect(goalRow).not.toContain("rv=");
    expect(
      commitmentRow.length - "Keep the first line.&#10;Keep the second line.".length,
    ).toBeLessThanOrEqual(400);
    expect(commitmentRow).toContain(`to="${alice}"`);
    expect(commitmentRow).toContain('dc="relationship_private"');
    expect(commitmentRow).toContain('d="Keep the first line.&#10;Keep the second line."');
    expect(commitmentRow).not.toContain("\n");
    expect(rendered).toContain("i=id, s=status, ca=created_age");
    expect(rendered).toContain(
      "cp is the participant the responsibility runs toward, not an owner or audience",
    );
    expect(rendered).toContain(
      "absent means no counterparty recorded: either none was named, or the row was written before the field existed (compare cat with 2026-09-04T16:32Z)",
    );
    expect(rendered).toContain("ec=enforcement_class");
  });

  it("keeps the sign of forward-looking stamps that deadline pressure keys on", () => {
    const future = goal("Ship the thing", { target_at: NOW_MS + 3 * 24 * 60 * 60_000 });
    const past = goal("Shipped the thing", { target_at: NOW_MS - 3 * 24 * 60 * 60_000 });
    const untargeted = goal("Never due", { target_at: null });
    const rendered = allSystemText(
      build(
        context({
          selfSnapshot: { values: [], goals: [future, past, untargeted], traits: [] },
          applicableCommitments: [
            commitment("Expires later", { expires_at: NOW_MS + 6 * 60 * 60_000 }),
          ],
        }),
      ),
    );
    const rowFor = (id: string): string =>
      selfClosingRows(rendered, "goal").find((row) => row.includes(`i="${id}"`))!;

    // A future target must not render as an age: the clamp at zero would print "~0s ago",
    // which is indistinguishable from a target that just passed and reads as the most
    // urgent value on the page while meaning the opposite.
    expect(rowFor(future.id)).toContain('ta="in 3d"');
    expect(rowFor(past.id)).toContain('ta="3d ago"');
    expect(rowFor(untargeted.id)).toContain('ta="unknown"');
    expect(rendered).not.toContain('ta="~0s ago"');
    expect(selfClosingRows(rendered, "c")[0]!).toContain('xa="in 6h"');
  });

  it("renders every authority directive in one line while keeping structural payloads exact", () => {
    const payload = `DIRECTIVE_HEAD_${"&".repeat(2_000)}_DIRECTIVE_TAIL`;
    const directives: NonNullable<DeliberationContext["creatorDirectiveBriefing"]>["directives"] = [
      ...Array.from({ length: 15 }, (_, index) => creatorDirective(index, `${index}:${payload}`)),
      {
        renderMode: "private",
        privateKind: "knowledge",
        kind: "subject_fact",
        subjectKind: "entity",
        subjectLabel: "private-subject",
        semanticSlot: null,
        semanticValue: null,
        canonicalFact: `PRIVATE_KNOWLEDGE_HEAD_${"k".repeat(2_000)}_PRIVATE_KNOWLEDGE_TAIL`,
        mentionPolicy: "only_if_topic_raised",
        priority: 500,
        createdAt: NOW_MS,
      },
      {
        renderMode: "private",
        privateKind: "operation",
        kind: "response_policy",
        operationalDirective: `PRIVATE_OPERATION_HEAD_${"o".repeat(2_000)}_PRIVATE_OPERATION_TAIL`,
        priority: 400,
        createdAt: NOW_MS,
      },
      {
        renderMode: "boundary",
        priority: 300,
        createdAt: NOW_MS,
      },
    ];
    const planner = build(
      context({
        creatorDirectiveBriefing: { directives },
      }),
    );
    const text = taggedBlock(allSystemText(planner), "borg_planner_authority_context");
    const rows = selfClosingRows(text, "d");

    expect(text).toContain('directives_total_for_current_audience="18"');
    expect(text).toContain('directives_rendered="18"');
    expect(text).toContain('<creator_directive_index rows_total_for_current_audience="18"');
    expect(text).toContain('rows_omitted_after_current_audience_scope="0"');
    expect(text).toContain(
      "rows_omitted_after_current_audience_scope counts only rows dropped after that scoping, by truncation or budget; no path here drops rows, so it reads zero on every turn. It is never a count of the directives the scope removed, and that count is deliberately not disclosed to this audience; a zero there says nothing about how many exist outside it.",
    );
    expect(rows).toHaveLength(18);
    expect(rows.map((row) => row.match(/i="([^"]+)"/)?.[1])).toEqual(
      Array.from({ length: 18 }, (_, index) => `cd_${index + 1}`),
    );
    expect(rows.every((row) => !row.includes("\n"))).toBe(true);
    expect(text).toContain("DIRECTIVE_HEAD_");
    expect(text).toContain("_DIRECTIVE_TAIL");
    expect(text).toContain("[ELIDED]");
    expect(text).toContain('sc="c" k="sf" dh="a" sps="not_captured" sk="entity"');
    expect(text).toContain('sl="subject-0"');
    expect(text).toContain('mp="answer_if_asked" pk="cf" px="h:');
    expect(text).toContain('sc="pk" k="sf" dh="pk" sps="not_captured"');
    expect(text).toContain('mp="only_if_topic_raised" pk="cf"');
    expect(text).toContain('sc="po" k="rp" dh="po" sps="not_captured"');
    expect(text).toContain('pk="op"');
    expect(text).toContain('sc="b" k="db" dh="b" sps="not_captured"');
    expect(text).toContain('pk="bp"');
    expect(text.match(/<omitted_count>0<\/omitted_count>/g)).toHaveLength(1);
    expect(planner.traceSummary.sections.authority_and_directives).toMatchObject({
      rowCount: 18,
      truncationCount: 16,
      omissionCount: 0,
    });
    expect(
      planner.traceSummary.sections.authority_and_directives?.estimatedTokens,
    ).toBeLessThanOrEqual(4_000);
  });

  it("keeps the empty directive index count explicitly audience-relative", () => {
    const rendered = taggedBlock(
      allSystemText(build(context({ creatorDirectiveBriefing: null }))),
      "borg_planner_authority_context",
    );

    expect(rendered).toContain(
      '<creator_directive_index status="none" complete_for_current_audience="true" rows_total_for_current_audience="0" rows_omitted_after_current_audience_scope="0" />',
    );
    expect(selfClosingRows(rendered, "d")).toHaveLength(0);
  });

  it("keys exact authority payloads on structural kind and renders every captured scope field", () => {
    const creatorId = createEntityId();
    const allowedId = createEntityId();
    const excludedId = createEntityId();
    const directiveId = createCreatorDirectiveId();
    const operation = `OPERATION_HEAD_${"o".repeat(1_000)}_OPERATION_TAIL`;
    const rendered = allSystemText(
      build(
        context({
          creatorDirectiveBriefing: {
            directives: [
              {
                renderMode: "content",
                kind: "response_policy",
                subjectKind: "entity",
                subjectLabel: "subject",
                semanticSlot: "public_name",
                semanticValue: "slot value that must not select the fact lane",
                canonicalFact: null,
                operationalDirective: operation,
                mentionPolicy: "never_mention",
                priority: 9,
                createdAt: NOW_MS,
                scope: {
                  directiveId,
                  createdByEntityId: creatorId,
                  sourceSessionId: DEFAULT_SESSION_ID,
                  contentScope: "allow_list",
                  allowedEntityIds: [allowedId],
                  excludedEntityIds: [excludedId],
                  subjectMayKnow: null,
                  mentionPolicy: "never_mention",
                  deniedAudienceBehavior: "render_boundary_when_relevant",
                  activationScope: "all_except",
                  activationAllowedEntityIds: [],
                  activationExcludedEntityIds: [excludedId],
                },
              },
            ],
          },
        }),
      ),
    );
    const row = selfClosingRows(rendered, "d")[0]!;

    expect(row).toContain('k="rp"');
    expect(row).toContain('pk="op"');
    expect(row).toContain(`px="f:${operation.length}/${operation.length}"`);
    expect(row).toContain(`v="${operation}"`);
    expect(row).not.toContain("[ELIDED]");
    expect(row).toContain('sps="exact"');
    expect(row).toContain(`di="${directiveId}"`);
    expect(row).toContain(`cb="${creatorId}"`);
    expect(row).toContain(`os="${DEFAULT_SESSION_ID}"`);
    expect(row).toContain('cs="allow_list"');
    expect(row).toContain(`ae="${allowedId}"`);
    expect(row).toContain(`xe="${excludedId}"`);
    expect(row).toContain('smk="null"');
    expect(row).toContain('mp="never_mention"');
    expect(row).toContain('dab="render_boundary_when_relevant"');
    expect(row).toContain('as="all_except"');
    expect(row).toContain('aae="none"');
    expect(row).toContain(`axe="${excludedId}"`);
  });

  it("lets the complete authority structural floor overflow instead of dropping rows", () => {
    const planner = build(
      context({
        creatorDirectiveBriefing: {
          directives: Array.from({ length: 150 }, (_, index) => creatorDirective(index, "x")),
        },
      }),
    );
    const text = taggedBlock(allSystemText(planner), "borg_planner_authority_context");

    expect(text).toContain('directives_total_for_current_audience="150"');
    expect(text).toContain('directives_rendered="150"');
    expect(selfClosingRows(text, "d")).toHaveLength(150);
    expect(text.match(/<omitted_count>0<\/omitted_count>/g)).toHaveLength(1);
    expect(planner.traceSummary.sections.authority_and_directives).toMatchObject({
      rowCount: 150,
      truncationCount: 0,
      omissionCount: 0,
    });
    expect(planner.traceSummary.sections.authority_and_directives?.estimatedTokens).toBeGreaterThan(
      4_000,
    );
  });

  it("matches legacy profile and relational entity membership for each assembled audience context", () => {
    const alice = createEntityId();
    const bob = createEntityId();
    const entityIds = [alice, bob];
    const participantProfiles = entityIds.map((entityId, index) =>
      profileContext(entityId, index, entityId),
    );
    const activeParticipants = participantProfiles.map(({ entityId, displayName, role }) => ({
      entityId,
      displayName,
      role,
    }));
    const relationalSlots = entityIds.map((entityId, index) =>
      relationalSlot(entityId, `relationship.slot.${index}`),
    );

    for (const audienceEntityId of entityIds) {
      const assembled = context({
        audienceEntityId,
        activeParticipants,
        participantProfiles,
        relationalSlots,
      });
      const compact = allSystemText(build(assembled));
      const legacy = buildBaseSystemPrompt(assembled, {
        retrievalContextBudget: 1_000,
        semanticContextBudget: 1_000,
        nowMs: NOW_MS,
      });

      expect(
        entityMembership(taggedBlock(compact, "borg_planner_audience_profile_digest"), entityIds),
      ).toEqual(entityMembership(taggedBlock(legacy, "borg_audience_profile"), entityIds));
      expect(
        entityMembership(taggedBlock(compact, "borg_planner_relational_digest"), entityIds),
      ).toEqual(entityMembership(taggedBlock(legacy, "relational_slot_constraints"), entityIds));
    }
  });

  it("renders each counterpart's last message both ways with its sessions, cap and label", () => {
    const entities = Array.from({ length: 22 }, () => createEntityId());
    const contacts = entities.map((entityId, index) =>
      contactRow(entityId, `name ${index}`, NOW_MS - index * 60_000, {
        ...(index === 1 ? { myLaterTurnWithoutReply: null } : {}),
        ...(index === 2 ? { theirLastMessage: null } : {}),
      }),
    );
    const otherSession = createSessionId();
    contacts[3] = {
      ...contacts[3]!,
      myLastMessage: { ...contacts[3]!.myLastMessage!, sessionId: otherSession },
    };
    contacts[4] = {
      ...contacts[4]!,
      myLaterTurnWithoutReply: {
        ...contacts[4]!.myLaterTurnWithoutReply!,
        sourceStreamEntryIds: [],
      },
    };
    const block = taggedBlock(
      allSystemText(build(context({ counterpartLastContacts: contacts }))),
      "borg_planner_counterpart_last_contact",
    );
    const rows = block
      .split("\n")
      .map((line) => line.trimStart())
      .filter((line) => line.startsWith("<contact_row "));
    const first = contacts[0]!;
    const second = contacts[1]!;
    const minute = (occurredAt: number) => `${new Date(occurredAt).toISOString().slice(0, 16)}Z`;

    expect(block).toContain('rows_total="22" cap="20" omitted="2"');
    expect(rows.map((row) => / entity_id="([^"]+)"/.exec(row)?.[1])).toEqual(entities.slice(0, 20));
    expect(rows[0]).toBe(
      `<contact_row entity_id="${first.entityId}" name="name 0" session="${first.theirLastMessage!.sessionId}" theirs_at="${minute(first.theirLastMessage!.occurredAt)}" mine_at="${minute(first.myLastMessage!.occurredAt)}" no_reply_turn_at="${minute(first.myLaterTurnWithoutReply!.occurredAt)}" no_reply_turn_record="${first.myLaterTurnWithoutReply!.sourceStreamEntryIds[0]}" dc="self_private" oa="${first.entityId}" pt="${first.entityId}" pub="none" />`,
    );
    // A row without a no-reply turn renders as it did before records were carried.
    expect(rows[1]).toBe(
      `<contact_row entity_id="${second.entityId}" name="name 1" session="${second.theirLastMessage!.sessionId}" theirs_at="${minute(second.theirLastMessage!.occurredAt)}" mine_at="${minute(second.myLastMessage!.occurredAt)}" dc="self_private" oa="${second.entityId}" pt="${second.entityId}" pub="none" />`,
    );
    expect(rows[2]).toContain('theirs_at="none" mine_at=');
    expect(rows[3]).not.toContain(" session=");
    expect(rows[3]).toContain(`mine_session="${otherSession}"`);
    expect(rows[3]).toContain(`theirs_session="${contacts[3]!.theirLastMessage!.sessionId}"`);
    expect(rows[4]).toContain(
      `no_reply_turn_at="${minute(contacts[4]!.myLaterTurnWithoutReply!.occurredAt)}" dc=`,
    );
    expect(rows[4]).not.toContain("no_reply_turn_record");
    expect(block).toContain(
      "no_reply_turn_record is the stream record that ended that turn; tool.stream.get on it shows how the turn ended",
    );

    const empty = taggedBlock(
      allSystemText(build(context())),
      "borg_planner_counterpart_last_contact",
    );
    expect(empty).toBe(
      '<borg_planner_counterpart_last_contact rows_total="0" cap="20" omitted="0">\n</borg_planner_counterpart_last_contact>',
    );
  });

  it("marks the last-contact section unavailable when its read failed, not as zero contacts", () => {
    const block = taggedBlock(
      allSystemText(build(context({ counterpartLastContacts: null }))),
      "borg_planner_counterpart_last_contact",
    );

    expect(block).toContain('<borg_planner_counterpart_last_contact status="read_failed">');
    expect(block).toContain("The last-contact read failed on this turn");
    expect(block).not.toContain("rows_total");
  });

  it("aggregates repeated decision derivations structurally and keeps firings separate", () => {
    const acts = "tool.openQuestions.resolve(oq_aaaaaaaaaaaaaaaa)";
    const newestId = "selfdec_aaaaaaaaaaaaaaaa";
    const unlabeledDerivation = livedEntry({
      id: "decision_unlabeled",
      kind: "self_decision_introspection",
      occurredAt: NOW_MS - 3_000,
      text: "An older derivation without disclosure metadata.",
      outcomeReference: "goal_aaaaaaaaaaaaaaaa",
    });
    delete unlabeledDerivation.state_metadata?.disclosure_label;
    const entries = [
      unlabeledDerivation,
      livedEntry({
        id: "decision_old",
        kind: "self_decision_introspection",
        occurredAt: NOW_MS - 2_000,
        text: "First wording for the settled outcome.",
        outcomeReference: "goal_aaaaaaaaaaaaaaaa",
        disclosureClass: "public",
        stance: "claim",
        beliefEffect: "introduced",
        decisionActs: acts,
      }),
      livedEntry({
        id: newestId,
        kind: "self_decision_introspection",
        occurredAt: NOW_MS - 1_000,
        text: "Different wording from the later derivation.",
        outcomeReference: "goal_aaaaaaaaaaaaaaaa",
        disclosureClass: "sensitive",
        stance: "correction",
        beliefEffect: "revised",
        decisionActs: "none",
      }),
      livedEntry({
        id: "density",
        kind: "self_decision_density",
        occurredAt: NOW_MS,
        text: "Twenty autonomous reflections fired today.",
      }),
    ];
    const text = allSystemText(build(context({ evidenceLedger: evidenceLedger(entries) })));

    expect(text.match(/<decision_row /g)).toHaveLength(1);
    expect(text).toContain(`<decision_row id="${newestId}"`);
    expect(text).toContain('outcome_ref="goal_aaaaaaaaaaaaaaaa"');
    expect(text).toContain('derivation_count="3"');
    expect(text).toContain("Different wording from the later derivation.");
    expect(text).not.toContain("First wording for the settled outcome.");
    expect(text).toContain('disclosure="disclosure_class=unknown');
    expect(text).toContain('category="firing_volume" kind="self_decision_density"');
    expect(text).toContain('<decision_acts derivation="1">unrecorded</decision_acts>');
    expect(text).toContain(`<decision_acts derivation="2">${acts}</decision_acts>`);
    expect(text).toContain('<decision_acts derivation="3">none</decision_acts>');
    expect(text).toContain(
      `derivation_order="1:decision_unlabeled:2026-08-12T23:59:57.000Z:none:stance=none:belief_effect=none|2:decision_old:2026-08-12T23:59:58.000Z:none:stance=claim:belief_effect=introduced|3:${newestId}:2026-08-12T23:59:59.000Z:none:stance=correction:belief_effect=revised"`,
    );
  });

  it("combines repeated decision origins in chronology rather than reverse-lexical id order", () => {
    const oldestOrigin = entityIdHelpers.parse("ent_zzzzzzzzzzzzzzzz");
    const newestOrigin = entityIdHelpers.parse("ent_aaaaaaaaaaaaaaaa");
    const entries = [
      livedEntry({
        id: "decision_zzzzzzzzzzzzzzzz",
        kind: "self_decision_introspection",
        occurredAt: NOW_MS - 2_000,
        text: "Oldest derivation.",
        outcomeReference: "goal_chronological_origin",
        disclosureClass: "sensitive",
        originAudienceEntityIds: [oldestOrigin],
      }),
      livedEntry({
        id: "decision_aaaaaaaaaaaaaaaa",
        kind: "self_decision_introspection",
        occurredAt: NOW_MS - 1_000,
        text: "Newest derivation.",
        outcomeReference: "goal_chronological_origin",
        disclosureClass: "sensitive",
        originAudienceEntityIds: [newestOrigin],
      }),
    ];

    const text = allSystemText(build(context({ evidenceLedger: evidenceLedger(entries) })));

    expect(text).toContain(`origin_audience=${oldestOrigin},${newestOrigin}`);
    expect(text).not.toContain(`origin_audience=${newestOrigin},${oldestOrigin}`);
  });

  it("prioritizes structural open loops and expands the lived budget on autonomous turns", () => {
    const outbound = ["attempt-one", "attempt-two"].map(
      (id, index) =>
        ({
          id,
          source_type: "assistant_stream",
          session_scope: "global",
          actor: "assistant",
          trust_rank: 80,
          text: `outbound ${index}`,
          occurred_at: NOW_MS - index,
          stream_index: 20 + index,
          state_metadata: { source_kind: "outbound_attempt", outcome: "unknown" },
        }) as EvidenceLedgerEntry,
    );
    outbound.push(
      {
        id: "attempt-failed",
        source_type: "assistant_stream",
        session_scope: "global",
        actor: "assistant",
        trust_rank: 80,
        text: "failed outbound",
        occurred_at: NOW_MS - 3,
        stream_index: 23,
        state_metadata: { source_kind: "outbound_attempt", outcome: "failed" },
      } as EvidenceLedgerEntry,
      {
        id: "attempt-succeeded",
        source_type: "assistant_stream",
        session_scope: "global",
        actor: "assistant",
        trust_rank: 80,
        text: "completed outbound",
        occurred_at: NOW_MS - 4,
        stream_index: 24,
        state_metadata: { source_kind: "outbound_attempt", outcome: "succeeded" },
      } as EvidenceLedgerEntry,
      {
        id: "attempt-not-made",
        source_type: "assistant_stream",
        session_scope: "global",
        actor: "assistant",
        trust_rank: 80,
        text: "skipped outbound",
        occurred_at: NOW_MS - 5,
        stream_index: 25,
        state_metadata: {
          source_kind: "outbound_attempt",
          status: "not_attempted",
          outcome: "failed",
        },
      } as EvidenceLedgerEntry,
    );
    const source = context({
      turnOrigin: "autonomous",
      workingMemory: {
        ...context().workingMemory,
        pending_actions: [
          { description: "unfinished reach", next_action: "wait", created_at: NOW_MS - 500 },
        ],
      },
      evidenceLedger: {
        ...evidenceLedger(),
        sections: [
          { id: "autobiographical_recall", label: "Autobiographical recall", entries: outbound },
        ],
        audienceStanding: {
          ...evidenceLedger().audienceStanding!,
          recentLivedExperienceEntries: Array.from({ length: 12 }, (_, index) =>
            livedEntry({
              id: `completed-${index}`,
              kind: "cross_session_activity",
              occurredAt: NOW_MS - 10_000 - index,
              text: `completed ${index}`,
            }),
          ),
        },
      } as EvidenceLedger,
    });
    const rendered = build(source);
    const lived = rendered.system.map((block) => block.text).join("\n");

    expect(lived).toContain('autonomous_open_loop_priority="true"');
    expect(lived).toContain('target_tokens="8000"');
    expect(lived.match(/<open_loop_row /g)).toHaveLength(4);
    expect(lived).toContain('id="attempt-one" kind="outbound_attempt"');
    expect(lived).toContain('id="attempt-two" kind="outbound_attempt"');
    expect(lived).toContain(
      'id="attempt-failed" kind="outbound_attempt" status="attempted" outcome="failed"',
    );
    expect(lived).not.toContain('id="attempt-succeeded"');
    expect(lived).not.toContain('id="attempt-not-made"');
    expect(lived.match(/<activity_row /g)).toHaveLength(4);
    expect(lived.indexOf("<open_loops ")).toBeLessThan(lived.indexOf("<firings_and_activity "));
  });

  it("reserves intention slots, rotates overflow, and reports origins and omissions", () => {
    const origin = createSessionId();
    const audience = createEntityId();
    const pending = Array.from({ length: 12 }, (_, i) => ({
      pending_action_id: `pact_${String(i).padStart(16, "0")}`,
      session_id: origin,
      description: `後で確認 ${i}`,
      next_action: null,
      audience_entity_id: audience,
      ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel([audience])),
    }));
    const source = context({
      turnOrigin: "autonomous",
      pendingActionProjection: { actions: pending, degraded: [], completed_pending_cleanup: [] },
      evidenceLedger: {
        ...evidenceLedger(),
        sections: [
          {
            id: "autobiographical_recall",
            label: "Recall",
            entries: Array.from(
              { length: 25 },
              (_, i) =>
                ({
                  id: `outbound:${i}`,
                  source_type: "assistant_stream",
                  session_scope: "global",
                  actor: "assistant",
                  trust_rank: 80,
                  text: "waiting",
                  state_metadata: { source_kind: "outbound_attempt", outcome: "unknown" },
                }) as EvidenceLedgerEntry,
            ),
          },
        ],
      } as EvidenceLedger,
    });
    const texts = [0, 1].map((turn_counter) =>
      allSystemText(build({ ...source, workingMemory: { ...source.workingMemory, turn_counter } })),
    );
    for (const text of texts) {
      expect(text.match(/<open_loop_row /g)).toHaveLength(20);
      expect(text.match(/kind="working_intent"/g)).toHaveLength(5);
      expect(text).toContain('working_intents_omitted="7"');
      expect(text).toContain(`session_id="${origin}"`);
      expect(text).toContain(`origin_audience=${audience}`);
    }
    expect(texts[0]).toContain(`pending_action_id="${pending[0]!.pending_action_id}"`);
    expect(texts[1]).not.toContain(`pending_action_id="${pending[0]!.pending_action_id}"`);
    expect(texts[1]).toContain(`pending_action_id="${pending[5]!.pending_action_id}"`);
  });

  it.each(["rollback", "completion"])(
    "presents a pending intention with its %s marker and disclosure label",
    (phase) => {
      const sessionId = createSessionId();
      const pendingActionId = "pact_0000000000000000";
      const actionId = pendingActionResolutionId({
        session_id: sessionId,
        pending_action_id: pendingActionId,
      });
      const text = allSystemText(
        build(
          context({
            turnOrigin: "autonomous",
            pendingActionProjection: {
              actions: [
                {
                  session_id: sessionId,
                  pending_action_id: pendingActionId,
                  description: "確認を再開",
                  next_action: null,
                  audience_entity_id: null,
                  ...(phase === "rollback"
                    ? { restored_from_action: { action_id: actionId, turn_id: "aborted-wake" } }
                    : {
                        completing_action: {
                          action_id: actionId,
                          turn_id: "pending-wake",
                          phase: "provisional" as const,
                        },
                      }),
                  ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel([])),
                },
              ],
              degraded: [],
              completed_pending_cleanup: [],
            },
          }),
        ),
      );
      expect(text).toContain(
        phase === "rollback"
          ? `restored_from_action_id="${actionId}" rollback_turn_id="aborted-wake"`
          : `completing_action_id="${actionId}" completion_turn_id="pending-wake"`,
      );
      if (phase === "completion") expect(text).toContain('status="completion_pending"');
      expect(text).toContain("確認を再開");
      expect(text).toContain("self_private");
    },
  );

  it("names each lane's cap and its own omission, and caps completed activity lower on a wake", () => {
    const completed = Array.from({ length: 12 }, (_, index) =>
      livedEntry({
        id: `completed-${index}`,
        kind: "cross_session_activity",
        occurredAt: NOW_MS - 10_000 - index,
        text: `completed ${index}`,
      }),
    );
    const lane = (planner: ReturnType<typeof build>, tag: string) => {
      const opening = taggedBlock(allSystemText(planner), "borg_planner_lived_experience_digest")
        .split("\n")
        .find((line) => line.trimStart().startsWith(`<${tag} `));
      return {
        cap: Number(opening?.match(/ cap="(\d+)"/)?.[1]),
        omitted: Number(opening?.match(/ omitted="(\d+)"/)?.[1]),
      };
    };

    const conversational = build(context({ evidenceLedger: evidenceLedger(completed) }));
    const wake = build(
      context({ turnOrigin: "autonomous", evidenceLedger: evidenceLedger(completed) }),
    );

    // The cap is the whole cause of the short lane: rendered saturates it, and
    // omitted is that lane's own residue rather than the digest-wide total.
    const conversationalActivity = lane(conversational, "firings_and_activity");
    const wakeActivity = lane(wake, "firings_and_activity");
    expect(wakeActivity.cap).toBeLessThan(conversationalActivity.cap);
    expect(allSystemText(conversational).match(/<activity_row /g)).toHaveLength(
      conversationalActivity.cap,
    );
    expect(allSystemText(wake).match(/<activity_row /g)).toHaveLength(wakeActivity.cap);
    expect(conversationalActivity.omitted).toBe(completed.length - conversationalActivity.cap);
    expect(wakeActivity.omitted).toBe(completed.length - wakeActivity.cap);

    // The lane a wake widens is the not-done one, and decisions are origin-stable.
    expect(lane(wake, "open_loops").cap).toBeGreaterThan(wakeActivity.cap);
    expect(lane(conversational, "open_loops").cap).toBeNaN();
    expect(lane(wake, "decisions").cap).toBe(lane(conversational, "decisions").cap);
    expect(lane(conversational, "decisions").omitted).toBe(0);

    // The open-loop lane is never queried off an autonomous turn, so a count
    // there would be reporting an unrun query as an empty result. The wake page
    // prints a real 0 for the same nothing; the conversational one must not.
    expect(allSystemText(conversational)).toContain('open_loop_rows_total="not_drawn"');
    expect(allSystemText(wake)).toContain('open_loop_rows_total="0"');

    // Both origins emit the attribute, so the un-drawn case is a value and never
    // an absence. Prose describing that case must key on the value being
    // non-numeric: promising a missing attribute would describe a render neither
    // origin produces, and a reader taking it literally would look for the slot
    // to be gone, find it present, and have to invent what the third state is.
    const openingLine = (planner: ReturnType<typeof build>) =>
      taggedBlock(allSystemText(planner), "borg_planner_lived_experience_digest").split("\n")[0] ??
      "";
    for (const planner of [conversational, wake]) {
      expect(openingLine(planner)).toMatch(/\bopen_loop_rows_total="[^"]+"/);
    }
    const laneProse = taggedBlock(
      allSystemText(conversational),
      "borg_planner_lived_experience_digest",
    )
      .split("\n")
      .filter((line) => line.trim().startsWith("<lane_budget>"));
    expect(laneProse).toHaveLength(1);
    expect(laneProse[0]).toContain(
      "a non-numeric value there means the lane was never queried and is not a count of zero",
    );

    // Same totals, different aggregate: the trailing count sums lane residues,
    // so it moves with the caps and with which lanes were drawn at all.
    const aggregate = (planner: ReturnType<typeof build>) =>
      Number(
        taggedBlock(allSystemText(planner), "borg_planner_lived_experience_digest").match(
          /<omitted_count>(\d+)<\/omitted_count>/,
        )?.[1],
      );
    expect(aggregate(conversational)).toBe(conversationalActivity.omitted);
    expect(aggregate(wake)).toBe(wakeActivity.omitted);
    expect(aggregate(wake)).toBeGreaterThan(aggregate(conversational));
  });

  it("pins the wake page's mechanism prose against the conversational page's", () => {
    // Only the conversational render of this digest is reachable to a reader who
    // cannot see a wake page, and only it is held in a prompt-surface fixture.
    // Rather than invent a width for the un-watched render, derive it: every
    // sentence readable on the watched page must appear verbatim on the wake
    // page, and the wake page may carry exactly one line that cannot be read
    // from the other side. Wake-only prose then has to be added deliberately.
    const laneTags = ["open_loops", "decisions", "firings_and_activity", "omitted_count"];
    const prose = (planner: ReturnType<typeof build>) =>
      taggedBlock(allSystemText(planner), "borg_planner_lived_experience_digest")
        .split("\n")
        .filter((line) => /^ {2}</.test(line))
        .map((line) => line.trim())
        .filter(
          (line) =>
            !laneTags.some(
              (tag) =>
                line.startsWith(`<${tag}>`) ||
                line.startsWith(`<${tag} `) ||
                line.startsWith(`</${tag}>`),
            ),
        );

    const conversational = prose(build(context({})));
    const wake = prose(build(context({ turnOrigin: "autonomous" })));

    expect(conversational.length).toBeGreaterThan(0);
    for (const line of conversational) expect(wake).toContain(line);

    const wakeOnly = wake.filter((line) => !conversational.includes(line));
    expect(wakeOnly).toHaveLength(1);
    expect(wakeOnly[0]?.startsWith("<autonomous_selection_policy>")).toBe(true);

    // Byte-symmetry is not truth. A line carried by both pages is the same
    // bytes on both, so any rendered value it quotes is being asserted on a
    // page where that value may not be what renders beside it -- and the pin
    // above passes an unscoped assertion exactly as it passes a scoped one.
    // Derive the hazard from the renders instead of naming it: every opening
    // attribute whose value moves with the origin is a slot the two pages
    // disagree about, and shared prose may quote neither side's reading of
    // one. Describing the branch stays open; asserting one side of it in prose
    // both sides carry does not. Only the origin-conditional line, which is
    // rendered on the page it describes, may quote that page's value.
    const openingAttributes = (planner: ReturnType<typeof build>) => {
      const opening =
        taggedBlock(allSystemText(planner), "borg_planner_lived_experience_digest").split(
          "\n",
        )[0] ?? "";
      return new Map<string, string>(
        [...opening.matchAll(/([a-z_]+)="([^"]*)"/g)].map((match) => [
          match[1] as string,
          match[2] as string,
        ]),
      );
    };
    const conversationalAttributes = openingAttributes(build(context({})));
    const wakeAttributes = openingAttributes(build(context({ turnOrigin: "autonomous" })));
    const originVaryingValues = [
      ...new Set([...conversationalAttributes.keys(), ...wakeAttributes.keys()]),
    ]
      .filter((name) => conversationalAttributes.get(name) !== wakeAttributes.get(name))
      .flatMap((name) => [conversationalAttributes.get(name), wakeAttributes.get(name)])
      .filter((value): value is string => value !== undefined && value.length > 0);

    expect(originVaryingValues).toContain("not_drawn");
    for (const line of conversational.filter((entry) => wake.includes(entry))) {
      for (const value of originVaryingValues) {
        expect(line).not.toMatch(
          new RegExp(`(^|[^\\w-])${value.replaceAll(/[.*+?^${}()|[\]\\-]/g, "\\$&")}([^\\w-]|$)`),
        );
      }
    }
  });

  it("combines disclosure fail-closed when the same open loop has two structural sources", () => {
    const questionId = "oq_open_loop";
    const source = context({
      turnOrigin: "autonomous",
      openQuestionsContext: [
        {
          id: questionId,
          question: "What remains unfinished?",
          status: "open",
          urgency: 0.5,
          source: "user",
          audience_entity_id: null,
          goal_id: null,
          created_at: NOW_MS - 2_000,
          last_touched: NOW_MS - 1_000,
          resolution_note: null,
          resolved_at: null,
          abandoned_reason: null,
          provenance: { kind: "manual" },
          disclosure_label: {
            disclosureClass: "public",
            originAudienceEntityIds: [],
            privateToEntityIds: [],
            publicToEntityIds: [],
          },
        } as never,
      ],
      evidenceLedger: {
        ...evidenceLedger(),
        sections: [
          {
            id: "autobiographical_recall",
            label: "Autobiographical recall",
            entries: [
              {
                id: "recalled-question",
                source_type: "system_metadata",
                session_scope: "global",
                actor: "memory",
                trust_rank: 70,
                text: "What remains unfinished?",
                state_metadata: {
                  source_kind: "open_question",
                  open_question_id: questionId,
                  status: "open",
                  occurred_at: NOW_MS,
                },
              },
            ],
          },
        ],
      } as EvidenceLedger,
    });
    const rendered = allSystemText(build(source));

    expect(rendered.match(new RegExp(`id="${questionId}"`, "g"))).toHaveLength(1);
    expect(rendered).toContain(
      `id="${questionId}" kind="open_question" status="open" outcome="pending"`,
    );
    expect(rendered).toContain('disclosure="disclosure_class=unknown');
  });

  it("renders complete indexes, explicit omission counts, and trace budget metrics", () => {
    const goals = Array.from({ length: 10 }, (_, index) =>
      goal(`Goal ${index}`, { priority: index }),
    );
    const entries = [
      ...Array.from({ length: 20 }, (_, index) =>
        livedEntry({
          id: `decision_${index}`,
          kind: "self_decision_introspection",
          occurredAt: NOW_MS - index,
          text: `Decision ${index}`,
          outcomeReference: `structural_outcome_${index}`,
        }),
      ),
      ...Array.from({ length: 18 }, (_, index) =>
        livedEntry({
          id: `activity_${index}`,
          kind: "cross_session_activity",
          occurredAt: NOW_MS - index,
          text: `Activity ${index}`,
        }),
      ),
    ];
    const executiveFocus = {
      selected_goal: goals[0]!,
      selected_score: null,
      candidates: goals.map((candidate, index) => ({
        goal_id: candidate.id,
        goal: candidate,
        score: 100 - index,
        components: { priority: 0, deadline_pressure: 0, context_fit: 0, progress_debt: 0 },
        reason: "ranked globally",
      })),
      threshold: 0,
      score_basis: {
        score_context: "turn_selection" as const,
        deadline_lookahead_ms: 1,
        progress_debt_stale_ms: 1,
      },
    };
    const planner = build(
      context({
        selfSnapshot: { values: [], goals, traits: [] },
        executiveFocus,
        evidenceLedger: evidenceLedger(entries),
      }),
    );
    const text = allSystemText(planner);

    expect(text.match(/<goal /g)).toHaveLength(10);
    expect(text.match(/<goal_detail /g)).toHaveLength(4);
    expect(text).toContain("<omitted_count>6</omitted_count>");
    expect(text.match(/<decision_row /g)).toHaveLength(8);
    expect(text.match(/<activity_row /g)).toHaveLength(8);
    expect(text).toContain("<omitted_count>22</omitted_count>");
    expect(planner.traceSummary.sections.goal_index).toMatchObject({
      rowCount: 14,
      omissionCount: 6,
    });
    expect(planner.traceSummary.sections.lived_experience).toMatchObject({
      rowCount: 16,
      omissionCount: 22,
    });
    expect(planner.traceSummary.totalEstimatedTokens).toBeGreaterThan(0);
  });

  it("keeps complete goal membership for a 98-goal snapshot inside the whole-block target", () => {
    const goals = Array.from({ length: 98 }, (_, index) =>
      goal(`GOAL_${index}_${"d".repeat(512)}`, {
        priority: 98 - index,
        created_at: NOW_MS - (98 - index) * 1_000,
        terminal_condition: `TERMINAL_${index}_${"t".repeat(512)}`,
        progress_notes: `PROGRESS_${index}_${"p".repeat(512)}`,
      }),
    );
    const candidates = goals.map((candidate, index) => ({
      goal_id: candidate.id,
      goal: candidate,
      score: 98 - index,
      components: { priority: 1, deadline_pressure: 1, context_fit: 1, progress_debt: 1 },
      reason: `REASON_${index}_${"r".repeat(512)}`,
    }));
    const topOpenSteps = goals.slice(0, 4).map((candidate, index) => ({
      id: createExecutiveStepId(),
      goal_id: candidate.id,
      description: `STEP_${index}_${"s".repeat(512)}`,
      status: "queued" as const,
      kind: "think" as const,
      due_at: null,
      last_attempt_ts: null,
      created_at: NOW_MS,
      updated_at: NOW_MS,
      provenance: { kind: "manual" as const },
    }));
    const planner = build(
      context({
        selfSnapshot: { values: [], goals, traits: [] },
        executiveFocus: {
          selected_goal: goals[0]!,
          selected_score: candidates[0]!,
          next_step: topOpenSteps[0]!,
          candidate_steps: {
            top_open_steps: topOpenSteps,
            omitted_open_step_count: 94,
          },
          candidates,
          threshold: 0,
          score_basis: {
            score_context: "turn_selection" as const,
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    );
    const block = taggedBlock(allSystemText(planner), "borg_planner_goal_digest");
    const indexBlock = taggedBlock(block, "goal_index");

    expect(block).toContain(
      `<borg_planner_goal_digest complete_membership="true" rows_total="98" goal_index_rows_rendered="98" membership_order="global_executive_score_desc_then_priority_desc_created_at_asc_id_asc" target_tokens="${PLANNER_GOAL_TARGET_TOKENS}"`,
    );
    expect(indexBlock.match(/<goal /g)).toHaveLength(98);
    expect(indexBlock).toContain("<omitted_count>0</omitted_count>");
    expect(block.match(/<next_step /g)).toHaveLength(4);
    expect(block).not.toContain(' goal_index_not_enumerated_budget="');
    expect(indexBlock).not.toContain("<goal_index_not_enumerated_budget ");
    expect(planner.traceSummary.sections.goal_index?.estimatedTokens).toBeLessThanOrEqual(
      PLANNER_GOAL_TARGET_TOKENS,
    );
  });

  it("keeps all 71 goals at the maximum description budget with long block histories", () => {
    // Eight measured live shapes. The two combined lengths are split evenly
    // here; all text, timestamps, handles and disclosure metadata are synthetic.
    const reasonLengths = [
      [1_401],
      [1_543, 1_543],
      [1_317, 1_318],
      [2_143],
      [1_712],
      [1_218],
      [1_044],
      [961],
    ];
    const historyGoals = reasonLengths.map((lengths, index) => {
      const blocked = index < 3;
      return goal(`HISTORY_${index}_${"d".repeat(512)}`, {
        status: blocked ? "blocked" : "active",
        priority: 8 - index,
        target_assigned_at: NOW_MS - 100_000,
        block_history: lengths.map((length, interval) => ({
          blocker: { kind: "until", until: NOW_MS + 60_000 },
          attempt_status: "attempted_unavailable",
          reason: `REASON_${index}_${interval}_`.padEnd(length, "r"),
          attempt_evidence: { kind: "journal_entry", id: index * 10 + interval + 1 },
          disclosure_label: memoryDisclosureLabelMetadata(selfPrivateMemoryDisclosureLabel()),
          blocked_at: NOW_MS - 60_000 + interval * 20_000,
          unblocked_at:
            blocked && interval === lengths.length - 1 ? null : NOW_MS - 50_000 + interval * 20_000,
          unblock_reason:
            blocked && interval === lengths.length - 1
              ? null
              : `RELEASE_${index}_${interval}_${"u".repeat(300)}`,
        })),
      });
    });
    const goals = [
      ...Array.from({ length: 63 }, (_, index) => goal(`GOAL_${index}_${"d".repeat(512)}`)),
      ...historyGoals,
    ];
    const candidates = goals
      .filter((entry) => entry.status === "active")
      .map((entry, index) => ({
        goal_id: entry.id,
        goal: entry,
        score: 1 - index / 100,
        components: { priority: 1, deadline_pressure: 0, context_fit: 1, progress_debt: 0 },
        reason: "ranked globally",
      }));
    const planner = build(
      context({
        selfSnapshot: { values: [], goals, traits: [] },
        executiveFocus: {
          selected_goal: goals[0]!,
          selected_score: candidates[0]!,
          candidates,
          threshold: 0,
          score_basis: {
            score_context: "turn_selection",
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    );
    const digest = taggedBlock(allSystemText(planner), "borg_planner_goal_digest");
    const indexBlock = taggedBlock(digest, "goal_index");

    expect(indexBlock).toContain('description_excerpt_budget_chars="96"');
    expect(indexBlock.match(/<goal /g)).toHaveLength(goals.length);
    expect(indexBlock).toContain('complete_membership="true"');
    expect(indexBlock).toContain("<omitted_count>0</omitted_count>");
    expect(planner.shownGoalIds).toEqual(expect.arrayContaining(goals.map((entry) => entry.id)));
    for (const entry of historyGoals.filter((entry) => entry.status === "blocked")) {
      expect(indexBlock).toContain(entry.block_history!.at(-1)!.reason);
    }
    expect(planner.traceSummary.sections.goal_index?.estimatedTokens).toBeLessThanOrEqual(
      PLANNER_GOAL_TARGET_TOKENS,
    );
  });

  it.each(["blocked", "active"] as const)(
    "renders compact closed intervals and full expanded history for a %s goal",
    (status) => {
      const current: GoalBlockRecord = {
        blocker: { kind: "entity", entity_id: createEntityId() },
        attempt_status: "attempted_unavailable",
        reason: `CURRENT_試み "<&quot;>"\n${"待".repeat(2_000)}_END`,
        attempt_evidence: { kind: "journal_entry", id: 77 },
        disclosure_label: memoryDisclosureLabelMetadata(selfPrivateMemoryDisclosureLabel()),
        blocked_at: NOW_MS - 10_000,
        unblocked_at: null,
        unblock_reason: null,
      };
      const closed: GoalBlockRecord[] = [1, 2].map((interval) => ({
        ...current,
        blocker: { kind: "goal", goal_id: createGoalId() },
        reason: `CLOSED_${interval}_${"過".repeat(1_500)}`,
        attempt_evidence: { kind: "journal_entry", id: interval },
        blocked_at: NOW_MS - (4 - interval) * 20_000,
        unblocked_at: NOW_MS - (4 - interval) * 20_000 + 10_000,
        unblock_reason: `RELEASE_${interval}_${"了".repeat(1_000)}`,
      }));
      const entry = goal("Remember why I parked this goal", {
        status,
        block_history: status === "blocked" ? [...closed, current] : closed,
        target_assigned_at: NOW_MS - 100_000,
      });
      const before = structuredClone(entry);
      const digest = renderGoalDigest(
        context({
          selfSnapshot: { values: [], goals: [entry], traits: [] },
          executiveFocus: {
            selected_goal: entry,
            selected_score: null,
            candidates: [],
            threshold: 0,
            score_basis: {
              score_context: "turn_selection",
              deadline_lookahead_ms: 1,
              progress_debt_stale_ms: 1,
            },
          },
        }),
      ).text;
      const indexRow = digest.match(/<goal [^>]*\/>/)![0];
      const detailRow = digest.match(/<goal_detail [^>]*\/>/)![0];
      const indexState = goalBlockStateFromRow(indexRow);
      const detailState = goalBlockStateFromRow(detailRow);

      expect(indexState).toEqual({
        block:
          status === "blocked"
            ? {
                blocker: current.blocker,
                attempt_status: current.attempt_status,
                reason: current.reason,
                attempt_evidence: current.attempt_evidence,
                blocked_at: current.blocked_at,
                disclosure_label: current.disclosure_label,
              }
            : null,
        block_history: closed.map((block) => ({
          blocked_at: block.blocked_at,
          unblocked_at: block.unblocked_at,
        })),
        target_assigned_at: entry.target_assigned_at,
      });
      expect(detailState).toEqual({
        block: status === "blocked" ? current : null,
        block_history: closed,
        target_assigned_at: entry.target_assigned_at,
      });
      for (const row of [indexRow, detailRow]) {
        expect(row.match(/CURRENT_試み/g) ?? []).toHaveLength(status === "blocked" ? 1 : 0);
      }
      for (const interval of closed) {
        expect(indexRow).not.toContain(interval.reason);
        expect(indexRow).not.toContain(interval.unblock_reason);
        expect(detailRow).toContain(interval.reason);
        expect(detailRow).toContain(interval.unblock_reason);
      }
      expect(entry).toEqual(before);
      expect(goalBlockStateFields(entry).block_history).toEqual(before.block_history);
    },
  );

  it.each([
    { name: "open, open", unblockedAts: [null, null], currentIndex: 1 },
    {
      name: "closed, open, closed",
      unblockedAts: [NOW_MS - 25_000, null, NOW_MS - 5_000],
      currentIndex: null,
    },
  ])(
    "represents every interval once in both row kinds for [$name] history",
    ({ unblockedAts, currentIndex }) => {
      const history: GoalBlockRecord[] = unblockedAts.map((unblocked_at, index) => ({
        blocker: { kind: "until", until: NOW_MS + 60_000 },
        attempt_status: "attempted_unavailable",
        reason: `ANOMALOUS_REASON_${index}`,
        attempt_evidence: { kind: "journal_entry", id: index + 1 },
        disclosure_label: memoryDisclosureLabelMetadata(selfPrivateMemoryDisclosureLabel()),
        blocked_at: NOW_MS - (unblockedAts.length - index) * 10_000,
        unblocked_at,
        unblock_reason: unblocked_at === null ? null : `ANOMALOUS_RELEASE_${index}`,
      }));
      const entry = goal("Goal with restored history", {
        status: currentIndex === null ? "active" : "blocked",
        block_history: history,
      });
      const digest = renderGoalDigest(
        context({
          selfSnapshot: { values: [], goals: [entry], traits: [] },
          executiveFocus: {
            selected_goal: entry,
            selected_score: null,
            candidates: [],
            threshold: 0,
            score_basis: {
              score_context: "turn_selection",
              deadline_lookahead_ms: 1,
              progress_debt_stale_ms: 1,
            },
          },
        }),
      ).text;
      const indexState = goalBlockStateFromRow(digest.match(/<goal [^>]*\/>/)![0]);
      const detailState = goalBlockStateFromRow(digest.match(/<goal_detail [^>]*\/>/)![0]);
      const otherHistory = history.filter((_, index) => index !== currentIndex);

      expect(detailState.block).toEqual(currentIndex === null ? null : history[currentIndex]);
      expect(indexState.block?.blocked_at ?? null).toBe(
        currentIndex === null ? null : history[currentIndex]!.blocked_at,
      );
      expect(detailState.block_history).toEqual(otherHistory);
      expect(indexState.block_history).toEqual(
        otherHistory.map((block) => ({
          blocked_at: block.blocked_at,
          unblocked_at: block.unblocked_at,
        })),
      );
      for (const state of [indexState, detailState]) {
        const represented: { blocked_at: number | null }[] = [
          ...state.block_history,
          ...(state.block === null ? [] : [state.block]),
        ];
        expect(represented.map((block) => block.blocked_at)).toEqual(
          history.map((block) => block.blocked_at),
        );
      }
    },
  );

  it("explains that an unexpanded goal's historical reasons are absent from the page", () => {
    const history: GoalBlockRecord[] = [0, 1].map((index) => ({
      blocker: { kind: "until", until: NOW_MS - (2 - index) * 10_000 },
      attempt_status: "attempted_unavailable",
      reason: `UNEXPANDED_PAST_REASON_${index}`,
      attempt_evidence: { kind: "journal_entry", id: index + 1 },
      disclosure_label: memoryDisclosureLabelMetadata(selfPrivateMemoryDisclosureLabel()),
      blocked_at: NOW_MS - (3 - index) * 10_000,
      unblocked_at: NOW_MS - (2 - index) * 10_000,
      unblock_reason: `UNEXPANDED_RELEASE_REASON_${index}`,
    }));
    const unexpanded = goal("Goal outside the expanded candidates", { block_history: history });
    const goals = [
      ...Array.from({ length: 4 }, (_, index) => goal(`Expanded goal ${index}`)),
      unexpanded,
    ];
    const candidates = goals.map((entry, index) => ({
      goal_id: entry.id,
      goal: entry,
      score: 1 - index / 10,
      components: { priority: 1, deadline_pressure: 0, context_fit: 1, progress_debt: 0 },
      reason: "ranked globally",
    }));
    const digest = renderGoalDigest(
      context({
        turnOrigin: "user",
        selfSnapshot: { values: [], goals, traits: [] },
        executiveFocus: {
          selected_goal: goals[0]!,
          selected_score: candidates[0]!,
          candidates,
          threshold: 0,
          score_basis: {
            score_context: "turn_selection",
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    ).text;
    const indexRow = digest.match(new RegExp(`<goal i="${unexpanded.id}"[^>]*\\/>`))![0];

    expect([...digest.matchAll(/<goal_detail i="([^"]+)"/g)].map((match) => match[1])).toEqual(
      goals.slice(0, 4).map((entry) => entry.id),
    );
    expect(goalBlockStateFromRow(indexRow)).toEqual({
      block: null,
      block_history: history.map((block) => ({
        blocked_at: block.blocked_at,
        unblocked_at: block.unblocked_at,
      })),
      target_assigned_at: null,
    });
    for (const block of history) {
      expect(digest).not.toContain(block.reason);
      expect(digest).not.toContain(block.unblock_reason);
    }
    expect(digest).toContain(
      "A pair says only that the interval existed; its reasons, release reasons, handles and labels are not in goal rows. They are in a goal_detail row when the goal has one, and other sections of a page that carry the goal, or a wake payload for it, may show them under their own budgets.",
    );
  });

  it("preserves unknown legacy block metadata without inventing times or evidence", () => {
    const legacy = legacyUnknownGoalBlock();
    const { disclosure_label, ...unlabeled } = legacy;
    const entry = goal("Legacy blocked goal", {
      status: "blocked",
      block_history: [unlabeled as GoalBlockRecord],
    });
    const digest = renderGoalDigest(
      context({
        selfSnapshot: { values: [], goals: [entry], traits: [] },
        executiveFocus: {
          selected_goal: entry,
          selected_score: null,
          candidates: [],
          threshold: 0,
          score_basis: {
            score_context: "turn_selection",
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    ).text;
    const indexState = goalBlockStateFromRow(digest.match(/<goal [^>]*\/>/)![0]);
    const detailState = goalBlockStateFromRow(digest.match(/<goal_detail [^>]*\/>/)![0]);

    expect(indexState).toEqual({
      block: {
        blocker: { kind: "legacy_unknown" },
        attempt_status: "not_recorded",
        reason: legacy.reason,
        blocked_at: null,
        disclosure_label,
      },
      block_history: [],
      target_assigned_at: null,
    });
    expect(detailState).toEqual({ block: legacy, block_history: [], target_assigned_at: null });
  });

  it("omits block_state from both rows of a never-blocked goal", () => {
    const entry = goal("Never blocked");
    const digest = renderGoalDigest(
      context({
        selfSnapshot: { values: [], goals: [entry], traits: [] },
        executiveFocus: {
          selected_goal: entry,
          selected_score: null,
          candidates: [],
          threshold: 0,
          score_basis: {
            score_context: "turn_selection",
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    ).text;

    expect(digest).toContain(`<goal i="${entry.id}"`);
    expect(digest).toContain(`<goal_detail i="${entry.id}"`);
    expect(digest).not.toContain("block_state");
  });

  it("drops only a ranked goal-index suffix and includes that remainder in trace omissions", () => {
    const goalCount = 300;
    const longField = "&".repeat(1_000);
    const goals = Array.from({ length: goalCount }, (_, index) =>
      goal(`GOAL_${index}_${longField}`, {
        priority: goalCount - index,
        created_at: NOW_MS - (goalCount - index) * 1_000,
        terminal_condition: longField,
        progress_notes: longField,
      }),
    );
    const candidates = goals.map((candidate, index) => ({
      goal_id: candidate.id,
      goal: candidate,
      score: goalCount - index,
      components: { priority: 1, deadline_pressure: 1, context_fit: 1, progress_debt: 1 },
      reason: longField,
    }));
    const selected = goals.at(-1)!;
    const step = {
      id: createExecutiveStepId(),
      goal_id: selected.id,
      description: "s".repeat(20_000),
      status: "doing" as const,
      kind: "think" as const,
      due_at: null,
      last_attempt_ts: null,
      created_at: NOW_MS,
      updated_at: NOW_MS,
      provenance: { kind: "manual" as const },
    };
    const input = context({
      selfSnapshot: { values: [], goals, traits: [] },
      executiveFocus: {
        selected_goal: selected,
        selected_score: candidates.at(-1)!,
        next_step: step,
        candidates,
        threshold: 0,
        score_basis: {
          score_context: "turn_selection",
          deadline_lookahead_ms: 1,
          progress_debt_stale_ms: 1,
        },
      },
    });
    const planner = build(input);
    const block = taggedBlock(allSystemText(planner), GOAL_DIGEST_TAG);
    const indexBlock = taggedBlock(block, GOAL_INDEX_TAG);
    const renderedIds = [...indexBlock.matchAll(/<goal i="([^"]+)"/g)].map((match) => match[1]);
    const omittedIndexCount = goals.length - renderedIds.length;
    const expandedBlock = taggedBlock(block, "top_global_candidates_expanded");
    const expandedOmissionCount = Number(
      /<omitted_count>(\d+)<\/omitted_count>/.exec(expandedBlock)?.[1],
    );

    expect(planner.shownGoalIds).toEqual(renderedIds);
    expect(renderedIds.length).toBeGreaterThanOrEqual(4);
    expect(renderedIds.length).toBeLessThan(goals.length);
    expect(renderedIds).toEqual(goals.slice(0, renderedIds.length).map((entry) => entry.id));
    expect(block).toContain('complete_membership="false"');
    expect(block).toContain(`goal_index_not_enumerated_budget="${omittedIndexCount}"`);
    expect(indexBlock).toContain(
      `<goal_index_not_enumerated_budget total="${omittedIndexCount}" membership_order="global_executive_score_desc_then_priority_desc_created_at_asc_id_asc" />`,
    );
    expect(indexBlock).toContain(`<omitted_count>${omittedIndexCount}</omitted_count>`);
    expect(planner.traceSummary.sections.goal_index).toMatchObject({
      rowCount: renderedIds.length + 4,
      omissionCount: omittedIndexCount + expandedOmissionCount,
    });
    expect(planner.traceSummary.sections.goal_index?.estimatedTokens).toBeLessThanOrEqual(
      PLANNER_GOAL_TARGET_TOKENS,
    );

    const wake = build({
      ...input,
      turnOrigin: "autonomous",
      autonomyTrigger: {
        source_name: "goal_followup_due",
        source_type: "trigger",
        event_id: GOAL_WAKE_EVENT_ID,
        sort_ts: NOW_MS,
        payload: { selected_goal_id: selected.id },
      },
    });
    const wakeText = allSystemText(wake);
    const wakeBudget = Number(
      / wake_goal_field_excerpt_budget_chars="(\d+)"/.exec(
        taggedBlock(wakeText, GOAL_DIGEST_TAG),
      )?.[1],
    );
    const stepExcerpt = headTailPlannerExcerpt(step.description, wakeBudget);
    expect(wakeBudget).toBeGreaterThan(0);
    expect(taggedBlock(wakeText, GOAL_INDEX_TAG)).toBe(indexBlock);
    expect(wake.shownGoalIds).toEqual([...renderedIds, selected.id]);
    expect(wakeText).toContain(`<goal_detail i="${selected.id}" s="active" sel="true" wake="true"`);
    expect(wakeText).toContain(
      `<next_step i="${step.id}" g="${selected.id}" sel="true" wake="true"`,
    );
    expect(wakeText).toContain(`d="${stepExcerpt.text}"`);
    expect(wake.traceSummary.sections.goal_index).toMatchObject({
      rowCount: renderedIds.length + 6,
      omissionCount: omittedIndexCount + expandedOmissionCount,
    });
    expect(wake.traceSummary.sections.goal_index?.estimatedTokens).toBeGreaterThan(
      PLANNER_GOAL_TARGET_TOKENS,
    );
  });

  it("expands the selected goal whatever its rank, and says which case the render is", () => {
    const goals = Array.from({ length: 6 }, (_, index) =>
      goal(`GOAL_${index}`, { terminal_condition: `CLOSES_WHEN_${index}` }),
    );
    const candidates = goals.map((candidate, index) => ({
      goal_id: candidate.id,
      goal: candidate,
      score: 1 - index / 10,
      components: {
        priority: 1,
        deadline_pressure: 1,
        context_fit: 1,
        progress_debt: 1,
      },
      reason: `REASON_${index}`,
    }));
    const focus = (selectedIndex: number | null) => ({
      selected_goal: selectedIndex === null ? null : goals[selectedIndex]!,
      selected_score: selectedIndex === null ? null : candidates[selectedIndex]!,
      candidates,
      threshold: 0.45,
      score_basis: {
        score_context: "turn_selection" as const,
        deadline_lookahead_ms: 1,
        progress_debt_stale_ms: 1,
      },
    });
    const expandedBlockFor = (selectedIndex: number | null) =>
      taggedBlock(
        allSystemText(
          build(
            context({
              selfSnapshot: { values: [], goals, traits: [] },
              executiveFocus: focus(selectedIndex),
            }),
          ),
        ),
        "top_global_candidates_expanded",
      );
    // A trigger that names a goal outright forces the selection past the score
    // sort, so the goal the turn is about can rank below every goal the limit
    // admits. Expanding by rank alone would print four goals the turn is not
    // about in full and leave this one with no closing condition at all.
    const forced = expandedBlockFor(5);
    const forcedIds = [...forced.matchAll(/<goal_detail i="([^"]+)"/g)].map((match) => match[1]);

    expect(forcedIds).toEqual([...goals.slice(0, 4), goals[5]!].map((entry) => entry.id));
    expect(forced).toContain('rows="5"');
    expect(forced).toContain('selected_goal_expanded="true"');
    expect(forced).toContain('tc="CLOSES_WHEN_5"');
    expect(forced).toContain(`<goal_detail i="${goals[5]!.id}" s="active" sel="true"`);
    expect(forced).toContain("<omitted_count>1</omitted_count>");

    const ranked = expandedBlockFor(0);
    const rankedIds = [...ranked.matchAll(/<goal_detail i="([^"]+)"/g)].map((match) => match[1]);

    expect(rankedIds).toEqual(goals.slice(0, 4).map((entry) => entry.id));
    expect(ranked).toContain('rows="4"');
    expect(ranked).toContain('selected_goal_expanded="true"');
    expect(ranked).toContain("<omitted_count>2</omitted_count>");

    const unselected = expandedBlockFor(null);

    expect(unselected).toContain('rows="4"');
    expect(unselected).toContain('selected_goal_expanded="none"');
  });

  it("reports retained statuses and scopes complete membership to the supplied snapshot", () => {
    const mixed = build(
      context({
        selfSnapshot: {
          values: [],
          goals: [goal("Still running"), goal("Retired", { status: "done" }), goal("Also running")],
          traits: [],
        },
      }),
    );
    const mixedText = allSystemText(mixed);

    const mixedBlock = taggedBlock(mixedText, "borg_planner_goal_digest");
    expect(mixedBlock).toContain(
      '<borg_planner_goal_digest complete_membership="true" rows_total="3" goal_index_rows_rendered="3"',
    );
    expect(mixedText).toContain(
      '<goal_index complete_membership="true" rows="3" statuses_present="active,done" description_excerpt_budget_chars=',
    );
    expect(mixedText).toContain(
      "The upstream snapshot is status-scoped; statuses_present names retained statuses",
    );
    expect(mixedBlock).not.toContain(' goal_index_not_enumerated_budget="');
    expect(mixedBlock).not.toContain("<goal_index_not_enumerated_budget ");

    const singleStatus = build(
      context({
        selfSnapshot: { values: [], goals: [goal("Still running")], traits: [] },
      }),
    );

    expect(allSystemText(singleStatus)).toContain(
      '<goal_index complete_membership="true" rows="1" statuses_present="active" description_excerpt_budget_chars=',
    );

    const empty = build(context({ selfSnapshot: { values: [], goals: [], traits: [] } }));

    expect(allSystemText(empty)).toContain(
      '<goal_index complete_membership="true" rows="0" statuses_present="none" description_excerpt_budget_chars=',
    );
  });

  it("renders the progress log oldest first and names pn as an append-only log in the legend", () => {
    const target = goal("Append-ordered progress log", {
      progress_notes: [
        `[${NOW_MS - 5 * 24 * 60 * 60_000}] OLDEST_PROGRESS_ENTRY`,
        `[${NOW_MS - 24 * 60 * 60_000}] ${"m".repeat(2_000)}`,
        `[${NOW_MS - 60_000}] NEWEST_PROGRESS_ENTRY`,
      ].join("\n"),
      last_progress_ts: NOW_MS - 60_000,
    });
    const planner = build(
      context({
        selfSnapshot: { values: [], goals: [target], traits: [] },
        executiveFocus: {
          selected_goal: target,
          selected_score: null,
          candidates: [
            {
              goal_id: target.id,
              goal: target,
              score: 1,
              components: {
                priority: 1,
                deadline_pressure: 1,
                context_fit: 1,
                progress_debt: 1,
              },
              reason: "focus",
            },
          ],
          threshold: 0,
          score_basis: {
            score_context: "turn_selection" as const,
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    );
    const text = allSystemText(planner);

    // pn keeps the oldest append at its head and the newest at its tail; the elision is the middle.
    expect(text).toContain("OLDEST_PROGRESS_ENTRY");
    expect(text).toContain("NEWEST_PROGRESS_ENTRY");
    expect(text).toContain("HEAD+TAIL EXCERPT");
    expect(text).toContain("pn is an append-ordered log, not a current note");
    expect(text).toContain("so pa dates its tail and never its head");
    expect(text).not.toContain("nothing here rewrites or deletes an entry once written");
    // Appending is the writers' convention; the column itself is replaced whole on every write.
    expect(text).toContain(
      "Appending is a habit of the writers that reach this field rather than a property the field enforces",
    );
    expect(text).toContain("every write replaces the whole column");
    expect(text).toContain(
      "the operator progress writer replaces it with the single note it was handed",
    );
    expect(text).toContain("an entry can be rewritten or dropped by a write from outside a turn");
    expect(text).toContain("rv counts such a write exactly as it counts an append.");
    // A replacing write displaces the entry it drops into the identity event it writes; it does not
    // destroy it. Without this, "dropped" reads as gone and an unread register reads as a limit.
    expect(text).toContain(
      "Those events carry the whole prior row, so a pn entry a later write replaced survives in them, out of reach from this page rather than gone",
    );
    // pn is an excerpt of the column, so its silence is not evidence about the column.
    expect(text).toContain("It is also an excerpt and not the log");
    expect(text).toContain("an entry missing from pn is not evidence it was never written");
    expect(text).toContain("the online turn reflector on user and autonomous turns");
    expect(text).toContain(
      "The reflector appends only when its own structured judgment says the turn made concrete movement; an emission alone does not write progress",
    );
    expect(text).toContain("sdebt uses this same progress_debt_stale_ms denominator");
    expect(text).toContain(
      "The separate executive-focus staleness cadence controls when the stale lane is eligible to wake; it does not rescale progress debt",
    );
    // The excerpt's size is a budget the marker is charged against, so rendered= is not it.
    expect(text).toContain('field_excerpt_budget_chars="240"');
    expect(text).toContain(
      "that budget is spent on the whole excerpt including the marker that announces the cut",
    );
    expect(text).toContain("rendered= cannot be read back as the budget");
    expect(text).toContain(
      "The budget is a fixed size rather than a share, so a longer log earns no more of this page than a short one",
    );
  });

  it("spends the expanded-field budget on the excerpt marker as well as the field text", () => {
    // One budget covers d, tc, pn and er, and it is spent on the whole excerpt -- so the
    // marker's rendered= sits below the printed budget by exactly the marker's own length,
    // and shifts between rows with the digit widths of the three numbers the marker carries.
    // Asserted as an identity against whatever the marker currently costs rather than
    // against a copied constant, so a template change cannot silently break the claim.
    const renderedByLength = [1_897, 40_028, 400_028].map((totalChars) => {
      const target = goal("Budgeted progress log", {
        progress_notes: "p".repeat(totalChars),
        last_progress_ts: NOW_MS - 60_000,
      });
      const text = allSystemText(
        build(
          context({
            selfSnapshot: { values: [], goals: [target], traits: [] },
            executiveFocus: {
              selected_goal: target,
              selected_score: null,
              candidates: [
                {
                  goal_id: target.id,
                  goal: target,
                  score: 1,
                  components: {
                    priority: 1,
                    deadline_pressure: 1,
                    context_fit: 1,
                    progress_debt: 1,
                  },
                  reason: "focus",
                },
              ],
              threshold: 0,
              score_basis: {
                score_context: "turn_selection" as const,
                deadline_lookahead_ms: 1,
                progress_debt_stale_ms: 1,
              },
            },
          }),
        ),
      );

      const budget = Number(/field_excerpt_budget_chars="(\d+)"/.exec(text)?.[1]);
      const progressAttribute = /\spn="([^"]*)"/.exec(text)?.[1];
      expect(progressAttribute).toBeDefined();
      const marker = / \[ELIDED \d+ CHARS; HEAD\+TAIL EXCERPT; rendered=\d+\/total=\d+\] /.exec(
        progressAttribute!,
      )?.[0];
      expect(marker).toBeDefined();
      const rendered = Number(/rendered=(\d+)\//.exec(marker!)?.[1]);
      const elided = Number(/\[ELIDED (\d+) CHARS/.exec(marker!)?.[1]);

      expect(marker).toContain(`total=${totalChars}`);
      expect(rendered + elided).toBe(totalChars);
      expect(rendered + marker!.length).toBe(budget);
      expect(rendered).toBeLessThan(budget);
      return rendered;
    });

    // Three marker widths, so the ceiling is demonstrably not one number the page could be
    // read back for -- which is the whole reason the legend says rendered= is not the budget.
    expect(new Set(renderedByLength).size).toBe(3);
  });

  it("prints the index description budget and closes each container against its own", () => {
    // The same goal's description is cut twice on this page, against two different
    // budgets, so a width reconstructed from one container's residue is not evidence
    // about the other. Both budgets are read off the page rather than copied, so
    // changing either constant cannot make the identity pass by accident.
    const target = goal("d".repeat(4_096));
    const text = allSystemText(
      build(
        context({
          selfSnapshot: { values: [], goals: [target], traits: [] },
          executiveFocus: {
            selected_goal: target,
            selected_score: null,
            candidates: [
              {
                goal_id: target.id,
                goal: target,
                score: 1,
                components: {
                  priority: 1,
                  deadline_pressure: 1,
                  context_fit: 1,
                  progress_debt: 1,
                },
                reason: "focus",
              },
            ],
            threshold: 0,
            score_basis: {
              score_context: "turn_selection" as const,
              deadline_lookahead_ms: 1,
              progress_debt_stale_ms: 1,
            },
          },
        }),
      ),
    );

    const detailedContainerBudget = (open: string, close: string, attribute: string) => {
      const section = text.slice(text.indexOf(open), text.indexOf(close));
      expect(section).not.toBe("");
      const budget = Number(new RegExp(`${attribute}="(\\d+)"`).exec(section)?.[1]);
      const excerpt = /\sd="([^"]*)"/.exec(section)?.[1];
      expect(excerpt).toBeDefined();
      const marker = / \[ELIDED \d+ CHARS; HEAD\+TAIL EXCERPT; rendered=\d+\/total=\d+\] /.exec(
        excerpt!,
      )?.[0];
      expect(marker).toBeDefined();
      const rendered = Number(/rendered=(\d+)\//.exec(marker!)?.[1]);
      expect(rendered + marker!.length).toBe(budget);
      return { budget, rendered };
    };

    const indexSection = text.slice(text.indexOf("<goal_index"), text.indexOf("</goal_index>"));
    const indexBudget = Number(/description_excerpt_budget_chars="(\d+)"/.exec(indexSection)?.[1]);
    const indexExcerpt = /\sd="([^"]*)"/.exec(indexSection)?.[1];
    expect(indexExcerpt).toBeDefined();
    expect(indexExcerpt).toContain("[ELIDED]");
    expect(indexExcerpt).toHaveLength(indexBudget);

    const expanded = detailedContainerBudget(
      "<top_global_candidates_expanded",
      "</top_global_candidates_expanded>",
      "field_excerpt_budget_chars",
    );

    // Two containers, one description, two widths -- which is the whole reason the
    // legend says a budget governs the container that prints it and nothing else.
    expect(indexBudget).not.toBe(expanded.budget);
    expect(indexExcerpt!.length - "[ELIDED]".length).not.toBe(expanded.rendered);
    expect(text).toContain(
      "The one-line index rows carry a d of their own, sized against a separate, smaller, dynamically selected budget",
    );
    expect(text).toContain("A budget printed on one container governs that container alone");
    expect(text).toContain(
      "a number matching it elsewhere is a different budget that happens to agree",
    );
  });

  it("renders each expanded candidate's top open step and reports exact in-scope omissions", () => {
    const goals = Array.from({ length: 7 }, (_, index) => goal(`Goal ${index}`));
    const target = goals[0]!;
    const otherCandidate = goals[1]!;
    const selectedStep = {
      id: "exstep_aaaaaaaaaaaaaaaa" as never,
      goal_id: target.id,
      description: "Top open step of the selected goal",
      status: "doing" as const,
      kind: "think" as const,
      due_at: null,
      last_attempt_ts: null,
      created_at: NOW_MS,
      updated_at: NOW_MS,
      provenance: { kind: "manual" as const },
    };
    const otherStep = {
      ...selectedStep,
      id: "exstep_bbbbbbbbbbbbbbbb" as never,
      goal_id: otherCandidate.id,
      description: "Top open step of the other expanded goal",
      status: "queued" as const,
    };
    const planner = build(
      context({
        selfSnapshot: { values: [], goals, traits: [] },
        executiveFocus: {
          selected_goal: target,
          selected_score: null,
          next_step: selectedStep,
          candidate_steps: {
            top_open_steps: [selectedStep, otherStep],
            omitted_open_step_count: 3,
          },
          candidates: [
            {
              goal_id: target.id,
              goal: target,
              score: 1,
              components: {
                priority: 1,
                deadline_pressure: 1,
                context_fit: 1,
                progress_debt: 1,
              },
              reason: "focus",
            },
            {
              goal_id: otherCandidate.id,
              goal: otherCandidate,
              score: 0.9,
              components: {
                priority: 0.9,
                deadline_pressure: 1,
                context_fit: 1,
                progress_debt: 1,
              },
              reason: "other candidate",
            },
          ],
          threshold: 0,
          score_basis: {
            score_context: "turn_selection" as const,
            deadline_lookahead_ms: 1,
            progress_debt_stale_ms: 1,
          },
        },
      }),
    );
    const text = allSystemText(planner);

    const stepRows = text.match(/<next_step [^\n]+/g) ?? [];
    expect(stepRows).toHaveLength(2);
    expect(stepRows.find((row) => row.match(selectedStep.id))).toContain('sel="true"');
    expect(stepRows.find((row) => row.match(otherStep.id))).toContain('sel="false"');
    expect(text).toContain(
      '<executive_next_step_omitted_count scope="expanded_candidates_top_open">3</executive_next_step_omitted_count>',
    );
    expect(text).toContain("follows top_global_candidates_expanded membership and order");
    expect(text).toContain("Steps of goals outside the expansion are not queried");
    expect(text).toContain("remain uncounted");

    expect(text.match(/<goal /g)).toHaveLength(goals.length);
    expect(text).toContain("<omitted_count>0</omitted_count>");
    expect(text).toContain("complete_membership=true means every rows_total goal has an index row");
  });

  describe("goals the wake names", () => {
    const description = "Work through the named part of the plan. ".repeat(30);
    const terminal = "Close once every named part holds. ".repeat(12);
    const progress = "A previous progress note.\n".repeat(2_000);
    const reason = "A long executive reason for this score. ".repeat(10);
    const stepDescription = "Check one remaining part of the task. ".repeat(12);
    const goals = Array.from({ length: 7 }, (_, index) =>
      goal(`${index} ${description}`, {
        terminal_condition: `${index} ${terminal}`,
        progress_notes: progress,
      }),
    );
    const candidates = goals.map((entry, index) => ({
      goal_id: entry.id,
      goal: entry,
      score: 1 - index / 10,
      components: { priority: 1, deadline_pressure: 1, context_fit: 1, progress_debt: 1 },
      reason,
    }));
    // Every goal carries a top open step; the planner renders those of the goals it expands.
    const steps = goals.map((entry, index) => ({
      id: createExecutiveStepId(),
      goal_id: entry.id,
      description: `${index} ${stepDescription}`,
      status: "queued" as const,
      kind: "think" as const,
      due_at: null,
      last_attempt_ts: null,
      created_at: NOW_MS,
      updated_at: NOW_MS,
      provenance: { kind: "manual" as const },
    }));
    const selected = goals[0]!;
    const input = context({
      turnOrigin: "autonomous",
      selfSnapshot: { values: [], goals, traits: [] },
      executiveFocus: {
        selected_goal: selected,
        selected_score: candidates[0]!,
        next_step: steps[0]!,
        candidate_steps: { top_open_steps: steps, omitted_open_step_count: 0 },
        candidates,
        threshold: 0,
        score_basis: {
          score_context: "turn_selection",
          deadline_lookahead_ms: 1,
          progress_debt_stale_ms: 1,
        },
      },
    });
    const wakeInput = (
      sourceName: string,
      payload: Record<string, unknown>,
    ): DeliberationContext => ({
      ...input,
      autonomyTrigger: {
        source_name: sourceName,
        source_type: "trigger",
        event_id: GOAL_WAKE_EVENT_ID,
        sort_ts: NOW_MS,
        payload,
      },
    });
    const digestOf = (planner: ReturnType<typeof build>) =>
      taggedBlock(allSystemText(planner), GOAL_DIGEST_TAG);
    const detailRowsOf = (digest: string) => digest.match(/<goal_detail [^\n]+/g) ?? [];
    const stepRowsOf = (digest: string) => digest.match(/<next_step [^\n]+/g) ?? [];
    const detailGoalId = (row: string) => /<goal_detail i="([^"]+)"/.exec(row)?.[1];
    const stepGoalId = (row: string) => / g="([^"]+)"/.exec(row)?.[1];
    const expandedOmissionCount = (digest: string) =>
      Number(
        /<omitted_count>(\d+)<\/omitted_count>/.exec(
          taggedBlock(digest, "top_global_candidates_expanded"),
        )?.[1],
      );
    const baseline = build(input);
    const baselineDigest = digestOf(baseline);
    const baselineDetails = detailRowsOf(baselineDigest);
    const baselineSteps = stepRowsOf(baselineDigest);
    const baselineSection = baseline.traceSummary.sections.goal_index!;
    const defaultProgress = / pn="[^"]*"/.exec(baselineDetails[0]!)![0];
    const defaultReason = / er="[^"]*"/.exec(baselineDetails[0]!)![0];

    function expectWakeRender(
      wake: DeliberationContext,
      named: readonly SelfSnapshotGoal[],
    ): { planner: ReturnType<typeof build>; digest: string; detailIds: string[] } {
      const planner = build(wake);
      const digest = digestOf(planner);
      const details = detailRowsOf(digest);
      const stepRows = stepRowsOf(digest);
      const namedIds = new Set<string>(named.map((entry) => entry.id));
      const unnamed = (goalId: string | undefined) => goalId === undefined || !namedIds.has(goalId);

      expect(digest).toContain(" wake_goal_field_excerpt_budget_chars=");
      expect(digest).toContain("wake=true says nothing about sel");
      expect(taggedBlock(digest, GOAL_INDEX_TAG)).toBe(taggedBlock(baselineDigest, GOAL_INDEX_TAG));
      expect(details.filter((row) => unnamed(detailGoalId(row)))).toEqual(
        baselineDetails.filter((row) => unnamed(detailGoalId(row))),
      );
      expect(stepRows.filter((row) => unnamed(stepGoalId(row)))).toEqual(
        baselineSteps.filter((row) => unnamed(stepGoalId(row))),
      );
      for (const entry of named) {
        const rows = details.filter((row) => detailGoalId(row) === entry.id);
        const step = steps.find((candidate) => candidate.goal_id === entry.id)!;
        const sel = entry.id === selected.id;

        expect(rows).toHaveLength(1);
        expect(rows[0]).toContain(
          `<goal_detail i="${entry.id}" s="active" sel="${sel}" wake="true" rv=`,
        );
        expect(rows[0]).toContain(
          `d="${entry.description}" tc="${entry.terminal_condition}"${defaultProgress}`,
        );
        expect(rows[0]).toContain(defaultReason);
        expect(stepRows.filter((row) => stepGoalId(row) === entry.id)).toEqual([
          expect.stringContaining(
            `<next_step i="${step.id}" g="${entry.id}" sel="${sel}" wake="true" k=`,
          ),
        ]);
        expect(stepRows.find((row) => stepGoalId(row) === entry.id)).toContain(
          `d="${step.description}"`,
        );
      }

      return {
        planner,
        digest,
        detailIds: details.map((row) => detailGoalId(row)!),
      };
    }

    it("renders pages without a goal the wake names exactly as before", () => {
      expect(baselineDetails.map(detailGoalId)).toEqual(goals.slice(0, 4).map((entry) => entry.id));
      expect(defaultProgress).toContain("[ELIDED ");
      expect(defaultReason).toContain("[ELIDED ");
      expect(baselineDigest).not.toContain('wake="true"');
      expect(baselineDigest).not.toContain("wake_goal_field_excerpt_budget_chars");

      for (const wake of [
        wakeInput("scheduled_reflection", { interval_ms: 60_000 }),
        wakeInput("executive_focus_due", {
          reason: "goal_stale",
          selected_goal_id: createGoalId(),
        }),
      ]) {
        const planner = build(wake);

        expect(digestOf(planner)).toBe(baselineDigest);
        expect(planner.traceSummary.sections.goal_index).toEqual(baselineSection);
      }
    });

    it("expands the goal a stale-goal wake names when the focus selection is another goal", () => {
      const named = goals[5]!;
      const wake = wakeInput("executive_focus_due", {
        reason: "goal_stale",
        selected_goal_id: named.id,
        selected_goal: { id: named.id, description: named.description },
      });
      const { planner, digest, detailIds } = expectWakeRender(wake, [named]);

      expect(detailIds).toEqual([...baselineDetails.map(detailGoalId), named.id]);
      expect(digest).toContain('rows="5" selected_goal_expanded="true"');
      expect(expandedOmissionCount(digest)).toBe(expandedOmissionCount(baselineDigest) - 1);
      expect(planner.shownGoalIds).toEqual(baseline.shownGoalIds);
      expect(planner.traceSummary.sections.goal_index).toMatchObject({
        rowCount: baselineSection.rowCount + 2,
        truncationCount: baselineSection.truncationCount + 2,
        omissionCount: baselineSection.omissionCount - 1,
      });
      // The finalizer's copy of the digest is not given the wake's goals.
      expect(renderGoalDigest(wake).text).toBe(baselineDigest);
    });

    it("widens the followup goal's own rows when the wake names the selected goal", () => {
      const wake = wakeInput("goal_followup_due", {
        selected_goal_id: selected.id,
        selected_goal: { id: selected.id, description: selected.description },
      });
      const { planner, detailIds } = expectWakeRender(wake, [selected]);

      expect(detailIds).toEqual(baselineDetails.map(detailGoalId));
      expect(planner.traceSummary.sections.goal_index).toMatchObject({
        rowCount: baselineSection.rowCount,
        truncationCount: baselineSection.truncationCount - 3,
        omissionCount: baselineSection.omissionCount,
      });
    });

    it("expands every goal a batched wake names, primary and secondary rows alike", () => {
      const secondaryOutside = goals[6]!;
      const secondaryInside = goals[2]!;
      const wake = wakeInput("goal_followup_due", {
        selected_goal_id: selected.id,
        selected_goal: { id: selected.id, description: selected.description },
        secondary_due_goals: [
          {
            source_name: "executive_focus_due",
            goal_id: secondaryOutside.id,
            reason: "goal_stale",
          },
          { source_name: "executive_focus_due", goal_id: secondaryInside.id, reason: "goal_stale" },
        ],
      });
      const { planner, digest, detailIds } = expectWakeRender(wake, [
        selected,
        secondaryOutside,
        secondaryInside,
      ]);

      expect(detailIds).toEqual([...baselineDetails.map(detailGoalId), secondaryOutside.id]);
      expect(expandedOmissionCount(digest)).toBe(expandedOmissionCount(baselineDigest) - 1);
      expect(planner.traceSummary.sections.goal_index).toMatchObject({
        rowCount: baselineSection.rowCount + 2,
        truncationCount: baselineSection.truncationCount - 4,
        omissionCount: baselineSection.omissionCount - 1,
      });
    });
  });

  it("reports source-ledger rows excluded by the compact ledger and carries omission guidance", () => {
    const currentEntries = [
      livedEntry({
        id: "current_1",
        kind: "current_message",
        occurredAt: NOW_MS,
        text: "Current message one",
      }),
      livedEntry({
        id: "current_2",
        kind: "current_message",
        occurredAt: NOW_MS,
        text: "Current message two",
      }),
    ];
    const episodeEntries = [
      livedEntry({
        id: "episode_1",
        kind: "episode",
        occurredAt: NOW_MS,
        text: "Episode one",
      }),
      livedEntry({
        id: "episode_2",
        kind: "episode",
        occurredAt: NOW_MS,
        text: "Episode two",
      }),
    ];
    const ledger = {
      ...evidenceLedger(),
      sections: [
        {
          id: "current_user_message" as const,
          label: "Current user",
          entries: currentEntries,
        },
        { id: "episodes" as const, label: "Episodes", entries: episodeEntries },
      ],
    };
    const compactPlannerLedger = buildCompactPlannerLedgerPrompt(ledger);
    const planner = buildCompactPlannerSystemPrompt({
      context: context({ evidenceLedger: ledger }),
      staticPrefix: "STATIC_HEAD_SENTINEL",
      compactPlannerLedger,
    });
    const text = planner.system.map((block) => block.text).join("\n\n");

    expect(text).toContain('<section id="current_user_message" omitted_count="1" />');
    expect(text).toContain('<section id="episodes" omitted_count="2" />');
    expect(text).toContain("<omitted_count>3</omitted_count>");
    expect(text).toContain("I name that limitation in plan.uncertainty");
    expect(text).toContain("conservative about creating NEW follow-up intents");
    expect(planner.traceSummary.sections.compact_evidence_ledger?.omissionCount).toBe(3);
  });

  it("uses visible head+tail excerpts for advisory commitments and never truncates critical directives", () => {
    const advisoryDirective = `ADVISORY_HEAD_${"a".repeat(1_500)}_ADVISORY_TAIL`;
    const criticalDirective = `CRITICAL_HEAD_${"c".repeat(1_500)}_CRITICAL_TAIL`;
    const planner = build(
      context({
        applicableCommitments: [
          commitment(advisoryDirective),
          commitment(criticalDirective, {
            enforcement_class: "critical",
            critical_domain: "safety",
          }),
        ],
      }),
    );
    const text = allSystemText(planner);

    expect(text).toContain("ADVISORY_HEAD_");
    expect(text).toContain("_ADVISORY_TAIL");
    expect(text).toContain("[ELIDED]");
    expect(text).toContain('shape="head+tail"');
    expect(text).toMatch(/ r="\d+" n="\d+" e="\d+"/);
    expect(text).toContain(criticalDirective);
    expect(text).toContain('critical_overflow="false"');
    expect(planner.traceSummary.criticalOverflow).toBe(false);
    expect(planner.traceSummary.sections.commitments?.truncationCount).toBe(1);
    expect(planner.traceSummary.sections.commitments?.omissionCount).toBe(0);
  });

  it("keeps critical membership and reports the exact budget remainder at live row scale", () => {
    const restrictedAudience = createEntityId();
    const critical = [
      commitment("CRITICAL_BUDGET_ALPHA", {
        id: "cmt_0000000000000001" as CommitmentRecord["id"],
        enforcement_class: "critical",
        critical_domain: "privacy",
        priority: -1,
      }),
      commitment("CRITICAL_BUDGET_BETA", {
        id: "cmt_0000000000000002" as CommitmentRecord["id"],
        enforcement_class: "critical",
        critical_domain: "safety",
        priority: -2,
      }),
    ];
    const ordinary = Array.from({ length: 156 }, (_unused, index) =>
      commitment(`ADVISORY_${index}_${"d".repeat(1_000)}`, {
        id: `cmt_${(index + 3).toString(36).padStart(16, "0")}` as CommitmentRecord["id"],
        kind: (["assistant_commitment", "participant_preference", "process_norm"] as const)[
          index % 3
        ],
        priority: 156 - index,
        created_at: NOW_MS - (156 - index) * 1_000,
        restricted_audience: index % 2 === 0 ? restrictedAudience : null,
      }),
    );
    const planner = build(
      context({
        applicableCommitments: [...ordinary, ...critical],
        applicableCommitmentsReadAtMs: NOW_MS - 1_234,
      }),
    );
    const block = taggedBlock(allSystemText(planner), "borg_planner_commitment_digest");
    const renderedIds = new Set([...block.matchAll(/<c i="([^"]+)"/g)].map((match) => match[1]));
    const omitted = ordinary.filter((entry) => !renderedIds.has(entry.id));
    const omittedCount = Number(/membership_not_enumerated_budget="(\d+)"/.exec(block)?.[1]);
    const advisoryBudget = Number(/advisory_excerpt_reserved_chars="(\d+)"/.exec(block)?.[1]);
    const firstRenderedAdvisory = ordinary.find((entry) => renderedIds.has(entry.id));
    const firstRenderedAdvisoryRow =
      firstRenderedAdvisory === undefined
        ? ""
        : (block.match(new RegExp(`<c i="${firstRenderedAdvisory.id}"[^>]+/>`))?.[0] ?? "");
    const retainedDirectiveChars = Number(/ r="(\d+)"/.exec(firstRenderedAdvisoryRow)?.[1]);
    const disclosureBreakdown =
      block.match(/<membership_not_enumerated_by_disclosure_class ([^>]+)\/>/)?.[1] ?? "";
    const kindBreakdown = block.match(/<membership_not_enumerated_by_kind ([^>]+)\/>/)?.[1] ?? "";
    const omittedRelationshipPrivate = omitted.filter(
      (entry) => entry.restricted_audience !== null,
    ).length;
    const omittedUnknown = omitted.length - omittedRelationshipPrivate;

    expect(block).toContain('rows_total="158"');
    expect(block).toContain('rows_total_as_of="2026-08-12T23:59:58.766Z"');
    expect(block).toContain(
      'membership_order="critical_commitments_first_then_priority_desc_created_at_asc_id_asc"',
    );
    expect(block).toContain('complete_membership="false"');
    expect(renderedIds).toContain(critical[0]!.id);
    expect(renderedIds).toContain(critical[1]!.id);
    expect(omitted.length).toBeGreaterThan(0);
    expect(omittedCount).toBe(omitted.length);
    expect(block).toContain(`<membership_not_enumerated_budget total="${omitted.length}">`);
    expect(disclosureBreakdown).toContain(`relationship_private="${omittedRelationshipPrivate}"`);
    expect(disclosureBreakdown).toContain(`unknown="${omittedUnknown}"`);
    for (const kind of [
      "assistant_commitment",
      "participant_preference",
      "process_norm",
    ] as const) {
      expect(kindBreakdown).toContain(
        `${kind}="${omitted.filter((entry) => entry.kind === kind).length}"`,
      );
    }
    expect(firstRenderedAdvisory).toBeDefined();
    expect(firstRenderedAdvisoryRow).toContain("[ELIDED]");
    expect(retainedDirectiveChars + "[ELIDED]".length).toBe(advisoryBudget);
    expect(planner.traceSummary.sections.commitments).toMatchObject({
      estimatedTokens: expect.any(Number),
      omissionCount: omitted.length,
      criticalOverflow: false,
    });
    expect(planner.traceSummary.sections.commitments!.estimatedTokens).toBeLessThanOrEqual(8_000);
  });

  it("detects critical overflow from the actual XML-escaped row", () => {
    const criticalDirective = "&".repeat(15_000);
    const planner = build(
      context({
        applicableCommitments: [
          commitment(criticalDirective, {
            enforcement_class: "critical",
            critical_domain: "safety",
          }),
        ],
      }),
    );
    const commitmentSection = planner.traceSummary.sections.commitments;

    expect(Math.ceil(criticalDirective.length / 4)).toBeLessThan(8_000);
    expect(allSystemText(planner)).toContain("&amp;".repeat(15_000));
    expect(commitmentSection?.estimatedTokens).toBeGreaterThan(8_000);
    expect(commitmentSection?.criticalOverflow).toBe(true);
    expect(planner.traceSummary.criticalOverflow).toBe(true);
  });

  it("allocates advisory excerpts against their actual XML-escaped rows", () => {
    const planner = build(
      context({
        applicableCommitments: Array.from({ length: 30 }, () => commitment("&".repeat(20_000))),
      }),
    );
    const text = allSystemText(planner);
    const budget = Number(text.match(/advisory_excerpt_reserved_chars="(\d+)"/)?.[1]);

    expect(text.match(/<c /g)).toHaveLength(30);
    expect(budget).toBeGreaterThanOrEqual(96);
    expect(budget).toBeLessThan(320);
    expect(planner.traceSummary.sections.commitments?.estimatedTokens).toBeLessThanOrEqual(8_000);
    expect(planner.traceSummary.sections.commitments?.criticalOverflow).toBe(false);
  });

  it("mechanically bounds schema-valid non-critical labels and reports the compact envelope", () => {
    const hugeTraitLabel = `TRAIT_HEAD_${"x".repeat(200_000)}_TRAIT_TAIL`;
    const planner = build(
      context({
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [
            {
              id: createTraitId(),
              label: hugeTraitLabel,
              strength: 0.8,
              last_reinforced: NOW_MS,
              last_decayed: null,
              state: "established",
              established_at: NOW_MS,
              confidence: 0.9,
              last_tested_at: null,
              last_contradicted_at: null,
              support_count: 1,
              contradiction_count: 0,
              evidence_episode_ids: [],
              provenance: { kind: "manual" },
            },
          ],
        },
      }),
    );
    const text = allSystemText(planner);

    expect(text).toContain("TRAIT_HEAD_");
    expect(text).toContain("_TRAIT_TAIL");
    expect(text).toContain("HEAD+TAIL EXCERPT");
    expect(text).not.toContain(hugeTraitLabel);
    expect(planner.traceSummary.sections.durable_self?.truncationCount).toBe(1);
    expect(planner.traceSummary.targetTokens).toBe(COMPACT_PLANNER_TARGET_TOKENS);
    expect(planner.traceSummary.overallOverflow).toBe(false);
  });

  it("bounds the conversational high-water surface with the measured decision acts and last-contact allowances", () => {
    const freeText = `FIELD_HEAD_${"x".repeat(20_000)}_FIELD_TAIL`;
    // Every row carries the mark of acts derived later, the costlier of the two forms.
    const highWaterDecisionActs = formatSelfDecisionActs({
      decisionActs: [
        {
          kind: "tool_write",
          tool_name: "tool.openQuestions.resolve",
          record_ids: ["oq_aaaaaaaaaaaaaaaa"],
        },
      ],
      decisionActsDerivation: SELF_DECISION_ACTS_DERIVED_FROM_STREAM,
    });
    const goals = Array.from({ length: 8 }, (_, index) =>
      goal(freeText, {
        priority: 10 - index,
        terminal_condition: freeText,
        progress_notes: freeText,
      }),
    );
    const executiveFocus = {
      selected_goal: goals[0]!,
      selected_score: null,
      candidates: goals.map((candidate, index) => ({
        goal_id: candidate.id,
        goal: candidate,
        score: 100 - index,
        components: { priority: 1, deadline_pressure: 1, context_fit: 1, progress_debt: 1 },
        reason: freeText,
      })),
      threshold: 0,
      score_basis: {
        score_context: "turn_selection" as const,
        deadline_lookahead_ms: 1,
        progress_debt_stale_ms: 1,
      },
    };
    const entities = Array.from({ length: 6 }, () => createEntityId());
    const participantProfiles = entities.map((entityId, index) =>
      profileContext(entityId, index, freeText),
    );
    const activeParticipants = participantProfiles.map(({ entityId, displayName, role }) => ({
      entityId,
      displayName,
      role,
    }));
    const relationalSlots = Array.from({ length: 12 }, (_, index) =>
      relationalSlot(entities[index % entities.length]!, freeText),
    );
    const livedEntries = [
      ...Array.from({ length: 10 }, (_, index) =>
        livedEntry({
          id: createSelfDecisionEventId(),
          kind: "self_decision_introspection",
          occurredAt: NOW_MS - index,
          text: freeText,
          outcomeReference: `high_water_outcome_${index}`,
          decisionActs: highWaterDecisionActs,
        }),
      ),
      ...Array.from({ length: 10 }, (_, index) =>
        livedEntry({
          id: `high_water_activity_${index}`,
          kind: "cross_session_activity",
          occurredAt: NOW_MS - index,
          text: freeText,
        }),
      ),
    ];
    const socialEntries = Array.from({ length: 8 }, (_, index) =>
      livedEntry({
        id: createObservedEventId(),
        kind: "observed_social_event",
        occurredAt: NOW_MS - index,
        text: freeText,
      }),
    );
    const baseLedger = evidenceLedger(livedEntries);
    const ledger: EvidenceLedger = {
      ...baseLedger,
      audienceStanding: {
        ...baseLedger.audienceStanding!,
        observedEventIntrospectionEntries: socialEntries,
      },
    };
    const values: DeliberationContext["selfSnapshot"]["values"] = Array.from({ length: 4 }, () => ({
      id: createValueId(),
      label: freeText,
      description: freeText,
      priority: 5,
      created_at: NOW_MS,
      last_affirmed: NOW_MS,
      state: "established",
      established_at: NOW_MS,
      confidence: 0.9,
      last_tested_at: null,
      last_contradicted_at: null,
      support_count: 1,
      contradiction_count: 0,
      evidence_episode_ids: [],
      provenance: { kind: "manual" },
    }));
    const traits: DeliberationContext["selfSnapshot"]["traits"] = Array.from({ length: 4 }, () => ({
      id: createTraitId(),
      label: freeText,
      strength: 0.8,
      last_reinforced: NOW_MS,
      last_decayed: null,
      state: "established",
      established_at: NOW_MS,
      confidence: 0.9,
      last_tested_at: null,
      last_contradicted_at: null,
      support_count: 1,
      contradiction_count: 0,
      evidence_episode_ids: [],
      provenance: { kind: "manual" },
    }));
    const planner = build(
      context({
        selfSnapshot: { values, goals, traits: traits },
        executiveFocus,
        applicableCommitments: Array.from({ length: 12 }, () => commitment(freeText)),
        activeParticipants,
        participantProfiles,
        relationalSlots,
        counterpartLastContacts: highWaterContactRows(freeText),
        evidenceLedger: ledger,
      }),
    );

    expect(planner.traceSummary.sections.goal_index?.estimatedTokens).toBeLessThanOrEqual(
      PLANNER_GOAL_TARGET_TOKENS,
    );
    expect(planner.traceSummary.sections.commitments?.estimatedTokens).toBeLessThanOrEqual(8_000);
    expect(planner.traceSummary.sections.lived_experience?.estimatedTokens).toBeLessThanOrEqual(
      PLANNER_LIVED_EXPERIENCE_TARGET_TOKENS,
    );
    expect(planner.traceSummary.totalEstimatedTokens).toBeGreaterThanOrEqual(20_000);
    expect(planner.traceSummary.totalEstimatedTokens).toBeLessThanOrEqual(
      COMPACT_PLANNER_TARGET_TOKENS,
    );
    expect(planner.traceSummary.overallOverflow).toBe(false);
    expect(planner.traceSummary.truncationCount).toBeGreaterThan(0);
  });

  it("keeps the complete large authority index and reports total overflow", () => {
    const freeText = `LIVE_HEAD_${"x".repeat(2_000)}_LIVE_TAIL`;
    const goals = Array.from({ length: 109 }, (_, index) =>
      goal(`${index}:${freeText}`, {
        priority: 109 - index,
        terminal_condition: freeText,
        progress_notes: freeText,
      }),
    );
    const executiveFocus = {
      selected_goal: goals[0]!,
      selected_score: null,
      candidates: goals.map((candidate, index) => ({
        goal_id: candidate.id,
        goal: candidate,
        score: 1_000 - index,
        components: { priority: 1, deadline_pressure: 1, context_fit: 1, progress_debt: 1 },
        reason: freeText,
      })),
      threshold: 0,
      score_basis: {
        score_context: "turn_selection" as const,
        deadline_lookahead_ms: 1,
        progress_debt_stale_ms: 1,
      },
    };
    const planner = build(
      context({
        selfSnapshot: { values: [], goals, traits: [] },
        executiveFocus,
        applicableCommitments: Array.from({ length: 126 }, (_, index) =>
          commitment(`${index}:${freeText}`),
        ),
        creatorDirectiveBriefing: {
          directives: Array.from({ length: 100 }, (_, index) =>
            creatorDirective(index, `${index}:${freeText}`),
          ),
        },
        counterpartLastContacts: highWaterContactRows(freeText),
      }),
    );

    expect(planner.traceSummary.sections.goal_index?.rowCount).toBe(113);
    expect(planner.traceSummary.sections.commitments?.rowCount).toBeLessThan(126);
    expect(
      (planner.traceSummary.sections.commitments?.rowCount ?? 0) +
        (planner.traceSummary.sections.commitments?.omissionCount ?? 0),
    ).toBe(126);
    expect(planner.traceSummary.sections.authority_and_directives).toMatchObject({
      rowCount: 100,
      omissionCount: 0,
    });
    const authorityRows = selfClosingRows(
      taggedBlock(allSystemText(planner), "borg_planner_authority_context"),
      "d",
    );
    expect(authorityRows).toHaveLength(100);
    expect(Math.max(...authorityRows.map((row) => row.length))).toBeLessThanOrEqual(250);
    const goalBlock = taggedBlock(allSystemText(planner), "borg_planner_goal_digest");
    expect(goalBlock).toContain('complete_membership="true"');
    expect(goalBlock).toContain("<omitted_count>0</omitted_count>");
    expect(planner.traceSummary.sections.goal_index?.estimatedTokens).toBeLessThanOrEqual(
      PLANNER_GOAL_TARGET_TOKENS,
    );
    expect(planner.traceSummary.sections.commitments?.estimatedTokens).toBeLessThanOrEqual(8_000);
    expect(planner.traceSummary.sections.authority_and_directives?.estimatedTokens).toBeGreaterThan(
      4_000,
    );
    expect(planner.traceSummary.totalEstimatedTokens).toBeGreaterThan(
      COMPACT_PLANNER_TARGET_TOKENS,
    );
    expect(planner.traceSummary.overallOverflow).toBe(true);
  });

  it("keeps correction counts outside note excerpts when several identity events compete for wake and planner budgets", async () => {
    const h = await createOfflineTestHarness();
    try {
      for (let i = 0; i < 6; i++) {
        const q = h.openQuestionsRepository.add({
          question: `Question ${i}`,
          urgency: 0.5,
          source: "reflection",
          provenance: { kind: "manual" },
        });
        const evidenceId = createStreamEntryId();
        const resolved = h.openQuestionsRepository.resolve(q.id, {
          resolution_note: `HEAD ${"note ".repeat(2_000)} TAIL`,
          resolution_evidence_stream_entry_ids: [evidenceId],
        });
        for (let j = 0; j < 2; j++) {
          h.identityService.correctOpenQuestionResolution(
            q.id,
            {
              correction_note: `Correction ${i}/${j} ${"text ".repeat(390)}`,
              evidence: [{ id: evidenceId, basis: "own_read" }],
            },
            {
              author: "borg",
              turn_id: "wake",
              turn_kind: "autonomous",
              path: "tool",
              provenance: { kind: "manual" },
            },
            publicMemoryDisclosureLabel(),
            { expectedResolution: openQuestionResolutionIdentity(resolved) },
          );
        }
      }
      const tool = createIdentityEventsListForCognitionTool({
        listEvents: () => h.identityEventRepository.list({ limit: 100 }),
      });
      const { events } = tool.outputSchema.parse(
        await tool.invoke({ limit: 100 }, { sessionId: DEFAULT_SESSION_ID, origin: "autonomous" }),
      );
      expect(events).toHaveLength(12);
      const trigger = {
        source_name: "scheduled_reflection",
        source_type: "trigger" as const,
        event_id: "multi-correction",
        sort_ts: NOW_MS,
        payload: { recent_identity_events: events },
      };
      const wake = formatAutonomyTriggerContext(trigger);
      const plannerText = plannerAutonomyTriggerText(trigger);
      expect(plannerText).toBe(formatAutonomyTriggerContext(trigger, 4_000));
      for (const [text, budget] of [
        [wake, 32_000],
        [plannerText, 4_000],
      ] as const) {
        expect(text.length).toBeLessThanOrEqual(budget);
        const payload = JSON.parse(
          text.slice(
            text.indexOf("payload:\n") + "payload:\n".length,
            text.indexOf("\nnote on recent_identity_events:"),
          ),
        );
        const selected: typeof events = payload.recent_identity_events;
        expect(selected.length).toBeGreaterThan(0);
        expect(text).toContain(
          `recent_identity_events_omitted: ${events.length - selected.length}.`,
        );
        if (budget === 4_000) expect(selected.length).toBeLessThan(events.length);
        for (const row of selected) {
          const original = events.find((event) => event.id === row.id)!;
          for (const key of ["old", "new"] as const) {
            const snapshot = row.resolution_correction_snapshots![key];
            const count =
              original.resolution_correction_snapshots![key].resolution_correction_count;
            expect(snapshot.resolution_correction_count).toBe(count);
            expect(
              (snapshot.resolution_corrections?.length ?? 0) +
                (snapshot.resolution_corrections_omitted?.count ?? 0),
            ).toBe(count ?? 0);
            for (const correction of snapshot.resolution_corrections ?? []) {
              expect(correction.disclosure_label).toBeDefined();
              expect(correction.text).toBe(
                original.resolution_correction_snapshots![key].resolution_corrections?.find(
                  (c) => c.seq === correction.seq,
                )?.text,
              );
            }
          }
          expect(row.change.excerpt_exact).toBe(false);
        }
      }
    } finally {
      await h.cleanup();
    }
  });

  it.each([6_000, 100_000])(
    "keeps the autonomy bounding notice first on the final planner surface (%i chars)",
    (textChars) => {
      const planner = build(
        context({
          turnOrigin: "autonomous",
          autonomyTrigger: {
            source_name: "scheduled_reflection",
            source_type: "trigger",
            event_id: "scheduled-reflection:1000",
            sort_ts: NOW_MS,
            payload: {
              recent_identity_events: [
                {
                  id: 1,
                  record_type: "goal",
                  record_id: "goal_aaaaaaaaaaaaaaaa",
                  action: "update",
                  change: { excerpt_head: "old-to-new", excerpt_tail: null, excerpt_exact: false },
                },
              ],
              prior_self_thought: { text: "x".repeat(textChars) },
            },
          },
        }),
      );
      const surface = taggedBlock(allSystemText(planner), "autonomy_trigger");
      expect(surface).toMatch(/^<autonomy_trigger[^>]*>excerpt_notice:/);
      expect(surface).toContain("mechanically bounded to 4000 chars");
      expect(surface).toContain("old-to-new change excerpt is bounded to 1500 chars");
      expect(surface).toContain("recent_identity_events_omitted: 0");
      expect(surface.match(/excerpt_notice:/g)).toHaveLength(1);
      expect(surface).toContain("[ELIDED]");
    },
  );

  it("keeps every presented dormant question's id and opening on the planner surface", () => {
    const audience = ["ent_aaaaaaaaaaaaaaaa", "ent_bbbbbbbbbbbbbbbb", "ent_cccccccccccccccc"];
    const label = {
      disclosure: `disclosure_class=relationship_private origin_audience=${audience.join(",")} private-to=${audience.join(",")}; I can use this internally; I do not disclose it to the current audience unless authorized`,
      disclosure_label: {
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: audience,
        private_to_entity_ids: audience,
        public_to_entity_ids: [],
      },
    };
    const episodes = (offset: number) =>
      Array.from({ length: 5 }, (_, index) => ({
        id: `ep_${String(offset + index).padStart(16, "d")}`,
        title: `Wątek ${offset + index}`,
        narrative: "narracja epizodu ".repeat(100),
        ...label,
        citation_chain: Array.from({ length: 2 }, (_, entry) => ({
          id: `strm_${String((offset + index) * 2 + entry).padStart(16, "e")}`,
          content: "wpis strumienia ".repeat(30),
          ...label,
        })),
      }));
    const trigger = {
      source_name: "open_question_dormant",
      source_type: "trigger" as const,
      event_id: "oq_ffffffffffffffff:1786492800000",
      sort_ts: NOW_MS - 86_400_000,
      payload: {
        open_question_id: "oq_ffffffffffffffff",
        question: `Czy wczesna flaga była diagnozą? ${"Które pole by to rozstrzygnęło? ".repeat(20)}Koniec.`,
        urgency: 0.41,
        last_touched: NOW_MS - 86_400_000,
        unresolved_rumination_ticks: 4,
        last_ruminated_at: NOW_MS - 86_000_000,
        ...label,
        additional_questions: [
          {
            open_question_id: "oq_gggggggggggggggg",
            question: `この問いは計画の頁に届くか。${"どの欄が決めるのか。".repeat(40)}終わり`,
            urgency: 0.34,
            last_touched: NOW_MS - 86_300_000,
            unresolved_rumination_ticks: 1,
            last_ruminated_at: null,
            ...label,
            related_episodes: episodes(5),
          },
        ],
        related_episodes: episodes(0),
      },
    };
    // A head+tail crop of the shared rendering, the planner's former bound, cut the second
    // question out of the middle while the wake still latched it.
    expect(headTailPlannerExcerpt(formatAutonomyTriggerContext(trigger), 4_000).text).not.toContain(
      "oq_gggggggggggggggg",
    );

    const surface = taggedBlock(
      allSystemText(build(context({ turnOrigin: "autonomous", autonomyTrigger: trigger }))),
      "autonomy_trigger",
    );
    expect(surface).toContain('"open_question_id": "oq_ffffffffffffffff"');
    expect(surface).toContain('"open_question_id": "oq_gggggggggggggggg"');
    expect(surface).toContain("Czy wczesna flaga była diagnozą?");
    expect(surface).toContain("この問いは計画の頁に届くか。");
    expect(surface).toContain("mechanically bounded to 4000 chars");
    expect(surface).toContain("related_episodes_omitted: 10.");
    expect(surface).not.toContain("payload_fields_omitted");
    expect(surface).not.toContain("HEAD+TAIL EXCERPT");
  });

  it("keeps every presented dormant question's id on the planner surface when labels outgrow its cap", () => {
    const audience = Array.from(
      { length: 8 },
      (_, index) => `ent_${String(index).padStart(16, "h")}`,
    );
    const label = {
      disclosure: `disclosure_class=self_private origin_audience=${audience.join(",")} private-to=${audience.join(",")}; I can use this internally; I do not disclose it to the current audience unless authorized`,
      disclosure_label: {
        disclosure_class: "self_private",
        origin_audience_entity_ids: audience,
        private_to_entity_ids: audience,
        public_to_entity_ids: [],
      },
    };
    const question = (id: string, text: string, offsetMs: number) => ({
      open_question_id: id,
      question: text,
      urgency: 0.5,
      last_touched: NOW_MS - offsetMs,
      unresolved_rumination_ticks: 0,
      last_ruminated_at: null,
      ...label,
      related_episodes: Array.from({ length: 5 }, (_, index) => ({
        id: `ep_${id.slice(3, 8)}${String(index).padStart(11, "i")}`,
        narrative: "narracja epizodu ".repeat(40),
        ...label,
      })),
    });
    const ids = ["oq_jjjjjjjjjjjjjjjj", "oq_kkkkkkkkkkkkkkkk", "oq_llllllllllllllll"];
    const trigger = {
      source_name: "open_question_dormant",
      source_type: "trigger" as const,
      event_id: `${ids[0]}:${NOW_MS - 86_400_000}`,
      sort_ts: NOW_MS - 86_400_000,
      payload: {
        ...question(
          ids[0]!,
          `Czy to pole coś zapisuje? ${"Gdzie to widać? ".repeat(15)}`,
          86_400_000,
        ),
        additional_questions: [
          question(ids[1]!, `この問いは計画に届くか。${"どの欄か。".repeat(30)}`, 86_300_000),
          question(ids[2]!, `Did the plan see this one? ${"Which page? ".repeat(20)}`, 86_200_000),
        ],
        prior_self_thought: { text: "poprzednia myśl ".repeat(20), ...label },
      },
    };

    const surface = taggedBlock(
      allSystemText(build(context({ turnOrigin: "autonomous", autonomyTrigger: trigger }))),
      "autonomy_trigger",
    );
    for (const id of ids) {
      expect(surface).toContain(`"open_question_id": "${id}"`);
    }
    expect(surface).toContain("mechanically bounded to 4000 chars");
    expect(surface).toMatch(/payload_fields_omitted: \d+\./);
    expect(surface).not.toContain("HEAD+TAIL EXCERPT");
    // Labels alone outgrow the cap, so the fit cut the questions to their ids; their texts come
    // back whole beside those labels, and so does the thought.
    const payload = autonomyTriggerPayload(plannerAutonomyTriggerText(trigger));
    const sources = [trigger.payload, ...trigger.payload.additional_questions];
    for (const [index, row] of [payload, ...payload.additional_questions].entries()) {
      expect(row.open_question_id).toBe(ids[index]);
      expect(row.question).toBe(sources[index]!.question);
      expect(row.disclosure_label).toEqual(label.disclosure_label);
    }
    expect(payload.prior_self_thought.text).toBe(trigger.payload.prior_self_thought.text);
  });

  describe("texts the wake is about", () => {
    const label = (audience: string[]) => ({
      disclosure: `disclosure_class=relationship_private origin_audience=${audience.join(",")} private-to=${audience.join(",")}; I can use this internally; I do not disclose it to the current audience unless authorized`,
      disclosure_label: {
        disclosure_class: "relationship_private",
        origin_audience_entity_ids: audience,
        private_to_entity_ids: audience,
        public_to_entity_ids: [],
      },
    });
    const audience = ["ent_mmmmmmmmmmmmmmmm", "ent_nnnnnnnnnnnnnnnn"];
    const thought = {
      text: `Ostatni wpis w dzienniku. ${"Sprawdziłem jedno pole i odłożyłem resztę. ".repeat(30)}`,
      updated_at: NOW_MS - 3_600_000,
      self_entity_id: "ent_oooooooooooooooo",
      ...label([]),
    };
    // Everything but the texts the wake is about, which the fit and the planner page share.
    const withoutWholeTexts = (payload: Record<string, unknown>) => {
      const strip = (row: unknown) => {
        if (row === null || typeof row !== "object") return row;
        const {
          question: _question,
          disclosure: _disclosure,
          disclosure_label: _label,
          ...rest
        } = row as Record<string, unknown>;
        return rest;
      };
      const { prior_self_thought: _thought, additional_questions, ...rest } = payload;
      return {
        ...(strip(rest) as Record<string, unknown>),
        additional_questions: Array.isArray(additional_questions)
          ? additional_questions.map(strip)
          : additional_questions,
      };
    };

    it("shows every presented question and the carried thought whole when labels and structure nearly fill the cap", () => {
      const question = (id: string, text: string, offset: number) => ({
        open_question_id: id,
        question: text,
        urgency: 0.4,
        last_touched: NOW_MS - 86_400_000 + offset * 60_000,
        unresolved_rumination_ticks: 2,
        last_ruminated_at: NOW_MS - 86_000_000,
        ...label(audience),
        related_episodes: Array.from({ length: 5 }, (_, index) => ({
          id: `ep_${String(offset + index).padStart(16, "p")}`,
          title: `Wątek ${offset + index}`,
          narrative: "narracja epizodu ".repeat(60),
          ...label(audience),
        })),
      });
      const trigger = {
        source_name: "open_question_dormant",
        source_type: "trigger" as const,
        event_id: `oq_qqqqqqqqqqqqqqqq:${NOW_MS - 86_400_000}`,
        sort_ts: NOW_MS - 86_400_000,
        payload: {
          ...question(
            "oq_qqqqqqqqqqqqqqqq",
            `Czy pierwszy zapis był już tą samą diagnozą? ${"Które pole by to rozstrzygnęło? ".repeat(14)}Koniec.`,
            0,
          ),
          additional_questions: [
            question(
              "oq_rrrrrrrrrrrrrrrr",
              `この沈黙は選択だったのか、それとも切れた配線だったのか。${"どの記録が決めるのか。".repeat(30)}終わり`,
              5,
            ),
            question(
              "oq_ssssssssssssssss",
              `Was the second note a copy of the first one? ${"Which field would tell them apart? ".repeat(14)}End.`,
              10,
            ),
          ],
          prior_self_thought: thought,
        },
      };
      const sources = [trigger.payload, ...trigger.payload.additional_questions];
      // The fit at the planner's cap alone: labels and structure leave every text a short excerpt.
      const fitted = formatAutonomyTriggerContext(trigger, 4_000);
      const fit = autonomyTriggerPayload(fitted);
      for (const [index, row] of [fit, ...fit.additional_questions].entries()) {
        expect(row.question).not.toBe(sources[index]!.question);
      }
      expect(fit.prior_self_thought?.text).not.toBe(thought.text);

      const surface = plannerAutonomyTriggerText(trigger);
      const payload = autonomyTriggerPayload(surface);
      for (const [index, row] of [payload, ...payload.additional_questions].entries()) {
        const source = sources[index]!;
        expect(row.open_question_id).toBe(source.open_question_id);
        expect(row.question).toBe(source.question);
        expect(row.disclosure).toBe(source.disclosure);
        expect(row.disclosure_label).toEqual(source.disclosure_label);
      }
      expect(payload.prior_self_thought.text).toBe(thought.text);
      expect(payload.prior_self_thought.disclosure_label).toEqual(thought.disclosure_label);
      // The cap still governs everything else exactly as it did, and no later crop undid the fit.
      expect(withoutWholeTexts(payload)).toEqual(withoutWholeTexts(fit));
      expect(autonomyTriggerNotes(surface)).toBe(autonomyTriggerNotes(fitted));
      expect(surface.length).toBeGreaterThan(4_000);
      expect(surface).not.toContain("HEAD+TAIL EXCERPT");
    });

    it("changes only the carried thought on a reflection wake", () => {
      const events = Array.from({ length: 6 }, (_, index) => ({
        id: 900 + index,
        record_type: "trait",
        record_id: `trt_${String(index).padStart(16, "v")}`,
        action: "decay",
        reason: null,
        ts: NOW_MS - index * 60_000,
        change: {
          format: "top_level_fields_old_to_new",
          changed_fields: ["strength"],
          excerpt_head: `{"strength":{"old":0.${index}${"1".repeat(600)}`,
          excerpt_tail: `${"2".repeat(600)}}}`,
          excerpt_exact: false,
          excerpt_chars: 1_206,
          source_chars: 4_000,
        },
        ...label(audience),
      }));
      const trigger = {
        source_name: "scheduled_reflection",
        source_type: "trigger" as const,
        event_id: `scheduled-reflection:${NOW_MS}`,
        sort_ts: NOW_MS,
        payload: {
          interval_ms: 14_400_000,
          recent_identity_events: events,
          prior_self_thought: thought,
        },
      };
      const fitted = formatAutonomyTriggerContext(trigger, 4_000);
      const fit = autonomyTriggerPayload(fitted);
      const surface = plannerAutonomyTriggerText(trigger);
      const payload = autonomyTriggerPayload(surface);
      const omittedEvents = (text: string) =>
        /recent_identity_events_omitted: (\d+)\./.exec(text)?.[1];

      expect(fit.prior_self_thought.text).not.toBe(thought.text);
      expect(payload.prior_self_thought.text).toBe(thought.text);
      expect({ ...payload.prior_self_thought, text: null }).toEqual({
        ...fit.prior_self_thought,
        text: null,
      });
      // The identity events keep the count and the excerpts the fit gave them.
      expect(fit.recent_identity_events.length).toBeGreaterThan(0);
      expect(fit.recent_identity_events.length).toBeLessThan(events.length);
      expect({ ...payload, prior_self_thought: null }).toEqual({
        ...fit,
        prior_self_thought: null,
      });
      expect(omittedEvents(surface)).toBe(omittedEvents(fitted));
      expect(autonomyTriggerNotes(surface)).toBe(autonomyTriggerNotes(fitted));
    });
  });

  it("keeps the generic excerpt shape mechanical and announces every cut", () => {
    const source = `HEAD_${"x".repeat(500)}_TAIL`;
    const excerpt = headTailPlannerExcerpt(source, 120);

    expect(excerpt.truncated).toBe(true);
    expect(excerpt.text).toContain("HEAD_");
    expect(excerpt.text).toContain("_TAIL");
    expect(excerpt.text).toContain("HEAD+TAIL EXCERPT");
    expect(excerpt.text).toContain(`total=${source.length}`);
    expect(excerpt.elidedChars).toBeGreaterThan(0);
  });

  it("renders a zero-length source as an exact zero-character excerpt", () => {
    expect(headTailPlannerExcerpt("", 120)).toEqual({
      text: "",
      truncated: false,
      renderedChars: 0,
      totalChars: 0,
      elidedChars: 0,
    });
  });

  it("keeps astral characters whole across both planner head and tail cuts", () => {
    const source = `a${"😀".repeat(500)}b`;
    const excerpt = headTailPlannerExcerpt(source, 120);
    const hasLoneSurrogate = Array.from(excerpt.text).some((character) => {
      const codePoint = character.codePointAt(0) ?? 0;
      return codePoint >= 0xd800 && codePoint <= 0xdfff;
    });

    expect(excerpt.text).toMatch(/^a😀/u);
    expect(excerpt.text).toMatch(/😀b$/u);
    expect(hasLoneSurrogate).toBe(false);
  });
});
