import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { afterEach, describe, expect, it, vi } from "vitest";
import { makeAutobiographicalPeriod } from "../../test-support/factories/memory.js";

import { operatorAttentionPromptRow } from "../../memory/operator-attention/disclosure.js";
import {
  selfPrivateMemoryDisclosureLabel,
  unknownMemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import { pendingActionResolutionId } from "../../memory/working/index.js";
import type { LLMCompleteResult } from "../../llm/index.js";
import { goalSchema } from "../../memory/self/types.js";
import { FixedClock } from "../../util/clock.js";
import {
  DEFAULT_SESSION_ID,
  createCreatorDirectiveId,
  createEntityId,
  createExecutiveStepId,
  createGoalId,
  createStreamEntryId,
} from "../../util/ids.js";
import { FakeLLMClient } from "../../llm/test-support/fake-client.js";
import type { DeliberationContext } from "./types.js";
import { renderEntry } from "../evidence-ledger/section-rendering.js";
import {
  buildBaseSystemPrompt,
  buildCacheableBaseSystemPromptParts,
} from "./prompt/system-prompt.js";
import {
  buildPlannerContextCaptureRecord,
  anchorPlannerRequest,
  captureCompactPlannerContext,
  createPlannerCaptureRenderInput,
  parsePlannerContextCaptureRecord,
  PlannerContextCapture,
  plannerContextCapturePath,
  plannerSurfaceText,
  renderCapturedPlannerSurfacePair,
  type PlannerContextCaptureRecord,
} from "./planner-context-capture.js";
import { replayPlannerContextCapture } from "./planner-ab-replay.js";
import { createS2PlannerRequestSnapshot } from "./s2-planner.js";
import { waitForContextCaptureMaintenance } from "./context-capture-storage.js";

const NOW_MS = Date.UTC(2026, 7, 13, 20, 0, 0);
const tempDirs: string[] = [];

afterEach(async () => {
  await waitForContextCaptureMaintenance();
  vi.restoreAllMocks();
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

function context(overrides: Partial<DeliberationContext> = {}): DeliberationContext {
  return {
    sessionId: DEFAULT_SESSION_ID,
    nowMs: NOW_MS,
    turnId: "turn_capture_test",
    userMessage: "Please plan this carefully.",
    perception: {
      entities: [],
      mode: "reflective",
      affectiveSignal: { valence: 0, arousal: 0, dominant_emotion: null },
      temporalCue: null,
    },
    retrievalResult: [],
    workingMemory: {
      session_id: DEFAULT_SESSION_ID,
      turn_counter: 8,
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
    ...overrides,
  };
}

function renderInput(sourceContext = context()) {
  const options = {
    retrievalContextBudget: 8_000,
    semanticContextBudget: 16_000,
    nowMs: NOW_MS,
  };
  const baseSystemPrompt = buildBaseSystemPrompt(sourceContext, options);
  const cacheable = buildCacheableBaseSystemPromptParts(sourceContext, options);

  return createPlannerCaptureRenderInput({
    context: sourceContext,
    legacyBaseSystemPrompt: baseSystemPrompt,
    compactStaticPrefix: cacheable.staticPrefix,
    compactPlannerLedger: null,
    additionalPromptSections: [
      { blockId: "borg_session_reentry_continuity", text: "re-entry test block" },
    ],
    dialogueMessages: [{ role: "user", content: sourceContext.userMessage }],
    model: "claude-opus-test",
    maxTokens: 4_096,
  });
}

function record(input = renderInput()): PlannerContextCaptureRecord {
  const liveSurface = renderCapturedPlannerSurfacePair(input).compact.rendered.system;
  const liveOutput = {
    plan: {
      uncertainty: "",
      verification_steps: [],
      tensions: [],
      voice_note: "",
      emission_recommendation: "emit" as const,
      intents: [],
    },
    reasoning: "reference reasoning",
    usage: { input_tokens: 100, output_tokens: 20, stop_reason: "tool_use" },
  };
  return buildPlannerContextCaptureRecord({
    captureId: "capture_test",
    capturedAt: NOW_MS,
    liveSurfaceVariant: "compact",
    renderInput: input,
    liveOutcome: {
      status: "completed",
      attempts: 1,
      structuralReason: "emit_turn_plan",
    },
    liveOutput,
    liveRequest: anchorPlannerRequest(
      createS2PlannerRequestSnapshot({
        attempt: 1,
        system: liveSurface,
        messages: input.dialogueMessages,
        model: input.model,
        maxTokens: input.maxTokens,
        ...(input.thinking === undefined ? {} : { thinking: input.thinking }),
        ...(input.effort === undefined ? {} : { effort: input.effort }),
        ...(input.compactContext.turnOrigin === undefined
          ? {}
          : { turnOrigin: input.compactContext.turnOrigin }),
      }),
    ),
  });
}

// A last-contact row whose three marks each carry a source record, the no-reply turn's included.
function counterpartContactRow() {
  const entityId = createEntityId();
  const mark = (occurredAt: number) => ({
    occurredAt,
    sessionId: DEFAULT_SESSION_ID,
    audienceEntityId: entityId,
    sourceStreamEntryIds: [createStreamEntryId()],
  });
  return {
    entityId,
    displayName: "Peer",
    theirLastMessage: mark(NOW_MS - 3 * 60_000),
    myLastMessage: mark(NOW_MS - 2 * 60_000),
    myLaterTurnWithoutReply: mark(NOW_MS - 60_000),
    disclosureLabel: selfPrivateMemoryDisclosureLabel([entityId]),
  };
}

describe("planner context capture", () => {
  it.each([
    null,
    {
      shown_episodes: 3,
      omitted_episodes: 5,
      window_rule: "newest_contiguous_suffix" as const,
      limiting_bound: "maxEpisodesPerRun" as const,
    },
  ])("preserves and clones recalled-period coverage through capture and replay: %j", (coverage) => {
    const source = context({
      evidenceLedger: {
        sections: [
          {
            id: "autobiographical_recall",
            label: "Recalled periods",
            entries: [
              {
                id: "recalled_period",
                source_type: "system_metadata",
                session_scope: "global",
                actor: "memory",
                trust_rank: 1,
                text: "My recalled period narrative.",
                state_metadata: {
                  source_kind: "autobiographical_period",
                  narrative_coverage: coverage,
                },
              },
            ],
          },
        ],
        transcriptIncluded: false,
        transcriptCompacted: false,
        originalTranscriptTokenEstimate: 0,
        compactedTranscriptEntryCount: 0,
        rawPreservedUserTranscriptEntryCount: 0,
        estimatedTokens: 0,
      },
    });
    const input = renderInput(source);
    const captured = input.compactContext.evidenceLedger!.sections[0]!.entries[0]!;
    expect(captured.state_metadata?.narrative_coverage).toEqual(coverage);
    if (coverage !== null) {
      expect(captured.state_metadata?.narrative_coverage).not.toBe(coverage);
      coverage.shown_episodes = 99;
    }
    const parsed = parsePlannerContextCaptureRecord(JSON.parse(JSON.stringify(record(input))));
    const replayed = parsed.render_input.compactContext.evidenceLedger!.sections[0]!.entries[0]!;
    expect(replayed.text).toBe("My recalled period narrative.");
    expect(renderEntry(replayed)).toContain(
      coverage === null
        ? "Latest narration pass input: coverage unknown."
        : "Latest narration pass input: newest 3 episodes shown (contiguous suffix, chronological order); 5 earlier episodes omitted; limiting bound: maxEpisodesPerRun.",
    );
  });
  it.each([
    null,
    {
      shown_episodes: 3,
      omitted_episodes: 5,
      window_rule: "newest_contiguous_suffix" as const,
      limiting_bound: "maxInputTokensPerRun" as const,
    },
  ])("round-trips narrative coverage into both replay surfaces: %j", (coverage) => {
    const input = renderInput(
      context({
        selfSnapshot: {
          values: [],
          goals: [],
          traits: [],
          currentPeriod: makeAutobiographicalPeriod({ narrative_coverage: coverage }),
        },
      }),
    );
    const parsed = parsePlannerContextCaptureRecord(JSON.parse(JSON.stringify(record(input))));
    const pair = renderCapturedPlannerSurfacePair(parsed.render_input);
    const expected =
      coverage === null
        ? "Latest narration pass input: coverage unknown."
        : "Latest narration pass input: newest 3 episodes shown (contiguous suffix, chronological order); 5 earlier episodes omitted; limiting bound: maxInputTokensPerRun.";
    expect(JSON.stringify(parsed)).toContain('"narrative_coverage":' + JSON.stringify(coverage));
    expect(JSON.stringify(pair.legacy.rendered.system)).toContain(expected);
    expect(JSON.stringify(pair.compact.rendered.system)).toContain(expected);
  });
  it("keeps capture disabled at sample rate zero without touching the data dir", () => {
    const dataDir = mkdtempSync(join(tmpdir(), "borg-planner-capture-off-"));
    tempDirs.push(dataDir);
    const capture = new PlannerContextCapture({
      dataDir,
      sampleRate: 0,
      random: () => 0,
    });

    expect(capture.shouldCapture()).toBe(false);
    expect(existsSync(plannerContextCapturePath(dataDir))).toBe(false);
    expect(existsSync(join(dataDir, "captures"))).toBe(false);
  });

  it("round-trips the rendering closure through JSON with byte-identical paired surfaces", () => {
    const repositoryGet = vi.fn();
    const reRetrieve = vi.fn();
    const attentionRows = [
      operatorAttentionPromptRow({
        record_key: "cclink:capture",
        filed_at: NOW_MS,
        filer_entity_id: createEntityId(),
        subject: "Capture subject",
      }),
      operatorAttentionPromptRow({
        record_key: "cclink:unknown",
        filed_at: NOW_MS - 1,
        filer_entity_id: createEntityId(),
        subject: null,
        disclosure_label: unknownMemoryDisclosureLabel(),
      }),
    ];
    const input = renderInput(
      context({
        entityRepository: {
          get: repositoryGet,
        } as unknown as DeliberationContext["entityRepository"],
        reRetrieve,
        turnMechanismEvidence: {
          recentSuppressions: [],
          recentRegenerations: [],
          autonomySchedulerState: {
            operatorAttentionIndex: {
              total: 125,
              subjectless: 4,
              records: attentionRows,
            },
            observedAt: NOW_MS,
            enabled: true,
            tickInFlight: false,
            intervalMs: 60_000,
            droppedIntervalFires: { since_interval_armed: 0, current_tick: null },
            intervalArmedAt: NOW_MS - 3_600_000,
            // Non-empty on purpose: an empty list round-trips through a
            // projector that drops the field just as well as through one that
            // carries it, and this pair is the only guard on that boundary.
            sources: [
              {
                name: "executive_focus_due",
                type: "trigger",
                category: "operational",
                enabled: true,
                next_due_at: NOW_MS + 120_000,
                runtime_holds: [
                  { kind: "event_retry", until: NOW_MS + 180_000, event_id: "goal-retry:1" },
                ],
              },
              {
                name: "mood_valence_drop",
                type: "condition",
                category: "operational",
                enabled: true,
              },
            ],
            nextTickAt: NOW_MS + 60_000,
            scheduledTickAt: NOW_MS + 60_000,
            fleetBrake: {
              enabled: true,
              empty_streak: 0,
              empty_streak_threshold: 5,
              streak_anchor_ts: null,
              cooldown_until: null,
              error_streak: 0,
              error_streak_threshold: 3,
              error_paused_until: null,
              bypass_count: 0,
              freshness_bypass_cap: 3,
              window_outcomes: {
                headway: 0,
                silent: 0,
                error: 0,
                busy: 0,
                interrupted: 0,
                not_run: 0,
              },
              window_headway_reasons: { total: 0, without_detail: 0, reasons: [] },
              window_error_reasons: { total: 0, without_detail: 0, reasons: [] },
              window_silent_reasons: { total: 0, without_detail: 0, reasons: [] },
              window_interrupted_reasons: { total: 0, without_detail: 0, reasons: [] },
            },
            budget: {
              max_wakes_per_window: 6,
              window_ms: 60 * 60_000,
              window_started_at: NOW_MS - 60 * 60_000,
              source_budgets: [{ source: "executive_focus_due", usage: 2, limit: 2 }],
              used_in_current_window: 1,
              reserved_contemplative_wakes_per_window: 2,
              contemplative_used_in_current_window: 1,
              wakes_in_current_window_by_trigger: [
                {
                  trigger_name: "scheduled_wake",
                  wake_count: 1,
                  in_flight: 1,
                  in_flight_started_at: [NOW_MS - 30 * 60_000],
                  outcome_counts: {
                    headway: 0,
                    silent: 0,
                    error: 0,
                    busy: 0,
                    interrupted: 0,
                    not_run: 0,
                  },
                },
              ],
              next_budget_slot_frees_at: NOW_MS + 20 * 60_000,
            },
          },
        },
      }),
    );
    const livePair = renderCapturedPlannerSurfacePair(input);
    const serialized = JSON.stringify(record(input));
    const parsed = parsePlannerContextCaptureRecord(JSON.parse(serialized) as unknown);
    const replayPair = renderCapturedPlannerSurfacePair(parsed.render_input);

    expect(replayPair.compact.rendered.system).toEqual(livePair.compact.rendered.system);
    expect(replayPair.legacy.rendered.system).toEqual(livePair.legacy.rendered.system);
    expect(plannerSurfaceText(replayPair.compact.rendered.system)).toContain(
      "Harness scheduler state",
    );
    expect(plannerSurfaceText(replayPair.compact.rendered.system)).toContain("in_flight=1");
    expect(plannerSurfaceText(replayPair.compact.rendered.system)).toContain(
      'source_cap=2/2 window=1h rolling hold=source_cap hold=event_retry event_id="goal-retry:1"',
    );
    expect(replayPair.legacy.rendered.system).toContain("Harness scheduler state");
    expect(replayPair.legacy.rendered.system).toContain(
      "Operator attention records: total=125, 4 without a subject",
    );
    expect(plannerSurfaceText(replayPair.compact.rendered.system)).toContain(
      "Operator attention records: total=125, 4 without a subject",
    );
    expect(plannerSurfaceText(replayPair.compact.rendered.system)).toContain("Capture subject");
    const capturedRows =
      parsed.render_input.compactContext.turnMechanismEvidence?.autonomySchedulerState
        ?.operatorAttentionIndex?.records;
    expect(capturedRows).toEqual(attentionRows);
    expect(capturedRows?.[0]?.disclosure_label).not.toBe(attentionRows[0]?.disclosure_label);
    const replayRows = plannerSurfaceText(replayPair.compact.rendered.system)
      .split("\n")
      .filter((line) => line.includes("| subject="));
    expect(replayRows).toHaveLength(2);
    expect(replayRows[0]).toContain("disclosure_class=operator_private");
    expect(replayRows[1]).toContain("disclosure_class=unknown");
    expect(replayPair.compact.fingerprint).toEqual(livePair.compact.fingerprint);
    expect(replayPair.legacy.fingerprint).toEqual(livePair.legacy.fingerprint);
    expect(parsed.expected_surfaces).toEqual({
      compact: livePair.compact.fingerprint,
      legacy: livePair.legacy.fingerprint,
    });
    expect(parsed.render_input.compactContext).not.toHaveProperty("entityRepository");
    expect(parsed.render_input.compactContext).not.toHaveProperty("reRetrieve");
    expect(repositoryGet).not.toHaveBeenCalled();
    expect(reRetrieve).not.toHaveBeenCalled();
  });

  it("replays global pending handles, labels, and rotation on both planner surfaces", () => {
    const input = renderInput(
      context({
        turnOrigin: "autonomous",
        pendingActionProjection: {
          degraded: [DEFAULT_SESSION_ID],
          completed_pending_cleanup: [
            {
              session_id: DEFAULT_SESSION_ID,
              pending_action_id: "pact_9999999999999999",
              action_id: pendingActionResolutionId({
                session_id: DEFAULT_SESSION_ID,
                pending_action_id: "pact_9999999999999999",
              }),
              audience_entity_id: null,
              ...memoryDisclosurePayloadFields(unknownMemoryDisclosureLabel()),
            },
          ],
          actions: Array.from({ length: 25 }, (_, i) => ({
            session_id: DEFAULT_SESSION_ID,
            pending_action_id: `pact_${String(i).padStart(16, "0")}`,
            description: `Intent ${i}`,
            next_action: null,
            audience_entity_id: null,
            ...memoryDisclosurePayloadFields(unknownMemoryDisclosureLabel()),
          })),
        },
      }),
    );
    const live = renderCapturedPlannerSurfacePair(input);
    const parsed = parsePlannerContextCaptureRecord(JSON.parse(JSON.stringify(record(input))));
    const replay = renderCapturedPlannerSurfacePair(parsed.render_input);
    expect(replay.compact.rendered.system).toEqual(live.compact.rendered.system);
    expect(replay.legacy.rendered.system).toEqual(live.legacy.rendered.system);
    expect(plannerSurfaceText(replay.compact.rendered.system)).toContain(
      'working_intents_rotation="15"',
    );
    expect(replay.legacy.rendered.system).toContain('rotation="15"');
    expect(plannerSurfaceText(replay.compact.rendered.system)).toContain(
      'pending_action_id="pact_0000000000000015"',
    );
    expect(replay.legacy.rendered.system).toContain("disclosure_label");
    expect(replay.legacy.rendered.system).toContain("Unavailable working-memory files");
    expect(replay.legacy.rendered.system).toContain("completed_pending_cleanup");
    expect(plannerSurfaceText(replay.compact.rendered.system)).toContain(
      "completed_pending_cleanup",
    );
    expect(plannerSurfaceText(replay.compact.rendered.system)).toContain(
      "working_intents_degraded",
    );
  });

  it.each([0, 1])(
    "replays a version-2 capture without a subjectless count and %i displayed null-subject rows",
    (shownRows) => {
      const raw = JSON.parse(JSON.stringify(record())) as {
        schema_version: number;
        render_input: { compactContext: Record<string, unknown> };
      };
      expect(raw.schema_version).toBe(2);
      const attention = {
        total: 125,
        records: Array.from({ length: shownRows }, () =>
          operatorAttentionPromptRow({
            record_key: "historical-filing",
            filed_at: NOW_MS,
            filer_entity_id: createEntityId(),
            subject: null,
          }),
        ),
      };
      raw.render_input.compactContext.turnMechanismEvidence = {
        recentSuppressions: [],
        recentRegenerations: [],
        autonomySchedulerState: {
          operatorAttentionIndex: attention,
          observedAt: NOW_MS,
          enabled: true,
          tickInFlight: false,
          intervalMs: 60_000,
          droppedIntervalFires: { since_interval_armed: 0, current_tick: null },
          intervalArmedAt: NOW_MS,
          nextTickAt: NOW_MS + 60_000,
          scheduledTickAt: NOW_MS + 60_000,
          sources: [],
          fleetBrake: {
            enabled: true,
            empty_streak: 0,
            empty_streak_threshold: 5,
            streak_anchor_ts: null,
            cooldown_until: null,
            error_streak: 0,
            error_streak_threshold: 3,
            error_paused_until: null,
            bypass_count: 0,
            freshness_bypass_cap: 3,
            window_outcomes: {
              headway: 0,
              silent: 0,
              error: 0,
              busy: 0,
              interrupted: 0,
              not_run: 0,
            },
            window_headway_reasons: { total: 0, without_detail: 0, reasons: [] },
            window_error_reasons: { total: 0, without_detail: 0, reasons: [] },
            window_silent_reasons: { total: 0, without_detail: 0, reasons: [] },
            window_interrupted_reasons: { total: 0, without_detail: 0, reasons: [] },
          },
          budget: {
            max_wakes_per_window: 6,
            window_ms: 60 * 60_000,
            window_started_at: NOW_MS - 60 * 60_000,
            used_in_current_window: 0,
            reserved_contemplative_wakes_per_window: 2,
            contemplative_used_in_current_window: 0,
            wakes_in_current_window_by_trigger: [],
            next_budget_slot_frees_at: null,
          },
        },
      };
      const parsed = parsePlannerContextCaptureRecord(raw);
      expect(
        parsed.render_input.compactContext.turnMechanismEvidence?.autonomySchedulerState
          ?.operatorAttentionIndex,
      ).not.toHaveProperty("subjectless");
      const replay = renderCapturedPlannerSurfacePair(parsed.render_input);
      const text = plannerSurfaceText(replay.compact.rendered.system);
      const heading = text
        .split("\n")
        .map((line) => line.trim())
        .find((line) => line.startsWith("Operator attention records:"));
      expect(heading).toBe(
        `Operator attention records: total=125; latest ${shownRows} shown, newest first.`,
      );
      expect(heading).not.toContain("without a subject");
      expect(heading).not.toContain("undefined");
      expect(
        text.split("\n").filter((line) => line.includes("| subject=subject unavailable")),
      ).toHaveLength(shownRows);
    },
  );

  it("preserves block history and answered-edge basis across planner capture and replay", () => {
    const goal = goalSchema.parse({
      id: createGoalId(),
      description: "等待資料",
      priority: 3,
      parent_goal_id: null,
      status: "blocked",
      progress_notes: null,
      last_progress_ts: null,
      created_at: NOW_MS - 60_000,
      target_at: null,
      provenance: { kind: "manual" },
      block_history: [
        {
          blocker: { kind: "until", until: NOW_MS + 60_000 },
          attempt_status: "attempted_unavailable",
          reason: "試しましたが、まだ利用できません。",
          blocked_at: NOW_MS - 30_000,
          unblocked_at: null,
          unblock_reason: null,
        },
      ],
    });
    const source = context({
      selfSnapshot: { values: [], goals: [goal], traits: [] },
      turnMechanismEvidence: {
        recentSuppressions: [],
        recentRegenerations: [],
        answeredWindow: {
          session_id: DEFAULT_SESSION_ID,
          observed_at: NOW_MS,
          state: "recorded",
          basis: {
            turn_id: "turn_answered",
            response_entry_id: "stream_response",
            response_at: NOW_MS - 5_000,
            response_kind: "agent_msg",
            last_answered_entry_id: "stream_answered",
            last_answered_at: NOW_MS - 10_000,
            answered_entry_count: 1,
          },
          outside: {
            state: "arrived_after_edge",
            arrived_after_edge: 2,
            unselected_within_window: 0,
            before_window: 0,
            without_edge: null,
          },
        },
      },
    });
    const input = renderInput(source);
    const parsed = parsePlannerContextCaptureRecord(JSON.parse(JSON.stringify(record(input))));
    expect(parsed.render_input.compactContext.selfSnapshot.goals[0]?.block_history).toEqual(
      goal.block_history,
    );
    expect(parsed.render_input.compactContext.turnMechanismEvidence?.answeredWindow).toEqual(
      source.turnMechanismEvidence?.answeredWindow,
    );
    const replay = renderCapturedPlannerSurfacePair(parsed.render_input);
    const live = renderCapturedPlannerSurfacePair(input);
    expect(replay.compact.rendered.system).toEqual(live.compact.rendered.system);
    expect(replay.legacy.rendered.system).toEqual(live.legacy.rendered.system);
    expect(plannerSurfaceText(replay.compact.rendered.system)).toContain("stream_answered");
    expect(plannerSurfaceText(replay.compact.rendered.system)).toContain(
      goal.block_history![0]!.reason,
    );
  });

  it("reads a pre-projection capture and safely fidelity-gates live replay", async () => {
    const creatorId = createEntityId();
    const directiveId = createCreatorDirectiveId();
    const baseContext = context();
    const source = record(
      renderInput(
        context({
          turnOrigin: "autonomous",
          workingMemory: {
            ...baseContext.workingMemory,
            pending_actions: [
              {
                description: "Historical pending action",
                next_action: "Continue later",
                created_at: NOW_MS - 1_000,
              },
            ],
          },
          creatorDirectiveBriefing: {
            directives: [
              {
                renderMode: "content",
                kind: "subject_fact",
                subjectKind: "borg_self",
                subjectLabel: "Borg",
                semanticSlot: null,
                semanticValue: null,
                canonicalFact: "Captured fact",
                operationalDirective: null,
                mentionPolicy: "answer_if_asked",
                priority: 1,
                createdAt: NOW_MS,
                scope: {
                  directiveId,
                  createdByEntityId: creatorId,
                  sourceSessionId: DEFAULT_SESSION_ID,
                  contentScope: "public",
                  allowedEntityIds: [],
                  excludedEntityIds: [],
                  subjectMayKnow: true,
                  mentionPolicy: "answer_if_asked",
                  deniedAudienceBehavior: "omit",
                  activationScope: "same_as_disclosure",
                  activationAllowedEntityIds: [],
                  activationExcludedEntityIds: [],
                },
              },
            ],
          },
        }),
      ),
    );
    const raw = JSON.parse(JSON.stringify(source)) as {
      render_input: {
        compactContext: {
          workingMemory: Record<string, unknown>;
          creatorDirectiveBriefing: { directives: Record<string, unknown>[] };
          evidenceLedger?: Record<string, unknown>;
          openQuestionsContext?: unknown;
        };
      };
    };
    delete raw.render_input.compactContext.workingMemory.pending_actions;
    delete raw.render_input.compactContext.workingMemory.updated_at;
    delete raw.render_input.compactContext.openQuestionsContext;
    if (
      raw.render_input.compactContext.evidenceLedger !== undefined &&
      raw.render_input.compactContext.evidenceLedger !== null
    ) {
      delete raw.render_input.compactContext.evidenceLedger.sections;
    }
    for (const directive of raw.render_input.compactContext.creatorDirectiveBriefing.directives) {
      delete directive.scope;
    }

    const parsed = parsePlannerContextCaptureRecord(raw);
    const pair = renderCapturedPlannerSurfacePair(parsed.render_input);
    const llm = new FakeLLMClient();
    const replay = await replayPlannerContextCapture(parsed, {
      mode: "live",
      llmClient: llm,
    });

    expect(plannerSurfaceText(pair.compact.rendered.system)).toContain('sps="not_captured"');
    expect(replay.pairing_status).toBe("skipped_fidelity");
    expect(llm.requests).toHaveLength(0);
  });

  it("re-renders a capture whose contact marks predate their source records, with no record", () => {
    const row = counterpartContactRow();
    const raw = JSON.parse(
      JSON.stringify(record(renderInput(context({ counterpartLastContacts: [row] })))),
    ) as {
      render_input: {
        compactContext: {
          counterpartLastContacts: Record<
            "theirLastMessage" | "myLastMessage" | "myLaterTurnWithoutReply",
            { sourceStreamEntryIds?: unknown }
          >[];
        };
      };
    };
    for (const captured of raw.render_input.compactContext.counterpartLastContacts) {
      delete captured.theirLastMessage.sourceStreamEntryIds;
      delete captured.myLastMessage.sourceStreamEntryIds;
      delete captured.myLaterTurnWithoutReply.sourceStreamEntryIds;
    }

    const replay = plannerSurfaceText(
      renderCapturedPlannerSurfacePair(parsePlannerContextCaptureRecord(raw).render_input).compact
        .rendered.system,
    );
    // The capture never held the ids, so the page is the one a no-reply turn without ids renders.
    const withoutRecord = plannerSurfaceText(
      renderCapturedPlannerSurfacePair(
        renderInput(
          context({
            counterpartLastContacts: [
              {
                ...row,
                myLaterTurnWithoutReply: {
                  ...row.myLaterTurnWithoutReply,
                  sourceStreamEntryIds: [],
                },
              },
            ],
          }),
        ),
      ).compact.rendered.system,
    );

    expect(replay).toContain(`<contact_row entity_id="${row.entityId}" name="Peer"`);
    expect(replay).toContain(
      `no_reply_turn_at="${new Date(row.myLaterTurnWithoutReply.occurredAt).toISOString().slice(0, 16)}Z" dc=`,
    );
    expect(replay).not.toContain("no_reply_turn_record=");
    expect(replay).toBe(withoutRecord);
  });

  it("round-trips a contact row's no-reply turn record through capture and replay", () => {
    const row = counterpartContactRow();
    const input = renderInput(context({ counterpartLastContacts: [row] }));
    const parsed = parsePlannerContextCaptureRecord(JSON.parse(JSON.stringify(record(input))));
    const replay = renderCapturedPlannerSurfacePair(parsed.render_input).compact;

    expect(replay.fingerprint).toEqual(renderCapturedPlannerSurfacePair(input).compact.fingerprint);
    expect(plannerSurfaceText(replay.rendered.system)).toContain(
      `no_reply_turn_record="${row.myLaterTurnWithoutReply.sourceStreamEntryIds[0]}"`,
    );
  });

  it("skips oversized records and counts the skip without creating a capture file", async () => {
    const dataDir = mkdtempSync(join(tmpdir(), "borg-planner-capture-size-"));
    tempDirs.push(dataDir);
    const capture = new PlannerContextCapture({
      dataDir,
      sampleRate: 1,
      maxRecordBytes: 64,
    });

    const result = await capture.write(record());

    expect(result).toMatchObject({ status: "skipped", reason: "record_oversized" });
    expect(capture.snapshotStats()).toEqual({
      captured: 0,
      oversizedSkipped: 1,
      fileFullSkipped: 0,
      failed: 0,
    });
    expect(existsSync(plannerContextCapturePath(dataDir))).toBe(false);
  });

  it("rotates at the file cap and captures the triggering record", async () => {
    const dataDir = mkdtempSync(join(tmpdir(), "borg-planner-capture-cap-"));
    tempDirs.push(dataDir);
    const firstRecord = { ...record(), capture_id: "capture_a" };
    const triggeringRecord = { ...record(), capture_id: "capture_b" };
    const lineBytes = Buffer.byteLength(`${JSON.stringify(firstRecord)}\n`);
    const emit = vi.fn();
    const logger = { info: vi.fn(), error: vi.fn() };
    const capture = new PlannerContextCapture({
      dataDir,
      sampleRate: 1,
      maxRecordBytes: lineBytes,
      maxFileBytes: lineBytes,
      clock: new FixedClock(NOW_MS),
      tracer: { enabled: true, includePayloads: false, emit },
      logger,
    });

    await expect(capture.write(firstRecord)).resolves.toMatchObject({ status: "captured" });
    await expect(capture.write(triggeringRecord)).resolves.toMatchObject({ status: "captured" });

    const path = plannerContextCapturePath(dataDir);
    await waitForContextCaptureMaintenance(path);
    expect(readFileSync(path, "utf8").trim().split("\n")).toHaveLength(1);
    expect(JSON.parse(readFileSync(path, "utf8"))).toMatchObject({ capture_id: "capture_b" });
    const [rotatedName] = readdirSync(join(dataDir, "captures")).filter((name) =>
      name.startsWith("planner-contexts.jsonl.rotated-"),
    );
    expect(rotatedName).toBe("planner-contexts.jsonl.rotated-20260813T200000.000Z.gz");
    expect(
      JSON.parse(gunzipSync(readFileSync(join(dataDir, "captures", rotatedName!))).toString()),
    ).toMatchObject({ capture_id: "capture_a" });
    expect(capture.snapshotStats()).toEqual({
      captured: 2,
      oversizedSkipped: 0,
      fileFullSkipped: 0,
      failed: 0,
    });
    expect(emit).toHaveBeenCalledWith(
      "deliberation.planner_context_capture.captured",
      expect.objectContaining({ reason: "rotated" }),
    );
    expect(logger.info).toHaveBeenCalledWith(
      "Rotated deliberation context capture",
      expect.objectContaining({ capturePath: path }),
    );
    expect(logger.error).not.toHaveBeenCalled();
  });

  it("repairs pre-existing capture directory and file permissions under umask 0022", async () => {
    const dataDir = mkdtempSync(join(tmpdir(), "borg-planner-capture-mode-"));
    tempDirs.push(dataDir);
    const captureDirectory = join(dataDir, "captures");
    const path = plannerContextCapturePath(dataDir);
    mkdirSync(captureDirectory, { mode: 0o755 });
    writeFileSync(path, "", { mode: 0o644 });
    chmodSync(captureDirectory, 0o755);
    chmodSync(path, 0o644);
    const capture = new PlannerContextCapture({ dataDir, sampleRate: 1 });
    const previousUmask = process.umask(0o022);

    try {
      await expect(capture.write(record())).resolves.toMatchObject({ status: "captured" });
    } finally {
      process.umask(previousUmask);
    }

    expect(statSync(captureDirectory).mode & 0o777).toBe(0o700);
    expect(statSync(path).mode & 0o777).toBe(0o600);
  });

  it("rejects a captures-directory symlink that escapes dataDir", async () => {
    const dataDir = mkdtempSync(join(tmpdir(), "borg-planner-capture-contained-"));
    const outside = mkdtempSync(join(tmpdir(), "borg-planner-capture-outside-"));
    tempDirs.push(dataDir, outside);
    symlinkSync(outside, join(dataDir, "captures"));
    const capture = new PlannerContextCapture({ dataDir, sampleRate: 1 });

    await expect(capture.write(record())).resolves.toMatchObject({
      status: "failed",
      reason: expect.stringContaining("must resolve below"),
    });
    expect(existsSync(join(outside, "planner-contexts.jsonl"))).toBe(false);
  });

  it("captures only the compact renderer's assembled context closure", () => {
    const captured = captureCompactPlannerContext(context());

    expect(captured).toMatchObject({
      sessionId: DEFAULT_SESSION_ID,
      nowMs: NOW_MS,
      selfSnapshot: { values: [], goals: [], traits: [] },
    });
    expect(captured).not.toHaveProperty("userMessage");
    expect(captured).not.toHaveProperty("retrievalResult");
    expect(captured).not.toHaveProperty("recencyMessages");
    expect(captured).not.toHaveProperty("currentUserContent");
  });

  it("round-trips expanded-candidate step data for planner replay", () => {
    const goalId = createGoalId();
    const topStep = {
      id: createExecutiveStepId(),
      goal_id: goalId,
      description: "Preserve the expanded candidate's top step",
      status: "doing" as const,
      kind: "think" as const,
      due_at: NOW_MS + 60_000,
      last_attempt_ts: NOW_MS - 60_000,
      created_at: NOW_MS - 120_000,
      updated_at: NOW_MS,
      provenance: { kind: "manual" as const },
    };
    const input = renderInput(
      context({
        executiveFocus: {
          selected_goal: null,
          selected_score: null,
          next_step: null,
          candidate_steps: {
            top_open_steps: [topStep],
            omitted_open_step_count: 2,
          },
          candidates: [],
          threshold: 0,
          score_basis: {
            score_context: "turn_selection",
            deadline_lookahead_ms: 0,
            progress_debt_stale_ms: 0,
          },
        },
      }),
    );
    const parsed = parsePlannerContextCaptureRecord(
      JSON.parse(JSON.stringify(record(input))) as unknown,
    );

    expect(parsed.render_input.compactContext.executiveFocus?.candidateSteps).toMatchObject({
      topOpenSteps: [
        {
          id: topStep.id,
          goal_id: goalId,
          description: topStep.description,
        },
      ],
      omittedOpenStepCount: 2,
    });
    expect(renderCapturedPlannerSurfacePair(parsed.render_input).compact.fingerprint).toEqual(
      renderCapturedPlannerSurfacePair(input).compact.fingerprint,
    );
  });

  it("omits unused nested sensitive payloads while preserving disclosure labels", () => {
    const disclosure = {
      disclosureClass: "relationship_private" as const,
      originAudienceEntityIds: ["ent_origin"],
      privateToEntityIds: ["ent_private"],
      publicToEntityIds: [],
    };
    const source = context({
      perception: {
        entities: ["UNUSED_PERCEPTION_ENTITY"],
        entityMentions: [{ name: "UNUSED_ENTITY_MENTION", kind: "person" }],
        mode: "reflective",
        affectiveSignal: { valence: 0.2, arousal: 0.4, dominant_emotion: "curiosity" },
        temporalCue: { label: "UNUSED_TEMPORAL_PAYLOAD" },
      },
      workingMemory: {
        ...context().workingMemory,
        pending_actions: [
          {
            description: "VISIBLE_PENDING_ACTION",
            next_action: null,
            created_at: NOW_MS,
            unused_sensitive_payload: "UNUSED_PENDING_ACTION_DETAIL",
          },
        ],
        suppressed: [{ id: "unused", reason: "UNUSED_SUPPRESSION", until_turn: 99 }],
        pending_procedural_attempts: [
          {
            problem_text: "UNUSED_PROCEDURAL_ATTEMPT",
            approach_summary: "unused",
            selected_skill_id: null,
            source_stream_ids: ["strm_unused"],
            turn_counter: 1,
            audience_entity_id: null,
          },
        ],
      } as unknown as DeliberationContext["workingMemory"],
      selectedSkill: {
        skill: {
          id: "skill_selected",
          applies_when: "selected applies",
          approach: "selected approach",
          disclosure_label: disclosure,
        },
        evaluatedCandidates: [{ skill: { approach: "UNUSED_EVALUATED_CANDIDATE" } }],
      } as unknown as DeliberationContext["selectedSkill"],
      evidenceLedger: {
        sections: [],
        audienceStanding: {
          recentLivedExperienceEntries: [
            {
              id: "lived_1",
              source_type: "system_metadata",
              session_scope: "global",
              actor: "memory",
              trust_rank: 1,
              text: "visible lived text",
              state_metadata: {
                lived_experience_kind: "self_decision_introspection",
                decision_acts: "tool.journal.append(42)",
                disclosure_label: disclosure,
                unused_sensitive_payload: "UNUSED_LEDGER_METADATA",
              },
            },
          ],
          renderRecentLivedExperience: true,
          observedEventIntrospectionEntries: [],
          commitmentEntries: [],
          relationalEntries: [],
        },
        sharedState: {
          entries: [{ superseded_by_id: null, value: "UNUSED_SHARED_STATE_PAYLOAD" }],
        },
        imageAttachments: [{ label: "UNUSED_IMAGE_PAYLOAD" }],
        transcriptIncluded: false,
        transcriptCompacted: false,
        originalTranscriptTokenEstimate: 0,
        compactedTranscriptEntryCount: 0,
        rawPreservedUserTranscriptEntryCount: 0,
        estimatedTokens: 0,
      } as unknown as DeliberationContext["evidenceLedger"],
    });

    const captured = captureCompactPlannerContext(source);
    const serialized = JSON.stringify(captured);

    expect(captured.perception).not.toHaveProperty("entities");
    expect(captured.perception).not.toHaveProperty("temporalCue");
    expect(captured.workingMemory).toMatchObject({
      pendingActionCount: 1,
      pendingProceduralAttemptCount: 1,
    });
    expect(captured.workingMemory).not.toHaveProperty("suppressed");
    expect(captured.selectedSkill).not.toHaveProperty("evaluatedCandidates");
    expect(serialized).not.toContain("UNUSED_PERCEPTION_ENTITY");
    expect(serialized).not.toContain("UNUSED_ENTITY_MENTION");
    expect(serialized).not.toContain("UNUSED_TEMPORAL_PAYLOAD");
    expect(serialized).toContain('"decision_acts":"tool.journal.append(42)"');
    expect(serialized).toContain("VISIBLE_PENDING_ACTION");
    expect(serialized).not.toContain("UNUSED_PENDING_ACTION_DETAIL");
    expect(serialized).not.toContain("UNUSED_PROCEDURAL_ATTEMPT");
    expect(serialized).not.toContain("UNUSED_SUPPRESSION");
    expect(serialized).not.toContain("UNUSED_EVALUATED_CANDIDATE");
    expect(serialized).not.toContain("UNUSED_LEDGER_METADATA");
    expect(serialized).not.toContain("UNUSED_SHARED_STATE_PAYLOAD");
    expect(serialized).not.toContain("UNUSED_IMAGE_PAYLOAD");
    expect(serialized).toContain('"disclosureClass":"relationship_private"');
    expect(serialized).toContain('"privateToEntityIds":["ent_private"]');
  });

  it("dry replay renders both variants without invoking the LLM", async () => {
    const llm = new FakeLLMClient();
    const captureRecord = record();

    const result = await replayPlannerContextCapture(captureRecord, {
      mode: "dry",
      pairIndex: 0,
      now: () => NOW_MS + 1,
    });

    expect(llm.requests).toHaveLength(0);
    expect(result.mode).toBe("dry");
    expect(result.surfaces.compact.byteFaithfulToCapture).toBe(true);
    expect(result.surfaces.legacy.byteFaithfulToCapture).toBe(true);
    expect(result.surfaces.compact.fingerprint.systemChars).toBeGreaterThan(0);
    expect(result.surfaces.legacy.fingerprint.systemChars).toBeGreaterThan(0);
    expect(result).not.toHaveProperty("live");
  });

  it("live paired replay is write-isolated from retrieval and substrate repositories", async () => {
    const reRetrieve = vi.fn();
    const repositoryUpdate = vi.fn();
    const entityRepository = {
      get: vi.fn(),
      upsert: repositoryUpdate,
    } as unknown as DeliberationContext["entityRepository"];
    const captureRecord = record(renderInput(context({ reRetrieve, entityRepository })));
    const response = {
      text: "planner reasoning",
      input_tokens: 123,
      output_tokens: 17,
      cache_creation_input_tokens: 7,
      cache_read_input_tokens: 11,
      stop_reason: "tool_use",
      tool_calls: [
        {
          id: "toolu_plan",
          name: "EmitTurnPlan",
          input: {
            uncertainty: "",
            verification_steps: [],
            tensions: [],
            voice_note: "",
            emission_recommendation: "emit",
            intents: [],
          },
        },
      ],
    } satisfies LLMCompleteResult;
    const llm = new FakeLLMClient({ responses: [response, response] });

    const result = await replayPlannerContextCapture(captureRecord, {
      mode: "live",
      llmClient: llm,
      pairIndex: 1,
      now: () => NOW_MS + 2,
    });

    expect(llm.requests).toHaveLength(2);
    expect(llm.requests.map((request) => request.budget)).toEqual([
      "cognition-plan",
      "cognition-plan",
    ]);
    expect(result.execution_order).toEqual(["legacy", "compact"]);
    expect(result.live?.legacy).toMatchObject({
      status: "completed",
      usage: {
        input_tokens: 123,
        cache_creation_input_tokens: 7,
        cache_read_input_tokens: 11,
      },
    });
    expect(result.live?.compact).toMatchObject({ status: "completed" });
    expect(reRetrieve).not.toHaveBeenCalled();
    expect(repositoryUpdate).not.toHaveBeenCalled();
  });

  it("excludes degraded source captures by default and labels included replay degradation", async () => {
    const completed = record();
    const degraded = parsePlannerContextCaptureRecord({
      ...completed,
      live_outcome: {
        status: "degraded",
        attempts: 2,
        structuralReason: "missing_emit_turn_plan_tool_use",
        plan: null,
        reasoning: "no tool",
        usage: { input_tokens: 2, output_tokens: 1, stop_reason: "end_turn" },
      },
    });
    const excludedLlm = new FakeLLMClient();

    const excluded = await replayPlannerContextCapture(degraded, {
      mode: "live",
      llmClient: excludedLlm,
    });
    expect(excluded.pairing_status).toBe("excluded_source_outcome");
    expect(excludedLlm.requests).toHaveLength(0);

    const miss = {
      text: "no plan tool",
      input_tokens: 2,
      output_tokens: 1,
      stop_reason: "end_turn",
      tool_calls: [],
    } satisfies LLMCompleteResult;
    const includedLlm = new FakeLLMClient({ responses: [miss, miss, miss, miss] });
    const included = await replayPlannerContextCapture(degraded, {
      mode: "live",
      llmClient: includedLlm,
      includeNonCompleted: true,
    });
    expect(included.pairing_status).toBe("paired");
    expect(included.live?.compact).toMatchObject({
      status: "degraded",
      attempts: 2,
      structuralReason: "missing_emit_turn_plan_tool_use",
    });
    expect(included.live?.legacy).toMatchObject({ status: "degraded", attempts: 2 });
  });

  it("skips live replay when the stored exact-surface fidelity is false", async () => {
    const captureRecord = parsePlannerContextCaptureRecord({
      ...record(),
      fidelity: {
        ...record().fidelity,
        verified: false,
        exactLiveSurfaceMatchesProjection: false,
      },
    });
    const llm = new FakeLLMClient();

    const result = await replayPlannerContextCapture(captureRecord, {
      mode: "live",
      llmClient: llm,
    });

    expect(result.pairing_status).toBe("skipped_fidelity");
    expect(llm.requests).toHaveLength(0);
  });

  it("skips before live calls when the current canonical request drifts from capture", async () => {
    const source = record();
    const captureRecord = parsePlannerContextCaptureRecord({
      ...source,
      fidelity: {
        ...source.fidelity,
        liveRequest: {
          ...source.fidelity.liveRequest,
          canonicalSha256: "0".repeat(64),
        },
      },
    });
    const llm = new FakeLLMClient();

    const result = await replayPlannerContextCapture(captureRecord, {
      mode: "live",
      llmClient: llm,
    });

    expect(result.pairing_status).toBe("skipped_fidelity");
    expect(result.fidelity).toEqual({
      storedVerified: true,
      currentSourceRequestMatchesCapture: false,
    });
    expect(llm.requests).toHaveLength(0);
  });
});
