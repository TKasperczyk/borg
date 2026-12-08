import {
  readRecordEvidenceContexts,
  recordEvidenceContext,
} from "../../memory/common/record-evidence.js";
import {
  EVIDENCE_GUIDANCE,
  evidencePromptFields,
  renderEvidencePromptLines,
} from "../evidence-labels.js";
import { goalBlockStateFields } from "../../memory/self/goal-blocks.js";
import { z } from "zod";

import {
  callStructuredTool,
  isStructuredToolCallError,
  type LLMClient,
  type LLMToolDefinition,
  toToolInputSchema,
} from "../../llm/index.js";
import {
  commitmentMemoryDisclosureLabel,
  goalMemoryDisclosureLabel,
  memoryDisclosurePayloadFields,
} from "../../memory/common/disclosure-serializers.js";
import { selfPrivateMemoryDisclosureLabel } from "../../retrieval/index.js";
import { episodeIdSchema, type Episode } from "../../memory/episodic/index.js";
import {
  semanticEdgeIdSchema,
  semanticNodeIdSchema,
  type SemanticEdge,
  type SemanticNode,
} from "../../memory/semantic/index.js";
import { streamEntryIdSchema, type StreamEntry } from "../../stream/index.js";
import { toTraceJsonValue } from "../../tracing/tracer.js";
import { dedupePreservingOrder } from "../../util/collections.js";
import { BudgetExceededError } from "../../util/errors.js";
import { epochMsToIso } from "../../util/iso-instant.js";

import type { ReverserRegistry } from "../audit-log.js";
import { getBudgetErrorTokens, withBudget } from "../budget.js";
import { serializeDisclosureLabeledTargetPayload } from "../disclosure-target-serialization.js";
import { offlineProcessError } from "../process-errors.js";
import type {
  OfflineChange,
  OfflineContext,
  OfflineProcess,
  OfflineProcessError,
  OfflineResult,
} from "../types.js";
import {
  buildOverseerFlagAuditPayload,
  gateMisattributionFlag,
  gateRepairResolvable,
  overseerFlagAuditPayloadSchema,
  overseerFlagKindSchema,
  overseerFlagPayloadSchema,
  overseerToolFlagSchemaForTarget,
  sourceBundlePromptParts,
  resolveTargetSourceBundle,
  sourceAssessmentSchema,
  suppressedOverseerFlagSchema,
  type OverseerSourceBundle,
  type OverseerTargetType,
} from "./source-grounding.js";

const OVERSEER_TOOL_NAME = "EmitOverseerFlags";
const OVERSEER_TARGET_TYPES = ["episode", "semantic_node", "semantic_edge"] as const;

// One tool per target type: the model is offered exactly the repair fields
// that target's review refs can take, and every time field is an ISO-8601
// string on the wire (parsed to epoch ms by the schema). See
// overseerToolFlagSchemaForTarget for why both matter.
function overseerResponseSchemaFor(targetType: OverseerTargetType) {
  return z.object({
    flags: z.array(overseerToolFlagSchemaForTarget(targetType)),
  });
}

const overseerResponseSchemaByTarget = Object.fromEntries(
  OVERSEER_TARGET_TYPES.map((targetType) => [targetType, overseerResponseSchemaFor(targetType)]),
) as Record<OverseerTargetType, ReturnType<typeof overseerResponseSchemaFor>>;

function createOverseerTool(targetType: OverseerTargetType): LLMToolDefinition {
  return {
    name: OVERSEER_TOOL_NAME,
    description: "Emit grounded overseer review flags for a memory item.",
    inputSchema: toToolInputSchema(overseerResponseSchemaByTarget[targetType]),
  };
}

export const OVERSEER_TOOLS = Object.fromEntries(
  OVERSEER_TARGET_TYPES.map((targetType) => [targetType, createOverseerTool(targetType)]),
) as Record<OverseerTargetType, LLMToolDefinition>;

const HOUR_MS = 60 * 60 * 1_000;

const overseerPlanItemBaseSchema = z.object({
  kind: overseerFlagKindSchema,
  reason: z.string().min(1),
  confidence: z.number().min(0).max(1),
  patch: z.record(z.string(), z.unknown()).optional(),
  corrected_start_time: z.number().finite().optional(),
  corrected_end_time: z.number().finite().optional(),
  patch_description: z.string().min(1).optional(),
  repair_target_type: z
    .enum(["trait", "value", "commitment", "goal", "autobiographical_period"])
    .optional(),
  repair_target_id: z.string().min(1).optional(),
  repair_op: z.enum(["reinforce", "contradict", "patch"]).optional(),
  evidence_episode_ids: z.array(z.string().min(1)).optional(),
  suggested_valid_to: z.number().finite().optional(),
  by_edge_id: semanticEdgeIdSchema.optional(),
  source_assessment: sourceAssessmentSchema.optional(),
  cited_stream_ids: z.array(streamEntryIdSchema).optional(),
  quoted_span: z.string().min(1).optional(),
  provenance_note: z.string().min(1).optional(),
  overseer_flag: overseerFlagAuditPayloadSchema,
});

const overseerPlanItemSchema = z
  .discriminatedUnion("target_type", [
    z.object({
      target_type: z.literal("episode"),
      target_id: episodeIdSchema,
    }),
    z.object({
      target_type: z.literal("semantic_node"),
      target_id: semanticNodeIdSchema,
    }),
    z.object({
      target_type: z.literal("semantic_edge"),
      target_id: semanticEdgeIdSchema,
    }),
  ])
  .and(overseerPlanItemBaseSchema);

const overseerCandidateStatsSchema = z.object({
  proposed: z.number().int().nonnegative(),
  accepted: z.number().int().nonnegative(),
  rejected: z.number().int().nonnegative(),
});

export const overseerPlanSchema = z.object({
  process: z.literal("overseer"),
  items: z.array(overseerPlanItemSchema),
  suppressed_flags: z.array(suppressedOverseerFlagSchema).default([]),
  errors: z
    .array(
      z.object({
        process: z.literal("overseer"),
        message: z.string(),
        code: z.string().optional(),
        target_type: z.enum(["episode", "semantic_node", "semantic_edge"]).optional(),
        target_id: z.string().min(1).optional(),
      }),
    )
    .default([]),
  tokens_used: z.number().int().nonnegative(),
  budget_exhausted: z.boolean().default(false),
  candidate_stats: overseerCandidateStatsSchema.optional(),
});

export type OverseerPlan = z.infer<typeof overseerPlanSchema>;
type OverseerPlanItem = OverseerPlan["items"][number];
type OverseerProposedProvenance = {
  kind: "offline";
  process: "overseer";
};

type OverseerTarget =
  | {
      type: "episode";
      id: Episode["id"];
      created_at: number;
      content: Episode;
    }
  | {
      type: "semantic_node";
      id: SemanticNode["id"];
      created_at: number;
      content: SemanticNode;
    }
  | {
      type: "semantic_edge";
      id: SemanticEdge["id"];
      created_at: number;
      content: SemanticEdge;
    };

type OverseerReversal = {
  reviewItemId?: number;
};

function invalidFlagsResponse(error: unknown): unknown {
  if (isStructuredToolCallError(error, "missing_tool_call")) {
    return new TypeError(`Overseer did not emit tool ${OVERSEER_TOOL_NAME}`);
  }

  if (
    isStructuredToolCallError(error, "invalid_payload") ||
    isStructuredToolCallError(error, "llm_failed")
  ) {
    return error.cause ?? error;
  }

  return error;
}

function parseFlags(targetType: OverseerTargetType, input: unknown) {
  return overseerResponseSchemaByTarget[targetType].parse(input);
}

function isAssistantAuthoredReviewSource(entry: Pick<StreamEntry, "kind">): boolean {
  return (
    entry.kind === "agent_msg" ||
    entry.kind === "agent_observed" ||
    entry.kind === "agent_suppressed"
  );
}

function uniqueStreamIds(ids: readonly z.infer<typeof streamEntryIdSchema>[]) {
  return dedupePreservingOrder(ids);
}

async function assistantAuthoredCitedStreamEntryIds(
  ctx: OfflineContext,
  citedStreamIds: readonly z.infer<typeof streamEntryIdSchema>[] | undefined,
) {
  if (citedStreamIds === undefined || citedStreamIds.length === 0) {
    return [];
  }

  const resolved = await ctx.retrievalPipeline.resolveSourceEntries(citedStreamIds);

  return uniqueStreamIds(
    citedStreamIds.filter((streamEntryId) => {
      const entry = resolved.get(streamEntryId);

      return entry !== undefined && isAssistantAuthoredReviewSource(entry);
    }),
  );
}

function summarizeSelfState(ctx: OfflineContext): string {
  const rawGoals = ctx.goalsRepository.list({ statuses: ["active", "blocked"] });
  const rawCommitments = ctx.commitmentRepository.list({ activeOnly: true });
  const resolvedDisclosure = ctx.sourceStreamAudienceDisclosureResolver?.resolve({
    goalTrees: rawGoals,
    commitments: rawCommitments,
  }) ?? { goalTrees: rawGoals, commitments: rawCommitments };
  const values =
    ctx.valuesRepository
      .list()
      .map((value) =>
        JSON.stringify({
          id: value.id,
          label: value.label,
          ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
        }),
      )
      .join(" | ") || "none";
  const goals =
    resolvedDisclosure.goalTrees
      .map((goal) =>
        JSON.stringify({
          id: goal.id,
          description: goal.description,
          status: goal.status,
          ...goalBlockStateFields(goal),
          counterparty_entity_id: goal.counterparty_entity_id ?? null,
          ...memoryDisclosurePayloadFields(goalMemoryDisclosureLabel(goal)),
        }),
      )
      .join(" | ") || "none";
  const traits =
    ctx.traitsRepository
      .list()
      .map((trait) =>
        JSON.stringify({
          id: trait.id,
          label: trait.label,
          strength: trait.strength,
          ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
        }),
      )
      .join(" | ") || "none";
  const commitments =
    resolvedDisclosure.commitments
      .map((commitment) =>
        JSON.stringify({
          id: commitment.id,
          directive: commitment.directive,
          ...memoryDisclosurePayloadFields(commitmentMemoryDisclosureLabel(commitment)),
        }),
      )
      .join(" | ") || "none";
  const currentPeriod = ctx.autobiographicalRepository.currentPeriod();
  const currentPeriodRow =
    currentPeriod === null
      ? "none"
      : JSON.stringify({
          id: currentPeriod.id,
          label: currentPeriod.label,
          ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
        });

  return [
    `Values: ${values}`,
    `Goals: ${goals}`,
    `Traits: ${traits}`,
    `Commitments: ${commitments}`,
    `CurrentPeriod: ${currentPeriodRow}`,
  ].join("\n");
}

const TARGET_TIME_FIELDS = [
  "start_time",
  "end_time",
  "created_at",
  "last_verified_at",
  "valid_from",
  "valid_to",
  "invalidated_at",
] as const;

// The model reads the target's epoch-ms timestamps and must answer with times
// of its own. It writes ISO-8601 (see overseerToolFlagSchemaForTarget), so
// show it each time in that form too rather than asking it to convert.
function withIsoTimestamps<T extends { content: Record<string, unknown> }>(payload: T): T {
  const isoFields: Record<string, string> = {};

  for (const field of TARGET_TIME_FIELDS) {
    const iso = epochMsToIso(payload.content[field]);

    if (iso !== null) {
      isoFields[`${field}_iso`] = iso;
    }
  }

  return { ...payload, content: { ...payload.content, ...isoFields } };
}

async function buildPrompt(
  target: OverseerTarget,
  ctx: OfflineContext,
  sourceBundle: OverseerSourceBundle,
  selfStateSummary: string,
  maxFlagsPerTarget: number,
): Promise<string> {
  const contexts = await readRecordEvidenceContexts(
    ctx,
    [
      { record_type: target.type, record_id: target.id },
      ...sourceBundle.source_episodes.map((episode) => ({
        record_type: "episode" as const,
        record_id: episode.id,
      })),
    ],
    {
      readLoadedText: (handle) => {
        if (handle.record_type !== target.type || handle.record_id !== target.id) return undefined;
        if (target.type === "episode") return target.content.narrative;
        if (target.type === "semantic_node") return target.content.description;
        return undefined;
      },
    },
  );
  const payload = withIsoTimestamps(await serializeDisclosureLabeledTargetPayload(ctx, target));
  const serializedTarget = {
    ...payload,
    content: {
      ...payload.content,
      ...evidencePromptFields(
        recordEvidenceContext(contexts, {
          record_type: target.type,
          record_id: target.id,
        }),
      ),
    },
  };

  const misattributionLines =
    target.type === "semantic_edge"
      ? []
      : [
          "For misattribution, use only the resolved source entries below. Include quoted_span as the exact target text span being challenged, cited_stream_ids from those entries, source_assessment, and patch fields that directly correct the target memory.",
          "The patch must be a repair the target can actually take. For an episode target the only permitted patch keys are participants, audience_entity_id, narrative and tags; for a semantic_node target they are label, aliases, description and source_episode_ids. I never invent a domain-shaped key (business_owner, status, owner and the like) -- to correct a claim inside an episode's prose I patch narrative. A patch with any other key is discarded and the flag is lost.",
          "I do not flag a memory that already states the correction I would make. A sentence attributing a value to one source while the memory goes on to resolve a different value is not a misattribution: the memory's claim is its conclusion, not each source it weighs. I check the whole target text for the conclusion before flagging, and quoted_span must be the claim I am actually challenging.",
          "Set source_assessment to supports_flag only when the cited source entries support the flag, contradicts_flag when they refute the flag, and provenance_insufficient when the provided source entries are missing or inadequate.",
          "Audience entity metadata below is legitimate grounding for the listed display_name. If the target uses that exact display_name for the audience and a source episode is tagged with that audience entity_id, do not flag the audience-name reference merely because the raw source text omits the name.",
        ];
  const temporalDriftLine = {
    episode:
      "For temporal drift, provide corrected_start_time and/or corrected_end_time and/or a replacement patch_description; a temporal_drift flag with none of them is discarded.",
    semantic_node:
      "For temporal drift, provide a replacement patch_description; a temporal_drift flag without it is discarded.",
    semantic_edge:
      "For temporal drift or identity inconsistency on this edge, provide suggested_valid_to and optional by_edge_id; only flag an edge that should be reviewed for closure.",
  }[target.type];

  const paragraphs = [
    `Check the memory item for ${target.type === "semantic_edge" ? "temporal drift and identity inconsistency" : "misattribution, temporal drift, and identity inconsistency"}.`,
    "If you flag an issue, include the concrete repair payload needed to fix it.",
    ...misattributionLines,
    temporalDriftLine,
    "Every time value I emit is an ISO-8601 date-time with a zone offset, in the same form as the *_iso fields shown on the source entries and on time-bearing memory items. I never emit a time as a bare number.",
    ...(target.type === "semantic_edge"
      ? []
      : [
          "For identity inconsistency, target a specific value, goal, trait, commitment, or autobiographical period by id and propose reinforce, contradict, or patch.",
        ]),
    "In goal records, counterparty_entity_id is the participant the responsibility runs toward, not an owner or an audience.",
    `I emit at most ${maxFlagsPerTarget} flags for this item, the most serious first. Emitting more risks the tool call being cut off by the output limit, which loses every flag.`,
    `Emit your result by calling the ${OVERSEER_TOOL_NAME} tool exactly once.`,
    selfStateSummary,
    "Memory item:",
    serializedTarget,
    "Raw source entries:",
  ];
  return renderEvidencePromptLines([
    EVIDENCE_GUIDANCE,
    ...paragraphs.flatMap((paragraph) => [paragraph, ""]),
    ...sourceBundlePromptParts(sourceBundle, contexts),
  ]);
}

async function collectTargets(ctx: OfflineContext): Promise<OverseerTarget[]> {
  const [episodes, nodes] = await Promise.all([
    ctx.episodicRepository.listAll(),
    ctx.semanticNodeRepository.list({
      includeArchived: true,
      limit: 200,
    }),
  ]);
  const edges = ctx.semanticEdgeRepository.listEdges();

  return [
    ...episodes.map(
      (episode) =>
        ({
          type: "episode",
          id: episode.id,
          created_at: episode.created_at,
          content: episode,
        }) satisfies OverseerTarget,
    ),
    ...nodes.map(
      (node) =>
        ({
          type: "semantic_node",
          id: node.id,
          created_at: node.created_at,
          content: node,
        }) satisfies OverseerTarget,
    ),
    ...edges.map(
      (edge) =>
        ({
          type: "semantic_edge",
          id: edge.id,
          created_at: edge.created_at,
          content: edge,
        }) satisfies OverseerTarget,
    ),
  ];
}

function computeSinceTimestamp(ctx: OfflineContext): number {
  const priorAuditTs = ctx.auditLog.list({ process: "overseer" })[0]?.applied_at ?? 0;
  const lookbackTs = ctx.clock.now() - ctx.config.offline.overseer.lookbackHours * HOUR_MS;

  return Math.max(priorAuditTs, lookbackTs);
}

// A flag the plan drops leaves no review item and no audit row. The trace is the
// only place its content survives, so the operator can read what was raised and
// why it could not be filed (2026-12-08: two identity flags were lost with
// nothing recorded but an error message). The flag itself is payload-gated.
function traceRejectedFlag(
  ctx: OfflineContext,
  target: OverseerTarget,
  flag: z.infer<typeof overseerFlagPayloadSchema>,
  reason: string,
): void {
  if (ctx.tracer?.enabled !== true) {
    return;
  }

  ctx.tracer.emit("overseer.flag.rejected", {
    turnId: ctx.runId,
    target_type: target.type,
    target_id: target.id,
    kind: flag.kind,
    confidence: flag.confidence,
    reason,
    rejected_flag: toTraceJsonValue(flag),
  });
}

function buildChange(item: OverseerPlan["items"][number]): OfflineChange {
  return {
    process: "overseer",
    action: "flag",
    targets: {
      kind: item.kind,
      target_type: item.target_type,
      target_id: item.target_id,
    },
    preview: {
      reason: item.reason,
      confidence: item.confidence,
      ...(item.patch === undefined ? {} : { patch: item.patch }),
      ...(item.patch_description === undefined
        ? {}
        : { patch_description: item.patch_description }),
      ...(item.suggested_valid_to === undefined
        ? {}
        : { suggested_valid_to: item.suggested_valid_to }),
      ...(item.by_edge_id === undefined ? {} : { by_edge_id: item.by_edge_id }),
      ...(item.source_assessment === undefined
        ? {}
        : { source_assessment: item.source_assessment }),
      ...(item.cited_stream_ids === undefined ? {} : { cited_stream_ids: item.cited_stream_ids }),
      ...(item.provenance_note === undefined ? {} : { provenance_note: item.provenance_note }),
      ...(item.repair_target_type === undefined
        ? {}
        : {
            repair_target_type: item.repair_target_type,
            repair_target_id: item.repair_target_id,
            repair_op: item.repair_op,
          }),
    },
  };
}

function candidateStatsForPlan(
  plan: Pick<OverseerPlan, "items" | "suppressed_flags" | "candidate_stats">,
): NonNullable<OfflineResult["candidate_stats"]> {
  return (
    plan.candidate_stats ?? {
      proposed: plan.items.length + plan.suppressed_flags.length,
      accepted: plan.items.length,
      rejected: plan.suppressed_flags.length,
    }
  );
}

function buildIdentityRepairRefs(
  item: OverseerPlanItem,
  proposedProvenance: OverseerProposedProvenance,
): Record<string, unknown> {
  return item.target_type === "semantic_edge"
    ? {
        target_type: "semantic_edge",
        target_kind: "semantic_edge",
        target_id: item.target_id,
        ...(item.suggested_valid_to === undefined
          ? {}
          : { suggested_valid_to: item.suggested_valid_to }),
        ...(item.by_edge_id === undefined ? {} : { by_edge_id: item.by_edge_id }),
        reason: item.reason,
        proposed_provenance: proposedProvenance,
        source_target_type: item.target_type,
        source_target_id: item.target_id,
      }
    : {
        target_type: item.repair_target_type ?? item.target_type,
        target_id: item.repair_target_id ?? item.target_id,
        repair_op: item.repair_op ?? "patch",
        ...(item.patch === undefined ? {} : { patch: item.patch }),
        ...(item.evidence_episode_ids === undefined
          ? {}
          : { evidence_episode_ids: item.evidence_episode_ids }),
        proposed_provenance: proposedProvenance,
        source_target_type: item.target_type,
        source_target_id: item.target_id,
      };
}

function buildMisattributionRepairRefs(input: {
  item: OverseerPlanItem;
  proposedProvenance: OverseerProposedProvenance;
  reviewedAssistantStreamEntryIds: readonly StreamEntry["id"][];
}): Record<string, unknown> {
  return {
    target_type: input.item.target_type,
    target_id: input.item.target_id,
    ...(input.item.patch === undefined ? {} : { patch: input.item.patch }),
    ...(input.item.cited_stream_ids === undefined
      ? {}
      : { evidence_stream_ids: input.item.cited_stream_ids }),
    ...(input.reviewedAssistantStreamEntryIds.length === 0
      ? {}
      : { reviewed_assistant_stream_entry_ids: input.reviewedAssistantStreamEntryIds }),
    proposed_provenance: input.proposedProvenance,
  };
}

// The temporal_drift review refs are a strict discriminated union on target_type
// (review-handlers/temporal-drift.ts): episode carries corrected_start_time /
// corrected_end_time / patch_description, semantic_node carries patch_description,
// semantic_edge carries suggested_valid_to / by_edge_id / reason. The model may
// attach any of these to any target; shaping the refs by target_type here keeps
// them resolvable by construction instead of losing the flag at enqueue
// (prod 2026-09-11: "Unrecognized key: suggested_valid_to" on a semantic_node;
// 2026-09-12: "Unrecognized keys: corrected_start_time, corrected_end_time").
function buildTemporalDriftRepairRefs(
  item: OverseerPlanItem,
  proposedProvenance: OverseerProposedProvenance,
): Record<string, unknown> {
  const patchDescription =
    item.patch_description === undefined ? {} : { patch_description: item.patch_description };

  switch (item.target_type) {
    case "episode":
      return {
        target_type: item.target_type,
        target_id: item.target_id,
        ...(item.corrected_start_time === undefined
          ? {}
          : { corrected_start_time: item.corrected_start_time }),
        ...(item.corrected_end_time === undefined
          ? {}
          : { corrected_end_time: item.corrected_end_time }),
        ...patchDescription,
        proposed_provenance: proposedProvenance,
      };
    case "semantic_node":
      return {
        target_type: item.target_type,
        target_id: item.target_id,
        ...patchDescription,
        proposed_provenance: proposedProvenance,
      };
    case "semantic_edge":
      return {
        target_type: item.target_type,
        target_id: item.target_id,
        target_kind: "semantic_edge",
        reason: item.reason,
        ...(item.suggested_valid_to === undefined
          ? {}
          : { suggested_valid_to: item.suggested_valid_to }),
        ...(item.by_edge_id === undefined ? {} : { by_edge_id: item.by_edge_id }),
        proposed_provenance: proposedProvenance,
      };
  }
}

function buildRepairRefs(input: {
  item: OverseerPlanItem;
  proposedProvenance: OverseerProposedProvenance;
  reviewedAssistantStreamEntryIds: readonly StreamEntry["id"][];
}): Record<string, unknown> {
  switch (input.item.kind) {
    case "identity_inconsistency":
      return buildIdentityRepairRefs(input.item, input.proposedProvenance);
    case "misattribution":
      return buildMisattributionRepairRefs(input);
    case "temporal_drift":
      return buildTemporalDriftRepairRefs(input.item, input.proposedProvenance);
  }
}

export type OverseerProcessOptions = {
  reviewQueueRepository: OfflineContext["reviewQueueRepository"];
  registry: ReverserRegistry;
};

export class OverseerProcess implements OfflineProcess<OverseerPlan> {
  readonly name = "overseer" as const;

  constructor(private readonly options: OverseerProcessOptions) {
    this.options.registry.register(this.name, "flag", async ({ reversal }) => {
      const parsed = reversal as Partial<OverseerReversal>;

      if (typeof parsed.reviewItemId === "number") {
        this.options.reviewQueueRepository.delete(parsed.reviewItemId);
      }
    });
  }

  async plan(ctx: OfflineContext, opts: { budget?: number } = {}): Promise<OverseerPlan> {
    const errors: OfflineProcessError[] = [];
    const items: OverseerPlan["items"] = [];
    const suppressedFlags: OverseerPlan["suppressed_flags"] = [];
    const candidateStats: NonNullable<OfflineResult["candidate_stats"]> = {
      proposed: 0,
      accepted: 0,
      rejected: 0,
    };
    const budget = opts.budget ?? ctx.config.offline.overseer.budget;
    const sinceTs = computeSinceTimestamp(ctx);
    const targets = (await collectTargets(ctx))
      .filter((target) => target.created_at >= sinceTs)
      .sort((left, right) => right.created_at - left.created_at)
      .slice(0, ctx.config.offline.overseer.maxChecksPerRun);
    const selfStateSummary = summarizeSelfState(ctx);
    let tokensUsed = 0;
    let budgetExhausted = false;

    try {
      const budgeted = await withBudget(this.name, budget, async ({ wrapClient }) => {
        const llmClient: LLMClient = wrapClient(ctx.llm.background);

        for (const target of targets) {
          try {
            const sourceBundle = await resolveTargetSourceBundle(target, ctx);
            const flags = (
              await callStructuredTool({
                llmClient,
                request: {
                  model: ctx.config.anthropic.models.background,
                  system:
                    "You audit recently formed memories. Flag only grounded QA concerns and keep false positives low.",
                  messages: [
                    {
                      role: "user",
                      content: await buildPrompt(
                        target,
                        ctx,
                        sourceBundle,
                        selfStateSummary,
                        ctx.config.offline.overseer.maxFlagsPerTarget,
                      ),
                    },
                  ],
                  tools: [OVERSEER_TOOLS[target.type]],
                  tool_choice: { type: "tool", name: OVERSEER_TOOL_NAME },
                  max_tokens: ctx.config.offline.overseer.maxOutputTokens,
                  budget: "offline-overseer",
                },
                toolName: OVERSEER_TOOL_NAME,
                outputLimitIsHard: true,
                parse: (input) => parseFlags(target.type, input),
              })
            ).parsed.flags;

            for (const flag of flags) {
              candidateStats.proposed += 1;

              if (flag.confidence < 0.5) {
                traceRejectedFlag(ctx, target, flag, "LOW-CONFIDENCE");
                candidateStats.rejected += 1;
                continue;
              }

              if (flag.kind === "misattribution") {
                // A semantic_edge has no misattribution repair shape at all.
                if (target.type === "semantic_edge") {
                  candidateStats.rejected += 1;
                  continue;
                }

                const suppression = gateMisattributionFlag(flag, sourceBundle, target.type);

                if (suppression !== null) {
                  traceRejectedFlag(ctx, target, flag, suppression.reason);
                  suppressedFlags.push(suppression);
                  candidateStats.rejected += 1;
                  continue;
                }
              }

              const overseerFlag = buildOverseerFlagAuditPayload(flag, sourceBundle);
              const baseItem = {
                kind: flag.kind,
                reason: flag.reason,
                confidence: flag.confidence,
                overseer_flag: overseerFlag,
                ...(flag.patch === undefined ? {} : { patch: flag.patch }),
                ...(flag.corrected_start_time === undefined
                  ? {}
                  : { corrected_start_time: flag.corrected_start_time }),
                ...(flag.corrected_end_time === undefined
                  ? {}
                  : { corrected_end_time: flag.corrected_end_time }),
                ...(flag.patch_description === undefined
                  ? {}
                  : { patch_description: flag.patch_description }),
                // suggested_valid_to / by_edge_id exist only on the semantic_edge
                // variant of the review refs schemas, which are strict. Carrying
                // them onto an episode or semantic_node target builds refs that
                // the review queue rejects as unresolvable, losing the flag.
                ...(target.type === "semantic_edge" && flag.suggested_valid_to !== undefined
                  ? { suggested_valid_to: flag.suggested_valid_to }
                  : {}),
                ...(target.type === "semantic_edge" && flag.by_edge_id !== undefined
                  ? { by_edge_id: flag.by_edge_id }
                  : {}),
                ...(flag.source_assessment === undefined
                  ? {}
                  : { source_assessment: flag.source_assessment }),
                ...(flag.cited_stream_ids === undefined
                  ? {}
                  : { cited_stream_ids: flag.cited_stream_ids }),
                ...(flag.provenance_note === undefined
                  ? {}
                  : { provenance_note: flag.provenance_note }),
                ...(flag.repair_target_type === undefined
                  ? {}
                  : {
                      repair_target_type: flag.repair_target_type,
                      repair_target_id: flag.repair_target_id,
                      repair_op: flag.repair_op,
                    }),
                ...(flag.evidence_episode_ids === undefined
                  ? {}
                  : { evidence_episode_ids: flag.evidence_episode_ids }),
              };

              const item: OverseerPlanItem =
                target.type === "episode"
                  ? { target_type: "episode", target_id: target.id, ...baseItem }
                  : target.type === "semantic_node"
                    ? { target_type: "semantic_node", target_id: target.id, ...baseItem }
                    : { target_type: "semantic_edge", target_id: target.id, ...baseItem };

              if (item.kind !== "misattribution") {
                const suppression = gateRepairResolvable(
                  flag,
                  item.kind,
                  buildRepairRefs({
                    item,
                    proposedProvenance: { kind: "offline", process: this.name },
                    reviewedAssistantStreamEntryIds: [],
                  }),
                );

                if (suppression !== null) {
                  traceRejectedFlag(ctx, target, flag, suppression.reason);
                  suppressedFlags.push(suppression);
                  candidateStats.rejected += 1;
                  continue;
                }
              }

              items.push(item);
              candidateStats.accepted += 1;
            }
          } catch (error) {
            if (error instanceof BudgetExceededError) {
              throw error;
            }

            errors.push(
              offlineProcessError(this.name, invalidFlagsResponse(error), {
                target_type: target.type,
                target_id: target.id,
              }),
            );
          }
        }
      });

      tokensUsed = budgeted.tokens_used;
    } catch (error) {
      tokensUsed = getBudgetErrorTokens(error);
      budgetExhausted = error instanceof BudgetExceededError;
      errors.push(offlineProcessError(this.name, error));
    }

    return overseerPlanSchema.parse({
      process: this.name,
      items,
      suppressed_flags: suppressedFlags,
      errors,
      tokens_used: tokensUsed,
      budget_exhausted: budgetExhausted,
      candidate_stats: candidateStats,
    });
  }

  preview(plan: OverseerPlan): OfflineResult {
    const parsed = overseerPlanSchema.parse(plan);

    return {
      process: this.name,
      dryRun: true,
      changes: parsed.items.map((item) => buildChange(item)),
      tokens_used: parsed.tokens_used,
      errors: parsed.errors,
      budget_exhausted: parsed.budget_exhausted,
      candidate_stats: candidateStatsForPlan(parsed),
    };
  }

  async apply(ctx: OfflineContext, rawPlan: OverseerPlan): Promise<OfflineResult> {
    const plan = overseerPlanSchema.parse(rawPlan);
    const changes: OfflineChange[] = [];
    const proposedProvenance = {
      kind: "offline" as const,
      process: this.name,
    };

    const applyErrors: OfflineProcessError[] = [];

    for (const item of plan.items) {
      const reviewedAssistantStreamEntryIds =
        item.kind === "misattribution"
          ? await assistantAuthoredCitedStreamEntryIds(ctx, item.cited_stream_ids)
          : [];
      const repairRefs = buildRepairRefs({
        item,
        proposedProvenance,
        reviewedAssistantStreamEntryIds,
      });
      const refs = {
        ...repairRefs,
        overseer_flag: item.overseer_flag,
      };
      let reviewItem;

      try {
        reviewItem = ctx.reviewQueueRepository.enqueue({
          kind: item.kind,
          refs,
          reason: item.reason,
        });
      } catch (error) {
        // The queue refuses refs its handler could never resolve. A flag that
        // slips past the plan-time gates must not abort the whole apply or,
        // worse, enqueue a permanently-throwing item -- record it, with the
        // record it was raised on, where maintenance reports surface errors and
        // move on.
        applyErrors.push(
          offlineProcessError(this.name, error, {
            target_type: item.target_type,
            target_id: item.target_id,
          }),
        );
        continue;
      }

      ctx.auditLog.record({
        run_id: ctx.runId,
        process: this.name,
        action: "flag",
        targets: {
          kind: item.kind,
          target_type: item.target_type,
          target_id: item.target_id,
          overseer_flag: item.overseer_flag,
        },
        reversal: {
          reviewItemId: reviewItem.id,
        } satisfies OverseerReversal,
      });
      changes.push(buildChange(item));
    }

    return {
      process: this.name,
      dryRun: false,
      changes,
      tokens_used: plan.tokens_used,
      errors: [...plan.errors, ...applyErrors],
      budget_exhausted: plan.budget_exhausted,
      candidate_stats: candidateStatsForPlan(plan),
    };
  }

  async run(
    ctx: OfflineContext,
    opts: { dryRun?: boolean; budget?: number },
  ): Promise<OfflineResult> {
    const plan = await this.plan(ctx, opts);
    return opts.dryRun === true ? this.preview(plan) : this.apply(ctx, plan);
  }
}
