import { DEFAULT_GOAL_MAX_INACTIVITY_MS } from "../memory/self/goal-inactivity.js";
import { similarityConfigSchema, similarityValuesSchema } from "./similarity.js";
import { DEFAULT_RAW_QUERY_MAX_BYTES } from "../retrieval/raw-query.js";
import { AUTONOMY_WAKE_SOURCE_NAMES } from "../autonomy/types.js";
import { embeddingProviderSchema, readEmbeddingProviderEnv } from "./embedding-provider.js";
import {
  DEFAULT_EMBEDDING_MAX_BATCH_BYTES,
  embeddingMaxInputBytesSchema,
  readEmbeddingMaxInputBytesEnv,
} from "./embedding-input.js";
export {
  similarityThresholds,
  logSimilarityProfile,
  DEFAULT_SIMILARITY_PROFILES,
  QWEN_SIMILARITY_MODEL,
  BGE_SIMILARITY_MODEL,
} from "./similarity.js";
export type {
  SimilarityThresholds,
  SimilarityConfig,
  SimilarityConfigSource,
} from "./similarity.js";
import { join } from "node:path";
import { z } from "zod";

import { reflectionIntervalConfigSchema } from "../autonomy/reflection-interval.js";
import { DEFAULT_HOST_CAPABILITIES_SECTION } from "../cognition/prompts/host-capability-contracts.js";
import { DEFAULT_MAX_LOCKED_ENTRY_TEXT_CHARS } from "../cognition/shared-state/constants.js";
import {
  DEFAULT_CONTEXT_CAPTURE_ROTATION_KEEP,
  DEFAULT_FINALIZER_CONTEXT_CAPTURE_MAX_FILE_BYTES,
  DEFAULT_PLANNER_CONTEXT_CAPTURE_MAX_FILE_BYTES,
  DEFAULT_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET,
} from "../cognition/deliberation/constants.js";
import {
  EVIDENCE_LEDGER_SECTION_DEFINITIONS,
  type EvidenceLedgerSectionId,
} from "../cognition/evidence-ledger/types.js";
import { DEFAULT_EXECUTIVE_GOAL_FOCUS_THRESHOLD } from "../executive/index.js";
import { OFFLINE_PROCESS_NAMES, type OfflineProcessName } from "../contracts/offline-process.js";
import {
  DEFAULT_RECENT_LIVED_EXPERIENCE_CAP,
  DEFAULT_RECENT_LIVED_EXPERIENCE_DENSITY_CAP,
  DEFAULT_RECENT_LIVED_EXPERIENCE_GAP_THRESHOLD_MS,
  DEFAULT_RECENT_LIVED_EXPERIENCE_RECENCY_WINDOW_MS,
} from "../memory/activity/lived-experience.js";
import { sessionIdSchema, sessionSourceTypeSchema } from "../sessions/index.js";
import { readJsonFile } from "../util/atomic-write.js";
import { ConfigError } from "../util/errors.js";
import { isNodeError, isPlainRecord } from "../util/guards.js";
import { expandPath } from "../util/path.js";
import { positiveIntegerValue } from "../util/parse.js";

const DEFAULT_DATA_DIR = "~/.borg";
export const DEFAULT_ACTIVE_PARTICIPANT_LIMIT = 8;

const anthropicAuthModeSchema = z.enum(["auto", "oauth", "api-key"]);
export const postGenerationGuardModeSchema = z.enum(["enforce", "shadow"]);
function normalizeLlmEnabledAlias(value: unknown): unknown {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return value;
  }

  const record = { ...(value as Record<string, unknown>) };

  if (record.llmEnabled === undefined && record.useLlmFallback !== undefined) {
    record.llmEnabled = record.useLlmFallback;
  }

  delete record.useLlmFallback;

  return record;
}

const perceptionConfigSchema = z
  .preprocess(
    normalizeLlmEnabledAlias,
    z
      .object({
        llmEnabled: z.boolean().default(true),
      })
      .strict(),
  )
  .prefault({});
const frameAnomalyConfigSchema = z
  .object({
    peerChannelSourceTypes: z.array(sessionSourceTypeSchema).default(["kira"]),
  })
  .strict()
  .prefault({});
const internalIdentifierGuardConfigSchema = z
  .object({
    // Empty unless the operator authorizes a source whose audience can inspect
    // and meaningfully use Borg substrate identifiers.
    substratePrivilegedSourceTypes: z.array(sessionSourceTypeSchema).default([]),
  })
  .strict()
  .prefault({});
const affectiveConfigSchema = z
  .preprocess(
    normalizeLlmEnabledAlias,
    z
      .object({
        // Affective perception uses the background model as the primary classifier
        // when configured; heuristics are the offline/test fallback path.
        llmEnabled: z.boolean().default(true),
        incomingMoodWeight: z.number().min(0).max(1).default(0.3),
        moodHistoryRetentionDays: z.number().positive().default(90),
        moodHalfLifeHours: z.number().positive().default(24),
      })
      .strict(),
  )
  .prefault({});
const postGenerationGuardConfigSchema = z
  .object({
    mode: postGenerationGuardModeSchema.default("enforce"),
  })
  .prefault({});
const commitmentEnforceConfigSchema = z
  .object({
    regenerateBeforeSuppress: z.boolean().default(true),
    rewriteOnViolation: z.boolean().default(false),
  })
  .strict()
  .prefault({});
const commitmentsConfigSchema = z
  .object({
    enforce: commitmentEnforceConfigSchema,
  })
  .strict()
  .prefault({});
const evidenceLedgerSectionIds = EVIDENCE_LEDGER_SECTION_DEFINITIONS.map(
  (definition) => definition.id,
) as [EvidenceLedgerSectionId, ...EvidenceLedgerSectionId[]];
const evidenceLedgerSectionIdSchema = z.enum(evidenceLedgerSectionIds);
const evidenceLedgerSectionOptionsSchema = z
  .object({
    maxEntries: z.number().int().positive().optional(),
    maxTokens: z.number().int().positive().optional(),
  })
  .strict();
const sharedStateKindSoftCapsSchema = z
  .object({
    locked: z.number().int().positive().default(24),
    live: z.number().int().positive().default(10),
    low_salience_live: z.number().int().positive().default(4),
    dormant_live: z.number().int().positive().default(1),
    invalidated: z.number().int().positive().default(4),
    tentative: z.number().int().positive().default(2),
  })
  .strict()
  .prefault({});
const sharedStateRenderReservedSlotsSchema = z
  .object({
    live: z.number().int().nonnegative().default(8),
    invalidated: z.number().int().nonnegative().default(3),
  })
  .strict()
  .prefault({});
const sharedStatePreviousArtifactSummaryMaxEntriesSchema = z
  .object({
    locked: z.number().int().nonnegative().default(14),
    live: z.number().int().nonnegative().default(8),
    low_salience_live: z.number().int().nonnegative().default(2),
    dormant_live: z.number().int().nonnegative().default(0),
    invalidated: z.number().int().nonnegative().default(4),
    tentative: z.number().int().nonnegative().default(2),
  })
  .strict()
  .prefault({});
const sharedStatePreviousArtifactSummaryConfigSchema = z
  .object({
    maxEntries: sharedStatePreviousArtifactSummaryMaxEntriesSchema,
    summaryTokenBudget: z.number().int().positive().default(6_000),
    maxEntryTextTokens: z.number().int().positive().default(1_000),
  })
  .strict()
  .prefault({});
const sharedStateCompilerPrefilterConfigSchema = z
  .object({
    enabled: z.boolean().default(true),
  })
  .strict()
  .prefault({});
const sharedStateLedgerDeltaConfigSchema = z
  .object({
    enabled: z.boolean().default(true),
    minTailPerSection: z.number().int().nonnegative().default(3),
  })
  .strict()
  .prefault({});
const sharedStateConfigSchema = z
  .object({
    maxActiveEntries: z.number().int().positive().default(40),
    maxLockedEntryTextChars: z
      .number()
      .int()
      .positive()
      .default(DEFAULT_MAX_LOCKED_ENTRY_TEXT_CHARS),
    maxLiveEntriesPerKey: z.number().int().positive().default(2),
    recentTurnThreshold: z.number().int().positive().default(5),
    dormantTurnThreshold: z.number().int().positive().default(15),
    kindSoftCaps: sharedStateKindSoftCapsSchema,
    renderMaxEntries: z.number().int().positive().default(40),
    renderMaxTokens: z.number().int().positive().default(5_000),
    renderReservedSlots: sharedStateRenderReservedSlotsSchema,
    renderLockedCap: z.number().int().nonnegative().default(14),
    newestStateChangeReservedSlots: z.number().int().nonnegative().default(3),
    previousArtifactSummary: sharedStatePreviousArtifactSummaryConfigSchema,
    compilerPrefilter: sharedStateCompilerPrefilterConfigSchema,
    ledgerDelta: sharedStateLedgerDeltaConfigSchema,
  })
  .strict()
  .prefault({});
const recentLivedExperienceConfigSchema = z
  .object({
    recencyWindowMs: z
      .number()
      .int()
      .nonnegative()
      .default(DEFAULT_RECENT_LIVED_EXPERIENCE_RECENCY_WINDOW_MS),
    cap: z.number().int().positive().default(DEFAULT_RECENT_LIVED_EXPERIENCE_CAP),
    densityCap: z.number().int().positive().default(DEFAULT_RECENT_LIVED_EXPERIENCE_DENSITY_CAP),
    gapThresholdMs: z
      .number()
      .int()
      .nonnegative()
      .default(DEFAULT_RECENT_LIVED_EXPERIENCE_GAP_THRESHOLD_MS),
  })
  .strict()
  .prefault({});
const evidenceLedgerConfigSchema = z
  .object({
    enabled: z.boolean().default(true),
    currentSessionTranscriptTokenBudget: z.number().int().positive().default(2_500),
    actionThreadRenderLimit: z.number().int().positive().default(12),
    actionThreadSourceRecordLimit: z.number().int().positive().default(256),
    actionThreadSalienceClassReservedSlots: z.number().int().nonnegative().default(1),
    actionThreadAudienceReservedSlots: z.number().int().nonnegative().default(1),
    finalizerTargetTokens: z.number().int().positive().default(60_000),
    finalizerHardCapTokens: z.number().int().positive().default(100_000),
    finalizerMaxEntryTextTokens: z.number().int().positive().default(1_200),
    recentLivedExperience: recentLivedExperienceConfigSchema,
    sectionOptions: z
      .partialRecord(evidenceLedgerSectionIdSchema, evidenceLedgerSectionOptionsSchema)
      .default({}),
    decisionArtifact: sharedStateConfigSchema,
  })
  .prefault({});
const cognitionThinkingConfigSchema = z
  .object({
    enabled: z.boolean().default(false),
    // "adaptive" (Opus 4.6+/Sonnet 4.6; always on for Opus and Sonnet 5.6)
    // lets the model decide thinking depth and uses `effort`; "enabled" is the
    // deprecated manual budget_tokens mode for older models.
    mode: z.enum(["adaptive", "enabled"]).default("adaptive"),
    // Borg uses "high" for cognition. The client also sends high when effort
    // is omitted on Opus and Sonnet 5.6, whose API default is medium.
    // NOTE: "max" is intentionally NOT
    // the default -- empirically it thinks without bound and exhausts max_tokens
    // before emitting a tool, stalling the turn; use "high"/"xhigh" for deep
    // thinking that still emits.
    effort: z.enum(["low", "medium", "high", "xhigh", "max"]).default("high"),
    budget_tokens: z.number().int().positive().default(4096),
  })
  .prefault({});
const generationCognitionConfigSchema = z
  .object({
    thinking: cognitionThinkingConfigSchema,
  })
  .prefault({});
const actionLifecycleConfigSchema = z
  .object({
    archiveStaleAfterInactiveTurns: z.number().int().nonnegative().default(20),
  })
  .strict()
  .prefault({});
const cognitionConfigSchema = z
  .object({
    actionLifecycle: actionLifecycleConfigSchema,
  })
  .strict()
  .prefault({});
const attachmentsConfigSchema = z
  .object({
    maxBytesPerImage: z
      .number()
      .int()
      .positive()
      .default(10 * 1024 * 1024),
    maxWidth: z.number().int().positive().default(8192),
    maxHeight: z.number().int().positive().default(8192),
    maxImagesPerTurn: z.number().int().positive().default(4),
    maxImagesPerLedger: z.number().int().positive().default(4),
    maxLedgerImageBytes: z
      .number()
      .int()
      .positive()
      .default(8 * 1024 * 1024),
    maxRetrievedImageRefs: z.number().int().positive().default(8),
    imageRenderMaxDimension: z.number().int().positive().default(8192),
    perceptionPromptVersion: z.string().min(1).default("v88-p1-2026-05-25"),
  })
  .strict()
  .prefault({});
const contradictionRoutingConfigSchema = z
  .object({
    enabled: z.boolean().default(true),
    cooldownTurns: z.number().int().nonnegative().default(5),
  })
  .strict()
  .prefault({});
const deliberationConfigSchema = z
  .object({
    contradictionRouting: contradictionRoutingConfigSchema,
    planRequestedVerificationMembershipTokenBudget: z
      .number()
      .int()
      .positive()
      .default(DEFAULT_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET),
    finalizerDynamicPromptCacheEnabled: z.boolean().default(true),
    finalizerTransport: z.enum(["unary", "streaming"]).default("unary"),
    finalizerSurfaceVariant: z
      .enum(["compact", "compact_conversational", "legacy"])
      .default("legacy"),
    finalizerContextCaptureSampleRate: z.number().min(0).max(1).default(0),
    finalizerContextCaptureMaxFileBytes: z
      .number()
      .int()
      .positive()
      .default(DEFAULT_FINALIZER_CONTEXT_CAPTURE_MAX_FILE_BYTES),
    plannerSurfaceVariant: z.enum(["compact", "legacy"]).default("compact"),
    plannerContextCaptureSampleRate: z.number().min(0).max(1).default(0),
    plannerContextCaptureMaxFileBytes: z
      .number()
      .int()
      .positive()
      .default(DEFAULT_PLANNER_CONTEXT_CAPTURE_MAX_FILE_BYTES),
    contextCaptureRotationKeep: z
      .number()
      .int()
      .nonnegative()
      .default(DEFAULT_CONTEXT_CAPTURE_ROTATION_KEEP),
  })
  .strict()
  .prefault({});
const episodicConfigSchema = z
  .object({
    salienceGateEnabled: z.boolean().default(true),
  })
  .strict()
  .prefault({});
const postGenerationGuardsConfigSchema = z
  .object({
    commitment: postGenerationGuardConfigSchema,
    closurePressure: postGenerationGuardConfigSchema,
  })
  .strict()
  .prefault({});
const maintenanceProcessSchema = z.enum(OFFLINE_PROCESS_NAMES);
const maintenanceProcessOverridesSchema = z
  .partialRecord(
    maintenanceProcessSchema,
    z
      .object({
        budget: z.number().int().positive().optional(),
        params: z.record(z.string(), z.unknown()).optional(),
      })
      .strict(),
  )
  .superRefine((overrides, context) => {
    const maxItemsPerPass = overrides["review-resolver"]?.params?.maxItemsPerPass;
    if (maxItemsPerPass !== undefined && positiveIntegerValue(maxItemsPerPass) === null) {
      context.addIssue({
        code: z.ZodIssueCode.custom,
        message: "Review resolver maxItemsPerPass must be a positive integer",
        path: ["review-resolver", "params", "maxItemsPerPass"],
      });
    }
  });

export type PostGenerationGuardMode = z.infer<typeof postGenerationGuardModeSchema>;
const DEFAULT_OPUS_MODEL = "claude-opus-5-6";
const DEFAULT_SONNET_MODEL = "claude-sonnet-5-6";
const anthropicModelsConfigSchema = z
  .object({
    // The main cognition/extraction/background slots default to Opus 5.6.
    // Recall expansion is a small structured fanout task and has its own
    // Haiku slot so it can stay fast without reusing background.
    // Creator-directive extraction is a nuanced semantic classification
    // (it must split a durable fact from a behavioral rule), which Haiku
    // under-emits; it gets its own Sonnet slot -- stronger than the recall
    // Haiku, cheaper than the Opus cognition slot -- and only fires on
    // creator-in-operator turns, so the cost is bounded.
    cognition: z.string().min(1).default(DEFAULT_OPUS_MODEL),
    background: z.string().min(1).default(DEFAULT_OPUS_MODEL),
    extraction: z.string().min(1).default(DEFAULT_OPUS_MODEL),
    recallExpansion: z.string().min(1).default("claude-haiku-5-5"),
    // Action-state (including post-generation closes) and goal-promotion extraction.
    // Resolve at the consumer so an omitted slot follows the configured recall model.
    preTurnExtraction: z.string().min(1).optional(),
    // Corrective preferences need careful interpretation of participant restrictions.
    correctivePreference: z.string().min(1).default(DEFAULT_SONNET_MODEL),
    // Shared-state compilation must distinguish corrections and decisions from completed acts.
    sharedStateCompiler: z.string().min(1).default(DEFAULT_SONNET_MODEL),
    creatorDirective: z.string().min(1).default(DEFAULT_SONNET_MODEL),
    imagePerception: z.string().min(1).default("claude-haiku-5-5"),
  })
  .prefault({});

const anthropicConfigSchema = z
  .object({
    auth: anthropicAuthModeSchema.default("auto"),
    apiKey: z.string().min(1).optional(),
    models: anthropicModelsConfigSchema,
    oauthSseInactivityTimeoutMs: z.number().int().positive().default(120_000),
    oauthSseFirstMessageEventTimeoutMs: z.number().int().positive().default(240_000),
    oauthSseMessageEventGapTimeoutMs: z.number().int().positive().default(180_000),
    oauthFetchHeadersTimeoutMs: z.number().int().positive().default(120_000),
    oauthUnaryBodyTimeoutMs: z.number().int().positive().default(120_000),
    unaryCallTimeoutMs: z.number().int().positive().default(360_000),
    streamingCallTimeoutMs: z.number().int().positive().default(720_000),
    transportStallMaxRetries: z.number().int().min(0).default(1),
    transportGatewayRetryDelayMs: z.number().int().min(0).optional(),
  })
  .prefault({});

const configBaseSchema = z.object({
  dataDir: z.string().min(1).default(DEFAULT_DATA_DIR).transform(expandPath),
  defaultUser: z.string().min(1).optional(),
  selfReferenceNote: z.string().trim().max(300).optional(),
  host_capabilities: z.string().min(1).default(DEFAULT_HOST_CAPABILITIES_SECTION),
  perception: perceptionConfigSchema,
  frameAnomaly: frameAnomalyConfigSchema,
  internalIdentifierGuard: internalIdentifierGuardConfigSchema,
  affective: affectiveConfigSchema,
  similarity: similarityConfigSchema,
  embedding: z
    .object({
      baseUrl: z.string().url().default("http://localhost:1234/v1"),
      apiKey: z.string().min(1).default("lm-studio"),
      model: z.string().min(1).default("text-embedding-qwen3-embedding-8b"),
      dims: z.number().int().positive().default(4096),
      provider: embeddingProviderSchema.optional(),
      // Qwen3 uses byte-level BPE: tokens <= UTF-8 bytes, so 32000 bytes fits
      // every provider in any language. A character cap cannot guarantee this.
      maxInputBytes: embeddingMaxInputBytesSchema.optional(),
      // Largest array sent to the embeddings endpoint in one request. Local
      // inference servers fail hard rather than degrade on big batches -- an 8B
      // model under LM Studio returned `400 "Model has unloaded or crashed."`
      // at 128 inputs, which takes the model down for every consumer on the
      // host. Raise only if your provider is known to handle it.
      maxBatchSize: z.number().int().positive().default(32),
      // Sum of prepared input UTF-8 bytes per request; a larger single input
      // travels alone, still bounded by maxInputBytes when configured.
      maxBatchBytes: z.number().int().positive().default(DEFAULT_EMBEDDING_MAX_BATCH_BYTES),
      requestTimeoutMs: z.number().int().positive().default(120_000),
      // Cap on one HTTP attempt inside requestTimeoutMs while a transport retry
      // remains, so a stalled connection is retried instead of spending the
      // whole deadline. The last permitted attempt keeps the rest of it.
      attemptTimeoutMs: z.number().int().positive().default(30_000),
      rateLimitMaxRetries: z.number().int().nonnegative().default(2),
      rateLimitBaseDelayMs: z.number().int().positive().default(1_000),
    })
    .prefault({}),
  anthropic: anthropicConfigSchema,
  retrieval: z
    .object({
      semanticOverfetchMultiplier: z.number().int().min(1).max(10).default(3),
      // Keep the raw recall vector focused on recent input; bytes work in every
      // language. 6 KiB leaves room for several messages below the transport cap.
      rawQueryMaxBytes: z.number().int().positive().default(DEFAULT_RAW_QUERY_MAX_BYTES),
      // One outer deadline, including one repair. It stays below the search-tool
      // budget (tools.searchTimeoutMs) so that inside a tool call a slow plan
      // degrades to the raw query instead of timing the whole search out. The
      // sidecar explicitly keeps its short planner budget.
      recallExpansionTimeoutMs: z.number().int().min(0).default(45_000),
      recallExpansionAttemptTimeoutMs: z.number().int().positive().default(40_000),
      recallExpansionMaxTokens: z.number().int().positive().default(3_072),
      recallExpansionRepairMaxTokens: z.number().int().positive().default(6_144),
      recallExpansionSemanticVariantCount: z.number().int().min(1).max(8).default(3),
      // IANA zone the recall planner resolves relative time references in ("yesterday", "in
      // July"); the audience's calendar, not the pod's.
      recallPlannerTimeZone: z.string().min(1).default("UTC"),
      // Live-turn attention weights. Deployment-tunable on purpose: `semantic`
      // is fused against a RAW cosine similarity, whose spread is a property of
      // the corpus rather than of the code. A corpus whose episodes are
      // thematically diverse separates widely, so a high `semantic` buys real
      // ranking signal; a thematically narrow corpus separates by a few
      // hundredths, where the same weight mostly displaces salience without
      // replacing it. One global constant therefore cannot serve every bank --
      // measure a deployment with `pnpm retrieval:signal-report` before
      // changing these. (`heat` is normalized before fusion; `semantic` is not,
      // which is the asymmetry that makes this corpus-dependent.)
      attentionWeights: z
        .object({
          semantic: z.number().min(0).default(0.65),
          // Applied only when the turn carries goal descriptions.
          goal_relevance: z.number().min(0).default(0.1),
          value_alignment: z.number().min(0).default(0),
          mood: z.number().min(0).default(0),
          // Applied only when the query carries a temporal signal.
          time: z.number().min(0).default(0.2),
          // Applied only when audience terms are resolved.
          social: z.number().min(0).default(0.15),
          // Applied only when the query carries an entity signal.
          entity: z.number().min(0).default(0.2),
          heat: z.number().min(0).default(0.15),
          suppression_penalty: z.number().min(0).default(0.5),
        })
        .strict()
        .prefault({}),
      lexicalFusion: z
        .object({
          enabled: z.boolean().default(false),
        })
        .prefault({}),
      semantic: z
        .object({
          underReviewMultiplier: z.number().min(0).max(1).default(0.5),
          statusMultipliers: z
            .object({
              active: z.number().min(0).max(1).default(1),
              superseded: z.number().min(0).max(1).default(0.5),
              contradicted: z.number().min(0).max(1).default(0.3),
              quarantined: z.number().min(0).max(1).default(0.2),
            })
            .strict()
            .prefault({}),
        })
        .prefault({}),
    })
    .prefault({}),
  commitments: commitmentsConfigSchema,
  attachments: attachmentsConfigSchema,
  cognition: cognitionConfigSchema,
  deliberation: deliberationConfigSchema,
  episodic: episodicConfigSchema,
  generation: z
    .object({
      discourseStateHardCapTurns: z.number().int().positive().default(50),
      activeParticipantLimit: z.number().int().positive().default(DEFAULT_ACTIVE_PARTICIPANT_LIMIT),
      cognition: generationCognitionConfigSchema,
      evidenceLedger: evidenceLedgerConfigSchema,
      postGenerationGuards: postGenerationGuardsConfigSchema,
    })
    .prefault({}),
  streamIngestion: z
    .object({
      settle: z
        .object({
          // Default off: set settleMs around 3000 and maxSettleMs around
          // 30000 in busy multi-participant chats to coalesce reply bursts.
          settleMs: z.number().int().nonnegative().default(0),
          maxSettleMs: z.number().int().nonnegative().default(30_000),
        })
        .strict()
        .prefault({}),
      preTurnCatchup: z
        .object({
          maxEntries: z.number().int().positive().default(100),
        })
        .prefault({}),
    })
    .prefault({}),
  executive: z
    .object({
      goalFocusThreshold: z.number().min(0).max(1).default(DEFAULT_EXECUTIVE_GOAL_FOCUS_THRESHOLD),
    })
    .prefault({}),
  offline: z
    .object({
      consolidator: z
        .object({
          temporalProximityMs: z
            .number()
            .int()
            .nonnegative()
            .default(30 * 24 * 60 * 60 * 1_000),
          highSimilarityTemporalBypassMaxGapMs: z
            .number()
            .int()
            .nonnegative()
            .default(180 * 24 * 60 * 60 * 1_000),
          minClusterSize: z.number().int().positive().default(2),
          maxClustersPerRun: z.number().int().positive().default(2),
          maxFamilyRawMembers: z.number().int().positive().default(64),
          budget: z.number().int().positive().default(60_000),
        })
        .prefault({}),
      reflector: z
        .object({
          minSupport: z.number().int().positive().default(3),
          ceilingConfidence: z.number().positive().max(0.5).default(0.5),
          maxInsightsPerRun: z.number().int().positive().default(2),
          // Bound the evidence in one cluster prompt. Clusters are newest-first,
          // so the cap keeps the most recent episodes. Tokens are the chars/4
          // estimate over the actual prompt row, roughly half of provider
          // tokens (util/token-estimate.ts); the count cap is the structural
          // guarantee. Without this the prompt grows with the corpus and the
          // budget below is only a runaway guard, not a bound.
          maxEpisodesPerCluster: z.number().int().positive().default(120),
          maxClusterInputTokens: z.number().int().positive().default(40_000),
          // Sized against observed usage, not guessed. The budget sink runs
          // AFTER each call, so an abort total is a LOWER bound on what a
          // completing run costs -- reflector aborted at 248k-271k against the
          // old 200k cap on eight of nine consecutive nightly runs, discarding
          // the whole phase after paying for it. Per-call prompts are now
          // 170k-330k tokens, so two calls alone exceeded the old cap. These
          // caps stay runaway guards (a looping process still trips them),
          // they are no longer work limiters. Revisit if prompt size grows.
          budget: z.number().int().positive().default(800_000),
        })
        .prefault({}),
      associator: z
        .object({
          episodesPerSample: z.number().int().positive().max(8).default(8),
          maxSamplesPerRun: z.number().int().positive().max(2).default(2),
          maxFindingsPerRun: z.number().int().positive().max(4).default(4),
          ceilingConfidence: z.number().positive().max(0.5).default(0.5),
          budget: z.number().int().positive().default(60_000),
        })
        .prefault({}),
      semanticExtractor: z
        .object({
          maxEpisodesPerRun: z.number().int().positive().default(8),
          maxInputTokensPerRun: z.number().int().positive().default(150_000),
          budget: z.number().int().positive().default(60_000),
        })
        .prefault({}),
      proceduralSynthesizer: z
        .object({
          minSupport: z.number().int().positive().default(2),
          maxSkillsPerRun: z.number().int().positive().default(3),
          minContextAttemptsForSplit: z.number().int().positive().default(5),
          minDivergenceForSplit: z.number().min(0).max(1).default(0.3),
          splitCooldownDays: z.number().positive().default(7),
          splitClaimStaleSec: z.number().int().positive().default(1_800),
          maxSplitParseFailures: z.number().int().positive().default(3),
          budget: z.number().int().positive().default(16_000),
        })
        .prefault({}),
      curator: z
        .object({
          t1Heat: z.number().positive().default(5),
          t2Heat: z.number().positive().default(15),
          t3DemoteHeat: z.number().positive().default(3),
          archiveAgeDays: z.number().positive().default(45),
          archiveMinHeat: z.number().nonnegative().default(1),
          episodeDecayIntervalMs: z
            .number()
            .positive()
            .default(24 * 60 * 60 * 1_000),
          traitDecayIntervalMs: z
            .number()
            .positive()
            .default(24 * 60 * 60 * 1_000),
          episodeSalienceHalfLifeDays: z.number().positive().default(30),
          episodeHeatHalfLifeDays: z.number().positive().default(7),
          traitHalfLifeDays: z.number().positive().default(30),
          retrievalLogRetentionDays: z.number().positive().default(90),
        })
        .prefault({}),
      overseer: z
        .object({
          lookbackHours: z.number().positive().default(24),
          maxChecksPerRun: z.number().int().positive().default(8),
          // One call audits one memory item, and its flags array was unbounded:
          // prod 2026-09-11 truncated EmitOverseerFlags at max_tokens (8000) and
          // lost the whole check. A per-target flag cap is what bounds the
          // output; the max_tokens ceiling is only headroom above it.
          maxFlagsPerTarget: z.number().int().positive().default(4),
          // Output ceiling for one EmitOverseerFlags call. Healthy calls are small
          // (replayed 2026-09-13 across 141 prod targets: max 1,318 output tokens,
          // a 2.5k-char patch); the only calls that ever reached the ceiling were
          // degenerate loops that emit nothing usable, so headroom above the
          // flag cap only buys a loop more time and tokens. Raise it if a
          // legitimate long repair (a full-narrative patch on a long episode)
          // is ever seen cut off.
          maxOutputTokens: z.number().int().positive().default(8_000),
          budget: z.number().int().positive().nullable().default(null),
        })
        .prefault({}),
      reviewResolver: z
        .object({
          maxItemsPerPass: z.number().int().positive().default(3),
          budget: z.number().int().positive().nullable().default(null),
          // Autonomous mode: no human ever reviews the queue — the LLM decides
          // everything. Default false preserves the historical contract (the
          // resolver handles five kinds, identity_inconsistency is manual-only,
          // and a needs_manual verdict permanently parks the item for a human).
          // When true:
          //   - identity_inconsistency joins the resolver's kind roster (its
          //     apply handler always existed; only the decision path was
          //     reserved for humans);
          //   - needs_manual stops being a dead letter: the diagnostic stamp
          //     gains an attempt counter, stamped items stay eligible for
          //     retry, and after maxNeedsManualAttempts the item is terminally
          //     dismissed (no mutation) with the diagnostic as the reason;
          //   - the overseer-flag judge prompt biases toward deciding instead
          //     of "default to needs_manual when in doubt".
          // The citation and taint checks still apply. Their failures feed
          // the bounded retry.
          // Deployments without any human review surface (e.g. the team-agent
          // memory sidecar) should set this: for them the "manual" queue is a
          // dead letterbox and pending items rot invisibly.
          autonomous: z.boolean().default(false),
          maxNeedsManualAttempts: z.number().int().positive().default(3),
        })
        .prefault({}),
      ruminator: z
        .object({
          maxQuestionsPerRun: z.number().int().positive().default(8),
          // Threshold applies to RetrievalConfidence.overall, a conservative
          // epistemic evidence-quality signal, not the relevance ranking score.
          resolveConfidenceThreshold: z.number().min(0).max(1).default(0.55),
          duplicateJudgmentMaxPairs: z.number().int().positive().default(24),
          duplicateJudgmentMinRemainingBudgetFraction: z.number().min(0).max(1).default(0.25),
          revisitPeriodMinDays: z.number().positive().default(2),
          revisitPeriodMaxDays: z.number().positive().default(30),
          stalenessDays: z.number().positive().default(30),
          staleNoTractionTicks: z.number().int().positive().default(4),
          maxConsecutiveRefusals: z.number().int().positive().default(3),
          refusalBackoffDays: z.number().positive().default(7),
          // Aborted at 40k-48k against the old 40k cap on five of nine runs.
          // See the reflector budget comment for the sizing rationale.
          budget: z.number().int().positive().default(150_000),
        })
        .prefault({}),
      selfNarrator: z
        .object({
          // The default 250_000-token prompt estimate is roughly 500_000 provider tokens.
          // Two attempts: 2 * (250_000 * 2 + 16_000) = 1_032_000 provider tokens.
          // The remaining 168_000 covers the repair instruction and headroom.
          budget: z.number().int().positive().default(1_200_000),
          // Complete input estimate: system, tool schema, and observation user message.
          maxPromptTokens: z.number().int().positive().default(250_000),
          maxObservationsPerRun: z.number().int().positive().default(4),
          minSupportEpisodes: z.number().int().positive().default(2),
          // Bound the episode evidence in one narration call. Without this the
          // prompt grows with the period (259k provider tokens on one bank,
          // over the 262k context). Rows are estimated with the chars/4
          // estimator, which understates provider tokens by roughly 2x on
          // measured surfaces (util/token-estimate.ts), so the count cap is
          // the structural guarantee and the token cap a second bound.
          maxEpisodesPerRun: z.number().int().positive().default(150),
          maxInputTokensPerRun: z.number().int().positive().default(60_000),
          cadenceHintDays: z.number().positive().default(7),
        })
        .prefault({}),
      livedExperienceDaySummarizer: z
        .object({
          budget: z.number().int().positive().default(160_000),
          windowDays: z.number().int().positive().default(7),
          maxDaysPerRun: z.number().int().positive().default(3),
          maxSelfDecisionEventsPerDay: z.number().int().positive().default(96),
          maxActivityEventsPerDay: z.number().int().positive().default(256),
          maxEpisodesPerDay: z.number().int().positive().default(12),
          maxActionRecordsPerDay: z.number().int().positive().default(64),
        })
        .prefault({}),
      beliefReviser: z
        .object({
          confidenceDropMultiplier: z.number().min(0).max(1).default(0.5),
          confidenceFloor: z.number().min(0).max(1).default(0.05),
          regradeBatchSize: z.number().int().positive().default(10),
          maxEventsPerRun: z.number().int().positive().default(32),
          maxReviewsPerRun: z.number().int().positive().default(128),
          claimStaleSec: z.number().positive().default(600),
          maxParseFailures: z.number().int().positive().default(3),
          // Call-count cap for regrade LLM work; run `budget` remains token-based.
          maxLlmCalls: z.number().int().positive().default(20),
          consecutiveParseFailureLimit: z.number().int().positive().default(5),
        })
        .prefault({}),
      creatorDirectiveReconciler: z
        .object({
          maxFamiliesPerRun: z.number().int().positive().default(8),
          budget: z.number().int().positive().default(60_000),
        })
        .prefault({}),
      commitmentReconciler: z
        .object({
          maxGroupsPerRun: z.number().int().positive().default(8),
          budget: z.number().int().positive().default(60_000),
        })
        .prefault({}),
    })
    .prefault({}),
  maintenance: z
    .object({
      // Maintenance is core to the architecture (cold paths do real work --
      // semantic insight extraction, contradiction sweeps, decay/promotion,
      // belief revision). Default on so a fresh deployment actually runs the
      // dream cycle once a runtime (daemon, etc.) calls scheduler.start().
      enabled: z.boolean().default(true),
      lightIntervalMs: z.number().int().positive().default(14_400_000),
      heavyIntervalMs: z.number().int().positive().default(86_400_000),
      startupGraceMs: z.number().int().nonnegative().default(30_000),
      busyRetryBaseMs: z.number().int().positive().default(60_000),
      busyRetryMaxMs: z.number().int().positive().default(900_000),
      optimizeStorage: z.boolean().default(true),
      lightBudget: z.number().int().positive().nullable().default(null),
      heavyBudget: z.number().int().positive().nullable().default(null),
      processOverrides: z
        .object({
          light: maintenanceProcessOverridesSchema.default({
            "review-resolver": { params: { maxItemsPerPass: 3 } },
          }),
          heavy: maintenanceProcessOverridesSchema.default({}),
        })
        .prefault({}),
      // These cadence lists are the single authority for offline process
      // enablement. Remove a process from both lists to disable it.
      lightProcesses: z
        .array(maintenanceProcessSchema)
        .default(["consolidator", "semantic-extractor", "curator", "review-resolver"]),
      heavyProcesses: z
        .array(maintenanceProcessSchema)
        .default([
          "reflector",
          "overseer",
          "associator",
          "review-resolver",
          "ruminator",
          "self-narrator",
          "lived-experience-day-summarizer",
          "procedural-synthesizer",
          "belief-reviser",
          "creator-directive-reconciler",
          "commitment-reconciler",
        ]),
    })
    .prefault({}),
  tools: z
    .object({
      defaultTimeoutMs: z.number().int().positive().default(5_000),
      searchTimeoutMs: z.number().int().positive().default(60_000),
      searchMaxTimeoutMs: z.number().int().positive().default(120_000),
    })
    .strict()
    .prefault({}),
  autonomy: z
    .object({
      // Self-initiated cognition is part of the architecture's "autonomous
      // being" framing. The scheduler skeleton is default on (a runtime calls
      // scheduler.start(); library callers stay in control because start() is
      // explicit, and maxWakesPerWindow caps the cost). But only the wake
      // sources enabled by default are the event-driven conditions
      // (commitment_revoked, open_question_urgency_bump), executive-focus-due,
      // and the deliberate scheduled-wake lever. Time-threshold triggers keep
      // conservative library defaults but may be enabled by long-lived
      // deployments once their records have matured.
      enabled: z.boolean().default(true),
      intervalMs: z.number().int().positive().default(60_000),
      prepToolTimeoutMs: z.number().int().positive().default(120_000),
      prepToolMaxTimeoutMs: z.number().int().positive().default(300_000),
      preparationMaxElapsedMs: z.number().int().positive().default(300_000),
      maxWakesPerWindow: z.number().int().positive().default(6),
      // No per-source cap by default. A deployment allowing 25 wakes can set
      // maxWakesPerWindowBySource: { open_question_dormant: 12 } to retain room
      // for other sources within the same rolling budget window.
      maxWakesPerWindowBySource: z
        .partialRecord(z.enum(AUTONOMY_WAKE_SOURCE_NAMES), z.number().int().positive())
        .default({}),
      goalWakeBatchMax: z.number().int().positive().default(5),
      budgetWindowMs: z.number().int().positive().default(86_400_000),
      reservedContemplativeWakesPerWindow: z.number().int().nonnegative().default(1),
      proactiveOutbound: z
        .object({
          enabled: z.boolean().default(false),
          maxPostsPerWindow: z.number().int().positive().default(2),
          maxPostsPerTargetPerWindow: z.number().int().positive().default(1),
          windowMs: z.number().int().positive().default(86_400_000),
          maxAuthorizedTargets: z.number().int().positive().default(20),
          allowByCreatorDirective: z.boolean().default(true),
          allowByConfig: z
            .object({
              sessionIds: z.array(sessionIdSchema).default([]),
              sourceTypes: z.array(sessionSourceTypeSchema).default([]),
            })
            .prefault({}),
        })
        .prefault({}),
      fleetBrake: z
        .object({
          enabled: z.boolean().default(true),
          emptyStreakThreshold: z.number().int().positive().default(5),
          baseCooldownMs: z.number().int().positive().default(1_800_000),
          cooldownMultiplier: z.number().min(1).default(2),
          maxCooldownMs: z.number().int().positive().default(21_600_000),
          errorStreakThreshold: z.number().int().positive().default(3),
          errorBasePauseMs: z.number().int().positive().default(300_000),
          errorMaxPauseMs: z.number().int().positive().default(1_800_000),
          freshnessBypassCap: z.number().int().nonnegative().default(3),
        })
        .prefault({}),
      executiveFocus: z
        .object({
          // Default on alongside autonomy so a stale selected goal or due
          // executive step actually causes a self-initiated turn instead of
          // sitting silently until the next user message.
          enabled: z.boolean().default(true),
          stalenessSec: z.number().int().positive().default(86_400),
          dueLeadSec: z.number().int().nonnegative().default(0),
          wakeCooldownSec: z.number().int().nonnegative().default(3_600),
          emptyWakeBackoffMultiplier: z.number().min(1).default(2),
          wakeCooldownMaxSec: z.number().int().positive().default(86_400),
          // After this many consecutive empty wakes a stale goal goes dormant
          // (exits exec-focus selection) until it makes headway, instead of
          // merely slowing to the cooldown cap. Keeps a pool of never-
          // progressing goals from summing into a steady drip of empty wakes.
          emptyWakeDormancyCount: z.number().int().positive().default(3),
        })
        .prefault({}),
      triggers: z
        .object({
          commitmentExpiring: z
            .object({
              // Default off: commitments rarely carry expires_at, so this
              // trigger is structurally inert. See the autonomy comment above.
              enabled: z.boolean().default(false),
              lookaheadMs: z.number().int().positive().default(86_400_000),
            })
            .prefault({}),
          openQuestionDormant: z
            .object({
              // Default off: the 7-day dormancy window is inert against
              // memory that is currently days old. See the comment above.
              enabled: z.boolean().default(false),
              dormantMs: z.number().int().positive().default(604_800_000),
            })
            .prefault({}),
          scheduledReflection: reflectionIntervalConfigSchema.prefault({}),
          scheduledWake: z
            .object({
              // On by default but inert unless Borg actually schedules a wake
              // via tool.scheduledWakes.create -- the entity's deliberate,
              // one-time self-invocation lever.
              enabled: z.boolean().default(true),
            })
            .prefault({}),
          goalFollowupDue: z
            .object({
              // Conservative library default; long-lived deployments may
              // enable this once goal records have matured.
              enabled: z.boolean().default(false),
              lookaheadMs: z.number().int().positive().default(604_800_000),
              staleMs: z.number().int().positive().default(1_209_600_000),
              maxInactivityMs: z.number().int().positive().default(DEFAULT_GOAL_MAX_INACTIVITY_MS),
              respectStaleBackoff: z.boolean().default(true),
            })
            .prefault({}),
        })
        .prefault({}),
      conditions: z
        .object({
          commitmentRevoked: z
            .object({
              enabled: z.boolean().default(true),
            })
            .prefault({}),
          moodValenceDrop: z
            .object({
              enabled: z.boolean().default(false),
              threshold: z.number().min(-1).max(1).default(-0.5),
              windowN: z.number().int().positive().default(5),
              activationPeriodMs: z.number().int().positive().default(86_400_000),
            })
            .prefault({}),
          openQuestionUrgencyBump: z
            .object({
              enabled: z.boolean().default(true),
              threshold: z.number().min(0).max(1).default(0.9),
            })
            .prefault({}),
        })
        .prefault({}),
    })
    .prefault({}),
});

const configOutputSchema = configBaseSchema.transform(
  (config): z.output<typeof configBaseSchema> => ({
    defaultUser: undefined,
    ...config,
    anthropic: {
      apiKey: undefined,
      ...config.anthropic,
    },
  }),
);

export const configSchema = configOutputSchema.superRefine((value, context) => {
  for (const [section, minimumKey, maximumKey, minimum, maximum] of [
    [
      "tools",
      "searchTimeoutMs",
      "searchMaxTimeoutMs",
      value.tools.searchTimeoutMs,
      value.tools.searchMaxTimeoutMs,
    ],
    [
      "autonomy",
      "prepToolTimeoutMs",
      "prepToolMaxTimeoutMs",
      value.autonomy.prepToolTimeoutMs,
      value.autonomy.prepToolMaxTimeoutMs,
    ],
    [
      "retrieval",
      "recallExpansionMaxTokens",
      "recallExpansionRepairMaxTokens",
      value.retrieval.recallExpansionMaxTokens,
      value.retrieval.recallExpansionRepairMaxTokens,
    ],
  ] as const) {
    if (maximum < minimum)
      context.addIssue({
        code: z.ZodIssueCode.custom,
        message: `${maximumKey} must be at least ${minimumKey}`,
        path: [section, maximumKey],
      });
  }
  if (value.anthropic.auth === "api-key" && value.anthropic.apiKey === undefined) {
    context.addIssue({
      code: z.ZodIssueCode.custom,
      message: "Anthropic API key must be configured when anthropic.auth is api-key",
      path: ["anthropic", "apiKey"],
    });
  }

  for (const cadence of ["light", "heavy"] as const) {
    const processes = value.maintenance[`${cadence}Processes`];
    if (new Set(processes).size !== processes.length) {
      context.addIssue({
        code: z.ZodIssueCode.custom,
        message: `Maintenance ${cadence} process list must not contain duplicates`,
        path: ["maintenance", `${cadence}Processes`],
      });
    }
  }

  if (value.offline.ruminator.revisitPeriodMinDays > value.offline.ruminator.revisitPeriodMaxDays) {
    context.addIssue({
      code: z.ZodIssueCode.custom,
      message: "Ruminator minimum revisit period must not exceed its maximum revisit period",
      path: ["offline", "ruminator", "revisitPeriodMinDays"],
    });
  }
});

export type Config = z.infer<typeof configSchema>;
type ConfigInput = z.input<typeof configSchema>;
type DeepPartial<T> = T extends readonly unknown[]
  ? T
  : T extends object
    ? { [K in keyof T]?: DeepPartial<T[K]> }
    : T;
type ConfigOverrides = DeepPartial<ConfigInput>;

export const DEFAULT_CONFIG: Config = configSchema.parse({});

export type LoadConfigOptions = {
  dataDir?: string;
  env?: NodeJS.ProcessEnv;
};

function readOptionalEnvString(env: NodeJS.ProcessEnv, name: string): string | undefined {
  const value = env[name]?.trim();
  return value ? value : undefined;
}

function readOptionalEnvNumber(env: NodeJS.ProcessEnv, name: string): number | undefined {
  const raw = readOptionalEnvString(env, name);

  if (raw === undefined) {
    return undefined;
  }

  const value = Number(raw);

  if (!Number.isFinite(value)) {
    throw new ConfigError(`Environment variable ${name} must be a finite number`);
  }

  return value;
}

function readOptionalMaintenanceProcessList(
  env: NodeJS.ProcessEnv,
  name: string,
): OfflineProcessName[] | undefined {
  const raw = env[name];
  if (raw === undefined) {
    return undefined;
  }

  const items = raw.split(",").map((item) => item.trim());
  if (items.length === 0 || items.some((item) => item.length === 0)) {
    throw new ConfigError(`Environment variable ${name} must be a comma-separated process list`);
  }

  const parsed = z.array(maintenanceProcessSchema).safeParse(items);
  if (!parsed.success) {
    throw new ConfigError(
      `Environment variable ${name} contains an unknown process; expected: ${OFFLINE_PROCESS_NAMES.join(", ")}`,
      { cause: parsed.error },
    );
  }

  if (new Set(parsed.data).size !== parsed.data.length) {
    throw new ConfigError(`Environment variable ${name} must not contain duplicate processes`);
  }

  return parsed.data;
}

function readOptionalEnvFloat(env: NodeJS.ProcessEnv, name: string): number | undefined {
  const raw = readOptionalEnvString(env, name);

  if (raw === undefined) {
    return undefined;
  }

  const value = Number(raw);

  if (!Number.isFinite(value)) {
    throw new ConfigError(`Environment variable ${name} must be a finite number`);
  }

  return value;
}

function readOptionalEnvUnitInterval(env: NodeJS.ProcessEnv, name: string): number | undefined {
  const raw = readOptionalEnvString(env, name);

  if (raw === undefined) {
    return undefined;
  }

  const value = Number(raw);

  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new ConfigError(`Environment variable ${name} must be between 0 and 1`);
  }

  return value;
}

function readOptionalEnvBoolean(env: NodeJS.ProcessEnv, name: string): boolean | undefined {
  const raw = readOptionalEnvString(env, name);

  if (raw === undefined) {
    return undefined;
  }

  if (raw === "true" || raw === "1") {
    return true;
  }

  if (raw === "false" || raw === "0") {
    return false;
  }

  throw new ConfigError(`Environment variable ${name} must be true/false or 1/0`);
}

function readOptionalEnvBooleanAlias(
  env: NodeJS.ProcessEnv,
  primary: string,
  deprecated: string,
): boolean | undefined {
  return readOptionalEnvBoolean(env, primary) ?? readOptionalEnvBoolean(env, deprecated);
}

function readOptionalEnvAnthropicAuthMode(
  env: NodeJS.ProcessEnv,
  name: string,
): z.infer<typeof anthropicAuthModeSchema> | undefined {
  const raw = readOptionalEnvString(env, name);

  if (raw === undefined) {
    return undefined;
  }

  const parsed = anthropicAuthModeSchema.safeParse(raw);

  if (!parsed.success) {
    throw new ConfigError(
      `Environment variable ${name} must be one of: ${anthropicAuthModeSchema.options.join(", ")}`,
    );
  }

  return parsed.data;
}

function mergeConfigOverrides(base: ConfigOverrides, override: ConfigOverrides): ConfigOverrides {
  const merged: Record<string, unknown> = { ...(base as Record<string, unknown>) };

  for (const [key, value] of Object.entries(override as Record<string, unknown>)) {
    if (value === undefined) {
      continue;
    }

    const existing = merged[key];
    merged[key] =
      isPlainRecord(existing) && isPlainRecord(value)
        ? mergeConfigOverrides(existing as ConfigOverrides, value as ConfigOverrides)
        : value;
  }

  return merged as ConfigOverrides;
}

function setConfigOverride(
  overrides: ConfigOverrides,
  path: readonly [string, ...string[]],
  value: unknown,
): void {
  if (value === undefined) {
    return;
  }

  let cursor = overrides as Record<string, unknown>;

  for (let index = 0; index < path.length - 1; index += 1) {
    const key = path[index] as string;
    const existing = cursor[key];

    if (isPlainRecord(existing)) {
      cursor = existing;
      continue;
    }

    const next: Record<string, unknown> = {};
    cursor[key] = next;
    cursor = next;
  }

  cursor[path[path.length - 1] as string] = value;
}

function loadEnvOverrides(env: NodeJS.ProcessEnv): ConfigOverrides {
  const overrides: ConfigOverrides = {};
  const similarityOverrides = readOptionalEnvString(env, "BORG_SIMILARITY_OVERRIDES");
  if (similarityOverrides !== undefined) {
    try {
      setConfigOverride(
        overrides,
        ["similarity", "overrides"],
        similarityValuesSchema.partial().parse(JSON.parse(similarityOverrides) as unknown),
      );
    } catch (cause) {
      throw new ConfigError(
        "BORG_SIMILARITY_OVERRIDES must be a JSON object of valid similarity overrides",
        { cause },
      );
    }
  }

  setConfigOverride(overrides, ["dataDir"], readOptionalEnvString(env, "BORG_DATA_DIR"));
  setConfigOverride(overrides, ["defaultUser"], readOptionalEnvString(env, "BORG_DEFAULT_USER"));
  setConfigOverride(
    overrides,
    ["host_capabilities"],
    readOptionalEnvString(env, "BORG_HOST_CAPABILITIES"),
  );
  setConfigOverride(
    overrides,
    ["perception", "llmEnabled"],
    readOptionalEnvBooleanAlias(
      env,
      "BORG_PERCEPTION_LLM_ENABLED",
      "BORG_PERCEPTION_USE_LLM_FALLBACK",
    ),
  );
  setConfigOverride(
    overrides,
    ["affective", "llmEnabled"],
    readOptionalEnvBooleanAlias(
      env,
      "BORG_AFFECTIVE_LLM_ENABLED",
      "BORG_AFFECTIVE_USE_LLM_FALLBACK",
    ),
  );
  setConfigOverride(
    overrides,
    ["affective", "incomingMoodWeight"],
    readOptionalEnvUnitInterval(env, "BORG_AFFECTIVE_INCOMING_MOOD_WEIGHT"),
  );
  setConfigOverride(
    overrides,
    ["affective", "moodHistoryRetentionDays"],
    readOptionalEnvFloat(env, "BORG_AFFECTIVE_MOOD_HISTORY_RETENTION_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["affective", "moodHalfLifeHours"],
    readOptionalEnvFloat(env, "BORG_AFFECTIVE_MOOD_HALF_LIFE_HOURS"),
  );
  setConfigOverride(
    overrides,
    ["episodic", "salienceGateEnabled"],
    readOptionalEnvBoolean(env, "BORG_EPISODIC_SALIENCE_GATE_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["embedding", "baseUrl"],
    readOptionalEnvString(env, "BORG_EMBEDDING_BASE_URL"),
  );
  setConfigOverride(
    overrides,
    ["embedding", "apiKey"],
    readOptionalEnvString(env, "BORG_EMBEDDING_API_KEY"),
  );
  setConfigOverride(
    overrides,
    ["embedding", "model"],
    readOptionalEnvString(env, "BORG_EMBEDDING_MODEL"),
  );
  setConfigOverride(
    overrides,
    ["embedding", "dims"],
    readOptionalEnvNumber(env, "BORG_EMBEDDING_DIMS"),
  );
  setConfigOverride(overrides, ["embedding", "provider"], readEmbeddingProviderEnv(env));
  setConfigOverride(overrides, ["embedding", "maxInputBytes"], readEmbeddingMaxInputBytesEnv(env));
  for (const [key, envKey] of [
    ["requestTimeoutMs", "BORG_EMBEDDING_REQUEST_TIMEOUT_MS"],
    ["attemptTimeoutMs", "BORG_EMBEDDING_ATTEMPT_TIMEOUT_MS"],
    ["rateLimitMaxRetries", "BORG_EMBEDDING_RATE_LIMIT_MAX_RETRIES"],
    ["rateLimitBaseDelayMs", "BORG_EMBEDDING_RATE_LIMIT_BASE_DELAY_MS"],
  ] as const) {
    setConfigOverride(overrides, ["embedding", key], readOptionalEnvNumber(env, envKey));
  }
  setConfigOverride(
    overrides,
    ["anthropic", "auth"],
    readOptionalEnvAnthropicAuthMode(env, "BORG_ANTHROPIC_AUTH"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "apiKey"],
    readOptionalEnvString(env, "ANTHROPIC_API_KEY"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "cognition"],
    readOptionalEnvString(env, "BORG_MODEL_COGNITION"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "background"],
    readOptionalEnvString(env, "BORG_MODEL_BACKGROUND"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "extraction"],
    readOptionalEnvString(env, "BORG_MODEL_EXTRACTION"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "recallExpansion"],
    readOptionalEnvString(env, "BORG_MODEL_RECALL_EXPANSION"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "preTurnExtraction"],
    readOptionalEnvString(env, "BORG_MODEL_PRE_TURN_EXTRACTION"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "correctivePreference"],
    readOptionalEnvString(env, "BORG_MODEL_CORRECTIVE_PREFERENCE"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "sharedStateCompiler"],
    readOptionalEnvString(env, "BORG_MODEL_SHARED_STATE_COMPILER"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "models", "creatorDirective"],
    readOptionalEnvString(env, "BORG_MODEL_CREATOR_DIRECTIVE"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "oauthSseInactivityTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_OAUTH_SSE_INACTIVITY_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "oauthSseFirstMessageEventTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_OAUTH_SSE_FIRST_MESSAGE_EVENT_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "oauthSseMessageEventGapTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_OAUTH_SSE_MESSAGE_EVENT_GAP_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "oauthFetchHeadersTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_OAUTH_FETCH_HEADERS_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "oauthUnaryBodyTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_OAUTH_UNARY_BODY_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "unaryCallTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_UNARY_CALL_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "streamingCallTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_STREAMING_CALL_TIMEOUT_MS"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "transportStallMaxRetries"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_TRANSPORT_STALL_MAX_RETRIES"),
  );
  setConfigOverride(
    overrides,
    ["anthropic", "transportGatewayRetryDelayMs"],
    readOptionalEnvNumber(env, "BORG_ANTHROPIC_TRANSPORT_GATEWAY_RETRY_DELAY_MS"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxBytesPerImage"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_BYTES_PER_IMAGE"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxWidth"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_WIDTH"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxHeight"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_HEIGHT"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxImagesPerTurn"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_IMAGES_PER_TURN"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxImagesPerLedger"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_IMAGES_PER_LEDGER"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxLedgerImageBytes"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_LEDGER_IMAGE_BYTES"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "maxRetrievedImageRefs"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_MAX_RETRIEVED_IMAGE_REFS"),
  );
  setConfigOverride(
    overrides,
    ["attachments", "imageRenderMaxDimension"],
    readOptionalEnvNumber(env, "BORG_ATTACHMENTS_IMAGE_RENDER_MAX_DIMENSION"),
  );
  setConfigOverride(
    overrides,
    ["retrieval", "semantic", "underReviewMultiplier"],
    readOptionalEnvUnitInterval(env, "BORG_RETRIEVAL_SEMANTIC_UNDER_REVIEW_MULTIPLIER"),
  );
  setConfigOverride(
    overrides,
    ["retrieval", "lexicalFusion", "enabled"],
    readOptionalEnvBoolean(env, "BORG_RETRIEVAL_LEXICAL_FUSION_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["retrieval", "rawQueryMaxBytes"],
    readOptionalEnvNumber(env, "BORG_RETRIEVAL_RAW_QUERY_MAX_BYTES"),
  );
  setConfigOverride(
    overrides,
    ["retrieval", "recallExpansionTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_RETRIEVAL_RECALL_EXPANSION_TIMEOUT_MS"),
  );
  for (const [key, envKey] of [
    ["recallExpansionAttemptTimeoutMs", "BORG_RETRIEVAL_RECALL_EXPANSION_ATTEMPT_TIMEOUT_MS"],
    ["recallExpansionMaxTokens", "BORG_RETRIEVAL_RECALL_EXPANSION_MAX_TOKENS"],
    ["recallExpansionRepairMaxTokens", "BORG_RETRIEVAL_RECALL_EXPANSION_REPAIR_MAX_TOKENS"],
  ] as const) {
    setConfigOverride(overrides, ["retrieval", key], readOptionalEnvNumber(env, envKey));
  }
  setConfigOverride(
    overrides,
    ["retrieval", "recallExpansionSemanticVariantCount"],
    readOptionalEnvNumber(env, "BORG_RETRIEVAL_RECALL_EXPANSION_SEMANTIC_VARIANT_COUNT"),
  );
  setConfigOverride(
    overrides,
    ["retrieval", "recallPlannerTimeZone"],
    readOptionalEnvString(env, "BORG_RETRIEVAL_RECALL_PLANNER_TIME_ZONE"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "contradictionRouting", "enabled"],
    readOptionalEnvBoolean(env, "BORG_DELIBERATION_CONTRADICTION_ROUTING_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "contradictionRouting", "cooldownTurns"],
    readOptionalEnvNumber(env, "BORG_DELIBERATION_CONTRADICTION_ROUTING_COOLDOWN_TURNS"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "planRequestedVerificationMembershipTokenBudget"],
    readOptionalEnvNumber(
      env,
      "BORG_DELIBERATION_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET",
    ),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "finalizerTransport"],
    readOptionalEnvString(env, "BORG_DELIBERATION_FINALIZER_TRANSPORT"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "finalizerSurfaceVariant"],
    readOptionalEnvString(env, "BORG_DELIBERATION_FINALIZER_SURFACE_VARIANT"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "finalizerContextCaptureSampleRate"],
    readOptionalEnvUnitInterval(env, "BORG_DELIBERATION_FINALIZER_CONTEXT_CAPTURE_SAMPLE_RATE"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "finalizerContextCaptureMaxFileBytes"],
    readOptionalEnvNumber(env, "BORG_DELIBERATION_FINALIZER_CONTEXT_CAPTURE_MAX_FILE_BYTES"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "plannerSurfaceVariant"],
    readOptionalEnvString(env, "BORG_DELIBERATION_PLANNER_SURFACE_VARIANT"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "plannerContextCaptureSampleRate"],
    readOptionalEnvUnitInterval(env, "BORG_DELIBERATION_PLANNER_CONTEXT_CAPTURE_SAMPLE_RATE"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "plannerContextCaptureMaxFileBytes"],
    readOptionalEnvNumber(env, "BORG_DELIBERATION_PLANNER_CONTEXT_CAPTURE_MAX_FILE_BYTES"),
  );
  setConfigOverride(
    overrides,
    ["deliberation", "contextCaptureRotationKeep"],
    readOptionalEnvNumber(env, "BORG_DELIBERATION_CONTEXT_CAPTURE_ROTATION_KEEP"),
  );
  setConfigOverride(
    overrides,
    ["cognition", "actionLifecycle", "archiveStaleAfterInactiveTurns"],
    readOptionalEnvNumber(
      env,
      "BORG_COGNITION_ACTION_LIFECYCLE_ARCHIVE_STALE_AFTER_INACTIVE_TURNS",
    ),
  );
  setConfigOverride(
    overrides,
    ["generation", "discourseStateHardCapTurns"],
    readOptionalEnvNumber(env, "BORG_GENERATION_DISCOURSE_HARD_CAP_TURNS"),
  );
  setConfigOverride(
    overrides,
    ["generation", "activeParticipantLimit"],
    readOptionalEnvNumber(env, "BORG_GENERATION_ACTIVE_PARTICIPANT_LIMIT"),
  );
  setConfigOverride(
    overrides,
    ["generation", "cognition", "thinking", "enabled"],
    readOptionalEnvBoolean(env, "BORG_GENERATION_COGNITION_THINKING_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["generation", "cognition", "thinking", "mode"],
    readOptionalEnvString(env, "BORG_GENERATION_COGNITION_THINKING_MODE"),
  );
  setConfigOverride(
    overrides,
    ["generation", "cognition", "thinking", "effort"],
    readOptionalEnvString(env, "BORG_GENERATION_COGNITION_THINKING_EFFORT"),
  );
  setConfigOverride(
    overrides,
    ["generation", "cognition", "thinking", "budget_tokens"],
    readOptionalEnvNumber(env, "BORG_GENERATION_COGNITION_THINKING_BUDGET_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "enabled"],
    readOptionalEnvBoolean(env, "BORG_GENERATION_EVIDENCE_LEDGER_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "currentSessionTranscriptTokenBudget"],
    readOptionalEnvNumber(
      env,
      "BORG_GENERATION_EVIDENCE_LEDGER_CURRENT_SESSION_TRANSCRIPT_TOKEN_BUDGET",
    ),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "actionThreadRenderLimit"],
    readOptionalEnvNumber(env, "BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_RENDER_LIMIT"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "actionThreadSourceRecordLimit"],
    readOptionalEnvNumber(env, "BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_SOURCE_RECORD_LIMIT"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "actionThreadSalienceClassReservedSlots"],
    readOptionalEnvNumber(
      env,
      "BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_SALIENCE_CLASS_RESERVED_SLOTS",
    ),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "actionThreadAudienceReservedSlots"],
    readOptionalEnvNumber(
      env,
      "BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_AUDIENCE_RESERVED_SLOTS",
    ),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "finalizerTargetTokens"],
    readOptionalEnvNumber(env, "BORG_GENERATION_EVIDENCE_LEDGER_FINALIZER_TARGET_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "finalizerHardCapTokens"],
    readOptionalEnvNumber(env, "BORG_GENERATION_EVIDENCE_LEDGER_FINALIZER_HARD_CAP_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "finalizerMaxEntryTextTokens"],
    readOptionalEnvNumber(env, "BORG_GENERATION_EVIDENCE_LEDGER_FINALIZER_MAX_ENTRY_TEXT_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "recentLivedExperience", "recencyWindowMs"],
    readOptionalEnvNumber(
      env,
      "BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_RECENCY_WINDOW_MS",
    ),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "recentLivedExperience", "cap"],
    readOptionalEnvNumber(env, "BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_CAP"),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "recentLivedExperience", "densityCap"],
    readOptionalEnvNumber(
      env,
      "BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_DENSITY_CAP",
    ),
  );
  setConfigOverride(
    overrides,
    ["generation", "evidenceLedger", "recentLivedExperience", "gapThresholdMs"],
    readOptionalEnvNumber(
      env,
      "BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_GAP_THRESHOLD_MS",
    ),
  );
  setConfigOverride(
    overrides,
    ["streamIngestion", "preTurnCatchup", "maxEntries"],
    readOptionalEnvNumber(env, "BORG_STREAM_INGESTION_PRE_TURN_CATCHUP_MAX_ENTRIES"),
  );
  setConfigOverride(
    overrides,
    ["streamIngestion", "settle", "settleMs"],
    readOptionalEnvNumber(env, "BORG_STREAM_INGESTION_SETTLE_MS"),
  );
  setConfigOverride(
    overrides,
    ["streamIngestion", "settle", "maxSettleMs"],
    readOptionalEnvNumber(env, "BORG_STREAM_INGESTION_MAX_SETTLE_MS"),
  );
  setConfigOverride(
    overrides,
    ["executive", "goalFocusThreshold"],
    readOptionalEnvUnitInterval(env, "BORG_EXECUTIVE_GOAL_FOCUS_THRESHOLD"),
  );
  setConfigOverride(
    overrides,
    ["offline", "consolidator", "minClusterSize"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_CONSOLIDATOR_MIN_CLUSTER_SIZE"),
  );
  setConfigOverride(
    overrides,
    ["offline", "consolidator", "maxClustersPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_CONSOLIDATOR_MAX_CLUSTERS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "consolidator", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_CONSOLIDATOR_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reflector", "minSupport"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REFLECTOR_MIN_SUPPORT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reflector", "ceilingConfidence"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_REFLECTOR_CEILING_CONFIDENCE"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reflector", "maxInsightsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REFLECTOR_MAX_INSIGHTS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reflector", "maxEpisodesPerCluster"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REFLECTOR_MAX_EPISODES_PER_CLUSTER"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reflector", "maxClusterInputTokens"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REFLECTOR_MAX_CLUSTER_INPUT_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reflector", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REFLECTOR_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "associator", "episodesPerSample"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_ASSOCIATOR_EPISODES_PER_SAMPLE"),
  );
  setConfigOverride(
    overrides,
    ["offline", "associator", "maxSamplesPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_ASSOCIATOR_MAX_SAMPLES_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "associator", "maxFindingsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_ASSOCIATOR_MAX_FINDINGS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "associator", "ceilingConfidence"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_ASSOCIATOR_CEILING_CONFIDENCE"),
  );
  setConfigOverride(
    overrides,
    ["offline", "associator", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_ASSOCIATOR_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "semanticExtractor", "maxEpisodesPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SEMANTIC_EXTRACTOR_MAX_EPISODES_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "semanticExtractor", "maxInputTokensPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SEMANTIC_EXTRACTOR_MAX_INPUT_TOKENS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "semanticExtractor", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SEMANTIC_EXTRACTOR_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "minSupport"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_MIN_SUPPORT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "maxSkillsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_MAX_SKILLS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "minContextAttemptsForSplit"],
    readOptionalEnvNumber(
      env,
      "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_MIN_CONTEXT_ATTEMPTS_FOR_SPLIT",
    ),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "minDivergenceForSplit"],
    readOptionalEnvUnitInterval(
      env,
      "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_MIN_DIVERGENCE_FOR_SPLIT",
    ),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "splitCooldownDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_SPLIT_COOLDOWN_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "splitClaimStaleSec"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_SPLIT_CLAIM_STALE_SEC"),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "maxSplitParseFailures"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_MAX_SPLIT_PARSE_FAILURES"),
  );
  setConfigOverride(
    overrides,
    ["offline", "proceduralSynthesizer", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_PROCEDURAL_SYNTHESIZER_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "t1Heat"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_T1_HEAT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "t2Heat"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_T2_HEAT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "t3DemoteHeat"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_T3_DEMOTE_HEAT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "archiveAgeDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_ARCHIVE_AGE_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "archiveMinHeat"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_ARCHIVE_MIN_HEAT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "episodeDecayIntervalMs"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_EPISODE_DECAY_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "traitDecayIntervalMs"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_TRAIT_DECAY_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "episodeSalienceHalfLifeDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_EPISODE_SALIENCE_HALF_LIFE_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "episodeHeatHalfLifeDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_EPISODE_HEAT_HALF_LIFE_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "traitHalfLifeDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_TRAIT_HALF_LIFE_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "curator", "retrievalLogRetentionDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_CURATOR_RETRIEVAL_LOG_RETENTION_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "overseer", "lookbackHours"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_OVERSEER_LOOKBACK_HOURS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "overseer", "maxChecksPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_OVERSEER_MAX_CHECKS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "overseer", "maxFlagsPerTarget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_OVERSEER_MAX_FLAGS_PER_TARGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "overseer", "maxOutputTokens"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_OVERSEER_MAX_OUTPUT_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "overseer", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_OVERSEER_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reviewResolver", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REVIEW_RESOLVER_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reviewResolver", "maxItemsPerPass"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REVIEW_RESOLVER_MAX_ITEMS_PER_PASS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reviewResolver", "autonomous"],
    readOptionalEnvBoolean(env, "BORG_OFFLINE_REVIEW_RESOLVER_AUTONOMOUS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "reviewResolver", "maxNeedsManualAttempts"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_REVIEW_RESOLVER_MAX_NEEDS_MANUAL_ATTEMPTS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "maxQuestionsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_RUMINATOR_MAX_QUESTIONS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "maxConsecutiveRefusals"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_RUMINATOR_MAX_CONSECUTIVE_REFUSALS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "refusalBackoffDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_RUMINATOR_REFUSAL_BACKOFF_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "resolveConfidenceThreshold"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_RUMINATOR_RESOLVE_CONFIDENCE_THRESHOLD"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "duplicateJudgmentMaxPairs"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_RUMINATOR_DUPLICATE_JUDGMENT_MAX_PAIRS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "duplicateJudgmentMinRemainingBudgetFraction"],
    readOptionalEnvUnitInterval(
      env,
      "BORG_OFFLINE_RUMINATOR_DUPLICATE_JUDGMENT_MIN_REMAINING_BUDGET_FRACTION",
    ),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "revisitPeriodMinDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_RUMINATOR_REVISIT_PERIOD_MIN_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "revisitPeriodMaxDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_RUMINATOR_REVISIT_PERIOD_MAX_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "stalenessDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_RUMINATOR_STALENESS_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "ruminator", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_RUMINATOR_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SELF_NARRATOR_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "maxPromptTokens"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SELF_NARRATOR_MAX_PROMPT_TOKENS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "maxObservationsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SELF_NARRATOR_MAX_OBSERVATIONS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "minSupportEpisodes"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SELF_NARRATOR_MIN_SUPPORT_EPISODES"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "maxEpisodesPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SELF_NARRATOR_MAX_EPISODES_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "maxInputTokensPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_SELF_NARRATOR_MAX_INPUT_TOKENS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "selfNarrator", "cadenceHintDays"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_SELF_NARRATOR_CADENCE_HINT_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "livedExperienceDaySummarizer", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "livedExperienceDaySummarizer", "windowDays"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_WINDOW_DAYS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "livedExperienceDaySummarizer", "maxDaysPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_MAX_DAYS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "livedExperienceDaySummarizer", "maxSelfDecisionEventsPerDay"],
    readOptionalEnvNumber(
      env,
      "BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_MAX_SELF_DECISION_EVENTS_PER_DAY",
    ),
  );
  setConfigOverride(
    overrides,
    ["offline", "livedExperienceDaySummarizer", "maxActivityEventsPerDay"],
    readOptionalEnvNumber(
      env,
      "BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_MAX_ACTIVITY_EVENTS_PER_DAY",
    ),
  );
  setConfigOverride(
    overrides,
    ["offline", "livedExperienceDaySummarizer", "maxEpisodesPerDay"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_MAX_EPISODES_PER_DAY"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "confidenceDropMultiplier"],
    readOptionalEnvUnitInterval(env, "BORG_OFFLINE_BELIEF_REVISER_CONFIDENCE_DROP_MULTIPLIER"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "confidenceFloor"],
    readOptionalEnvUnitInterval(env, "BORG_OFFLINE_BELIEF_REVISER_CONFIDENCE_FLOOR"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "regradeBatchSize"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_BELIEF_REVISER_REGRADE_BATCH_SIZE"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "maxEventsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_BELIEF_REVISER_MAX_EVENTS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "maxReviewsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_BELIEF_REVISER_MAX_REVIEWS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "claimStaleSec"],
    readOptionalEnvFloat(env, "BORG_OFFLINE_BELIEF_REVISER_CLAIM_STALE_SEC"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "maxParseFailures"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_BELIEF_REVISER_MAX_PARSE_FAILURES"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "maxLlmCalls"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_BELIEF_REVISER_MAX_LLM_CALLS"),
  );
  setConfigOverride(
    overrides,
    ["offline", "beliefReviser", "consecutiveParseFailureLimit"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_BELIEF_REVISER_CONSECUTIVE_PARSE_FAILURE_LIMIT"),
  );
  setConfigOverride(
    overrides,
    ["offline", "creatorDirectiveReconciler", "maxFamiliesPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_CREATOR_DIRECTIVE_RECONCILER_MAX_FAMILIES_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "creatorDirectiveReconciler", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_CREATOR_DIRECTIVE_RECONCILER_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["offline", "commitmentReconciler", "maxGroupsPerRun"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_COMMITMENT_RECONCILER_MAX_GROUPS_PER_RUN"),
  );
  setConfigOverride(
    overrides,
    ["offline", "commitmentReconciler", "budget"],
    readOptionalEnvNumber(env, "BORG_OFFLINE_COMMITMENT_RECONCILER_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "enabled"],
    readOptionalEnvBoolean(env, "BORG_MAINTENANCE_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "lightIntervalMs"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_LIGHT_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "heavyIntervalMs"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_HEAVY_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "startupGraceMs"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_STARTUP_GRACE_MS"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "busyRetryBaseMs"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_BUSY_RETRY_BASE_MS"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "busyRetryMaxMs"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_BUSY_RETRY_MAX_MS"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "optimizeStorage"],
    readOptionalEnvBoolean(env, "BORG_MAINTENANCE_OPTIMIZE_STORAGE"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "lightProcesses"],
    readOptionalMaintenanceProcessList(env, "BORG_MAINTENANCE_LIGHT_PROCESSES"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "heavyProcesses"],
    readOptionalMaintenanceProcessList(env, "BORG_MAINTENANCE_HEAVY_PROCESSES"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "lightBudget"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_LIGHT_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["maintenance", "heavyBudget"],
    readOptionalEnvNumber(env, "BORG_MAINTENANCE_HEAVY_BUDGET"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "intervalMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "prepToolTimeoutMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_PREP_TOOL_TIMEOUT_MS"),
  );
  for (const [key, envKey] of [
    ["prepToolMaxTimeoutMs", "BORG_AUTONOMY_PREP_TOOL_MAX_TIMEOUT_MS"],
    ["preparationMaxElapsedMs", "BORG_AUTONOMY_PREPARATION_MAX_ELAPSED_MS"],
  ] as const) {
    setConfigOverride(overrides, ["autonomy", key], readOptionalEnvNumber(env, envKey));
  }
  for (const [key, envKey] of [
    ["defaultTimeoutMs", "BORG_TOOLS_DEFAULT_TIMEOUT_MS"],
    ["searchTimeoutMs", "BORG_TOOLS_SEARCH_TIMEOUT_MS"],
    ["searchMaxTimeoutMs", "BORG_TOOLS_SEARCH_MAX_TIMEOUT_MS"],
  ] as const) {
    setConfigOverride(overrides, ["tools", key], readOptionalEnvNumber(env, envKey));
  }
  setConfigOverride(
    overrides,
    ["autonomy", "maxWakesPerWindow"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_MAX_WAKES_PER_WINDOW"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "goalWakeBatchMax"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_GOAL_WAKE_BATCH_MAX"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "budgetWindowMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_BUDGET_WINDOW_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "reservedContemplativeWakesPerWindow"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_RESERVED_CONTEMPLATIVE_WAKES_PER_WINDOW"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "proactiveOutbound", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_PROACTIVE_OUTBOUND_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "proactiveOutbound", "maxPostsPerWindow"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_PROACTIVE_OUTBOUND_MAX_POSTS_PER_WINDOW"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "proactiveOutbound", "maxPostsPerTargetPerWindow"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_PROACTIVE_OUTBOUND_MAX_POSTS_PER_TARGET_PER_WINDOW"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "proactiveOutbound", "windowMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_PROACTIVE_OUTBOUND_WINDOW_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "proactiveOutbound", "maxAuthorizedTargets"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_PROACTIVE_OUTBOUND_MAX_AUTHORIZED_TARGETS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "proactiveOutbound", "allowByCreatorDirective"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_PROACTIVE_OUTBOUND_ALLOW_BY_CREATOR_DIRECTIVE"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_FLEET_BRAKE_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "emptyStreakThreshold"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_EMPTY_STREAK_THRESHOLD"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "baseCooldownMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_BASE_COOLDOWN_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "cooldownMultiplier"],
    readOptionalEnvFloat(env, "BORG_AUTONOMY_FLEET_BRAKE_COOLDOWN_MULTIPLIER"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "maxCooldownMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_MAX_COOLDOWN_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "errorStreakThreshold"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_ERROR_STREAK_THRESHOLD"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "errorBasePauseMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_ERROR_BASE_PAUSE_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "errorMaxPauseMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_ERROR_MAX_PAUSE_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "fleetBrake", "freshnessBypassCap"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_FLEET_BRAKE_FRESHNESS_BYPASS_CAP"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "stalenessSec"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_STALENESS_SEC"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "dueLeadSec"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_DUE_LEAD_SEC"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "wakeCooldownSec"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_WAKE_COOLDOWN_SEC"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "emptyWakeBackoffMultiplier"],
    readOptionalEnvFloat(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_EMPTY_WAKE_BACKOFF_MULTIPLIER"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "wakeCooldownMaxSec"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_WAKE_COOLDOWN_MAX_SEC"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "executiveFocus", "emptyWakeDormancyCount"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_EXECUTIVE_FOCUS_EMPTY_WAKE_DORMANCY_COUNT"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "commitmentExpiring", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_TRIGGER_COMMITMENT_EXPIRING_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "commitmentExpiring", "lookaheadMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_COMMITMENT_EXPIRING_LOOKAHEAD_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "openQuestionDormant", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_TRIGGER_OPEN_QUESTION_DORMANT_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "openQuestionDormant", "dormantMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_OPEN_QUESTION_DORMANT_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "scheduledReflection", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_TRIGGER_SCHEDULED_REFLECTION_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "scheduledReflection", "intervalMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_SCHEDULED_REFLECTION_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "scheduledReflection", "minIntervalMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_SCHEDULED_REFLECTION_MIN_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "scheduledReflection", "maxIntervalMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_SCHEDULED_REFLECTION_MAX_INTERVAL_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "goalFollowupDue", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "goalFollowupDue", "lookaheadMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_LOOKAHEAD_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "goalFollowupDue", "staleMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_STALE_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "goalFollowupDue", "maxInactivityMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_MAX_INACTIVITY_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "triggers", "goalFollowupDue", "respectStaleBackoff"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_RESPECT_STALE_BACKOFF"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "commitmentRevoked", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_CONDITION_COMMITMENT_REVOKED_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "moodValenceDrop", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_CONDITION_MOOD_VALENCE_DROP_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "moodValenceDrop", "threshold"],
    readOptionalEnvFloat(env, "BORG_AUTONOMY_CONDITION_MOOD_VALENCE_DROP_THRESHOLD"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "moodValenceDrop", "windowN"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_CONDITION_MOOD_VALENCE_DROP_WINDOW_N"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "moodValenceDrop", "activationPeriodMs"],
    readOptionalEnvNumber(env, "BORG_AUTONOMY_CONDITION_MOOD_VALENCE_DROP_ACTIVATION_PERIOD_MS"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "openQuestionUrgencyBump", "enabled"],
    readOptionalEnvBoolean(env, "BORG_AUTONOMY_CONDITION_OPEN_QUESTION_URGENCY_BUMP_ENABLED"),
  );
  setConfigOverride(
    overrides,
    ["autonomy", "conditions", "openQuestionUrgencyBump", "threshold"],
    readOptionalEnvFloat(env, "BORG_AUTONOMY_CONDITION_OPEN_QUESTION_URGENCY_BUMP_THRESHOLD"),
  );

  return overrides;
}

function parseConfigFile(dataDir: string): ConfigOverrides {
  const configPath = join(dataDir, "config.json");

  try {
    const rawConfig = readJsonFile<unknown>(configPath);

    if (rawConfig === undefined) {
      return {};
    }

    const parsed = configBaseSchema.safeParse(rawConfig);

    if (!parsed.success) {
      throw new ConfigError(`Invalid config file at ${configPath}`, {
        cause: parsed.error,
        code: "CONFIG_FILE_INVALID",
      });
    }

    return rawConfig as ConfigOverrides;
  } catch (error) {
    if (isNodeError(error) && error.code === "ENOENT") {
      return {};
    }

    if (error instanceof ConfigError) {
      throw error;
    }

    throw new ConfigError(`Invalid config file at ${configPath}`, {
      cause: error,
      code: "CONFIG_FILE_INVALID",
    });
  }
}

export function loadConfig(options: LoadConfigOptions = {}): Config {
  const env = options.env ?? process.env;
  const envDataDir = readOptionalEnvString(env, "BORG_DATA_DIR");
  const lookupDataDir = expandPath(options.dataDir ?? envDataDir ?? DEFAULT_DATA_DIR);
  const fileOverrides = parseConfigFile(lookupDataDir);
  const envOverrides = loadEnvOverrides(env);
  let candidate = mergeConfigOverrides(
    { maintenance: { processOverrides: DEFAULT_CONFIG.maintenance.processOverrides } },
    mergeConfigOverrides(fileOverrides, envOverrides),
  );
  // Provider routing is opaque: the env object replaces the file object in full,
  // so migration and live requests do not inherit different routing options.
  setConfigOverride(candidate, ["embedding", "provider"], envOverrides.embedding?.provider);

  if (options.dataDir !== undefined) {
    candidate = mergeConfigOverrides(candidate, { dataDir: expandPath(options.dataDir) });
  }

  const parsed = configSchema.safeParse(candidate);

  if (!parsed.success) {
    throw new ConfigError("Invalid borg configuration", {
      cause: parsed.error,
    });
  }

  return parsed.data;
}

function redactSecret(value: string): string;
function redactSecret(value: string | undefined): string | undefined;
function redactSecret(value: string | undefined): string | undefined {
  return value === undefined ? undefined : "[REDACTED]";
}

export function redactConfig(config: Config): Config {
  return {
    ...config,
    perception: {
      ...config.perception,
    },
    frameAnomaly: {
      peerChannelSourceTypes: [...config.frameAnomaly.peerChannelSourceTypes],
    },
    internalIdentifierGuard: {
      substratePrivilegedSourceTypes: [
        ...config.internalIdentifierGuard.substratePrivilegedSourceTypes,
      ],
    },
    affective: {
      ...config.affective,
    },
    embedding: {
      ...config.embedding,
      apiKey: redactSecret(config.embedding.apiKey),
    },
    anthropic: {
      ...config.anthropic,
      apiKey: redactSecret(config.anthropic.apiKey),
    },
    retrieval: {
      semanticOverfetchMultiplier: config.retrieval.semanticOverfetchMultiplier,
      rawQueryMaxBytes: config.retrieval.rawQueryMaxBytes,
      recallExpansionTimeoutMs: config.retrieval.recallExpansionTimeoutMs,
      recallExpansionAttemptTimeoutMs: config.retrieval.recallExpansionAttemptTimeoutMs,
      recallExpansionMaxTokens: config.retrieval.recallExpansionMaxTokens,
      recallExpansionRepairMaxTokens: config.retrieval.recallExpansionRepairMaxTokens,
      recallPlannerTimeZone: config.retrieval.recallPlannerTimeZone,
      recallExpansionSemanticVariantCount: config.retrieval.recallExpansionSemanticVariantCount,
      attentionWeights: {
        ...config.retrieval.attentionWeights,
      },
      lexicalFusion: {
        ...config.retrieval.lexicalFusion,
      },
      semantic: {
        ...config.retrieval.semantic,
      },
    },
    episodic: {
      ...config.episodic,
    },
    streamIngestion: {
      settle: {
        ...config.streamIngestion.settle,
      },
      preTurnCatchup: {
        ...config.streamIngestion.preTurnCatchup,
      },
    },
    executive: {
      ...config.executive,
    },
    offline: {
      ...config.offline,
    },
    maintenance: {
      ...config.maintenance,
      lightProcesses: [...config.maintenance.lightProcesses],
      heavyProcesses: [...config.maintenance.heavyProcesses],
    },
    autonomy: {
      ...config.autonomy,
      fleetBrake: {
        ...config.autonomy.fleetBrake,
      },
      executiveFocus: {
        ...config.autonomy.executiveFocus,
      },
      triggers: {
        ...config.autonomy.triggers,
        commitmentExpiring: {
          ...config.autonomy.triggers.commitmentExpiring,
        },
        openQuestionDormant: {
          ...config.autonomy.triggers.openQuestionDormant,
        },
        scheduledReflection: {
          ...config.autonomy.triggers.scheduledReflection,
        },
        scheduledWake: {
          ...config.autonomy.triggers.scheduledWake,
        },
        goalFollowupDue: {
          ...config.autonomy.triggers.goalFollowupDue,
        },
      },
      proactiveOutbound: {
        ...config.autonomy.proactiveOutbound,
        allowByConfig: {
          sessionIds: [...config.autonomy.proactiveOutbound.allowByConfig.sessionIds],
          sourceTypes: [...config.autonomy.proactiveOutbound.allowByConfig.sourceTypes],
        },
      },
      conditions: {
        ...config.autonomy.conditions,
        commitmentRevoked: {
          ...config.autonomy.conditions.commitmentRevoked,
        },
        moodValenceDrop: {
          ...config.autonomy.conditions.moodValenceDrop,
        },
        openQuestionUrgencyBump: {
          ...config.autonomy.conditions.openQuestionUrgencyBump,
        },
      },
    },
  };
}
