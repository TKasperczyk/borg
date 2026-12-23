import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

import { afterEach, describe, expect, it } from "vitest";

import solDemoConfigKeys from "./fixtures/sol-demo-config-keys.json";

import { REFLECTION_HOUR_MS } from "../autonomy/reflection-interval.js";
import { DEFAULT_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET } from "../cognition/deliberation/constants.js";
import { OFFLINE_PROCESS_NAMES } from "../contracts/offline-process.js";
import { writeJsonFileAtomic } from "../util/atomic-write.js";
import { ConfigError } from "../util/errors.js";
import {
  DEFAULT_CONFIG,
  configSchema,
  loadConfig,
  redactConfig,
  similarityThresholds,
} from "./index.js";

const OPUS_56_MODEL = "claude-opus-5-6";
const SONNET_56_MODEL = "claude-sonnet-5-6";

describe("config", () => {
  it("validates the structural locked text write limit", () => {
    for (const maxLockedEntryTextChars of [0, -1, 1.5]) {
      expect(
        configSchema.safeParse({
          generation: { evidenceLedger: { decisionArtifact: { maxLockedEntryTextChars } } },
        }).success,
      ).toBe(false);
    }
    expect(
      configSchema.parse({
        generation: { evidenceLedger: { decisionArtifact: { maxLockedEntryTextChars: 120 } } },
      }).generation.evidenceLedger.decisionArtifact.maxLockedEntryTextChars,
    ).toBe(120);
  });

  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop() as string, { recursive: true, force: true });
    }
  });

  it("loads an optional self-reference note and limits its trimmed length", () => {
    const dataDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(dataDir);
    const configPath = join(dataDir, "config.json");
    const options = { dataDir, env: {} };
    const existingConfig = { defaultUser: "reader" };
    writeJsonFileAtomic(configPath, existingConfig);
    const withoutNote = loadConfig(options);
    expect(withoutNote.defaultUser).toBe(existingConfig.defaultUser);
    expect(withoutNote.selfReferenceNote).toBeUndefined();

    const selfReferenceNote = "I refer to myself by my given name.";
    writeJsonFileAtomic(configPath, {
      ...existingConfig,
      selfReferenceNote: ` ${selfReferenceNote} `,
    });
    expect(loadConfig(options).selfReferenceNote).toBe(selfReferenceNote);
    expect(configSchema.parse({ selfReferenceNote: " \t " }).selfReferenceNote).toBe("");

    const maxLengthNote = "a".repeat(300);
    expect(configSchema.parse({ selfReferenceNote: ` ${maxLengthNote} ` }).selfReferenceNote).toBe(
      maxLengthNote,
    );
    expect(configSchema.safeParse({ selfReferenceNote: `${maxLengthNote}!` }).success).toBe(false);
  });

  it("defaults the reflection cadence and validates operator bounds", () => {
    expect(DEFAULT_CONFIG.autonomy.triggers.scheduledReflection).toEqual({
      enabled: false,
      intervalMs: 4 * REFLECTION_HOUR_MS,
      minIntervalMs: REFLECTION_HOUR_MS,
      maxIntervalMs: 24 * REFLECTION_HOUR_MS,
    });

    const dataDir = mkdtempSync(join(tmpdir(), "borg-reflection-config-"));
    tempDirs.push(dataDir);
    const env = {
      BORG_AUTONOMY_TRIGGER_SCHEDULED_REFLECTION_MIN_INTERVAL_MS: String(2 * REFLECTION_HOUR_MS),
      BORG_AUTONOMY_TRIGGER_SCHEDULED_REFLECTION_MAX_INTERVAL_MS: String(12 * REFLECTION_HOUR_MS),
    };
    expect(loadConfig({ dataDir, env }).autonomy.triggers.scheduledReflection).toMatchObject({
      minIntervalMs: 2 * REFLECTION_HOUR_MS,
      maxIntervalMs: 12 * REFLECTION_HOUR_MS,
    });
    expect(
      configSchema.safeParse({
        autonomy: {
          triggers: {
            scheduledReflection: {
              minIntervalMs: 2 * REFLECTION_HOUR_MS,
              maxIntervalMs: REFLECTION_HOUR_MS,
            },
          },
        },
      }).success,
    ).toBe(false);
  });

  it("loads, validates and preserves the sprint retrieval and timing budgets when redacting", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const settings = [
      ["embedding", "requestTimeoutMs", "BORG_EMBEDDING_REQUEST_TIMEOUT_MS", 120000],
      ["embedding", "attemptTimeoutMs", "BORG_EMBEDDING_ATTEMPT_TIMEOUT_MS", 30000],
      ["embedding", "rateLimitMaxRetries", "BORG_EMBEDDING_RATE_LIMIT_MAX_RETRIES", 2],
      ["embedding", "rateLimitBaseDelayMs", "BORG_EMBEDDING_RATE_LIMIT_BASE_DELAY_MS", 1000],
      ["retrieval", "recallExpansionMaxTokens", "BORG_RETRIEVAL_RECALL_EXPANSION_MAX_TOKENS", 3072],
      [
        "retrieval",
        "recallExpansionRepairMaxTokens",
        "BORG_RETRIEVAL_RECALL_EXPANSION_REPAIR_MAX_TOKENS",
        6144,
      ],
      [
        "retrieval",
        "recallExpansionAttemptTimeoutMs",
        "BORG_RETRIEVAL_RECALL_EXPANSION_ATTEMPT_TIMEOUT_MS",
        40000,
      ],
      [
        "retrieval",
        "recallExpansionTimeoutMs",
        "BORG_RETRIEVAL_RECALL_EXPANSION_TIMEOUT_MS",
        45000,
      ],
      ["autonomy", "prepToolTimeoutMs", "BORG_AUTONOMY_PREP_TOOL_TIMEOUT_MS", 120000],
      ["autonomy", "prepToolMaxTimeoutMs", "BORG_AUTONOMY_PREP_TOOL_MAX_TIMEOUT_MS", 300000],
      ["autonomy", "preparationMaxElapsedMs", "BORG_AUTONOMY_PREPARATION_MAX_ELAPSED_MS", 300000],
      ["tools", "defaultTimeoutMs", "BORG_TOOLS_DEFAULT_TIMEOUT_MS", 5000],
      ["tools", "searchTimeoutMs", "BORG_TOOLS_SEARCH_TIMEOUT_MS", 60000],
      ["tools", "searchMaxTimeoutMs", "BORG_TOOLS_SEARCH_MAX_TIMEOUT_MS", 120000],
    ] as const;
    const env = Object.fromEntries(
      settings.map(([, , envKey, value]) => [envKey, String(value + 1)]),
    );
    const config = loadConfig({ dataDir: tempDir, env });
    const redacted = redactConfig(config);
    for (const [section, key, envKey, value] of settings) {
      expect(DEFAULT_CONFIG[section]).toHaveProperty(key, value);
      expect(config[section]).toHaveProperty(key, value + 1);
      expect(redacted[section]).toHaveProperty(key, value + 1);
      expect(() => loadConfig({ dataDir: tempDir, env: { [envKey]: "-1" } })).toThrow(ConfigError);
    }
  });

  it("accepts the documented Sol demo config keys without sidecar embedding environment variables", () => {
    // Hand-authored from the accepted merge plan; never read the live bank/config.
    const config = configSchema.parse(solDemoConfigKeys);
    expect(config.anthropic.models.preTurnExtraction).toBe(SONNET_56_MODEL);
    expect(config.frameAnomaly).toEqual(solDemoConfigKeys.frameAnomaly);
    expect(config.internalIdentifierGuard).toEqual(solDemoConfigKeys.internalIdentifierGuard);
    expect(config.embedding.model).toBe(solDemoConfigKeys.embedding.model);
    expect(config.embedding.dims).toBe(4096);
    expect(config.offline.selfNarrator).toMatchObject({
      maxEpisodesPerRun: 150,
      maxInputTokensPerRun: 60_000,
      maxPromptTokens: 250_000,
    });
    expect(config.offline.reflector).toMatchObject({
      maxEpisodesPerCluster: 120,
      maxClusterInputTokens: 40_000,
    });
    expect(similarityThresholds(config)).toEqual(similarityThresholds(DEFAULT_CONFIG));
  });

  it.each([
    { open_question_dormant: 12 },
    { invalid_source: 12 },
    { open_question_dormant: 0 },
    { open_question_dormant: 1.5 },
  ])("loads and validates source wake caps: %j", (caps) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-source-caps-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      autonomy: { maxWakesPerWindowBySource: caps },
    });
    if (caps.open_question_dormant === 12) {
      expect(loadConfig({ dataDir: tempDir, env: {} }).autonomy.maxWakesPerWindowBySource).toEqual(
        caps,
      );
    } else {
      expect(() => loadConfig({ dataDir: tempDir, env: {} })).toThrow(ConfigError);
    }
  });

  it("loads defaults without requiring API keys", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {},
    });

    expect(config.dataDir).toBe(tempDir);
    expect(config.embedding.baseUrl).toBe("http://localhost:1234/v1");
    expect(config.embedding.model).toBe("text-embedding-qwen3-embedding-8b");
    expect(config.anthropic.auth).toBe("auto");
    expect(config.anthropic.apiKey).toBeUndefined();
    expect(config.anthropic.models).toEqual({
      cognition: OPUS_56_MODEL,
      background: OPUS_56_MODEL,
      extraction: OPUS_56_MODEL,
      recallExpansion: "claude-haiku-5-5",
      correctivePreference: SONNET_56_MODEL,
      sharedStateCompiler: SONNET_56_MODEL,
      creatorDirective: SONNET_56_MODEL,
      imagePerception: "claude-haiku-5-5",
    });
    expect(config.anthropic).toMatchObject({
      oauthSseInactivityTimeoutMs: 120_000,
      oauthSseFirstMessageEventTimeoutMs: 240_000,
      oauthSseMessageEventGapTimeoutMs: 180_000,
      oauthFetchHeadersTimeoutMs: 120_000,
      oauthUnaryBodyTimeoutMs: 120_000,
      unaryCallTimeoutMs: 360_000,
      streamingCallTimeoutMs: 720_000,
    });
    expect(config.host_capabilities).toContain("Inputs available to me");
    expect(config.host_capabilities).toContain("Proactive outbound messaging");
    expect(config.perception.llmEnabled).toBe(true);
    expect(config.frameAnomaly.peerChannelSourceTypes).toEqual(["kira"]);
    expect(config.internalIdentifierGuard.substratePrivilegedSourceTypes).toEqual([]);
    expect(config.affective.llmEnabled).toBe(true);
    expect(config.episodic.salienceGateEnabled).toBe(true);
    expect(config.offline.curator.episodeDecayIntervalMs).toBe(24 * 60 * 60 * 1_000);
    expect(config.offline.curator.traitDecayIntervalMs).toBe(24 * 60 * 60 * 1_000);
    expect(config.offline.curator.episodeSalienceHalfLifeDays).toBe(30);
    expect(config.offline.curator.episodeHeatHalfLifeDays).toBe(7);
    expect(config.offline.curator.traitHalfLifeDays).toBe(30);
    expect(config.offline.curator.retrievalLogRetentionDays).toBe(90);
    expect(config.offline.selfNarrator.maxPromptTokens).toBe(250_000);
    expect(config.offline.selfNarrator.budget).toBe(1_200_000);
    expect(config.offline.selfNarrator.budget).toBeGreaterThan(2 * (250_000 * 2 + 16_000));
    expect(config.offline.semanticExtractor).toEqual({
      maxEpisodesPerRun: 8,
      maxInputTokensPerRun: 150_000,
      budget: 60_000,
    });
    expect(config.offline.associator).toEqual({
      episodesPerSample: 8,
      maxSamplesPerRun: 2,
      maxFindingsPerRun: 4,
      ceilingConfidence: 0.5,
      budget: 60_000,
    });
    expect(config.offline.creatorDirectiveReconciler).toEqual({
      maxFamiliesPerRun: 8,
      budget: 60_000,
    });
    expect(config.offline.commitmentReconciler).toEqual({
      maxGroupsPerRun: 8,
      budget: 60_000,
    });
    expect(config.offline.livedExperienceDaySummarizer).toEqual({
      budget: 160_000,
      windowDays: 7,
      maxDaysPerRun: 3,
      maxSelfDecisionEventsPerDay: 96,
      maxActivityEventsPerDay: 256,
      maxEpisodesPerDay: 12,
      maxActionRecordsPerDay: 64,
    });
    expect(config.offline.overseer.budget).toBeNull();
    expect(config.maintenance.lightProcesses).toEqual([
      "consolidator",
      "semantic-extractor",
      "curator",
      "review-resolver",
    ]);
    expect(config.maintenance.optimizeStorage).toBe(true);
    expect(config.maintenance.lightBudget).toBeNull();
    expect(config.maintenance.heavyBudget).toBeNull();
    expect(config.maintenance.startupGraceMs).toBe(30_000);
    expect(config.maintenance.busyRetryBaseMs).toBe(60_000);
    expect(config.maintenance.busyRetryMaxMs).toBe(900_000);
    expect(config.maintenance.heavyProcesses).toEqual([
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
    ]);
    expect([
      ...new Set([...config.maintenance.lightProcesses, ...config.maintenance.heavyProcesses]),
    ]).toEqual(expect.arrayContaining([...OFFLINE_PROCESS_NAMES]));
    expect(
      new Set([...config.maintenance.lightProcesses, ...config.maintenance.heavyProcesses]).size,
    ).toBe(OFFLINE_PROCESS_NAMES.length);
    expect(config.executive.goalFocusThreshold).toBe(0.45);
    expect(config.autonomy.maxWakesPerWindow).toBe(6);
    expect(config.autonomy.maxWakesPerWindowBySource).toEqual({});
    expect(config.autonomy.prepToolTimeoutMs).toBe(120_000);
    expect(config.autonomy.goalWakeBatchMax).toBe(5);
    expect(config.autonomy.budgetWindowMs).toBe(24 * 60 * 60 * 1_000);
    expect(config.autonomy.reservedContemplativeWakesPerWindow).toBe(1);
    expect(config.autonomy.proactiveOutbound).toEqual({
      enabled: false,
      maxPostsPerWindow: 2,
      maxPostsPerTargetPerWindow: 1,
      windowMs: 24 * 60 * 60 * 1_000,
      maxAuthorizedTargets: 20,
      allowByCreatorDirective: true,
      allowByConfig: {
        sessionIds: [],
        sourceTypes: [],
      },
    });
    expect(config.autonomy.fleetBrake).toEqual({
      enabled: true,
      emptyStreakThreshold: 5,
      baseCooldownMs: 30 * 60 * 1_000,
      cooldownMultiplier: 2,
      maxCooldownMs: 6 * 60 * 60 * 1_000,
      errorStreakThreshold: 3,
      errorBasePauseMs: 5 * 60 * 1_000,
      errorMaxPauseMs: 30 * 60 * 1_000,
      freshnessBypassCap: 3,
    });
    expect(config.autonomy.executiveFocus.wakeCooldownSec).toBe(3_600);
    expect(config.autonomy.executiveFocus.emptyWakeBackoffMultiplier).toBe(2);
    expect(config.autonomy.executiveFocus.wakeCooldownMaxSec).toBe(86_400);
    expect(config.autonomy.executiveFocus.emptyWakeDormancyCount).toBe(3);
    expect(config.autonomy.triggers.goalFollowupDue.respectStaleBackoff).toBe(true);
    expect(config.autonomy.triggers.goalFollowupDue.maxInactivityMs).toBe(2_592_000_000);
    expect(config.streamIngestion.settle).toEqual({
      settleMs: 0,
      maxSettleMs: 30_000,
    });
    expect(config.streamIngestion.preTurnCatchup.maxEntries).toBe(100);
    expect(config.retrieval.semanticOverfetchMultiplier).toBe(3);
    expect(config.retrieval.lexicalFusion.enabled).toBe(false);
    expect(config.deliberation.contradictionRouting).toEqual({
      enabled: true,
      cooldownTurns: 5,
    });
    expect(config.deliberation.planRequestedVerificationMembershipTokenBudget).toBe(
      DEFAULT_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET,
    );
    expect(config.deliberation.finalizerDynamicPromptCacheEnabled).toBe(true);
    expect(config.deliberation.finalizerTransport).toBe("unary");
    expect(config.deliberation.finalizerSurfaceVariant).toBe("legacy");
    expect(config.deliberation.finalizerContextCaptureSampleRate).toBe(0);
    expect(config.deliberation.finalizerContextCaptureMaxFileBytes).toBe(1024 * 1024 * 1024);
    expect(config.deliberation.plannerSurfaceVariant).toBe("compact");
    expect(config.deliberation.plannerContextCaptureSampleRate).toBe(0);
    expect(config.deliberation.plannerContextCaptureMaxFileBytes).toBe(512 * 1024 * 1024);
    expect(config.deliberation.contextCaptureRotationKeep).toBe(2);
    expect(config.commitments).toEqual({
      enforce: {
        regenerateBeforeSuppress: true,
        rewriteOnViolation: false,
      },
    });
    expect(config.generation.evidenceLedger).toEqual({
      enabled: true,
      currentSessionTranscriptTokenBudget: 2_500,
      actionThreadRenderLimit: 12,
      actionThreadSourceRecordLimit: 256,
      actionThreadSalienceClassReservedSlots: 1,
      actionThreadAudienceReservedSlots: 1,
      finalizerTargetTokens: 60_000,
      finalizerHardCapTokens: 100_000,
      finalizerMaxEntryTextTokens: 1_200,
      recentLivedExperience: {
        recencyWindowMs: 3 * 24 * 60 * 60_000,
        cap: 64,
        densityCap: 48,
        gapThresholdMs: 3 * 60 * 60_000,
      },
      sectionOptions: {},
      decisionArtifact: {
        maxActiveEntries: 40,
        maxLockedEntryTextChars: 4_000,
        maxLiveEntriesPerKey: 2,
        kindSoftCaps: {
          locked: 24,
          live: 10,
          low_salience_live: 4,
          dormant_live: 1,
          invalidated: 4,
          tentative: 2,
        },
        recentTurnThreshold: 5,
        dormantTurnThreshold: 15,
        renderMaxEntries: 40,
        renderMaxTokens: 5_000,
        renderReservedSlots: {
          live: 8,
          invalidated: 3,
        },
        renderLockedCap: 14,
        newestStateChangeReservedSlots: 3,
        previousArtifactSummary: {
          maxEntries: {
            locked: 14,
            live: 8,
            low_salience_live: 2,
            dormant_live: 0,
            invalidated: 4,
            tentative: 2,
          },
          summaryTokenBudget: 6_000,
          maxEntryTextTokens: 1_000,
        },
        compilerPrefilter: {
          enabled: true,
        },
        ledgerDelta: {
          enabled: true,
          minTailPerSection: 3,
        },
      },
    });
    expect(config.generation.cognition).toEqual({
      thinking: {
        enabled: false,
        mode: "adaptive",
        effort: "high",
        budget_tokens: 4096,
      },
    });
    expect(config.cognition.actionLifecycle).toEqual({
      archiveStaleAfterInactiveTurns: 20,
    });
    expect(config.generation.activeParticipantLimit).toBe(8);
    expect(config.generation.postGenerationGuards).toEqual({
      commitment: {
        mode: "enforce",
      },
      closurePressure: {
        mode: "enforce",
      },
    });
  });

  it("derives exported defaults from schema defaults", () => {
    expect(configSchema.parse({})).toEqual(DEFAULT_CONFIG);
  });

  it("allows the finalizer dynamic prompt cache breakpoint to be disabled", () => {
    const config = configSchema.parse({
      deliberation: {
        finalizerDynamicPromptCacheEnabled: false,
      },
    });

    expect(config.deliberation.finalizerDynamicPromptCacheEnabled).toBe(false);
  });

  it("lets the finalizer transport environment override take precedence", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: {
        finalizerTransport: "unary",
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_DELIBERATION_FINALIZER_TRANSPORT: "streaming",
      },
    });

    expect(config.deliberation.finalizerTransport).toBe("streaming");
  });

  it("honors the plan-requested verification membership budget environment override", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: {
        planRequestedVerificationMembershipTokenBudget: 64_000,
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_DELIBERATION_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET: "12000",
      },
    });

    expect(config.deliberation.planRequestedVerificationMembershipTokenBudget).toBe(12_000);
  });

  it.each([
    ["zero", "0"],
    ["negative", "-1"],
    ["NaN", "NaN"],
  ])("rejects a %s plan-requested verification membership budget", (_label, value) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: {
          BORG_DELIBERATION_PLAN_REQUESTED_VERIFICATION_MEMBERSHIP_TOKEN_BUDGET: value,
        },
      }),
    ).toThrow(ConfigError);
  });

  it("allows an immediate rollback to the legacy planner surface", () => {
    const config = configSchema.parse({
      deliberation: {
        plannerSurfaceVariant: "legacy",
      },
    });

    expect(config.deliberation.plannerSurfaceVariant).toBe("legacy");
  });

  it("defaults the finalizer diet to the byte-identical legacy surface", () => {
    expect(configSchema.parse({}).deliberation.finalizerSurfaceVariant).toBe("legacy");
    expect(configSchema.parse({}).deliberation.finalizerContextCaptureSampleRate).toBe(0);
  });

  it("accepts the conversationally scoped finalizer surface policy", () => {
    const config = configSchema.parse({
      deliberation: { finalizerSurfaceVariant: "compact_conversational" },
    });

    expect(config.deliberation.finalizerSurfaceVariant).toBe("compact_conversational");
  });

  it("lets finalizer surface and capture environment overrides take precedence", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: {
        finalizerSurfaceVariant: "legacy",
        finalizerContextCaptureSampleRate: 0.1,
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_DELIBERATION_FINALIZER_SURFACE_VARIANT: "compact",
        BORG_DELIBERATION_FINALIZER_CONTEXT_CAPTURE_SAMPLE_RATE: "0.75",
      },
    });

    expect(config.deliberation.finalizerSurfaceVariant).toBe("compact");
    expect(config.deliberation.finalizerContextCaptureSampleRate).toBe(0.75);
  });

  it("accepts the conversationally scoped finalizer policy from the existing environment flag", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: { finalizerSurfaceVariant: "compact" },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: { BORG_DELIBERATION_FINALIZER_SURFACE_VARIANT: "compact_conversational" },
    });

    expect(config.deliberation.finalizerSurfaceVariant).toBe("compact_conversational");
  });

  it("rejects invalid finalizer surface and capture environment overrides", () => {
    const firstDir = mkdtempSync(join(tmpdir(), "borg-"));
    const secondDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(firstDir, secondDir);
    expect(() =>
      loadConfig({
        dataDir: firstDir,
        env: { BORG_DELIBERATION_FINALIZER_SURFACE_VARIANT: "experimental" },
      }),
    ).toThrow(ConfigError);
    expect(() =>
      loadConfig({
        dataDir: secondDir,
        env: { BORG_DELIBERATION_FINALIZER_CONTEXT_CAPTURE_SAMPLE_RATE: "1.1" },
      }),
    ).toThrow(ConfigError);
  });

  it("lets the planner surface environment override take precedence over the config file", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: { plannerSurfaceVariant: "compact" },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: { BORG_DELIBERATION_PLANNER_SURFACE_VARIANT: "legacy" },
    });

    expect(config.deliberation.plannerSurfaceVariant).toBe("legacy");
  });

  it("rejects an invalid planner surface environment override", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: { BORG_DELIBERATION_PLANNER_SURFACE_VARIANT: "experimental" },
      }),
    ).toThrow(ConfigError);
  });

  it("lets the planner context capture sample-rate environment override take precedence", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: { plannerContextCaptureSampleRate: 0.1 },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: { BORG_DELIBERATION_PLANNER_CONTEXT_CAPTURE_SAMPLE_RATE: "0.75" },
    });

    expect(config.deliberation.plannerContextCaptureSampleRate).toBe(0.75);
  });

  it("loads context capture rotation limits from config.json and lets env override them", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      deliberation: {
        contextCaptureRotationKeep: 3,
        plannerContextCaptureMaxFileBytes: 1_024,
        finalizerContextCaptureMaxFileBytes: 2_048,
      },
    });

    const fromFile = loadConfig({ dataDir: tempDir, env: {} });
    expect(fromFile.deliberation).toMatchObject({
      contextCaptureRotationKeep: 3,
      plannerContextCaptureMaxFileBytes: 1_024,
      finalizerContextCaptureMaxFileBytes: 2_048,
    });

    const fromEnv = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_DELIBERATION_CONTEXT_CAPTURE_ROTATION_KEEP: "4",
        BORG_DELIBERATION_PLANNER_CONTEXT_CAPTURE_MAX_FILE_BYTES: "4096",
        BORG_DELIBERATION_FINALIZER_CONTEXT_CAPTURE_MAX_FILE_BYTES: "8192",
      },
    });
    expect(fromEnv.deliberation).toMatchObject({
      contextCaptureRotationKeep: 4,
      plannerContextCaptureMaxFileBytes: 4_096,
      finalizerContextCaptureMaxFileBytes: 8_192,
    });
  });

  it.each([
    ["BORG_DELIBERATION_CONTEXT_CAPTURE_ROTATION_KEEP", "-1"],
    ["BORG_DELIBERATION_PLANNER_CONTEXT_CAPTURE_MAX_FILE_BYTES", "0"],
    ["BORG_DELIBERATION_FINALIZER_CONTEXT_CAPTURE_MAX_FILE_BYTES", "1.5"],
  ])("rejects invalid context capture rotation override %s", (name, value) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() => loadConfig({ dataDir: tempDir, env: { [name]: value } })).toThrow(ConfigError);
  });

  it.each(["-0.01", "1.01", "not-a-number"])(
    "rejects invalid planner context capture sample rate %s",
    (sampleRate) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);

      expect(() =>
        loadConfig({
          dataDir: tempDir,
          env: { BORG_DELIBERATION_PLANNER_CONTEXT_CAPTURE_SAMPLE_RATE: sampleRate },
        }),
      ).toThrow(ConfigError);
    },
  );

  it("loads frame-anomaly peer channel source types from config", () => {
    const config = configSchema.parse({
      frameAnomaly: {
        peerChannelSourceTypes: ["kira", "peerlink"],
      },
    });

    expect(config.frameAnomaly.peerChannelSourceTypes).toEqual(["kira", "peerlink"]);
  });

  it("loads substrate-privileged source types for the internal-identifier guard", () => {
    const config = configSchema.parse({
      internalIdentifierGuard: {
        substratePrivilegedSourceTypes: ["claude_code", "peerlink"],
      },
    });

    expect(config.internalIdentifierGuard.substratePrivilegedSourceTypes).toEqual([
      "claude_code",
      "peerlink",
    ]);
  });

  it("accepts deprecated llm fallback aliases as llmEnabled config", () => {
    const config = configSchema.parse({
      perception: {
        useLlmFallback: false,
      },
      affective: {
        useLlmFallback: false,
      },
    });

    expect(config.perception.llmEnabled).toBe(false);
    expect(config.affective.llmEnabled).toBe(false);
    expect("useLlmFallback" in config.perception).toBe(false);
    expect("useLlmFallback" in config.affective).toBe(false);
  });

  it("caps semantic retrieval overfetch multiplier in config", () => {
    expect(
      configSchema.parse({
        retrieval: {
          semanticOverfetchMultiplier: 10,
        },
      }).retrieval.semanticOverfetchMultiplier,
    ).toBe(10);

    expect(() =>
      configSchema.parse({
        retrieval: {
          semanticOverfetchMultiplier: 11,
        },
      }),
    ).toThrow();
  });

  it("defaults raw recall queries to 6 KiB and lets env override the file budget", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    expect(DEFAULT_CONFIG.retrieval.rawQueryMaxBytes).toBe(6144);
    expect(loadConfig({ dataDir: tempDir, env: {} }).retrieval.rawQueryMaxBytes).toBe(6144);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      retrieval: { rawQueryMaxBytes: 8192, recallExpansionTimeoutMs: 4500 },
    });
    expect(loadConfig({ dataDir: tempDir, env: {} }).retrieval.rawQueryMaxBytes).toBe(8192);
    const config = loadConfig({
      dataDir: tempDir,
      env: { BORG_RETRIEVAL_RAW_QUERY_MAX_BYTES: "4096" },
    });
    expect(config.retrieval.rawQueryMaxBytes).toBe(4096);
    expect(config.retrieval.recallExpansionTimeoutMs).toBe(4500);
    expect(redactConfig(config).retrieval.rawQueryMaxBytes).toBe(4096);
  });

  it.each(["0", "-1", "1.5", "NaN", "Infinity", "many", "9007199254740992"])(
    "rejects an invalid raw recall query byte budget from env: %s",
    (value) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      expect(() =>
        loadConfig({
          dataDir: tempDir,
          env: { BORG_RETRIEVAL_RAW_QUERY_MAX_BYTES: value },
        }),
      ).toThrow(ConfigError);
    },
  );

  it.each([0, -1, 1.5, "4096", null, Number.MAX_SAFE_INTEGER + 1])(
    "rejects an invalid raw recall query byte budget in config: %j",
    (rawQueryMaxBytes) => {
      expect(configSchema.safeParse({ retrieval: { rawQueryMaxBytes } }).success).toBe(false);
    },
  );

  it("loads the recall-expansion timeout from the environment and defaults it to 45000ms", () => {
    const overrideDir = mkdtempSync(join(tmpdir(), "borg-"));
    const disabledDir = mkdtempSync(join(tmpdir(), "borg-"));
    const defaultDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(overrideDir, disabledDir, defaultDir);

    expect(
      loadConfig({
        dataDir: overrideDir,
        env: { BORG_RETRIEVAL_RECALL_EXPANSION_TIMEOUT_MS: "4500" },
      }).retrieval.recallExpansionTimeoutMs,
    ).toBe(4500);
    expect(
      loadConfig({
        dataDir: disabledDir,
        env: { BORG_RETRIEVAL_RECALL_EXPANSION_TIMEOUT_MS: "0" },
      }).retrieval.recallExpansionTimeoutMs,
    ).toBe(0);
    expect(loadConfig({ dataDir: defaultDir, env: {} }).retrieval.recallExpansionTimeoutMs).toBe(
      45000,
    );
    expect(() =>
      configSchema.parse({
        retrieval: {
          recallExpansionTimeoutMs: -1,
        },
      }),
    ).toThrow();
  });

  it("loads the recall planner variant count from the environment and defaults it to three", () => {
    const overrideDir = mkdtempSync(join(tmpdir(), "borg-"));
    const defaultDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(overrideDir, defaultDir);

    expect(
      loadConfig({
        dataDir: overrideDir,
        env: { BORG_RETRIEVAL_RECALL_EXPANSION_SEMANTIC_VARIANT_COUNT: "7" },
      }).retrieval.recallExpansionSemanticVariantCount,
    ).toBe(7);
    expect(
      loadConfig({ dataDir: defaultDir, env: {} }).retrieval.recallExpansionSemanticVariantCount,
    ).toBe(3);
    expect(() =>
      configSchema.parse({ retrieval: { recallExpansionSemanticVariantCount: 0 } }),
    ).toThrow();
    expect(() =>
      configSchema.parse({ retrieval: { recallExpansionSemanticVariantCount: 9 } }),
    ).toThrow();
  });

  it("loads the lexical fusion flag from the environment and defaults it off", () => {
    const enabledDir = mkdtempSync(join(tmpdir(), "borg-"));
    const defaultDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(enabledDir, defaultDir);

    expect(
      loadConfig({
        dataDir: enabledDir,
        env: { BORG_RETRIEVAL_LEXICAL_FUSION_ENABLED: "true" },
      }).retrieval.lexicalFusion.enabled,
    ).toBe(true);
    expect(loadConfig({ dataDir: defaultDir, env: {} }).retrieval.lexicalFusion.enabled).toBe(
      false,
    );
  });

  it("treats associator volume settings as hard caps", () => {
    expect(
      configSchema.parse({
        offline: {
          associator: {
            episodesPerSample: 8,
            maxSamplesPerRun: 2,
            maxFindingsPerRun: 4,
          },
        },
      }).offline.associator,
    ).toMatchObject({
      episodesPerSample: 8,
      maxSamplesPerRun: 2,
      maxFindingsPerRun: 4,
    });

    expect(() =>
      configSchema.parse({
        offline: {
          associator: {
            episodesPerSample: 9,
          },
        },
      }),
    ).toThrow();
    expect(() =>
      configSchema.parse({
        offline: {
          associator: {
            maxSamplesPerRun: 3,
          },
        },
      }),
    ).toThrow();
    expect(() =>
      configSchema.parse({
        offline: {
          associator: {
            maxFindingsPerRun: 5,
          },
        },
      }),
    ).toThrow();
  });

  it("keeps schema defaults when only one env var is set", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_OFFLINE_RUMINATOR_MAX_QUESTIONS_PER_RUN: "5",
      },
    });

    expect(config.offline.ruminator.maxQuestionsPerRun).toBe(5);
    expect(config.offline.overseer).toEqual(DEFAULT_CONFIG.offline.overseer);
    expect(config.generation.cognition).toEqual(DEFAULT_CONFIG.generation.cognition);
    expect(config.maintenance).toEqual(DEFAULT_CONFIG.maintenance);
  });

  it("loads ruminator revisit periods from defaults and environment", () => {
    const defaultDir = mkdtempSync(join(tmpdir(), "borg-"));
    const overrideDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(defaultDir, overrideDir);

    expect(loadConfig({ dataDir: defaultDir, env: {} }).offline.ruminator).toMatchObject({
      revisitPeriodMinDays: 2,
      revisitPeriodMaxDays: 30,
    });
    expect(
      loadConfig({
        dataDir: overrideDir,
        env: {
          BORG_OFFLINE_RUMINATOR_REVISIT_PERIOD_MIN_DAYS: "1.5",
          BORG_OFFLINE_RUMINATOR_REVISIT_PERIOD_MAX_DAYS: "45",
        },
      }).offline.ruminator,
    ).toMatchObject({
      revisitPeriodMinDays: 1.5,
      revisitPeriodMaxDays: 45,
    });
    expect(() =>
      configSchema.parse({
        offline: {
          ruminator: {
            revisitPeriodMinDays: 31,
            revisitPeriodMaxDays: 30,
          },
        },
      }),
    ).toThrow(/minimum revisit period/);
  });

  it("loads ruminator duplicate-judgment bounds from defaults and environment", () => {
    const defaultDir = mkdtempSync(join(tmpdir(), "borg-"));
    const overrideDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(defaultDir, overrideDir);

    expect(loadConfig({ dataDir: defaultDir, env: {} }).offline.ruminator).toMatchObject({
      duplicateJudgmentMaxPairs: 24,
      duplicateJudgmentMinRemainingBudgetFraction: 0.25,
    });
    expect(
      loadConfig({
        dataDir: overrideDir,
        env: {
          BORG_OFFLINE_RUMINATOR_DUPLICATE_JUDGMENT_MAX_PAIRS: "7",
          BORG_OFFLINE_RUMINATOR_DUPLICATE_JUDGMENT_MIN_REMAINING_BUDGET_FRACTION: "0.4",
        },
      }).offline.ruminator,
    ).toMatchObject({
      duplicateJudgmentMaxPairs: 7,
      duplicateJudgmentMinRemainingBudgetFraction: 0.4,
    });
  });

  it.each([
    ["BORG_OFFLINE_RUMINATOR_DUPLICATE_JUDGMENT_MAX_PAIRS", "0"],
    ["BORG_OFFLINE_RUMINATOR_DUPLICATE_JUDGMENT_MIN_REMAINING_BUDGET_FRACTION", "1.1"],
  ])("rejects an invalid ruminator duplicate-judgment bound %s=%s", (name, value) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() => loadConfig({ dataDir: tempDir, env: { [name]: value } })).toThrow(ConfigError);
  });

  it("loads and validates the self-narrator prompt cap", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    expect(
      loadConfig({
        dataDir: tempDir,
        env: { BORG_OFFLINE_SELF_NARRATOR_MAX_PROMPT_TOKENS: "120000" },
      }).offline.selfNarrator.maxPromptTokens,
    ).toBe(120_000);
    for (const value of ["0", "-1", "1.5"]) {
      expect(() =>
        loadConfig({
          dataDir: tempDir,
          env: { BORG_OFFLINE_SELF_NARRATOR_MAX_PROMPT_TOKENS: value },
        }),
      ).toThrow(ConfigError);
    }
  });

  it("loads the trait decay interval from the environment", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(
      loadConfig({
        dataDir: tempDir,
        env: { BORG_OFFLINE_CURATOR_TRAIT_DECAY_INTERVAL_MS: "43200000" },
      }).offline.curator.traitDecayIntervalMs,
    ).toBe(12 * 60 * 60 * 1_000);
  });

  it("accepts deprecated llm fallback env aliases", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_PERCEPTION_USE_LLM_FALLBACK: "false",
        BORG_AFFECTIVE_USE_LLM_FALLBACK: "false",
      },
    });

    expect(config.perception.llmEnabled).toBe(false);
    expect(config.affective.llmEnabled).toBe(false);
  });

  it("names the autonomy wake cap for the configured rolling window", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_AUTONOMY_MAX_WAKES_PER_WINDOW: "9",
        BORG_AUTONOMY_GOAL_WAKE_BATCH_MAX: "4",
        BORG_AUTONOMY_BUDGET_WINDOW_MS: "7200000",
        BORG_AUTONOMY_PREP_TOOL_TIMEOUT_MS: "45000",
        BORG_AUTONOMY_RESERVED_CONTEMPLATIVE_WAKES_PER_WINDOW: "2",
      },
    });

    expect(config.autonomy.maxWakesPerWindow).toBe(9);
    expect(config.autonomy.goalWakeBatchMax).toBe(4);
    expect(config.autonomy.budgetWindowMs).toBe(7_200_000);
    expect(config.autonomy.prepToolTimeoutMs).toBe(45_000);
    expect(config.autonomy.reservedContemplativeWakesPerWindow).toBe(2);
  });

  it("loads executive focus empty-wake backoff config from env", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_AUTONOMY_EXECUTIVE_FOCUS_EMPTY_WAKE_BACKOFF_MULTIPLIER: "3.5",
        BORG_AUTONOMY_EXECUTIVE_FOCUS_WAKE_COOLDOWN_MAX_SEC: "7200",
        BORG_AUTONOMY_EXECUTIVE_FOCUS_EMPTY_WAKE_DORMANCY_COUNT: "5",
      },
    });

    expect(config.autonomy.executiveFocus.emptyWakeBackoffMultiplier).toBe(3.5);
    expect(config.autonomy.executiveFocus.wakeCooldownMaxSec).toBe(7_200);
    expect(config.autonomy.executiveFocus.emptyWakeDormancyCount).toBe(5);
  });

  it("loads fleet-brake and followup rollback controls from env", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_AUTONOMY_FLEET_BRAKE_ENABLED: "false",
        BORG_AUTONOMY_FLEET_BRAKE_EMPTY_STREAK_THRESHOLD: "7",
        BORG_AUTONOMY_FLEET_BRAKE_BASE_COOLDOWN_MS: "120000",
        BORG_AUTONOMY_FLEET_BRAKE_COOLDOWN_MULTIPLIER: "3.5",
        BORG_AUTONOMY_FLEET_BRAKE_MAX_COOLDOWN_MS: "7200000",
        BORG_AUTONOMY_FLEET_BRAKE_ERROR_STREAK_THRESHOLD: "4",
        BORG_AUTONOMY_FLEET_BRAKE_ERROR_BASE_PAUSE_MS: "60000",
        BORG_AUTONOMY_FLEET_BRAKE_ERROR_MAX_PAUSE_MS: "900000",
        BORG_AUTONOMY_FLEET_BRAKE_FRESHNESS_BYPASS_CAP: "2",
        BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_RESPECT_STALE_BACKOFF: "false",
        BORG_AUTONOMY_TRIGGER_GOAL_FOLLOWUP_DUE_MAX_INACTIVITY_MS: "86400000",
      },
    });

    expect(config.autonomy.fleetBrake).toEqual({
      enabled: false,
      emptyStreakThreshold: 7,
      baseCooldownMs: 120_000,
      cooldownMultiplier: 3.5,
      maxCooldownMs: 7_200_000,
      errorStreakThreshold: 4,
      errorBasePauseMs: 60_000,
      errorMaxPauseMs: 900_000,
      freshnessBypassCap: 2,
    });
    expect(config.autonomy.triggers.goalFollowupDue.respectStaleBackoff).toBe(false);
    expect(config.autonomy.triggers.goalFollowupDue.maxInactivityMs).toBe(86_400_000);
  });

  it("loads autonomous proactive outbound gates from config and env", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    writeJsonFileAtomic(join(tempDir, "config.json"), {
      autonomy: {
        proactiveOutbound: {
          enabled: true,
          maxPostsPerWindow: 3,
          maxPostsPerTargetPerWindow: 2,
          windowMs: 3_600_000,
          allowByConfig: {
            sessionIds: ["default"],
            sourceTypes: ["demo"],
          },
        },
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_AUTONOMY_PROACTIVE_OUTBOUND_MAX_POSTS_PER_WINDOW: "4",
        BORG_AUTONOMY_PROACTIVE_OUTBOUND_MAX_POSTS_PER_TARGET_PER_WINDOW: "3",
        BORG_AUTONOMY_PROACTIVE_OUTBOUND_MAX_AUTHORIZED_TARGETS: "9",
        BORG_AUTONOMY_PROACTIVE_OUTBOUND_ALLOW_BY_CREATOR_DIRECTIVE: "false",
      },
    });

    expect(config.autonomy.proactiveOutbound).toEqual({
      enabled: true,
      maxPostsPerWindow: 4,
      maxPostsPerTargetPerWindow: 3,
      windowMs: 3_600_000,
      maxAuthorizedTargets: 9,
      allowByCreatorDirective: false,
      allowByConfig: {
        sessionIds: ["default"],
        sourceTypes: ["demo"],
      },
    });
  });

  it("loads host capabilities from the config file", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const hostCapabilities = [
      "Inputs available to me:",
      "- host-owned project tracker",
      "",
      "Output channels available now:",
      "- EmitAnswer: respond to the user",
      "- NotifyUserLater: send a user-visible follow-up",
    ].join("\n");

    writeJsonFileAtomic(join(tempDir, "config.json"), {
      host_capabilities: hostCapabilities,
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {},
    });

    expect(config.host_capabilities).toBe(hostCapabilities);
    expect(config.host_capabilities).not.toContain("Proactive outbound messaging");
  });

  it("defaults embedding batches to 32 inputs and 48,000 bytes and loads a file override", () => {
    expect(DEFAULT_CONFIG.embedding).toMatchObject({ maxBatchSize: 32, maxBatchBytes: 48_000 });
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    expect(loadConfig({ dataDir: tempDir, env: {} }).embedding).toMatchObject({
      maxBatchSize: 32,
      maxBatchBytes: 48_000,
    });
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      embedding: { maxBatchBytes: 24_000 },
    });
    const config = loadConfig({ dataDir: tempDir, env: {} });
    expect(config.embedding).toMatchObject({ maxBatchSize: 32, maxBatchBytes: 24_000 });
    expect(redactConfig(config).embedding.maxBatchBytes).toBe(24_000);
  });

  it.each([0, -1, 1.5, "48000", null, true, Infinity, NaN, Number.MAX_SAFE_INTEGER + 1])(
    "rejects invalid batch byte budget config %j",
    (maxBatchBytes) => {
      expect(configSchema.safeParse({ embedding: { maxBatchBytes } }).success).toBe(false);
    },
  );

  it("leaves the input byte cap absent by default and loads a file cap", () => {
    expect(DEFAULT_CONFIG.embedding).not.toHaveProperty("maxInputBytes");
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      embedding: { maxInputBytes: 32000 },
    });
    expect(loadConfig({ dataDir: tempDir, env: {} }).embedding.maxInputBytes).toBe(32000);
  });

  it.each(["1", "32000", " 32000 ", "0032000"])(
    "lets the input byte cap environment value %j override the file",
    (value) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      writeJsonFileAtomic(join(tempDir, "config.json"), {
        embedding: { maxInputBytes: 64000, model: "file-model" },
      });
      const config = loadConfig({
        dataDir: tempDir,
        env: { BORG_EMBEDDING_MAX_INPUT_BYTES: value },
      });
      expect(config.embedding.maxInputBytes).toBe(Number(value));
      expect(config.embedding.model).toBe("file-model");
    },
  );

  it.each([
    "",
    "  ",
    "0",
    "-1",
    "1.5",
    "32000.0",
    "32e3",
    "0x7d00",
    "+32000",
    "32000bytes",
    "Infinity",
    "NaN",
    "9007199254740992",
  ])("rejects invalid BORG_EMBEDDING_MAX_INPUT_BYTES %j with ConfigError", (value) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const load = () =>
      loadConfig({ dataDir: tempDir, env: { BORG_EMBEDDING_MAX_INPUT_BYTES: value } });
    expect(load).toThrow(ConfigError);
    expect(load).toThrow("BORG_EMBEDDING_MAX_INPUT_BYTES must be a positive integer");
  });

  it.each([0, -1, 1.5, "32000", null, true, Infinity, NaN, Number.MAX_SAFE_INTEGER + 1])(
    "rejects invalid input byte cap config %j",
    (maxInputBytes) => {
      expect(configSchema.safeParse({ embedding: { maxInputBytes } }).success).toBe(false);
    },
  );

  it("preserves arbitrary embedding provider JSON from the config file", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const provider = {
      data_collection: "deny",
      ignore: ["SiliconFlow"],
      future_option: { nested: [null, true, 1.25, "étiquette", { enabled: false }] },
    };
    writeJsonFileAtomic(join(tempDir, "config.json"), { embedding: { provider } });

    expect(loadConfig({ dataDir: tempDir, env: {} }).embedding.provider).toEqual(provider);
    expect(DEFAULT_CONFIG.embedding).not.toHaveProperty("provider");
  });

  it.each([{}, { data_collection: "deny", ignore: ["SiliconFlow"] }])(
    "replaces the complete file provider object with the env object %j",
    (provider) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      writeJsonFileAtomic(join(tempDir, "config.json"), {
        embedding: {
          model: "file-model",
          provider: { data_collection: "allow", order: ["file-provider"] },
        },
      });

      const config = loadConfig({
        dataDir: tempDir,
        env: { BORG_EMBEDDING_PROVIDER: JSON.stringify(provider) },
      });

      expect(config.embedding.provider).toEqual(provider);
      expect(config.embedding.model).toBe("file-model");
    },
  );

  it.each(["", "  ", "{", "undefined", "null", "[]", '"router"', "42", "true", "false"])(
    "rejects invalid or non-object BORG_EMBEDDING_PROVIDER %j with ConfigError",
    (provider) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      const load = () =>
        loadConfig({ dataDir: tempDir, env: { BORG_EMBEDDING_PROVIDER: provider } });

      expect(load).toThrow(ConfigError);
      expect(load).toThrow("BORG_EMBEDDING_PROVIDER must be a JSON object");
    },
  );

  it.each([null, [], "router", 42, true, new Date(0), { nested: undefined }, { nested: Infinity }])(
    "rejects non-object or non-JSON embedding provider config %j",
    (provider) => {
      expect(configSchema.safeParse({ embedding: { provider } }).success).toBe(false);
    },
  );

  it("merges config file values with environment overrides", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    writeJsonFileAtomic(join(tempDir, "config.json"), {
      embedding: {
        model: "file-model",
        dims: 2048,
      },
      anthropic: {
        models: {
          cognition: "file-cognition",
          recallExpansion: "file-recall",
          correctivePreference: "file-corrective-preference",
          sharedStateCompiler: "file-shared-state-compiler",
        },
      },
      offline: {
        curator: {
          retrievalLogRetentionDays: 60,
        },
        beliefReviser: {
          enabled: false,
          maxLlmCalls: 4,
        },
        creatorDirectiveReconciler: {
          maxFamiliesPerRun: 4,
        },
        associator: {
          maxFindingsPerRun: 2,
        },
        semanticExtractor: {
          maxEpisodesPerRun: 3,
        },
      },
      executive: {
        goalFocusThreshold: 0.4,
      },
      streamIngestion: {
        settle: {
          settleMs: 1_000,
          maxSettleMs: 10_000,
        },
        preTurnCatchup: {
          maxEntries: 12,
        },
      },
      cognition: {
        actionLifecycle: {
          archiveStaleAfterInactiveTurns: 24,
        },
      },
      generation: {
        evidenceLedger: {
          enabled: true,
          currentSessionTranscriptTokenBudget: 12_000,
          actionThreadRenderLimit: 10,
          sectionOptions: {
            current_session_transcript: {
              maxEntries: 24,
            },
            prior_session_memory: {
              maxTokens: 2_500,
            },
          },
        },
        cognition: {
          thinking: {
            enabled: false,
            budget_tokens: 2048,
          },
        },
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_EMBEDDING_MODEL: "env-model",
        BORG_EMBEDDING_DIMS: "1024",
        BORG_PERCEPTION_LLM_ENABLED: "false",
        BORG_EPISODIC_SALIENCE_GATE_ENABLED: "false",
        BORG_OFFLINE_CURATOR_RETRIEVAL_LOG_RETENTION_DAYS: "45",
        BORG_OFFLINE_BELIEF_REVISER_MAX_LLM_CALLS: "7",
        BORG_OFFLINE_CREATOR_DIRECTIVE_RECONCILER_MAX_FAMILIES_PER_RUN: "6",
        BORG_OFFLINE_CREATOR_DIRECTIVE_RECONCILER_BUDGET: "14000",
        BORG_OFFLINE_ASSOCIATOR_MAX_FINDINGS_PER_RUN: "3",
        BORG_OFFLINE_ASSOCIATOR_BUDGET: "13000",
        BORG_OFFLINE_SEMANTIC_EXTRACTOR_MAX_INPUT_TOKENS_PER_RUN: "90000",
        BORG_OFFLINE_SEMANTIC_EXTRACTOR_BUDGET: "12000",
        BORG_OFFLINE_LIVED_EXPERIENCE_DAY_SUMMARIZER_BUDGET: "123000",
        BORG_OFFLINE_OVERSEER_MAX_OUTPUT_TOKENS: "6000",
        BORG_EXECUTIVE_GOAL_FOCUS_THRESHOLD: "0.6",
        BORG_STREAM_INGESTION_PRE_TURN_CATCHUP_MAX_ENTRIES: "8",
        BORG_GENERATION_EVIDENCE_LEDGER_CURRENT_SESSION_TRANSCRIPT_TOKEN_BUDGET: "16000",
        BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_RENDER_LIMIT: "8",
        BORG_SIMILARITY_OVERRIDES: JSON.stringify({ actionThread: 0.9 }),
        BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_SOURCE_RECORD_LIMIT: "128",
        BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_SALIENCE_CLASS_RESERVED_SLOTS: "2",
        BORG_GENERATION_EVIDENCE_LEDGER_ACTION_THREAD_AUDIENCE_RESERVED_SLOTS: "3",
        BORG_GENERATION_EVIDENCE_LEDGER_FINALIZER_TARGET_TOKENS: "60000",
        BORG_GENERATION_EVIDENCE_LEDGER_FINALIZER_HARD_CAP_TOKENS: "100000",
        BORG_GENERATION_EVIDENCE_LEDGER_FINALIZER_MAX_ENTRY_TEXT_TOKENS: "900",
        BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_RECENCY_WINDOW_MS: "172800000",
        BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_CAP: "72",
        BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_DENSITY_CAP: "24",
        BORG_GENERATION_EVIDENCE_LEDGER_RECENT_LIVED_EXPERIENCE_GAP_THRESHOLD_MS: "60000",
        BORG_COGNITION_ACTION_LIFECYCLE_ARCHIVE_STALE_AFTER_INACTIVE_TURNS: "18",
        BORG_DELIBERATION_CONTRADICTION_ROUTING_ENABLED: "false",
        BORG_DELIBERATION_CONTRADICTION_ROUTING_COOLDOWN_TURNS: "3",
        BORG_STREAM_INGESTION_SETTLE_MS: "3000",
        BORG_STREAM_INGESTION_MAX_SETTLE_MS: "30000",
        BORG_GENERATION_COGNITION_THINKING_ENABLED: "true",
        BORG_GENERATION_COGNITION_THINKING_BUDGET_TOKENS: "8192",
        BORG_MAINTENANCE_OPTIMIZE_STORAGE: "false",
        BORG_MAINTENANCE_STARTUP_GRACE_MS: "1234",
        BORG_MAINTENANCE_BUSY_RETRY_BASE_MS: "2345",
        BORG_MAINTENANCE_BUSY_RETRY_MAX_MS: "3456",
        BORG_MODEL_RECALL_EXPANSION: "env-recall",
        BORG_MODEL_CORRECTIVE_PREFERENCE: "env-corrective-preference",
        BORG_MODEL_SHARED_STATE_COMPILER: "env-shared-state-compiler",
        BORG_ANTHROPIC_OAUTH_SSE_INACTIVITY_TIMEOUT_MS: "111",
        BORG_ANTHROPIC_OAUTH_SSE_FIRST_MESSAGE_EVENT_TIMEOUT_MS: "222",
        BORG_ANTHROPIC_OAUTH_SSE_MESSAGE_EVENT_GAP_TIMEOUT_MS: "333",
        BORG_ANTHROPIC_OAUTH_FETCH_HEADERS_TIMEOUT_MS: "444",
        BORG_ANTHROPIC_OAUTH_UNARY_BODY_TIMEOUT_MS: "555",
        BORG_ANTHROPIC_UNARY_CALL_TIMEOUT_MS: "666",
        BORG_ANTHROPIC_STREAMING_CALL_TIMEOUT_MS: "777",
        ANTHROPIC_API_KEY: "secret",
      },
    });

    expect(config.embedding.model).toBe("env-model");
    expect(config.embedding.dims).toBe(1024);
    expect(config.perception.llmEnabled).toBe(false);
    expect(config.episodic.salienceGateEnabled).toBe(false);
    expect(config.anthropic.auth).toBe("auto");
    expect(config.anthropic.apiKey).toBe("secret");
    expect(config.anthropic.models.cognition).toBe("file-cognition");
    expect(config.anthropic.models.recallExpansion).toBe("env-recall");
    expect(config.anthropic.models.correctivePreference).toBe("env-corrective-preference");
    expect(config.anthropic.models.sharedStateCompiler).toBe("env-shared-state-compiler");
    expect(config.anthropic.oauthSseInactivityTimeoutMs).toBe(111);
    expect(config.anthropic.oauthSseFirstMessageEventTimeoutMs).toBe(222);
    expect(config.anthropic.oauthSseMessageEventGapTimeoutMs).toBe(333);
    expect(config.anthropic.oauthFetchHeadersTimeoutMs).toBe(444);
    expect(config.anthropic.oauthUnaryBodyTimeoutMs).toBe(555);
    expect(config.anthropic.unaryCallTimeoutMs).toBe(666);
    expect(config.anthropic.streamingCallTimeoutMs).toBe(777);
    expect(config.executive.goalFocusThreshold).toBe(0.6);
    expect(config.streamIngestion.settle).toEqual({
      settleMs: 3000,
      maxSettleMs: 30000,
    });
    expect(config.streamIngestion.preTurnCatchup.maxEntries).toBe(8);
    expect(config.deliberation.contradictionRouting).toEqual({
      enabled: false,
      cooldownTurns: 3,
    });
    expect(config.commitments.enforce).toEqual({
      regenerateBeforeSuppress: true,
      rewriteOnViolation: false,
    });
    expect(config.generation.postGenerationGuards.commitment.mode).toBe("enforce");
    expect(config.generation.postGenerationGuards.closurePressure.mode).toBe("enforce");
    expect(config.generation.evidenceLedger.enabled).toBe(true);
    expect(config.generation.evidenceLedger.currentSessionTranscriptTokenBudget).toBe(16_000);
    expect(config.generation.evidenceLedger.actionThreadRenderLimit).toBe(8);
    expect(similarityThresholds(config).actionThread).toBe(0.9);
    expect(config.generation.evidenceLedger.actionThreadSourceRecordLimit).toBe(128);
    expect(config.generation.evidenceLedger.actionThreadSalienceClassReservedSlots).toBe(2);
    expect(config.generation.evidenceLedger.actionThreadAudienceReservedSlots).toBe(3);
    expect(config.generation.evidenceLedger.finalizerTargetTokens).toBe(60_000);
    expect(config.generation.evidenceLedger.finalizerHardCapTokens).toBe(100_000);
    expect(config.generation.evidenceLedger.finalizerMaxEntryTextTokens).toBe(900);
    expect(config.generation.evidenceLedger.recentLivedExperience).toEqual({
      recencyWindowMs: 172_800_000,
      cap: 72,
      densityCap: 24,
      gapThresholdMs: 60_000,
    });
    expect(config.generation.evidenceLedger.decisionArtifact).toMatchObject({
      maxActiveEntries: 40,
      maxLiveEntriesPerKey: 2,
      renderMaxEntries: 40,
      renderLockedCap: 14,
    });
    expect(config.generation.evidenceLedger.sectionOptions).toEqual({
      current_session_transcript: {
        maxEntries: 24,
      },
      prior_session_memory: {
        maxTokens: 2_500,
      },
    });
    expect(config.generation.cognition.thinking).toEqual({
      enabled: true,
      mode: "adaptive",
      effort: "high",
      budget_tokens: 8192,
    });
    expect(config.maintenance.optimizeStorage).toBe(false);
    expect(config.maintenance.startupGraceMs).toBe(1234);
    expect(config.maintenance.busyRetryBaseMs).toBe(2345);
    expect(config.maintenance.busyRetryMaxMs).toBe(3456);
    expect(config.cognition.actionLifecycle.archiveStaleAfterInactiveTurns).toBe(18);
    expect(config.offline.curator.retrievalLogRetentionDays).toBe(45);
    expect(config.offline.beliefReviser.maxLlmCalls).toBe(7);
    expect(config.offline.creatorDirectiveReconciler.maxFamiliesPerRun).toBe(6);
    expect(config.offline.creatorDirectiveReconciler.budget).toBe(14_000);
    expect(config.offline.associator.maxFindingsPerRun).toBe(3);
    expect(config.offline.associator.budget).toBe(13_000);
    expect(config.offline.semanticExtractor.maxEpisodesPerRun).toBe(3);
    expect(config.offline.semanticExtractor.maxInputTokensPerRun).toBe(90_000);
    expect(config.offline.semanticExtractor.budget).toBe(12_000);
    expect(config.offline.livedExperienceDaySummarizer.budget).toBe(123_000);
    expect(config.offline.overseer.maxOutputTokens).toBe(6_000);
  });

  it("accepts post-generation guard simple modes", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    writeJsonFileAtomic(join(tempDir, "config.json"), {
      generation: {
        postGenerationGuards: {
          commitment: {
            mode: "enforce",
          },
          closurePressure: {
            mode: "shadow",
          },
        },
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {},
    });

    expect(config.generation.postGenerationGuards.commitment.mode).toBe("enforce");
    expect(config.generation.postGenerationGuards.closurePressure.mode).toBe("shadow");
  });

  it("accepts commitment enforce guard options", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    writeJsonFileAtomic(join(tempDir, "config.json"), {
      commitments: {
        enforce: {
          rewriteOnViolation: true,
        },
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {},
    });

    expect(config.commitments.enforce).toEqual({
      regenerateBeforeSuppress: true,
      rewriteOnViolation: true,
    });
  });

  it("defaults recall expansion to the dedicated Haiku slot", () => {
    expect(DEFAULT_CONFIG.anthropic.models).toEqual({
      cognition: OPUS_56_MODEL,
      background: OPUS_56_MODEL,
      extraction: OPUS_56_MODEL,
      recallExpansion: "claude-haiku-5-5",
      correctivePreference: SONNET_56_MODEL,
      sharedStateCompiler: SONNET_56_MODEL,
      creatorDirective: SONNET_56_MODEL,
      imagePerception: "claude-haiku-5-5",
    });
  });

  it("defaults corrective preferences to Sonnet independently of recall expansion overrides", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: { BORG_MODEL_RECALL_EXPANSION: "custom-recall" },
    });

    expect(config.anthropic.models.correctivePreference).toBe(SONNET_56_MODEL);
    expect(config.anthropic.models.recallExpansion).toBe("custom-recall");
  });

  it("keeps pre-turn extraction optional and loads its file and environment overrides", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    const omitted = loadConfig({
      dataDir: tempDir,
      env: { BORG_MODEL_RECALL_EXPANSION: "custom-recall" },
    });
    expect(omitted.anthropic.models.preTurnExtraction).toBeUndefined();
    expect(omitted.anthropic.models.recallExpansion).toBe("custom-recall");
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      anthropic: { models: { preTurnExtraction: "file-pre-turn" } },
    });
    expect(loadConfig({ dataDir: tempDir, env: {} }).anthropic.models.preTurnExtraction).toBe(
      "file-pre-turn",
    );
    expect(
      loadConfig({ dataDir: tempDir, env: { BORG_MODEL_PRE_TURN_EXTRACTION: "env-pre-turn" } })
        .anthropic.models.preTurnExtraction,
    ).toBe("env-pre-turn");
    expect(() =>
      configSchema.parse({ anthropic: { models: { preTurnExtraction: "" } } }),
    ).toThrow();
  });

  it("defaults shared-state compilation to Sonnet independently of recall expansion overrides", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: { BORG_MODEL_RECALL_EXPANSION: "custom-recall" },
    });

    expect(config.anthropic.models.sharedStateCompiler).toBe(SONNET_56_MODEL);
    expect(config.anthropic.models.recallExpansion).toBe("custom-recall");
  });

  it("loads the shared-state compiler model from the config file", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      anthropic: { models: { sharedStateCompiler: "file-shared-state-compiler" } },
    });

    const config = loadConfig({ dataDir: tempDir, env: {} });

    expect(config.anthropic.models.sharedStateCompiler).toBe("file-shared-state-compiler");
    expect(config.anthropic.models.recallExpansion).toBe("claude-haiku-5-5");
  });

  it("requires an api key when anthropic auth mode is api-key", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: {
          BORG_ANTHROPIC_AUTH: "api-key",
        },
      }),
    ).toThrow(ConfigError);
  });

  it("throws config errors for invalid numeric environment values", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: {
          BORG_EMBEDDING_DIMS: "nope",
        },
      }),
    ).toThrow(ConfigError);
  });

  it("loads maintenance process lists and token budgets from the environment", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_MAINTENANCE_LIGHT_PROCESSES: " consolidator, curator ",
        BORG_MAINTENANCE_HEAVY_PROCESSES: "review-resolver,belief-reviser",
        BORG_MAINTENANCE_LIGHT_BUDGET: "1200",
        BORG_MAINTENANCE_HEAVY_BUDGET: "3400",
        BORG_OFFLINE_REVIEW_RESOLVER_BUDGET: "560",
        BORG_OFFLINE_REVIEW_RESOLVER_MAX_ITEMS_PER_PASS: "16",
        BORG_OFFLINE_REVIEW_RESOLVER_AUTONOMOUS: "true",
        BORG_OFFLINE_REVIEW_RESOLVER_MAX_NEEDS_MANUAL_ATTEMPTS: "2",
      },
    });

    expect(config.maintenance.lightProcesses).toEqual(["consolidator", "curator"]);
    expect(config.maintenance.heavyProcesses).toEqual(["review-resolver", "belief-reviser"]);
    expect(config.maintenance.lightBudget).toBe(1_200);
    expect(config.maintenance.heavyBudget).toBe(3_400);
    expect(config.offline.reviewResolver.budget).toBe(560);
    expect(config.offline.reviewResolver.maxItemsPerPass).toBe(16);
    expect(config.offline.reviewResolver.autonomous).toBe(true);
    expect(config.offline.reviewResolver.maxNeedsManualAttempts).toBe(2);
  });

  it("allows cadence overlap with independent process overrides and validates refusal backoff", () => {
    const config = configSchema.parse({
      maintenance: {
        lightProcesses: ["review-resolver"],
        heavyProcesses: ["review-resolver"],
      },
    });
    expect(config.maintenance.processOverrides).toEqual({
      light: { "review-resolver": { params: { maxItemsPerPass: 3 } } },
      heavy: {},
    });
    expect(config.offline.ruminator).toMatchObject({
      maxConsecutiveRefusals: 3,
      refusalBackoffDays: 7,
    });
    expect(() =>
      configSchema.parse({
        maintenance: { lightProcesses: ["review-resolver", "review-resolver"] },
      }),
    ).toThrow();
    expect(() =>
      configSchema.parse({
        maintenance: { processOverrides: { light: { "review-resolver": { budget: 0 } } } },
      }),
    ).toThrow();
    for (const ruminator of [
      { maxConsecutiveRefusals: 0 },
      { maxConsecutiveRefusals: 1.5 },
      { refusalBackoffDays: 0 },
    ]) {
      expect(() => configSchema.parse({ offline: { ruminator } })).toThrow();
    }
  });

  it.each([
    { light: { curator: { params: { custom: true } } }, expectedCut: 3 },
    { light: { "review-resolver": { budget: 100 } }, expectedCut: 3 },
    { light: { "review-resolver": { params: { custom: true } } }, expectedCut: 3 },
    { light: { "review-resolver": { params: { maxItemsPerPass: 5 } } }, expectedCut: 5 },
  ])(
    "merges production cadence defaults with partial overrides: $light",
    ({ light, expectedCut }) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      writeJsonFileAtomic(join(tempDir, "config.json"), {
        maintenance: { processOverrides: { light, heavy: { "review-resolver": { budget: 200 } } } },
      });
      const config = loadConfig({ dataDir: tempDir, env: {} });
      expect(config.maintenance.processOverrides.light).toMatchObject(light);
      expect(
        config.maintenance.processOverrides.light["review-resolver"]?.params?.maxItemsPerPass,
      ).toBe(expectedCut);
      expect(config.maintenance.processOverrides.heavy).toEqual({
        "review-resolver": { budget: 200 },
      });
    },
  );

  it.each(["light", "heavy"] as const)(
    "rejects invalid review-resolver cuts through the production loader for %s",
    (cadence) => {
      const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
      tempDirs.push(tempDir);
      for (const maxItemsPerPass of ["bad", "3", 0, -1, 1.5, null, true]) {
        writeJsonFileAtomic(join(tempDir, "config.json"), {
          maintenance: {
            processOverrides: {
              [cadence]: { "review-resolver": { params: { maxItemsPerPass } } },
            },
          },
        });
        expect(() => loadConfig({ dataDir: tempDir, env: {} })).toThrow(ConfigError);
      }
      writeJsonFileAtomic(join(tempDir, "config.json"), {
        maintenance: {
          processOverrides: {
            [cadence]: { "review-resolver": { params: { maxItemsPerPass: 5 } } },
          },
        },
      });
      expect(
        loadConfig({ dataDir: tempDir, env: {} }).maintenance.processOverrides[cadence][
          "review-resolver"
        ]?.params?.maxItemsPerPass,
      ).toBe(5);
    },
  );

  it("defaults review resolver autonomous mode off", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({ dataDir: tempDir, env: {} });

    expect(config.offline.reviewResolver.autonomous).toBe(false);
    expect(config.offline.reviewResolver.maxNeedsManualAttempts).toBe(3);
  });

  it.each([
    ["BORG_MAINTENANCE_LIGHT_BUDGET", "0"],
    ["BORG_MAINTENANCE_HEAVY_BUDGET", "-1"],
    ["BORG_OFFLINE_REVIEW_RESOLVER_BUDGET", "1.5"],
    ["BORG_OFFLINE_REVIEW_RESOLVER_MAX_ITEMS_PER_PASS", "0"],
    ["BORG_OFFLINE_REVIEW_RESOLVER_MAX_NEEDS_MANUAL_ATTEMPTS", "-2"],
  ])("rejects invalid positive integer budget %s=%s", (name, value) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() => loadConfig({ dataDir: tempDir, env: { [name]: value } })).toThrow(ConfigError);
  });

  it.each([
    ["unknown process", "consolidator,not-a-process"],
    ["blank entry", "consolidator,,curator"],
    ["leading blank", ",consolidator"],
    ["trailing blank", "consolidator,"],
    ["empty list", "   "],
    ["duplicate process", "consolidator,consolidator"],
  ])("rejects a maintenance CSV with %s", (_label, value) => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: { BORG_MAINTENANCE_LIGHT_PROCESSES: value },
      }),
    ).toThrow(ConfigError);
  });

  it("accepts negative and zero env numbers when the schema allows them", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        BORG_AUTONOMY_CONDITION_MOOD_VALENCE_DROP_THRESHOLD: "-0.5",
        BORG_OFFLINE_CURATOR_ARCHIVE_MIN_HEAT: "0",
        BORG_AUTONOMY_CONDITION_OPEN_QUESTION_URGENCY_BUMP_THRESHOLD: "0",
      },
    });

    expect(config.autonomy.conditions.moodValenceDrop.threshold).toBe(-0.5);
    expect(config.offline.curator.archiveMinHeat).toBe(0);
    expect(config.autonomy.conditions.openQuestionUrgencyBump.threshold).toBe(0);
  });

  it("rejects non-finite env numbers", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: {
          BORG_OFFLINE_CURATOR_ARCHIVE_MIN_HEAT: "NaN",
        },
      }),
    ).toThrow(ConfigError);
  });

  it("rejects reflector confidence ceilings above the hard cap", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    expect(() =>
      loadConfig({
        dataDir: tempDir,
        env: {
          BORG_OFFLINE_REFLECTOR_CEILING_CONFIDENCE: "0.9",
        },
      }),
    ).toThrow(ConfigError);
  });

  it("wraps invalid config file JSON in a typed config error", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);

    const configPath = join(tempDir, "config.json");
    writeFileSync(configPath, '{"broken"', "utf8");

    try {
      loadConfig({
        dataDir: tempDir,
        env: {},
      });
      expect.unreachable("loadConfig should have thrown");
    } catch (error) {
      expect(error).toBeInstanceOf(ConfigError);
      expect((error as ConfigError).code).toBe("CONFIG_FILE_INVALID");
      expect((error as ConfigError).message).toContain(configPath);
    }
  });

  it("redacts secrets for display", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
    tempDirs.push(tempDir);
    writeJsonFileAtomic(join(tempDir, "config.json"), {
      internalIdentifierGuard: {
        substratePrivilegedSourceTypes: ["claude_code"],
      },
    });

    const config = loadConfig({
      dataDir: tempDir,
      env: {
        ANTHROPIC_API_KEY: "secret",
        BORG_EMBEDDING_API_KEY: "embedding-secret",
        BORG_EMBEDDING_MAX_INPUT_BYTES: "32000",
        BORG_EMBEDDING_PROVIDER: '{"data_collection":"deny","ignore":["SiliconFlow"]}',
      },
    });

    expect(redactConfig(config)).toMatchObject({
      frameAnomaly: {
        peerChannelSourceTypes: ["kira"],
      },
      internalIdentifierGuard: {
        substratePrivilegedSourceTypes: ["claude_code"],
      },
      embedding: {
        apiKey: "[REDACTED]",
        provider: { data_collection: "deny", ignore: ["SiliconFlow"] },
        maxInputBytes: 32000,
      },
      anthropic: {
        apiKey: "[REDACTED]",
      },
    });
  });
});
