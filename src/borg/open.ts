import { EntityRepository } from "../memory/commitments/repository.js";
import { ReflectionIntervalRepository } from "../autonomy/reflection-interval.js";
import { createScheduledReflectionTrigger } from "../autonomy/triggers/scheduled-reflection.js";
import { FailureReportTracker } from "../util/failure-reports.js";
import { logSimilarityProfile } from "../config/similarity.js";
import {
  requireEmbeddingClientProfile,
  acquireEmbeddingBankAccess,
  assertBankNotFenced,
  assertEmbeddingProfilesMatch,
  guardBankEmbeddingProfile,
} from "../embeddings/bank-profile.js";
// Borg.open composition root: orders storage, repositories, tools, offline work, turns, and autonomy.
import { AgentDeliveryRepository } from "../cognition/ingestion/agent-deliveries.js";
import { TaskEventService } from "../cognition/ingestion/task-events.js";

import { SystemClock } from "../util/clock.js";
import {
  AttachmentBlobStore,
  AttachmentRepository,
  AttachmentService,
  ImageAttachmentLifecycleService,
  ImagePerceptionService,
} from "../attachments/index.js";
import { SessionLock } from "../cognition/index.js";
import {
  ChatResponseBacklogPrefixBuilder,
  ChatResponseCatchUpWorker,
  ChatResponseWatermarkCoordinator,
  BacklogTerminalService,
  MessageEnqueuer,
  type ChatResponseCatchUpWorkerConfig,
} from "../cognition/ingestion/index.js";
import { traceEmbeddingCallFailures } from "../tracing/provider-call-trace.js";
import { compositeTracer, createTurnTracer } from "../tracing/tracer.js";
import type { LanceDbStore } from "../storage/lancedb/index.js";
import type { SqliteDatabase } from "../storage/sqlite/index.js";
import {
  StreamEntryIndexRepository,
  StreamReader,
  StreamWatermarkRepository,
} from "../stream/index.js";
import { createOutboundPostTool } from "../tools/index.js";
import { createRecordIdResolver } from "../tools/record-id-resolver.js";
import { RecordCorrectionService } from "../memory/lifecycle-ops/correct-record.js";
import {
  AutonomousOutboundPolicy,
  MessageConnectorRegistry,
  OutboundDelivery,
  runDirectedOutboundTurn,
} from "../outbound/index.js";
import { withDerivedOutboundCapabilities } from "../cognition/prompts/host-capabilities.js";
import { buildAutonomyScheduler } from "./autonomy-setup.js";
import { buildMaintenanceScheduler } from "./maintenance-setup.js";
import { createEmbeddingClient, createLazyLlmClient, createLlmFactory } from "./clients.js";
import { buildStreamIngestionCoordinator } from "./ingestion-setup.js";
import { closeBestEffort } from "./lifecycle.js";
import { buildOfflineSetup } from "./offline-setup.js";
import { backfillSessionStreamEntryIndexAndAttachments } from "./reconciliation.js";
import { buildBorgRepositories } from "./repositories.js";
import {
  openBorgLanceTables,
  openBorgStorage,
  resolveBorgConfig,
  type BorgLanceTables,
} from "./storage-setup.js";
import { buildToolDispatcher } from "./tools-setup.js";
import { buildTurnOrchestrator } from "./turn-setup.js";
import { ClosingPageSourcesRepository } from "../cognition/persistence/closing-page-sources.js";
import type { BorgDependencies, BorgOpenOptions } from "./types.js";
import type { SessionId } from "../util/ids.js";
import { createActivityFacade } from "./facade.js";

const CHAT_RESPONSE_CATCH_UP_BACKOFF_CONFIG = {
  backoffBaseMs: 1_000,
  maxBackoffMs: 60_000,
} satisfies Pick<ChatResponseCatchUpWorkerConfig, "backoffBaseMs" | "maxBackoffMs">;

export async function openBorgDependencies(
  options: BorgOpenOptions = {},
): Promise<BorgDependencies> {
  const clock = options.clock ?? new SystemClock();
  const startedAt = clock.now();
  let sqlite: SqliteDatabase | undefined;
  let lance: LanceDbStore | undefined;
  let releaseEmbeddingBankAccess: (() => Promise<void>) | undefined;
  const pendingStartupTasks: Promise<unknown>[] = [];
  const failureReports = new FailureReportTracker("Borg stream diagnostic");
  let catchUpWorker: ChatResponseCatchUpWorker | undefined;

  try {
    const resolvedConfig = resolveBorgConfig(options);
    assertBankNotFenced(resolvedConfig.dataDir);
    const providerEmbeddingClient =
      options.embeddingClient ?? createEmbeddingClient(resolvedConfig);
    const effectiveEmbeddingProfile = requireEmbeddingClientProfile(providerEmbeddingClient);
    if (options.embeddingProfile !== undefined)
      assertEmbeddingProfilesMatch(effectiveEmbeddingProfile, options.embeddingProfile);
    if (options.embeddingDimensions !== undefined)
      assertEmbeddingProfilesMatch(effectiveEmbeddingProfile, {
        ...effectiveEmbeddingProfile,
        dimensions: options.embeddingDimensions,
      });
    releaseEmbeddingBankAccess = await acquireEmbeddingBankAccess(resolvedConfig.dataDir);
    await guardBankEmbeddingProfile(resolvedConfig.dataDir, effectiveEmbeddingProfile);
    const outboundConnectorRegistry = new MessageConnectorRegistry(
      options.outboundConnectors ?? [],
    );
    const config = {
      ...resolvedConfig,
      embedding: {
        ...resolvedConfig.embedding,
        model: effectiveEmbeddingProfile.model,
        dims: effectiveEmbeddingProfile.dimensions,
      },
      host_capabilities: withDerivedOutboundCapabilities({
        hostCapabilities: resolvedConfig.host_capabilities,
        outboundSourceTypes: outboundConnectorRegistry.sourceTypes(),
      }),
    };
    logSimilarityProfile(config, "borg open");
    const tracer = compositeTracer([
      createTurnTracer({
        tracerPath: options.tracerPath,
        env: options.env ?? process.env,
        clock,
      }),
      options.tracer,
    ]);
    const embeddingClient = traceEmbeddingCallFailures(providerEmbeddingClient, tracer);
    const storage = openBorgStorage(config);
    sqlite = storage.sqlite;
    lance = storage.lance;
    const tables: BorgLanceTables = await openBorgLanceTables({
      lance,
      embeddingDimensions: effectiveEmbeddingProfile.dimensions,
    });
    const attachmentRepository = new AttachmentRepository(sqlite);
    const entryIndex = new StreamEntryIndexRepository({
      entityRepository: new EntityRepository({ db: sqlite }),
      db: sqlite,
      dataDir: config.dataDir,
    });
    const imageAttachmentLifecycleService = new ImageAttachmentLifecycleService({
      db: sqlite,
      attachmentRepository,
      tracer,
    });
    const attachmentService = new AttachmentService({
      repository: attachmentRepository,
      blobStore: new AttachmentBlobStore(config.dataDir),
      config: config.attachments,
      entryIndex,
      createStreamReader: (sessionId) =>
        new StreamReader({
          dataDir: config.dataDir,
          sessionId,
          entryIndex,
        }),
      lifecycle: imageAttachmentLifecycleService,
      tracer,
    });
    const llmFactory = createLlmFactory(
      config,
      options.llmClient,
      options.env,
      clock,
      attachmentService,
      tracer,
    );
    const lazyLlmClient = createLazyLlmClient(llmFactory);
    const onStreamAppend: NonNullable<BorgOpenOptions["onStreamAppend"]> = (entries) => {
      try {
        options.onStreamAppend?.(entries);
      } finally {
        catchUpWorker?.onAppend(entries);
      }
    };
    const repositories = await buildBorgRepositories({
      startedAt,
      failureReports,
      pendingStartupTasks,
      config,
      sqlite,
      episodesTable: tables.episodesTable,
      semanticNodesTable: tables.semanticNodesTable,
      openQuestionsTable: tables.openQuestionsTable,
      skillsTable: tables.skillsTable,
      actionRecordsTable: tables.actionRecordsTable,
      imagePerceptionsTable: tables.imagePerceptionsTable,
      observedEventsTable: tables.observedEventsTable,
      embeddingClient,
      llmClient: lazyLlmClient,
      clock,
      tracer,
      attachmentRepository,
      entryIndex,
      onStreamAppend,
    });
    const imagePerceptionService = new ImagePerceptionService({
      repository: repositories.imagePerceptionRepository,
      attachmentRepository,
      llmClient: lazyLlmClient,
      embeddingClient,
      model: config.anthropic.models.imagePerception,
      promptVersion: config.attachments.perceptionPromptVersion,
      clock,
      tracer,
    });
    const sessionLock = new SessionLock({
      dataDir: config.dataDir,
    });
    const streamWatermarkRepository = new StreamWatermarkRepository({
      db: sqlite,
      clock,
    });
    const reflectionConfig = config.autonomy.triggers.scheduledReflection;
    const reflectionIntervalRepository = new ReflectionIntervalRepository({ db: sqlite, clock });
    const scheduledReflection = createScheduledReflectionTrigger({
      watermarkRepository: streamWatermarkRepository,
      intervalMs: reflectionConfig.intervalMs,
      intervalControl: {
        ...reflectionConfig,
        enabled: config.autonomy.enabled && reflectionConfig.enabled,
        repository: reflectionIntervalRepository,
      },
      clock,
    });
    // The scheduler runs the orchestrator, so the tools and orchestrator read
    // its live snapshot through this ref after both have been composed.
    const autonomySchedulerRef: {
      current: ReturnType<typeof buildAutonomyScheduler> | null;
    } = { current: null };
    const chatResponseWatermarkCoordinator = new ChatResponseWatermarkCoordinator({
      watermarkRepository: streamWatermarkRepository,
      entryIndex: repositories.entryIndex,
    });
    const recordIdResolver = createRecordIdResolver(sqlite);
    const recordCorrections = new RecordCorrectionService({ ...repositories, tracer });
    const toolDispatcher = buildToolDispatcher({
      db: sqlite,
      recordIdResolver,
      recordCorrections,
      recordEvidenceReader: {
        episodicRepository: repositories.episodicRepository,
        semanticNodeRepository: repositories.semanticNodeRepository,
        identityEventRepository: repositories.identityEventRepository,
        tracer,
      },
      toolTimeouts: config.tools,
      budgetTracer: tracer,
      loadSignals: (call) => {
        const state = embeddingClient.requestState?.();
        return {
          maintenanceActive: offline.maintenanceOrchestrator.getActivePassStartedAt() !== null,
          embeddingRetryAt: state?.retryAt,
          embeddingRequestStartedAt: state?.oldestRequestStartedAt,
          // A turn owns its own session lock. Only preparation observes it as contention.
          sessionBusy: call.turnId === undefined && sessionLock.isHeld(call.sessionId),
        };
      },
      dataDir: config.dataDir,
      entryIndex: repositories.entryIndex,
      sessionsRepository: repositories.sessionsRepository,
      sourceStreamAudienceDisclosureResolver: repositories.sourceStreamAudienceDisclosureResolver,
      retrievalPipeline: repositories.retrievalPipeline,
      episodicRepository: repositories.episodicRepository,
      semanticNodeRepository: repositories.semanticNodeRepository,
      semanticEdgeRepository: repositories.semanticEdgeRepository,
      semanticGraph: repositories.semanticGraph,
      commitmentRepository: repositories.commitmentRepository,
      entityRepository: repositories.entityRepository,
      observedEventRepository: repositories.observedEventRepository,
      selfDecisionRepository: repositories.selfDecisionRepository,
      goalsRepository: repositories.goalsRepository,
      executiveStepsRepository: repositories.executiveStepsRepository,
      openQuestionsRepository: repositories.openQuestionsRepository,
      actionRepository: repositories.actionRepository,
      identityService: repositories.identityService,
      skillRepository: repositories.skillRepository,
      trainOfThoughtRepository: repositories.trainOfThoughtRepository,
      scheduledWakesRepository: repositories.scheduledWakesRepository,
      reflectionInterval: {
        repository: reflectionIntervalRepository,
        minIntervalMs: reflectionConfig.minIntervalMs,
        maxIntervalMs: reflectionConfig.maxIntervalMs,
        wakeBudget: config.autonomy,
        describeInterval: () =>
          autonomySchedulerRef.current?.describeReflectionInterval() ??
          scheduledReflection.describeInterval(),
      },
      promptSurfaceHistoryRepository: repositories.promptSurfaceHistoryRepository,
      createStreamWriter: repositories.createStreamWriter,
      clock,
      tracer,
    });
    const outboundDelivery = new OutboundDelivery({
      connectorRegistry: outboundConnectorRegistry,
      createStreamWriter: repositories.createStreamWriter,
      clock,
    });
    const autonomousOutboundPolicy = new AutonomousOutboundPolicy({
      config: config.autonomy.proactiveOutbound,
      sessionsRepository: repositories.sessionsRepository,
      creatorDirectiveRepository: repositories.creatorDirectiveRepository,
      createStreamReader: (sessionId) =>
        new StreamReader({
          dataDir: config.dataDir,
          sessionId,
          entryIndex,
        }),
      transportSourceTypes: outboundConnectorRegistry.sourceTypes(),
      clock,
    });
    const offline = buildOfflineSetup({
      config,
      sqlite,
      clock,
      embeddingClient,
      lazyLlmClient,
      entryIndex: repositories.entryIndex,
      sourceStreamAudienceDisclosureResolver: repositories.sourceStreamAudienceDisclosureResolver,
      episodicRepository: repositories.episodicRepository,
      semanticNodeRepository: repositories.semanticNodeRepository,
      semanticEdgeRepository: repositories.semanticEdgeRepository,
      semanticBeliefDependencyRepository: repositories.semanticBeliefDependencyRepository,
      semanticReviewService: repositories.semanticReviewService,
      reviewQueueRepository: repositories.reviewQueueRepository,
      identityService: repositories.identityService,
      identityEventRepository: repositories.identityEventRepository,
      valuesRepository: repositories.valuesRepository,
      goalsRepository: repositories.goalsRepository,
      traitsRepository: repositories.traitsRepository,
      autobiographicalRepository: repositories.autobiographicalRepository,
      growthMarkersRepository: repositories.growthMarkersRepository,
      openQuestionsRepository: repositories.openQuestionsRepository,
      moodRepository: repositories.moodRepository,
      activityRepository: repositories.activityRepository,
      selfDecisionRepository: repositories.selfDecisionRepository,
      livedExperienceDaySummaryRepository: repositories.livedExperienceDaySummaryRepository,
      actionRepository: repositories.actionRepository,
      socialRepository: repositories.socialRepository,
      entityRepository: repositories.entityRepository,
      relationalSlotRepository: repositories.relationalSlotRepository,
      commitmentRepository: repositories.commitmentRepository,
      creatorDirectiveRepository: repositories.creatorDirectiveRepository,
      skillRepository: repositories.skillRepository,
      proceduralEvidenceRepository: repositories.proceduralEvidenceRepository,
      workingMemoryStore: repositories.workingMemoryStore,
      retrievalPipeline: repositories.retrievalPipeline,
      createStreamWriter: repositories.createStreamWriter,
      tracer,
    });
    const streamIngestionCoordinator = buildStreamIngestionCoordinator({
      enabled: options.liveExtraction ?? true,
      config,
      episodicRepository: repositories.episodicRepository,
      embeddingClient,
      lazyLlmClient,
      entityRepository: repositories.entityRepository,
      commitmentRepository: repositories.commitmentRepository,
      sourceStreamAudienceDisclosureResolver: repositories.sourceStreamAudienceDisclosureResolver,
      identityService: repositories.identityService,
      identityEventRepository: repositories.identityEventRepository,
      relationalSlotRepository: repositories.relationalSlotRepository,
      workingMemoryStore: repositories.workingMemoryStore,
      entryIndex: repositories.entryIndex,
      streamWatermarkRepository,
      chatResponseWatermarkCoordinator,
      createStreamWriter: repositories.createStreamWriter,
      ...(options.liveCommitmentExtraction === true
        ? {
            correctivePreferenceExtraction: {
              budget: options.liveCommitmentExtractionBudget ?? null,
            },
          }
        : {}),
      tracer,
      clock,
    });
    const repairSessionStreamEntryIndex = (sessionId: SessionId) =>
      backfillSessionStreamEntryIndexAndAttachments({
        dataDir: config.dataDir,
        sessionId,
        entryIndex: repositories.entryIndex,
        attachmentRepository,
      });
    const backlogTerminalService = new BacklogTerminalService({
      dataDir: config.dataDir,
      entryIndex: repositories.entryIndex,
      createStreamReader: (sessionId) =>
        new StreamReader({
          dataDir: config.dataDir,
          sessionId,
          entryIndex: repositories.entryIndex,
        }),
      createStreamWriter: repositories.createStreamWriter,
      coordinator: chatResponseWatermarkCoordinator,
      ...(streamIngestionCoordinator === undefined ? {} : { streamIngestionCoordinator }),
      ...(options.inbox?.onTerminalCommitted === undefined
        ? {}
        : { onTerminalCommitted: options.inbox.onTerminalCommitted }),
    });
    const taskEventService = new TaskEventService({
      dataDir: config.dataDir,
      entryIndex: repositories.entryIndex,
      repairSessionStreamEntryIndex,
      createStreamWriter: repositories.createStreamWriter,
    });
    const agentDeliveries = new AgentDeliveryRepository({
      db: sqlite,
      clock,
      onAvailable: options.inbox?.onDeliveryAvailable,
    });
    const messageEnqueuer = new MessageEnqueuer({
      sessionsRepository: repositories.sessionsRepository,
      entityRepository: repositories.entityRepository,
      activityRepository: repositories.activityRepository,
      attachmentService,
      imagePerceptionService,
      entryIndex: repositories.entryIndex,
      createReceiptStreamWriter: repositories.createNonNotifyingStreamWriter,
      repairSessionStreamEntryIndex,
      isDuplicatePendingResponse: (record) => {
        if (record.receipt_pending === true) {
          return true;
        }

        if (record.kind !== "user_msg" || record.turn_id !== null || record.entry_index === null) {
          return false;
        }

        const watermark = chatResponseWatermarkCoordinator.getWatermark(record.session_id);

        if (watermark === null) {
          return true;
        }

        return (
          record.entry_index >
          chatResponseWatermarkCoordinator.cursorEntryIndex(
            record.session_id,
            watermark,
            "duplicate response watermark",
          )
        );
      },
      onReceiptReady: (event) => {
        try {
          if (event.entries.length > 0) {
            options.onStreamAppend?.(event.entries);
          }
        } catch (error) {
          console.error("Stream append observer failed", {
            sessionId: event.sessionId,
            entryIds: event.entries.map((entry) => entry.id),
            cause: error instanceof Error ? error.message : String(error),
          });
        } finally {
          catchUpWorker?.onPendingSession(
            event.sessionId,
            event.pendingAt,
            event.entries.find((entry) => entry.kind === "user_msg")?.id,
          );
        }
      },
      clock,
    });
    const turnOrchestrator = buildTurnOrchestrator({
      closingPageSourcesRepository: new ClosingPageSourcesRepository(sqlite),
      recordIdResolver,
      recordCorrections,
      recordEvidenceReader: {
        episodicRepository: repositories.episodicRepository,
        semanticNodeRepository: repositories.semanticNodeRepository,
        identityEventRepository: repositories.identityEventRepository,
        tracer,
      },
      config,
      retrievalPipeline: repositories.retrievalPipeline,
      embeddingClient,
      episodicRepository: repositories.episodicRepository,
      semanticNodeRepository: repositories.semanticNodeRepository,
      entityRepository: repositories.entityRepository,
      commitmentRepository: repositories.commitmentRepository,
      sourceStreamAudienceDisclosureResolver: repositories.sourceStreamAudienceDisclosureResolver,
      creatorDirectiveRepository: repositories.creatorDirectiveRepository,
      sharedStateRepository: repositories.sharedStateRepository,
      operatorAttentionRepository: repositories.operatorAttentionRepository,
      activityRepository: repositories.activityRepository,
      livedExperienceDaySummaryRepository: repositories.livedExperienceDaySummaryRepository,
      selfDecisionRepository: repositories.selfDecisionRepository,
      trainOfThoughtRepository: repositories.trainOfThoughtRepository,
      observedEventRepository: repositories.observedEventRepository,
      reviewQueueRepository: repositories.reviewQueueRepository,
      identityService: repositories.identityService,
      valuesRepository: repositories.valuesRepository,
      goalsRepository: repositories.goalsRepository,
      traitsRepository: repositories.traitsRepository,
      autobiographicalRepository: repositories.autobiographicalRepository,
      growthMarkersRepository: repositories.growthMarkersRepository,
      openQuestionsRepository: repositories.openQuestionsRepository,
      executiveStepsRepository: repositories.executiveStepsRepository,
      moodRepository: repositories.moodRepository,
      actionRepository: repositories.actionRepository,
      socialRepository: repositories.socialRepository,
      skillRepository: repositories.skillRepository,
      proceduralEvidenceRepository: repositories.proceduralEvidenceRepository,
      relationalSlotRepository: repositories.relationalSlotRepository,
      skillSelector: repositories.skillSelector,
      workingMemoryStore: repositories.workingMemoryStore,
      llmFactory,
      toolDispatcher,
      sessionLock,
      streamIngestionCoordinator,
      chatResponseWatermarkCoordinator,
      outboundDelivery,
      autonomousOutboundPolicy,
      autonomySchedulerStateProvider: async () => {
        const scheduler = autonomySchedulerRef.current;
        return scheduler === null ? null : await scheduler.describe();
      },
      outboundSourceTypes: outboundConnectorRegistry.sourceTypes(),
      createStreamWriter: repositories.createStreamWriter,
      entryIndex: repositories.entryIndex,
      attachmentService,
      attachmentRepository,
      imagePerceptionRepository: repositories.imagePerceptionRepository,
      imagePerceptionService,
      clock,
      tracer,
      promptOverrideRepository: repositories.promptOverrideRepository,
      sessionsRepository: repositories.sessionsRepository,
    });
    toolDispatcher.register(
      createOutboundPostTool({
        sessionsRepository: repositories.sessionsRepository,
        connectorRegistry: outboundConnectorRegistry,
        autonomousOutboundPolicy,
        actionRepository: repositories.actionRepository,
        clock,
        postOutbound: (input) =>
          runDirectedOutboundTurn(
            {
              turnOrchestrator,
              substratePrivilegedSourceTypes:
                config.internalIdentifierGuard.substratePrivilegedSourceTypes,
            },
            input,
          ),
      }),
    );
    const chatResponseBacklogPrefixBuilder = new ChatResponseBacklogPrefixBuilder({
      entryIndex: repositories.entryIndex,
      createStreamReader: (sessionId) =>
        new StreamReader({
          dataDir: config.dataDir,
          sessionId,
          entryIndex: repositories.entryIndex,
        }),
    });
    const configuredRunner = options.inbox?.runner;
    const catchUpRunner =
      typeof configuredRunner === "function"
        ? configuredRunner({
            terminal: backlogTerminalService,
            entityRepository: repositories.entityRepository,
            sessions: repositories.sessionsRepository,
            activity: createActivityFacade({
              sqlite,
              activityRepository: repositories.activityRepository,
              sessionsRepository: repositories.sessionsRepository,
            }),
          })
        : configuredRunner;
    const taskEventRunner = options.inbox?.taskEventRunner?.({
      terminal: backlogTerminalService,
      taskEvents: taskEventService,
      deliveries: agentDeliveries,
      entityRepository: repositories.entityRepository,
      sessions: repositories.sessionsRepository,
      activity: createActivityFacade({
        sqlite,
        activityRepository: repositories.activityRepository,
        sessionsRepository: repositories.sessionsRepository,
      }),
      tracer,
    });
    catchUpWorker = new ChatResponseCatchUpWorker({
      ...(taskEventRunner === undefined
        ? {}
        : {
            taskEvents: { service: taskEventService, runner: taskEventRunner },
          }),
      coordinator: chatResponseWatermarkCoordinator,
      prefixBuilder: chatResponseBacklogPrefixBuilder,
      observer: options.inbox?.observer,
      entryIndex: repositories.entryIndex,
      repairSessionStreamEntryIndex,
      ...(catchUpRunner === undefined ? { turnOrchestrator } : { runner: catchUpRunner }),
      ...(options.inbox?.sessionPredicate === undefined
        ? {}
        : {
            sessionPredicate: (sessionId: SessionId) =>
              options.inbox!.sessionPredicate!(repositories.sessionsRepository.get(sessionId)),
          }),
      ...(options.inbox?.acquireLease === undefined
        ? {}
        : { acquireLease: options.inbox.acquireLease }),
      ...(options.inbox?.onTerminalCommitted === undefined
        ? {}
        : {
            onReconcileAdvance: ({ sessionId, advancedThrough }) => {
              const result = backlogTerminalService.findTerminalCoveringEntry({
                sessionId,
                entryId: advancedThrough.entryId,
              });
              if (result.status === "found") {
                options.inbox!.onTerminalCommitted!(result.terminalEntry);
              }
            },
          }),
      clock,
      config: {
        quietWindowMs: options.inbox?.settleMs ?? config.streamIngestion.settle.settleMs,
        maxWaitMs: options.inbox?.maxSettleMs ?? config.streamIngestion.settle.maxSettleMs,
        ...CHAT_RESPONSE_CATCH_UP_BACKOFF_CONFIG,
      },
    });
    const autonomyScheduler = buildAutonomyScheduler({
      maintenancePassStartedAt: () => offline.maintenanceOrchestrator.getActivePassStartedAt(),
      entryIndex: repositories.entryIndex,
      config,
      commitmentRepository: repositories.commitmentRepository,
      sourceStreamAudienceDisclosureResolver: repositories.sourceStreamAudienceDisclosureResolver,
      episodicRepository: repositories.episodicRepository,
      embeddingClient,
      goalsRepository: repositories.goalsRepository,
      executiveStepsRepository: repositories.executiveStepsRepository,
      openQuestionsRepository: repositories.openQuestionsRepository,
      moodRepository: repositories.moodRepository,
      streamWatermarkRepository,
      autonomyWakesRepository: repositories.autonomyWakesRepository,
      scheduledWakesRepository: repositories.scheduledWakesRepository,
      scheduledReflection,
      selfDecisionRepository: repositories.selfDecisionRepository,
      trainOfThoughtRepository: repositories.trainOfThoughtRepository,
      turnOrchestrator,
      toolDispatcher,
      autonomousOutboundPolicy,
      createStreamWriter: repositories.createStreamWriter,
      clock,
      tracer,
    });
    autonomySchedulerRef.current = autonomyScheduler;
    const maintenanceScheduler = buildMaintenanceScheduler({
      config,
      lance,
      orchestrator: offline.maintenanceOrchestrator,
      processRegistry: offline.offlineProcesses,
      cadenceWatermarkRepository: streamWatermarkRepository,
      clock,
      tracer,
      isBusy: () => sessionLock.isHeld(),
    });

    return {
      config,
      sqlite,
      lance,
      entryIndex: repositories.entryIndex,
      sourceStreamAudienceDisclosureResolver: repositories.sourceStreamAudienceDisclosureResolver,
      attachmentRepository,
      attachmentService,
      imagePerceptionRepository: repositories.imagePerceptionRepository,
      imageAttachmentLifecycleService,
      promptOverrideRepository: repositories.promptOverrideRepository,
      promptSurfaceHistoryRepository: repositories.promptSurfaceHistoryRepository,
      outboundConnectorRegistry,
      outboundDelivery,
      autonomousOutboundPolicy,
      sessionsRepository: repositories.sessionsRepository,
      episodicRepository: repositories.episodicRepository,
      semanticNodeRepository: repositories.semanticNodeRepository,
      semanticEdgeRepository: repositories.semanticEdgeRepository,
      semanticBeliefDependencyRepository: repositories.semanticBeliefDependencyRepository,
      semanticReviewService: repositories.semanticReviewService,
      semanticGraph: repositories.semanticGraph,
      reviewQueueRepository: repositories.reviewQueueRepository,
      identityEventRepository: repositories.identityEventRepository,
      identityService: repositories.identityService,
      valuesRepository: repositories.valuesRepository,
      goalsRepository: repositories.goalsRepository,
      traitsRepository: repositories.traitsRepository,
      autobiographicalRepository: repositories.autobiographicalRepository,
      growthMarkersRepository: repositories.growthMarkersRepository,
      openQuestionsRepository: repositories.openQuestionsRepository,
      executiveStepsRepository: repositories.executiveStepsRepository,
      moodRepository: repositories.moodRepository,
      actionRepository: repositories.actionRepository,
      socialRepository: repositories.socialRepository,
      entityRepository: repositories.entityRepository,
      commitmentRepository: repositories.commitmentRepository,
      creatorDirectiveRepository: repositories.creatorDirectiveRepository,
      sharedStateRepository: repositories.sharedStateRepository,
      operatorAttentionRepository: repositories.operatorAttentionRepository,
      activityRepository: repositories.activityRepository,
      livedExperienceDaySummaryRepository: repositories.livedExperienceDaySummaryRepository,
      correctionService: repositories.correctionService,
      skillRepository: repositories.skillRepository,
      proceduralContextStatsRepository: repositories.proceduralContextStatsRepository,
      proceduralEvidenceRepository: repositories.proceduralEvidenceRepository,
      relationalSlotRepository: repositories.relationalSlotRepository,
      skillSelector: repositories.skillSelector,
      retrievalPipeline: repositories.retrievalPipeline,
      workingMemoryStore: repositories.workingMemoryStore,
      autonomyWakesRepository: repositories.autonomyWakesRepository,
      scheduledWakesRepository: repositories.scheduledWakesRepository,
      selfDecisionRepository: repositories.selfDecisionRepository,
      trainOfThoughtRepository: repositories.trainOfThoughtRepository,
      observedEventRepository: repositories.observedEventRepository,
      turnOrchestrator,
      autonomyScheduler,
      maintenanceScheduler,
      streamIngestionCoordinator,
      chatResponseWatermarkCoordinator,
      backlogTerminalService,
      taskEventService,
      agentDeliveries,
      chatResponseCatchUpWorker: catchUpWorker,
      messageEnqueuer,
      auditLog: offline.auditLog,
      maintenanceOrchestrator: offline.maintenanceOrchestrator,
      offlineProcesses: offline.offlineProcesses,
      createStreamWriter: repositories.createStreamWriter,
      llmFactory,
      embeddingClient,
      releaseEmbeddingBankAccess,
      pendingStartupTasks,
      failureReports,
      tracer,
      clock,
    };
  } catch (error) {
    const pendingResults = await Promise.allSettled(pendingStartupTasks);
    const reportResults = await Promise.allSettled([failureReports.flush()]);
    const storesClosed = await closeBestEffort(sqlite, lance);
    if (
      storesClosed &&
      [...pendingResults, ...reportResults].every((result) => result.status === "fulfilled")
    ) {
      await releaseEmbeddingBankAccess?.();
    }
    throw error;
  }
}
