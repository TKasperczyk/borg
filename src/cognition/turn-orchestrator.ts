import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";

import type { OperatorAttentionRepository } from "../memory/operator-attention/index.js";
import type {
  AttachmentRepository,
  AttachmentService,
  ImagePerceptionRepository,
  ImagePerceptionService,
} from "../attachments/index.js";
import type { Config } from "../config/index.js";
import type { AutonomySchedulerDescription } from "../autonomy/index.js";
import type { ExecutiveStepsRepository } from "../executive/index.js";
import type { GoalPresentation } from "../executive/goal-presentation.js";
import type { EmbeddingClient } from "../embeddings/index.js";
import type { LLMClient } from "../llm/index.js";
import { MoodRepository } from "../memory/affective/index.js";
import type { SourceStreamAudienceDisclosureResolver } from "../memory/common/index.js";
import type {
  ActivityRepository,
  LivedExperienceDaySummaryRepository,
} from "../memory/activity/index.js";
import type { ActionRepository } from "../memory/actions/index.js";
import { CommitmentRepository, EntityRepository } from "../memory/commitments/index.js";
import type { CreatorDirectiveRepository } from "../memory/creator-directives/index.js";
import type { SharedStateRepository } from "../memory/shared-state/index.js";
import { EpisodicRepository } from "../memory/episodic/index.js";
import type { IdentityService } from "../memory/identity/index.js";
import type { ObservedEventRepository } from "../memory/observed-events/index.js";
import { SkillSelector } from "../memory/procedural/index.js";
import { RelationalSlotRepository } from "../memory/relational-slots/index.js";
import type { SelfDecisionRepository } from "../memory/self-decisions/index.js";
import type { TrainOfThoughtRepository } from "../memory/train-of-thought/index.js";
import {
  AutobiographicalRepository,
  GoalsRepository,
  GrowthMarkersRepository,
  TraitsRepository,
  ValuesRepository,
  type OpenQuestionsRepository,
} from "../memory/self/index.js";
import { type SemanticNodeRepository } from "../memory/semantic/index.js";
import { ReviewQueueRepository } from "../memory/review-queue/index.js";
import { SocialRepository } from "../memory/social/index.js";
import { WorkingMemoryStore, type WorkingMemory } from "../memory/working/index.js";
import type { RetrievalPipeline } from "../retrieval/index.js";
import type { AutonomousOutboundPolicy } from "../outbound/autonomous-policy.js";
import type { OutboundDelivery } from "../outbound/delivery.js";
import type { OutboundDeliveryReceipt } from "../outbound/types.js";
import type { SessionSourceType, SessionsRepository } from "../sessions/index.js";
import {
  ABORTED_TURN_EVENT,
  StreamReader,
  StreamWriter,
  type StreamEntryIndexRepository,
} from "../stream/index.js";
import type { ToolDispatcher } from "../tools/dispatcher.js";
import { SystemClock, type Clock } from "../util/clock.js";
import { CognitionError, SessionBusyError } from "../util/errors.js";
import { DEFAULT_SESSION_ID, type EntityId, type GoalId, type SessionId } from "../util/ids.js";
import type { ToolLoopCallRecord } from "./turn-action/index.js";
import { TurnActionCoordinator } from "./turn-action/turn-action-coordinator.js";
import { TurnActionStateService } from "./actions/turn-action-state-service.js";
import { AttributionLifecycleService } from "./attribution/lifecycle-service.js";
import { CommitmentGuardRunner } from "./commitments/guard-runner.js";
import { CorrectivePreferenceTurnService } from "./commitments/corrective-preference-service.js";
import { CreatorDirectiveTurnService } from "./creator-directives/service.js";
import type { SelfSnapshot } from "./deliberation/deliberator.js";
import { PlannerContextCapture } from "./deliberation/planner-context-capture.js";
import { FinalizerContextCapture } from "./deliberation/finalizer-context-capture.js";
import { TurnDiscourseStateService } from "./generation/turn-discourse-state.js";
import { TurnPostGenerationGuardRunner } from "./generation/turn-post-generation-guard.js";
import type { TurnEmission } from "./generation/types.js";
import { TurnGoalPromotionService } from "./goals/turn-goal-promotion-service.js";
import type {
  ChatResponseWatermarkCoordinator,
  StreamIngestionCoordinator,
} from "./ingestion/index.js";
import {
  TurnLifecycleTracker,
  type AbortCleanupFailure,
} from "./lifecycle/turn-lifecycle-tracker.js";
import { TurnPhaseCoordinator } from "./lifecycle/turn-phase-coordinator.js";
import type { TurnPhaseCoordinatorInput } from "./lifecycle/turn-phase/types.js";
import type { PromptOverrideRepository } from "./prompts/override-repository.js";
import { detectAffectiveSignal } from "./perception/affective-signal.js";
import { PerceptionGateway } from "./perception/gateway.js";
import { TurnOpeningPersistence } from "./persistence/turn-opening.js";
import type { ClosingPageSourcesRepository } from "./persistence/closing-page-sources.js";
import { PendingProceduralAttemptTracker } from "./procedural/pending-attempt-tracker.js";
import { TurnContextCompiler } from "./recency/index.js";
import type { Reflector } from "./reflection/index.js";
import { TurnReflectionCoordinator } from "./reflection/turn-reflection-coordinator.js";
import { TurnRetrievalCoordinator } from "./retrieval/turn-coordinator.js";
import { SessionLock } from "./session-lock.js";
import { TurnSelfContextBuilder } from "./self/turn-self-context.js";
import { runInProviderCallScope } from "../tracing/provider-call-trace.js";
import { NOOP_TRACER, type TurnTerminalOutcome, type TurnTracer } from "../tracing/tracer.js";
import type { TurnOrchestratorInput } from "./turn-input.js";
import { isAutonomousLikeTurnOrigin, type CognitiveMode, type IntentRecord } from "./types.js";
import {
  associateTurnExecutionMetricsWithError,
  createTurnExecutionMetrics,
  observeTurnLlmClient,
  snapshotTurnExecutionMetrics,
  turnExecutionMetricsStorage,
} from "./turn-execution-metrics.js";

export type TurnResult = {
  shownOpenQuestionIds?: readonly string[];
  shownGoalPresentations?: readonly GoalPresentation[];
  turn_id: string;
  mode: CognitiveMode;
  path: "system_1" | "system_2" | "suppressed";
  response: string;
  emitted: boolean;
  emission: TurnEmission;
  thoughts: string[];
  usage: {
    input_tokens: number;
    output_tokens: number;
    cache_creation_input_tokens?: number;
    cache_read_input_tokens?: number;
    stop_reason: string | null;
  };
  retrievedEpisodeIds: string[];
  referencedEpisodeIds: string[];
  intents: IntentRecord[];
  /** Nonterminal call outcomes across all attempts, including replaced emissions. */
  toolCalls: ToolLoopCallRecord[];
  finalizer_rounds: number;
  stall_retries: number;
  reflectionRetiredGoalIds?: GoalId[];
  agentMessageId?: string;
  outboundDelivery?: OutboundDeliveryReceipt;
};

export type TurnOrchestratorOptions = {
  closingPageSourcesRepository: Pick<ClosingPageSourcesRepository, "insert">;
  recordEvidenceReader?: import("../memory/common/record-evidence.js").RecordEvidenceReader;
  config: Config;
  retrievalPipeline: RetrievalPipeline;
  embeddingClient: EmbeddingClient;
  episodicRepository: EpisodicRepository;
  semanticNodeRepository?: SemanticNodeRepository;
  valuesRepository: ValuesRepository;
  goalsRepository: GoalsRepository;
  traitsRepository: TraitsRepository;
  autobiographicalRepository?: AutobiographicalRepository;
  growthMarkersRepository?: GrowthMarkersRepository;
  executiveStepsRepository: ExecutiveStepsRepository;
  moodRepository: MoodRepository;
  actionRepository: ActionRepository;
  socialRepository: SocialRepository;
  skillSelector: SkillSelector;
  relationalSlotRepository: RelationalSlotRepository;
  entityRepository: EntityRepository;
  commitmentRepository: CommitmentRepository;
  sourceStreamAudienceDisclosureResolver?: SourceStreamAudienceDisclosureResolver;
  creatorDirectiveRepository: CreatorDirectiveRepository;
  sharedStateRepository: SharedStateRepository;
  activityRepository?: ActivityRepository;
  livedExperienceDaySummaryRepository?: LivedExperienceDaySummaryRepository;
  selfDecisionRepository?: SelfDecisionRepository;
  trainOfThoughtRepository?: TrainOfThoughtRepository;
  observedEventRepository?: ObservedEventRepository;
  identityService: IdentityService;
  reviewQueueRepository: ReviewQueueRepository;
  openQuestionsRepository: OpenQuestionsRepository;
  workingMemoryStore: WorkingMemoryStore;
  llmFactory: () => LLMClient;
  createReflector: (llmClient: LLMClient) => Reflector;
  toolDispatcher: ToolDispatcher;
  clock?: Clock;
  createStreamWriter: (sessionId: SessionId) => StreamWriter;
  entryIndex?: StreamEntryIndexRepository;
  attachmentRepository: Pick<
    AttachmentRepository,
    "get" | "isActiveForStreamEntry" | "listByParentEntry"
  >;
  imagePerceptionRepository: Pick<ImagePerceptionRepository, "listByParentEntries">;
  attachmentService: AttachmentService;
  imagePerceptionService?: ImagePerceptionService;
  /**
   * Build a reader for the given session's stream. The orchestrator uses
   * this to compile the recent-dialogue window before a turn starts, so the
   * LLM can see its own prior responses without the working-memory
   * scratchpad indirection. Defaults to the standard on-disk reader.
   */
  createStreamReader?: (sessionId: SessionId) => StreamReader;
  /**
   * Compiles the recency window (recent user/assistant messages) from the
   * stream for every turn. A default is constructed if not provided.
   */
  turnContextCompiler?: TurnContextCompiler;
  /**
   * If provided, fires best-effort live episodic extraction after each turn
   * and bounded catch-up before the next turn's retrieval. If omitted, the
   * orchestrator skips live extraction entirely and relies on explicit
   * `borg.episodic.extract()` / `borg.dream.consolidate()` calls.
   */
  streamIngestionCoordinator?: StreamIngestionCoordinator;
  chatResponseWatermarkCoordinator?: ChatResponseWatermarkCoordinator;
  outboundDelivery?: Pick<OutboundDelivery, "deliver">;
  autonomousOutboundPolicy?: Pick<AutonomousOutboundPolicy, "promptContext">;
  operatorAttentionRepository?: Pick<OperatorAttentionRepository, "snapshot">;
  autonomySchedulerStateProvider?: () => Promise<AutonomySchedulerDescription | null>;
  outboundSourceTypes?: readonly SessionSourceType[];
  affectiveSignalDetector?: typeof detectAffectiveSignal;
  sessionLock?: SessionLock;
  tracer?: TurnTracer;
  promptOverrideRepository?: Pick<PromptOverrideRepository, "get">;
  sessionsRepository?: Pick<SessionsRepository, "count" | "get" | "list">;
};

function stripTurnLockMode(input: TurnOrchestratorInput): TurnPhaseCoordinatorInput {
  const { lockMode: _lockMode, ...phaseInput } = input;
  return phaseInput;
}

export class TurnOrchestrator {
  private admissionClosed = false;
  readonly postGenerationGuardRunner: TurnPostGenerationGuardRunner;
  private readonly clock: Clock;
  private readonly sessionLock: SessionLock;
  private readonly tracer: TurnTracer;
  private readonly selfContextBuilder: TurnSelfContextBuilder;
  private readonly turnPhaseCoordinator: TurnPhaseCoordinator;

  constructor(private readonly options: TurnOrchestratorOptions) {
    this.clock = options.clock ?? new SystemClock();
    this.tracer = options.tracer ?? NOOP_TRACER;
    const turnContextCompiler = options.turnContextCompiler ?? new TurnContextCompiler();
    this.sessionLock =
      options.sessionLock ??
      new SessionLock({
        dataDir: options.config.dataDir,
      });
    const createObservedLlmClient = () => observeTurnLlmClient(options.llmFactory());
    const createStreamReader =
      options.createStreamReader ??
      ((sessionId: SessionId) =>
        new StreamReader({
          dataDir: options.config.dataDir,
          sessionId,
          entryIndex: options.entryIndex,
        }));
    const perceptionGateway = new PerceptionGateway({
      config: options.config,
      llmFactory: createObservedLlmClient,
      clock: this.clock,
      tracer: this.tracer,
      getAffectiveSignalDetector: () => options.affectiveSignalDetector,
      turnContextCompiler,
      createStreamReader,
    });
    const turnOpeningPersistence = new TurnOpeningPersistence({
      workingMemoryStore: options.workingMemoryStore,
      activityRepository: options.activityRepository,
    });
    const attributionLifecycleService = new AttributionLifecycleService({
      socialRepository: options.socialRepository,
      traitsRepository: options.traitsRepository,
      episodicRepository: options.episodicRepository,
      clock: this.clock,
    });
    const turnRetrievalCoordinator = new TurnRetrievalCoordinator({
      commitmentRepository: options.commitmentRepository,
      sourceStreamAudienceDisclosureResolver: options.sourceStreamAudienceDisclosureResolver,
      entityRepository: options.entityRepository,
      reviewQueueRepository: options.reviewQueueRepository,
      moodRepository: options.moodRepository,
      retrievalPipeline: options.retrievalPipeline,
      skillSelector: options.skillSelector,
      ...(options.livedExperienceDaySummaryRepository === undefined
        ? {}
        : { livedExperienceDaySummaryRepository: options.livedExperienceDaySummaryRepository }),
      clock: this.clock,
      tracer: this.tracer,
    });
    const commitmentGuardRunner = new CommitmentGuardRunner({
      detectionModel: options.config.anthropic.models.background,
      rewriteModel: options.config.anthropic.models.cognition,
      mode: options.config.generation.postGenerationGuards.commitment.mode,
      regenerateBeforeSuppress: options.config.commitments.enforce.regenerateBeforeSuppress,
      rewriteOnViolation: options.config.commitments.enforce.rewriteOnViolation,
      entityRepository: options.entityRepository,
      tracer: this.tracer,
    });
    const pendingProceduralAttemptTracker = new PendingProceduralAttemptTracker();
    this.selfContextBuilder = new TurnSelfContextBuilder({
      embeddingClient: options.embeddingClient,
      valuesRepository: options.valuesRepository,
      goalsRepository: options.goalsRepository,
      sourceStreamAudienceDisclosureResolver: options.sourceStreamAudienceDisclosureResolver,
      traitsRepository: options.traitsRepository,
      autobiographicalRepository: options.autobiographicalRepository,
      growthMarkersRepository: options.growthMarkersRepository,
      executiveStepsRepository: options.executiveStepsRepository,
      clock: this.clock,
      tracer: this.tracer,
      goalFocusThreshold: options.config.executive.goalFocusThreshold,
      goalFollowupLookaheadMs: options.config.autonomy.triggers.goalFollowupDue.lookaheadMs,
      goalFollowupStaleMs: options.config.autonomy.triggers.goalFollowupDue.staleMs,
    });
    const correctivePreferenceTurnService = new CorrectivePreferenceTurnService({
      model: options.config.anthropic.models.correctivePreference,
      commitmentRepository: options.commitmentRepository,
      sourceStreamAudienceDisclosureResolver: options.sourceStreamAudienceDisclosureResolver,
      identityService: options.identityService,
      entityRepository: options.entityRepository,
      relationalSlotRepository: options.relationalSlotRepository,
      workingMemoryStore: options.workingMemoryStore,
      clock: this.clock,
      tracer: this.tracer,
    });
    const creatorDirectiveTurnService = new CreatorDirectiveTurnService({
      model: options.config.anthropic.models.creatorDirective,
      creatorDirectiveRepository: options.creatorDirectiveRepository,
      entityRepository: options.entityRepository,
      tracer: this.tracer,
    });
    const preTurnExtractionModel =
      options.config.anthropic.models.preTurnExtraction ??
      options.config.anthropic.models.recallExpansion;
    const turnActionStateService = new TurnActionStateService({
      model: preTurnExtractionModel,
      similarityConfig: options.config,
      actionRepository: options.actionRepository,
      embeddingClient: options.embeddingClient,
      clock: this.clock,
      tracer: this.tracer,
    });
    const turnGoalPromotionService = new TurnGoalPromotionService({
      model: preTurnExtractionModel,
      similarityConfig: options.config,
      identityService: options.identityService,
      goalsRepository: options.goalsRepository,
      executiveStepsRepository: options.executiveStepsRepository,
      embeddingClient: options.embeddingClient,
      entityRepository: options.entityRepository,
      clock: this.clock,
      tracer: this.tracer,
    });
    const discourseStateService = new TurnDiscourseStateService({
      tracer: this.tracer,
      clock: this.clock,
    });
    const postGenerationGuardRunner = new TurnPostGenerationGuardRunner({
      auditModel: options.config.anthropic.models.background,
      closurePressureMode: options.config.generation.postGenerationGuards.closurePressure.mode,
      substratePrivilegedSourceTypes:
        options.config.internalIdentifierGuard.substratePrivilegedSourceTypes,
      createStreamReader,
      actionRepository: options.actionRepository,
      relationalSlotRepository: options.relationalSlotRepository,
      clock: this.clock,
      tracer: this.tracer,
    });
    this.postGenerationGuardRunner = postGenerationGuardRunner;
    const plannerContextCapture =
      options.config.deliberation.plannerContextCaptureSampleRate === 0
        ? undefined
        : new PlannerContextCapture({
            dataDir: options.config.dataDir,
            sampleRate: options.config.deliberation.plannerContextCaptureSampleRate,
            maxFileBytes: options.config.deliberation.plannerContextCaptureMaxFileBytes,
            rotationKeep: options.config.deliberation.contextCaptureRotationKeep,
            clock: this.clock,
            tracer: this.tracer,
          });
    const finalizerContextCapture =
      options.config.deliberation.finalizerContextCaptureSampleRate === 0
        ? undefined
        : new FinalizerContextCapture({
            dataDir: options.config.dataDir,
            sampleRate: options.config.deliberation.finalizerContextCaptureSampleRate,
            maxFileBytes: options.config.deliberation.finalizerContextCaptureMaxFileBytes,
            rotationKeep: options.config.deliberation.contextCaptureRotationKeep,
            clock: this.clock,
            tracer: this.tracer,
            attachmentResolver: (attachmentId) =>
              options.attachmentService.fetchImageForLlm(attachmentId),
          });
    const turnActionCoordinator = new TurnActionCoordinator({
      similarityConfig: options.config,
      commitmentGuardRunner,
      postGenerationGuardRunner,
      embeddingClient: options.embeddingClient,
      pendingActionJudgeModel: options.config.anthropic.models.background,
      clock: this.clock,
      tracer: this.tracer,
    });
    const turnReflectionCoordinator = new TurnReflectionCoordinator({
      moodRepository: options.moodRepository,
      socialRepository: options.socialRepository,
      openQuestionsRepository: options.openQuestionsRepository,
      workingMemoryStore: options.workingMemoryStore,
      pendingProceduralAttemptTracker,
      createReflector: (llmClient) => options.createReflector(llmClient),
      clock: this.clock,
      tracer: this.tracer,
    });
    this.turnPhaseCoordinator = new TurnPhaseCoordinator({
      closingPageSourcesRepository: options.closingPageSourcesRepository,
      recordEvidenceReader: options.recordEvidenceReader,
      sessionLock: this.sessionLock,
      config: options.config,
      embeddingClient: options.embeddingClient,
      episodicRepository: options.episodicRepository,
      semanticNodeRepository: options.semanticNodeRepository,
      workingMemoryStore: options.workingMemoryStore,
      entityRepository: options.entityRepository,
      socialRepository: options.socialRepository,
      relationalSlotRepository: options.relationalSlotRepository,
      actionRepository: options.actionRepository,
      commitmentRepository: options.commitmentRepository,
      sourceStreamAudienceDisclosureResolver: options.sourceStreamAudienceDisclosureResolver,
      creatorDirectiveRepository: options.creatorDirectiveRepository,
      sharedStateRepository: options.sharedStateRepository,
      activityRepository: options.activityRepository,
      livedExperienceDaySummaryRepository: options.livedExperienceDaySummaryRepository,
      selfDecisionRepository: options.selfDecisionRepository,
      trainOfThoughtRepository: options.trainOfThoughtRepository,
      observedEventRepository: options.observedEventRepository,
      autobiographicalRepository: options.autobiographicalRepository,
      goalsRepository: options.goalsRepository,
      openQuestionsRepository: options.openQuestionsRepository,
      toolDispatcher: options.toolDispatcher,
      createStreamReader,
      entryIndex: options.entryIndex,
      attachmentRepository: options.attachmentRepository,
      imagePerceptionRepository: options.imagePerceptionRepository,
      attachmentService: options.attachmentService,
      imagePerceptionService: options.imagePerceptionService,
      streamIngestionCoordinator: options.streamIngestionCoordinator,
      chatResponseWatermarkCoordinator: options.chatResponseWatermarkCoordinator,
      outboundDelivery: options.outboundDelivery,
      autonomousOutboundPolicy: options.autonomousOutboundPolicy,
      operatorAttentionRepository: options.operatorAttentionRepository,
      autonomySchedulerStateProvider: options.autonomySchedulerStateProvider,
      outboundSourceTypes: options.outboundSourceTypes,
      llmFactory: createObservedLlmClient,
      perceptionGateway,
      turnOpeningPersistence,
      attributionLifecycleService,
      correctivePreferenceTurnService,
      creatorDirectiveTurnService,
      turnActionStateService,
      turnGoalPromotionService,
      selfContextBuilder: this.selfContextBuilder,
      turnRetrievalCoordinator,
      discourseStateService,
      postGenerationGuardRunner,
      turnActionCoordinator,
      turnReflectionCoordinator,
      clock: this.clock,
      tracer: this.tracer,
      ...(plannerContextCapture === undefined ? {} : { plannerContextCapture }),
      ...(finalizerContextCapture === undefined ? {} : { finalizerContextCapture }),
      promptOverrideRepository: options.promptOverrideRepository,
      ...(options.sessionsRepository === undefined
        ? {}
        : { sessionsRepository: options.sessionsRepository }),
    });
  }

  loadWorkingMemory(sessionId: SessionId): WorkingMemory {
    return this.options.workingMemoryStore.load(sessionId);
  }

  clearWorkingMemory(sessionId: SessionId): void {
    this.options.workingMemoryStore.clear(sessionId);
  }

  private async buildSelfSnapshot(audienceEntityId: EntityId | null): Promise<SelfSnapshot> {
    return this.selfContextBuilder.buildSelfSnapshot(audienceEntityId);
  }

  private async appendFailureEvent(
    streamWriter: StreamWriter,
    error: unknown,
    sessionId: SessionId,
    turnId: string,
    rollbackFailures: readonly AbortCleanupFailure[] = [],
  ): Promise<void> {
    const message =
      error instanceof Error
        ? `${error.name}: ${error.message}`
        : `Unknown error: ${String(error)}`;

    try {
      await streamWriter.append({
        kind: "internal_event",
        turn_id: turnId,
        turn_status: "aborted",
        content: {
          event: ABORTED_TURN_EVENT,
          turn_id: turnId,
          session_id: sessionId,
          reason: message,
          ...(rollbackFailures.length === 0
            ? {}
            : {
                rollback_incomplete: true,
                rollback_failure_count: rollbackFailures.length,
                rollback_failures: rollbackFailures.map((failure) => ({
                  operation: failure.operation,
                  id: failure.id,
                  error: failure.error,
                })),
              }),
        },
      });
    } catch {
      // Best-effort logging only.
    }

    if (this.tracer.enabled) {
      try {
        this.tracer.emit("turn.rejected", {
          turnId,
          reason: message,
          session_id: sessionId,
        });
      } catch {
        // Best-effort logging only; a tracer failure must not mask the turn error.
      }
    }
  }

  private emitTerminalTurn(input: {
    turnId: string;
    sessionId: SessionId;
    outcome: TurnTerminalOutcome;
    startedWallMs: number;
  }): void {
    if (!this.tracer.enabled) {
      return;
    }

    this.tracer.emit("turn.terminal", {
      turnId: input.turnId,
      turn_id: input.turnId,
      session_id: input.sessionId,
      outcome: input.outcome,
      ts: this.clock.now(),
      duration_ms: Math.max(0, performance.now() - input.startedWallMs),
    });
  }

  /** Fence new turns without interrupting a turn that already owns its session. */
  closeAdmission(): void {
    this.admissionClosed = true;
  }

  async run(input: TurnOrchestratorInput): Promise<TurnResult> {
    if (this.admissionClosed) {
      throw new CognitionError("Borg is shutting down", { code: "BORG_SHUTTING_DOWN" });
    }
    input = this.options.entityRepository.resolveReferences(input);
    const sessionId = input.sessionId ?? DEFAULT_SESSION_ID;
    this.options.attachmentService.validateAttachments(input.attachments ?? []);
    const effectiveLockMode =
      input.lockMode ?? (isAutonomousLikeTurnOrigin(input.origin) ? "try" : "block");
    const lease =
      effectiveLockMode === "try"
        ? await this.sessionLock.tryAcquire(sessionId)
        : effectiveLockMode === "block"
          ? await this.sessionLock.acquire(sessionId)
          : await this.sessionLock.acquire(sessionId, { timeoutMs: effectiveLockMode.timeoutMs });
    const phaseInput = stripTurnLockMode(input);

    // A user turn can have waited behind another turn before shutdown began.
    // Check after the asynchronous lock acquisition, before any turn writes.
    if (this.admissionClosed) {
      await lease?.release();
      throw new CognitionError("Borg is shutting down", { code: "BORG_SHUTTING_DOWN" });
    }

    if (lease === null) {
      throw new SessionBusyError(`Session ${sessionId} is busy`, {
        code: "SESSION_TURN_BUSY",
      });
    }

    const turnId = randomUUID();
    const globalTurnCounter =
      input.globalTurnCounter === undefined
        ? this.options.actionRepository.nextLifecycleTurnGlobal()
        : this.options.actionRepository.ensureLifecycleTurnGlobal(input.globalTurnCounter);
    const streamWriter = this.options.createStreamWriter(sessionId);
    const terminalStartedWallMs = performance.now();
    let terminalOutcome: TurnTerminalOutcome = "error";
    const executionMetrics = createTurnExecutionMetrics();
    const lifecycleTracker = new TurnLifecycleTracker({
      workingMemoryStore: this.options.workingMemoryStore,
      actionRepository: this.options.actionRepository,
      executiveStepsRepository: this.options.executiveStepsRepository,
      goalsRepository: this.options.goalsRepository,
      openQuestionsRepository: this.options.openQuestionsRepository,
      episodicRepository: this.options.episodicRepository,
      relationalSlotRepository: this.options.relationalSlotRepository,
      tracer: this.tracer,
    });

    try {
      try {
        try {
          const result = await turnExecutionMetricsStorage.run(executionMetrics, () =>
            runInProviderCallScope({ turnId, sessionId }, () =>
              this.turnPhaseCoordinator.run({
                input: phaseInput,
                globalTurnCounter,
                sessionId,
                turnId,
                streamWriter,
                lifecycleTracker,
              }),
            ),
          );
          lifecycleTracker.commitTurnState({ turnId, sessionId });
          terminalOutcome =
            result.terminalOutcome ??
            (result.path === "suppressed" ? "suppressed_action" : "reflected");
          return {
            ...result,
            ...snapshotTurnExecutionMetrics(executionMetrics),
          };
        } catch (error) {
          const rollbackFailures = await lifecycleTracker.cleanupAbortedTurnState({
            turnId,
            sessionId,
          });
          await this.appendFailureEvent(streamWriter, error, sessionId, turnId, rollbackFailures);
          terminalOutcome = "aborted";
          throw error;
        } finally {
          this.emitTerminalTurn({
            turnId,
            sessionId,
            outcome: terminalOutcome,
            startedWallMs: terminalStartedWallMs,
          });
        }
      } finally {
        streamWriter.close();
        await lease.release();
      }
    } catch (error) {
      associateTurnExecutionMetricsWithError(error, executionMetrics);
      throw error;
    }
  }
}
