import type { OperatorAttentionRepository } from "../../../memory/operator-attention/index.js";
import type { ToolLoopCallRecord } from "../../turn-action/index.js";
import type {
  AttachmentRepository,
  AttachmentService,
  ImagePerceptionRepository,
  ImagePerceptionService,
  TurnInputAttachment,
} from "../../../attachments/index.js";
import type { TurnActionCoordinator } from "../../turn-action/turn-action-coordinator.js";
import type { TurnActionStateService } from "../../actions/turn-action-state-service.js";
import type { AttributionLifecycleService } from "../../attribution/lifecycle-service.js";
import type { AutonomyTriggerContext } from "../../autonomy-trigger.js";
import type { CorrectivePreferenceTurnService } from "../../commitments/corrective-preference-service.js";
import type { CreatorDirectiveTurnService } from "../../creator-directives/service.js";
import type { TurnStakes } from "../../deliberation/deliberator.js";
import type { PlannerContextCapture } from "../../deliberation/planner-context-capture.js";
import type { FinalizerContextCapture } from "../../deliberation/finalizer-context-capture.js";
import type { TurnDiscourseStateService } from "../../generation/turn-discourse-state.js";
import type { TurnEmission } from "../../generation/types.js";
import type { TurnPostGenerationGuardRunner } from "../../generation/turn-post-generation-guard.js";
import type { TurnGoalPromotionService } from "../../goals/turn-goal-promotion-service.js";
import type {
  ChatResponseWatermarkCoordinator,
  StreamIngestionCoordinator,
} from "../../ingestion/index.js";
import type { PerceptionGateway } from "../../perception/gateway.js";
import type { TurnOpeningPersistence } from "../../persistence/turn-opening.js";
import type { ClosingPageSourcesRepository } from "../../persistence/closing-page-sources.js";
import type { TurnReflectionCoordinator } from "../../reflection/turn-reflection-coordinator.js";
import type { TurnRetrievalCoordinator } from "../../retrieval/turn-coordinator.js";
import type { TurnSelfContextBuilder } from "../../self/turn-self-context.js";
import type { TurnTerminalOutcome, TurnTracer } from "../../../tracing/tracer.js";
import type { PromptOverrideRepository } from "../../prompts/override-repository.js";
import type { CognitiveMode, IntentRecord, TurnOrigin } from "../../types.js";
import type { TurnOrchestratorInput } from "../../turn-input.js";
import type { Config } from "../../../config/index.js";
import type { EmbeddingClient } from "../../../embeddings/index.js";
import type { LLMClient } from "../../../llm/index.js";
import type {
  ActivityRepository,
  LivedExperienceDaySummaryRepository,
} from "../../../memory/activity/index.js";
import type { ActionRepository } from "../../../memory/actions/index.js";
import type { CommitmentRepository, EntityRepository } from "../../../memory/commitments/index.js";
import type { SourceStreamAudienceDisclosureResolver } from "../../../memory/common/index.js";
import type { CreatorDirectiveRepository } from "../../../memory/creator-directives/index.js";
import type { SharedStateRepository } from "../../../memory/shared-state/index.js";
import type { EpisodicRepository } from "../../../memory/episodic/index.js";
import type { ObservedEventRepository } from "../../../memory/observed-events/index.js";
import type { RelationalSlotRepository } from "../../../memory/relational-slots/index.js";
import type { SelfDecisionRepository } from "../../../memory/self-decisions/index.js";
import type { TrainOfThoughtRepository } from "../../../memory/train-of-thought/index.js";
import type {
  AutobiographicalRepository,
  GoalsRepository,
  OpenQuestionsRepository,
} from "../../../memory/self/index.js";
import type { SemanticNodeRepository } from "../../../memory/semantic/index.js";
import type { SocialRepository } from "../../../memory/social/index.js";
import type { WorkingMemoryStore } from "../../../memory/working/index.js";
import type { SessionsRepository } from "../../../sessions/index.js";
import type { SessionSourceType } from "../../../sessions/index.js";
import type {
  AutonomousOutboundPolicy,
  OutboundDelivery,
  OutboundDeliveryReceipt,
} from "../../../outbound/index.js";
import type {
  StreamEntryIndexRepository,
  StreamReader,
  StreamWriter,
} from "../../../stream/index.js";
import type { ToolDispatcher } from "../../../tools/dispatcher.js";
import type { Clock } from "../../../util/clock.js";
import type { EntityId, GoalId, SessionId } from "../../../util/ids.js";
import type { TurnLifecycleTracker } from "../turn-lifecycle-tracker.js";
import type { AutonomySchedulerDescription } from "../../../autonomy/index.js";

type WithoutLockMode<T> = T extends unknown ? Omit<T, "lockMode"> & { lockMode?: never } : never;

export type TurnPhaseCoordinatorInput = WithoutLockMode<TurnOrchestratorInput>;

export type TurnPhaseInput = {
  userMessage: string;
  attachments?: readonly TurnInputAttachment[];
  audience?: string;
  senderEntityId?: EntityId;
  stakes?: TurnStakes;
  sessionId?: SessionId;
  globalTurnCounter: number;
  origin?: TurnOrigin;
  autonomyTrigger?: AutonomyTriggerContext | null;
};

export type TurnPhaseResult = {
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
    stop_reason: string | null;
  };
  retrievedEpisodeIds: string[];
  referencedEpisodeIds: string[];
  intents: IntentRecord[];
  toolCalls: ToolLoopCallRecord[];
  reflectionRetiredGoalIds?: GoalId[];
  agentMessageId?: string;
  outboundDelivery?: OutboundDeliveryReceipt;
  terminalOutcome?: TurnTerminalOutcome;
};

export type TurnPhaseCoordinatorOptions = {
  closingPageSourcesRepository?: Pick<ClosingPageSourcesRepository, "insert">;
  recordEvidenceReader?: import("../../../memory/common/record-evidence.js").RecordEvidenceReader;
  config: Config;
  embeddingClient: EmbeddingClient;
  episodicRepository?: Pick<EpisodicRepository, "getMany"> &
    Partial<Pick<EpisodicRepository, "listRecentForCognition">>;
  semanticNodeRepository?: Pick<
    SemanticNodeRepository,
    "searchByVector" | "markSuperseded" | "markContradicted"
  > &
    Partial<Pick<SemanticNodeRepository, "getMany">>;
  workingMemoryStore: WorkingMemoryStore;
  sessionLock?: import("../../../memory/working/index.js").PendingActionSessionLock;
  entityRepository: EntityRepository;
  socialRepository: SocialRepository;
  relationalSlotRepository: RelationalSlotRepository;
  actionRepository: Pick<
    ActionRepository,
    | "get"
    | "list"
    | "update"
    | "recordActionArchiveConversationTurn"
    | "countActionArchiveInactiveTurns"
    | "scanActionArchiveCandidates"
  > &
    Partial<
      Pick<
        ActionRepository,
        "findSimilarDescriptionPairs" | "countActive" | "appendExtractionUpdate"
      >
    >;
  commitmentRepository: CommitmentRepository;
  sourceStreamAudienceDisclosureResolver?: SourceStreamAudienceDisclosureResolver;
  creatorDirectiveRepository: CreatorDirectiveRepository;
  sharedStateRepository: Pick<SharedStateRepository, "get" | "upsert"> &
    Partial<Pick<SharedStateRepository, "listRecentEntriesForCognition">>;
  activityRepository?: Pick<ActivityRepository, "record" | "listRecentOtherActiveSessionEvents"> &
    Partial<
      Pick<
        ActivityRepository,
        | "listRecentGlobalEvents"
        | "getMostRecentOtherActiveSessionEventOccurredAt"
        | "listDailyOtherActiveSessionDensity"
        | "countOtherActiveSessionConversationTurns"
        | "listCounterpartContactMarks"
      >
    >;
  selfDecisionRepository?: Pick<SelfDecisionRepository, "listRecentAutonomousSelfPrivate"> &
    Partial<
      Pick<
        SelfDecisionRepository,
        "listDailyAutonomousSelfPrivateDensity" | "countAutonomousSelfPrivateDecisions"
      >
    >;
  livedExperienceDaySummaryRepository?: Pick<LivedExperienceDaySummaryRepository, "listForWindow">;
  trainOfThoughtRepository?: Pick<TrainOfThoughtRepository, "append">;
  observedEventRepository?: Pick<
    ObservedEventRepository,
    | "record"
    | "listRecentGlobal"
    | "listRecurringGlobal"
    | "listRecentBySpeakers"
    | "searchByVector"
  >;
  goalsRepository: GoalsRepository;
  autobiographicalRepository?: Pick<AutobiographicalRepository, "listPeriods">;
  openQuestionsRepository: Pick<
    OpenQuestionsRepository,
    "findByHandles" | "get" | "list" | "resolve" | "countRuminations" | "countByStatus"
  >;
  toolDispatcher: ToolDispatcher;
  createStreamReader: (sessionId: SessionId) => StreamReader;
  entryIndex?: Pick<
    StreamEntryIndexRepository,
    | "countSessionEntriesByKind"
    | "lookup"
    | "lookupEntriesById"
    | "lookupMany"
    | "lookupSessionEntriesByKind"
    | "quarantinedSharedStateArtifactRefs"
  >;
  attachmentService: AttachmentService;
  attachmentRepository: Pick<
    AttachmentRepository,
    "get" | "isActiveForStreamEntry" | "listByParentEntry"
  >;
  imagePerceptionRepository: Pick<ImagePerceptionRepository, "listByParentEntries">;
  imagePerceptionService?: ImagePerceptionService;
  streamIngestionCoordinator?: StreamIngestionCoordinator;
  chatResponseWatermarkCoordinator?: ChatResponseWatermarkCoordinator;
  outboundDelivery?: Pick<OutboundDelivery, "deliver">;
  autonomousOutboundPolicy?: Pick<AutonomousOutboundPolicy, "promptContext">;
  operatorAttentionRepository?: Pick<OperatorAttentionRepository, "snapshot">;
  autonomySchedulerStateProvider?: () => Promise<AutonomySchedulerDescription | null>;
  outboundSourceTypes?: readonly SessionSourceType[];
  llmFactory: () => LLMClient;
  perceptionGateway: PerceptionGateway;
  turnOpeningPersistence: TurnOpeningPersistence;
  attributionLifecycleService: AttributionLifecycleService;
  correctivePreferenceTurnService: CorrectivePreferenceTurnService;
  creatorDirectiveTurnService: CreatorDirectiveTurnService;
  turnActionStateService: TurnActionStateService;
  turnGoalPromotionService: TurnGoalPromotionService;
  selfContextBuilder: TurnSelfContextBuilder;
  turnRetrievalCoordinator: TurnRetrievalCoordinator;
  discourseStateService: TurnDiscourseStateService;
  postGenerationGuardRunner: Pick<
    TurnPostGenerationGuardRunner,
    "listRecentCompletedActionsForCognition"
  >;
  turnActionCoordinator: TurnActionCoordinator;
  turnReflectionCoordinator: TurnReflectionCoordinator;
  clock: Clock;
  tracer: TurnTracer;
  plannerContextCapture?: PlannerContextCapture;
  finalizerContextCapture?: FinalizerContextCapture;
  promptOverrideRepository?: Pick<PromptOverrideRepository, "get">;
  sessionsRepository?: Pick<SessionsRepository, "count" | "get" | "list">;
};

export type RunTurnPhasesInput = {
  input: TurnPhaseCoordinatorInput;
  globalTurnCounter: number;
  sessionId: SessionId;
  turnId: string;
  streamWriter: StreamWriter;
  lifecycleTracker: TurnLifecycleTracker;
};
