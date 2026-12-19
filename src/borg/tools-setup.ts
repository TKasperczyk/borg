// Registers Borg's built-in read and memory tools with a dispatcher.

import type { Clock } from "../util/clock.js";
import type { SqliteDatabase } from "../storage/sqlite/index.js";
import { ClosingPageSourcesRepository } from "../cognition/persistence/closing-page-sources.js";
import type { SessionsRepository } from "../sessions/index.js";
import { createRecordIdResolver, type RecordIdResolver } from "../tools/record-id-resolver.js";
import { createRecordCorrectTool } from "../tools/internal/record-correct.js";
import {
  createReflectionIntervalTools,
  type ReflectionIntervalToolOptions,
} from "../tools/internal/reflection-interval.js";
import type { RecordCorrectionService } from "../memory/lifecycle-ops/correct-record.js";
import type { Config } from "../config/index.js";
import type { ToolDispatchCall } from "../tools/dispatcher.js";
import type { TimeoutLoadSignals } from "../util/timeout-policy.js";
import type { ScheduledWakesRepository } from "../autonomy/index.js";
import type { ExecutiveStepsRepository } from "../executive/index.js";
import type { PromptSurfaceHistoryRepository } from "../cognition/prompts/prompt-surface-history.js";
import {
  combineMemoryDisclosureLabels,
  type SourceStreamAudienceDisclosureResolver,
  unknownMemoryDisclosureLabel,
} from "../memory/common/index.js";
import {
  goalMemoryDisclosureLabel,
  identityEventMemoryDisclosureLabel,
} from "../memory/common/disclosure-serializers.js";
import type { ActionRepository } from "../memory/actions/index.js";
import type { CommitmentRepository } from "../memory/commitments/index.js";
import type { EntityRepository } from "../memory/commitments/index.js";
import type { EpisodicRepository } from "../memory/episodic/index.js";
import type { LifecycleTracer } from "../memory/lifecycle-ops/index.js";
import type { ObservedEventRepository } from "../memory/observed-events/index.js";
import type { TurnTracer } from "../tracing/tracer.js";
import {
  parseIdentityEventDisclosureSources,
  type IdentityEvent,
  type IdentityService,
} from "../memory/identity/index.js";
import type { SkillRepository } from "../memory/procedural/index.js";
import type { GoalRecord, GoalsRepository, OpenQuestionsRepository } from "../memory/self/index.js";
import type { SelfDecisionRepository } from "../memory/self-decisions/index.js";
import type { TrainOfThoughtRepository } from "../memory/train-of-thought/index.js";
import {
  SELF_RECALL_SCOPE,
  mapWithDisclosureConcurrency,
  memoryDisclosureLabelForEpisodeIds,
  resolveMemoryDisclosureLabelForEpisodeIds,
  resolveMemoryDisclosureLabelsByEpisodeId,
  type MemoryDisclosureLabel,
  type RetrievalPipeline,
} from "../retrieval/index.js";
import type {
  SemanticEdge,
  SemanticEdgeRepository,
  SemanticGraph,
  SemanticNode,
  SemanticNodeRepository,
  SemanticWalkStep,
} from "../memory/semantic/index.js";
import {
  hydrateStreamEntriesById,
  readStreamEntryAtOffset,
  type StreamEntryIndexRepository,
} from "../stream/index.js";
import {
  ToolDispatcher,
  createCommitmentsListTool,
  createEpisodicRecentTool,
  createEpisodicGetTool,
  createStreamGetTool,
  createStreamListTool,
  createStreamSearchTool,
  createEpisodicSearchTool,
  createGoalsRetireTool,
  createGoalsBlockTool,
  createGoalsUnblockTool,
  createGoalsGetTool,
  createIdentityEventsListForCognitionTool,
  createJournalAppendTool,
  createObservedEventGetTool,
  createOpenQuestionsCreateTool,
  createOpenQuestionsResolveTool,
  createOpenQuestionsCorrectResolutionTool,
  createOpenQuestionsRuminationsTool,
  createOpenQuestionsGetTool,
  createActionsGetTool,
  createOwnRecordsListTool,
  createPromptSurfaceChangesTool,
  createScheduledWakesCancelTool,
  createScheduledWakesCreateTool,
  createScheduledWakesListTool,
  createSelfDecisionGetTool,
  createSemanticGetTool,
  createSemanticWalkTool,
  createSkillsListTool,
} from "../tools/index.js";
import type { BorgStreamWriterFactory } from "./types.js";

export type BuildToolDispatcherOptions = {
  db: SqliteDatabase;
  recordIdResolver?: RecordIdResolver;
  recordCorrections?: RecordCorrectionService;
  recordEvidenceReader?: import("../memory/common/record-evidence.js").RecordEvidenceReader;
  dataDir: string;
  entryIndex: StreamEntryIndexRepository;
  sessionsRepository: Pick<SessionsRepository, "get">;
  sourceStreamAudienceDisclosureResolver: SourceStreamAudienceDisclosureResolver;
  retrievalPipeline: RetrievalPipeline;
  episodicRepository: EpisodicRepository;
  semanticNodeRepository: SemanticNodeRepository;
  semanticEdgeRepository: Pick<SemanticEdgeRepository, "countByRelationAndDirection">;
  semanticGraph: SemanticGraph;
  commitmentRepository: CommitmentRepository;
  entityRepository: EntityRepository;
  observedEventRepository: Pick<ObservedEventRepository, "get">;
  selfDecisionRepository: Pick<SelfDecisionRepository, "get">;
  goalsRepository: GoalsRepository;
  executiveStepsRepository: Pick<ExecutiveStepsRepository, "topOpen">;
  openQuestionsRepository: OpenQuestionsRepository;
  actionRepository: Pick<ActionRepository, "get" | "readUpdateHistory">;
  identityService: IdentityService;
  skillRepository: SkillRepository;
  trainOfThoughtRepository: TrainOfThoughtRepository;
  scheduledWakesRepository: ScheduledWakesRepository;
  reflectionInterval?: ReflectionIntervalToolOptions;
  promptSurfaceHistoryRepository: PromptSurfaceHistoryRepository;
  createStreamWriter: BorgStreamWriterFactory;
  clock: Clock;
  tracer?: LifecycleTracer;
  budgetTracer?: Pick<TurnTracer, "emit">;
  toolTimeouts?: Config["tools"];
  loadSignals?: (call: ToolDispatchCall) => TimeoutLoadSignals;
};

async function identityEventDisclosureLabelsForCollection(
  events: readonly IdentityEvent[],
  episodicRepository: EpisodicRepository,
  sourceStreamAudienceDisclosureResolver: SourceStreamAudienceDisclosureResolver,
): Promise<ReadonlyMap<IdentityEvent["id"], MemoryDisclosureLabel>> {
  const parsedSources = events.map((event) => parseIdentityEventDisclosureSources(event));
  const episodeIds = [...new Set(parsedSources.flatMap((sources) => sources.sourceEpisodeIds))];
  const commitmentLabels = sourceStreamAudienceDisclosureResolver.resolveLabels({
    commitments: parsedSources.flatMap((sources) => sources.commitmentAccesses),
  }).commitmentLabels;
  let commitmentLabelOffset = 0;
  const commitmentDisclosureLabelsByEvent = parsedSources.map((sources) => {
    const labels = commitmentLabels.slice(
      commitmentLabelOffset,
      commitmentLabelOffset + sources.commitmentAccesses.length,
    );
    commitmentLabelOffset += sources.commitmentAccesses.length;
    return labels;
  });
  const episodes = episodeIds.length === 0 ? [] : await episodicRepository.getMany(episodeIds);
  const episodesById = new Map(episodes.map((episode) => [episode.id, episode]));
  const cachedEpisodicRepository: Pick<EpisodicRepository, "getMany"> = {
    async getMany(ids) {
      return ids.map((id) => episodesById.get(id)).filter((episode) => episode !== undefined);
    },
  };
  const labels = await mapWithDisclosureConcurrency(
    events,
    async (event, index) =>
      [
        event.id,
        await identityEventMemoryDisclosureLabel(event, {
          episodicRepository: cachedEpisodicRepository,
          commitmentDisclosureLabels: commitmentDisclosureLabelsByEvent[index],
        }),
      ] as const,
  );

  return new Map(labels);
}

async function annotateSemanticWalkSteps(
  steps: readonly SemanticWalkStep[],
  episodicRepository: EpisodicRepository,
): Promise<
  Array<
    Omit<SemanticWalkStep, "node" | "edgePath"> & {
      node: SemanticNode & { disclosureLabel: MemoryDisclosureLabel };
      edgePath: Array<SemanticEdge & { disclosureLabel: MemoryDisclosureLabel }>;
    }
  >
> {
  const labelsByEpisodeId = await resolveMemoryDisclosureLabelsByEpisodeId(
    episodicRepository,
    steps.flatMap((step) => [
      ...step.node.source_episode_ids,
      ...step.edgePath.flatMap((edge) => edge.evidence_episode_ids),
    ]),
  );

  return mapWithDisclosureConcurrency(steps, async (step) => ({
    ...step,
    node: {
      ...step.node,
      disclosureLabel: memoryDisclosureLabelForEpisodeIds(
        step.node.source_episode_ids,
        labelsByEpisodeId,
      ),
    },
    edgePath: step.edgePath.map((edge) => ({
      ...edge,
      disclosureLabel: memoryDisclosureLabelForEpisodeIds(
        edge.evidence_episode_ids,
        labelsByEpisodeId,
      ),
    })),
  }));
}

export function buildToolDispatcher(options: BuildToolDispatcherOptions): ToolDispatcher {
  const toolDispatcher = new ToolDispatcher({
    recordIdResolver: options.recordIdResolver ?? createRecordIdResolver(options.db),
    createStreamWriter: options.createStreamWriter,
    clock: options.clock,
    ...options.toolTimeouts,
    loadSignals: options.loadSignals,
    tracer: options.budgetTracer,
  });

  const disclosureLabelForGoal = (goal: GoalRecord) =>
    options.sourceStreamAudienceDisclosureResolver
      .resolveLabels({ goals: [goal] })
      .goalLabelsById.get(goal.id) ?? goalMemoryDisclosureLabel(goal);

  toolDispatcher
    .register(
      createEpisodicGetTool({
        episodicRepository: options.episodicRepository,
        recordEvidenceReader: options.recordEvidenceReader,
      }),
    )
    .register(
      createStreamGetTool({
        closingPageSourcesRepository: new ClosingPageSourcesRepository(options.db),
        readEntry: async (id) => {
          const record = options.entryIndex.lookupMany([id]).get(id);
          if (record === undefined) return null;
          const entries = await hydrateStreamEntriesById({
            dataDir: options.dataDir,
            sessionId: record.session_id,
            streamEntryIds: [id],
            entryIndex: options.entryIndex,
          });
          const entry = entries.get(id);
          if (entry === undefined) return null;
          return {
            entry,
            active: record.active,
            disclosureLabel:
              options.sourceStreamAudienceDisclosureResolver.resolveStreamEntryLabel(entry),
          };
        },
      }),
    )
    .register(
      createStreamListTool({
        dataDir: options.dataDir,
        entryIndex: options.entryIndex,
        sessionsRepository: options.sessionsRepository,
        entityRepository: options.entityRepository,
        sourceStreamAudienceDisclosureResolver: options.sourceStreamAudienceDisclosureResolver,
      }),
    )
    .register(
      createStreamSearchTool({
        dataDir: options.dataDir,
        entryIndex: options.entryIndex,
        sessionsRepository: options.sessionsRepository,
        entityRepository: options.entityRepository,
        sourceStreamAudienceDisclosureResolver: options.sourceStreamAudienceDisclosureResolver,
      }),
    )
    .register(
      createObservedEventGetTool({
        observedEventRepository: options.observedEventRepository,
        entityRepository: options.entityRepository,
      }),
    )
    .register(createSelfDecisionGetTool({ selfDecisionRepository: options.selfDecisionRepository }))
    .register(
      createGoalsGetTool({
        goalsRepository: options.goalsRepository,
        executiveStepsRepository: options.executiveStepsRepository,
        disclosureLabelForGoal,
      }),
    )
    .register(
      createEpisodicSearchTool({
        recordEvidenceReader: options.recordEvidenceReader,
        searchEpisodes: async (query, limit, context) => {
          const degradations: import("../retrieval/degradation.js").RetrievalDegradation[] = [];
          const currentAudienceEntityId = context.audienceEntityId ?? null;
          const retrieved = await options.retrievalPipeline.recallEpisodesForCognition(query, {
            limit,
            recallContext: {
              reader: SELF_RECALL_SCOPE,
              currentSessionId: context.sessionId,
              currentAudienceEntityId,
              currentParticipantEntityIds:
                currentAudienceEntityId === null ? [] : [currentAudienceEntityId],
            },
            rankingAudienceEntityId: currentAudienceEntityId,
            sessionId: context.sessionId,
            traceTurnId: context.turnId,
            signal: context.signal,
            onDegraded: (degradation) => {
              degradations.push(degradation);
              context.onRetrievalDegraded?.(degradation);
            },
          });

          return { episodes: retrieved.episodes, degradations };
        },
      }),
    )
    .register(
      createEpisodicRecentTool({
        recordEvidenceReader: options.recordEvidenceReader,
        listRecentEpisodes: (limit) => options.episodicRepository.listRecentForCognition({ limit }),
      }),
    )
    .register(
      createOwnRecordsListTool({
        listThoughtRecords: (input) =>
          options.entryIndex.listActiveEntriesByKindRange({
            kinds: ["thought"],
            sinceTs: input.sinceMs,
            untilTs: input.untilMs,
            limit: input.limit,
            ...(input.sessionId === undefined ? {} : { sessionId: input.sessionId }),
            ...(input.cursor === undefined ? {} : { cursor: input.cursor }),
          }),
        readThoughtRecord: (record) =>
          options.entryIndex.resolveEntityReferences(
            readStreamEntryAtOffset({
              dataDir: options.dataDir,
              sessionId: record.session_id,
              byteOffset: record.byte_offset,
              entryIndex: options.entryIndex,
            }),
          ),
        listJournalRecords: (input) => options.trainOfThoughtRepository.listForRange(input),
        listGoalDispositionRecords: (input) =>
          options.identityService.listGoalDispositionsInRange(input),
        disclosureLabelsForGoalDispositions: (events) =>
          identityEventDisclosureLabelsForCollection(
            events,
            options.episodicRepository,
            options.sourceStreamAudienceDisclosureResolver,
          ),
        clock: options.clock,
      }),
    )
    .register(
      createSemanticGetTool({
        recordEvidenceReader: options.recordEvidenceReader,
        semanticEdgeRepository: options.semanticEdgeRepository,
        readNode: async (id) => {
          const node = await options.semanticNodeRepository.get(id);
          if (node === null) return null;
          return {
            ...node,
            disclosureLabel: await resolveMemoryDisclosureLabelForEpisodeIds(
              options.episodicRepository,
              node.source_episode_ids,
            ),
          };
        },
      }),
    )
    .register(
      createSemanticWalkTool({
        recordEvidenceReader: options.recordEvidenceReader,
        walkGraph: async (fromId, walkOptions) => {
          const root = await options.semanticNodeRepository.get(fromId);

          if (root === null) {
            return [];
          }

          return annotateSemanticWalkSteps(
            await options.semanticGraph.walk(fromId, walkOptions),
            options.episodicRepository,
          );
        },
      }),
    )
    .register(
      createPromptSurfaceChangesTool({
        current: () => options.promptSurfaceHistoryRepository.current(),
        listChanges: (input) => options.promptSurfaceHistoryRepository.listChanges(input),
      }),
    )
    .register(
      createCommitmentsListTool({
        listCommitments: () =>
          options.commitmentRepository.list({
            activeOnly: true,
          }),
        disclosureLabelsForCommitments: (commitments) =>
          options.sourceStreamAudienceDisclosureResolver.resolveLabels({ commitments })
            .commitmentLabelsById,
      }),
    )
    .register(
      createOpenQuestionsCreateTool({
        createOpenQuestion: (input) => options.identityService.addOpenQuestion(input),
      }),
    )
    .register(
      createOpenQuestionsResolveTool({
        tracer: options.tracer,
        identityService: options.identityService,
        episodicRepository: options.episodicRepository,
        entryIndex: options.entryIndex,
        disclosureLabelForEvidence: async (episodeIds, streamEntryIds) =>
          combineMemoryDisclosureLabels([
            ...(episodeIds.length === 0
              ? []
              : [
                  await resolveMemoryDisclosureLabelForEpisodeIds(
                    options.episodicRepository,
                    episodeIds,
                  ),
                ]),
            // The episode arm resolves its label from the store; this one does not.
            // Existence was checked separately; the stream arm contributes one unknown per
            // cited entry by arity alone, and a stream-only resolution's
            // resolution_disclosure_label is that constant rather than a reading of the
            // entry it names. Failing closed is the point; it is not a derived label.
            ...streamEntryIds.map(() => unknownMemoryDisclosureLabel()),
          ]),
      }),
    )
    .register(
      createOpenQuestionsCorrectResolutionTool({
        identityService: options.identityService,
        openQuestionsRepository: options.openQuestionsRepository,
        episodicRepository: options.episodicRepository,
        entryIndex: options.entryIndex,
      }),
    )
    .register(
      createOpenQuestionsRuminationsTool({
        listRuminations: (listOptions) =>
          options.openQuestionsRepository.listRuminationsInRange(listOptions),
        getOpenQuestion: (id) => options.openQuestionsRepository.get(id),
        countRuminations: (id) => options.openQuestionsRepository.countRuminations(id),
        mergeTombstonePrimaryId: (id) =>
          options.openQuestionsRepository.mergeTombstonePrimaryId(id),
      }),
    )
    .register(
      createOpenQuestionsGetTool({
        openQuestionsRepository: options.openQuestionsRepository,
        identityService: options.identityService,
      }),
    )
    .register(
      createActionsGetTool({
        actionRepository: options.actionRepository,
        entityRepository: options.entityRepository,
      }),
    )
    .register(
      createGoalsRetireTool({
        goalsRepository: options.goalsRepository,
        disclosureLabelForGoal,
      }),
    )
    .register(
      createGoalsBlockTool({
        goalsRepository: options.goalsRepository,
        disclosureLabelForGoal,
      }),
    )
    .register(
      createGoalsUnblockTool({
        goalsRepository: options.goalsRepository,
        disclosureLabelForGoal,
      }),
    )
    .register(
      createJournalAppendTool({
        resolveSelfEntityId: () =>
          options.entityRepository.getSelf()?.id ??
          options.entityRepository.resolve("self", {
            kind: "self",
            provenance: "assistant_seeded",
          }),
        appendJournalEntry: (input) => options.trainOfThoughtRepository.append(input),
      }),
    )
    .register(
      createScheduledWakesCreateTool({
        scheduleWake: (input) => options.scheduledWakesRepository.schedule(input),
      }),
    )
    .register(
      createScheduledWakesListTool({
        listScheduledWakes: (input) => options.scheduledWakesRepository.list(input),
      }),
    )
    .register(
      createScheduledWakesCancelTool({
        cancelScheduledWake: (id) => options.scheduledWakesRepository.cancel(id),
      }),
    )
    .register(
      createIdentityEventsListForCognitionTool({
        listEvents: (listOptions) => options.identityService.listEvents(listOptions),
        disclosureLabelsForEvents: (events) =>
          identityEventDisclosureLabelsForCollection(
            events,
            options.episodicRepository,
            options.sourceStreamAudienceDisclosureResolver,
          ),
      }),
    )
    .register(
      createSkillsListTool({
        listSkills: (limit: number) => options.skillRepository.list(limit),
        listContextStatsForSkill: (skillId) =>
          options.skillRepository.listContextStatsForSkill(skillId),
      }),
    );

  if (options.reflectionInterval !== undefined) {
    const { get, set, clear } = createReflectionIntervalTools(options.reflectionInterval);
    toolDispatcher.register(get).register(set).register(clear);
  }

  if (options.recordCorrections !== undefined) {
    toolDispatcher.register(
      createRecordCorrectTool({
        recordCorrections: options.recordCorrections,
        createStreamWriter: options.createStreamWriter,
      }),
    );
  }
  return toolDispatcher;
}
