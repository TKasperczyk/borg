import { agentDeliveryMigrations } from "../cognition/ingestion/agent-deliveries.js";
// Opens Borg's configured storage engines and LanceDB tables.

import { join } from "node:path";

import { operatorAttentionMigrations } from "../memory/operator-attention/index.js";
import { autonomyMigrations } from "../autonomy/index.js";
import { promptOverrideMigrations } from "../cognition/prompts/override-migrations.js";
import { promptSurfaceHistoryMigrations } from "../cognition/prompts/prompt-surface-history-migrations.js";
import { closingPageSourcesMigrations } from "../cognition/persistence/closing-page-sources.js";
import {
  attachmentMigrations,
  createImagePerceptionTableSchema,
  imagePerceptionMigrations,
} from "../attachments/index.js";
import { DEFAULT_CONFIG, configSchema, loadConfig, type Config } from "../config/index.js";
import { executiveMigrations } from "../executive/index.js";
import { actionMigrations, createActionRecordsTableSchema } from "../memory/actions/index.js";
import { affectiveMigrations } from "../memory/affective/index.js";
import { activityMigrations } from "../memory/activity/index.js";
import { commitmentMigrations } from "../memory/commitments/index.js";
import { creatorDirectiveMigrations } from "../memory/creator-directives/index.js";
import { sharedStateMigrations } from "../memory/shared-state/index.js";
import { createEpisodesTableSchema, episodicMigrations } from "../memory/episodic/index.js";
import { identityMigrations } from "../memory/identity/index.js";
import { createSkillsTableSchema, proceduralMigrations } from "../memory/procedural/index.js";
import { relationalSlotMigrations } from "../memory/relational-slots/index.js";
import { createOpenQuestionsTableSchema, selfMigrations } from "../memory/self/index.js";
import { selfDecisionMigrations } from "../memory/self-decisions/index.js";
import { trainOfThoughtMigrations } from "../memory/train-of-thought/index.js";
import {
  createObservedEventsTableSchema,
  observedEventMigrations,
} from "../memory/observed-events/index.js";
import { createSemanticNodesTableSchema, semanticMigrations } from "../memory/semantic/index.js";
import { socialMigrations } from "../memory/social/index.js";
import { offlineMigrations } from "../offline/index.js";
import { retrievalMigrations } from "../retrieval/index.js";
import { sessionMigrations } from "../sessions/index.js";
import { LanceDbStore, type LanceDbTable } from "../storage/lancedb/index.js";
import {
  composeMigrations,
  openDatabase,
  type Migration,
  type SqliteDatabase,
} from "../storage/sqlite/index.js";
import { streamEntryIndexMigrations, streamWatermarkMigrations } from "../stream/index.js";

export type BorgStorage = {
  sqlite: SqliteDatabase;
  lance: LanceDbStore;
};

export type BorgLanceTables = {
  episodesTable: LanceDbTable;
  semanticNodesTable: LanceDbTable;
  openQuestionsTable: LanceDbTable;
  skillsTable: LanceDbTable;
  actionRecordsTable: LanceDbTable;
  imagePerceptionsTable: LanceDbTable;
  observedEventsTable: LanceDbTable;
};

export function resolveBorgConfig(options: {
  config?: Config;
  env?: NodeJS.ProcessEnv;
  dataDir?: string;
}): Config {
  const rawConfig = options.config ?? loadConfig({ env: options.env, dataDir: options.dataDir });

  return configSchema.parse({
    ...DEFAULT_CONFIG,
    ...rawConfig,
    dataDir: options.dataDir ?? rawConfig.dataDir ?? DEFAULT_CONFIG.dataDir,
    defaultUser: rawConfig.defaultUser ?? DEFAULT_CONFIG.defaultUser,
    perception: {
      ...DEFAULT_CONFIG.perception,
      ...rawConfig.perception,
    },
    affective: {
      ...DEFAULT_CONFIG.affective,
      ...(rawConfig as Partial<Config>).affective,
    },
    embedding: {
      ...DEFAULT_CONFIG.embedding,
      ...rawConfig.embedding,
    },
    anthropic: {
      ...DEFAULT_CONFIG.anthropic,
      ...rawConfig.anthropic,
      models: {
        ...DEFAULT_CONFIG.anthropic.models,
        ...rawConfig.anthropic?.models,
      },
    },
    attachments: {
      ...DEFAULT_CONFIG.attachments,
      ...(rawConfig as Partial<Config>).attachments,
    },
    streamIngestion: {
      ...DEFAULT_CONFIG.streamIngestion,
      ...(rawConfig as Partial<Config>).streamIngestion,
      settle: {
        ...DEFAULT_CONFIG.streamIngestion.settle,
        ...(rawConfig as Partial<Config>).streamIngestion?.settle,
      },
      preTurnCatchup: {
        ...DEFAULT_CONFIG.streamIngestion.preTurnCatchup,
        ...(rawConfig as Partial<Config>).streamIngestion?.preTurnCatchup,
      },
    },
    cognition: {
      ...DEFAULT_CONFIG.cognition,
      ...(rawConfig as Partial<Config>).cognition,
      actionLifecycle: {
        ...DEFAULT_CONFIG.cognition.actionLifecycle,
        ...(rawConfig as Partial<Config>).cognition?.actionLifecycle,
      },
    },
    generation: {
      ...DEFAULT_CONFIG.generation,
      ...(rawConfig as Partial<Config>).generation,
      cognition: {
        ...DEFAULT_CONFIG.generation.cognition,
        ...(rawConfig as Partial<Config>).generation?.cognition,
        thinking: {
          ...DEFAULT_CONFIG.generation.cognition.thinking,
          ...(rawConfig as Partial<Config>).generation?.cognition?.thinking,
        },
      },
      evidenceLedger: {
        ...DEFAULT_CONFIG.generation.evidenceLedger,
        ...(rawConfig as Partial<Config>).generation?.evidenceLedger,
      },
      postGenerationGuards: {
        ...DEFAULT_CONFIG.generation.postGenerationGuards,
        ...(rawConfig as Partial<Config>).generation?.postGenerationGuards,
        commitment: {
          ...DEFAULT_CONFIG.generation.postGenerationGuards.commitment,
          ...(rawConfig as Partial<Config>).generation?.postGenerationGuards?.commitment,
        },
        closurePressure: {
          ...DEFAULT_CONFIG.generation.postGenerationGuards.closurePressure,
          ...(rawConfig as Partial<Config>).generation?.postGenerationGuards?.closurePressure,
        },
      },
    },
    executive: {
      ...DEFAULT_CONFIG.executive,
      ...(rawConfig as Partial<Config>).executive,
    },
    offline: {
      ...DEFAULT_CONFIG.offline,
      ...rawConfig.offline,
      consolidator: {
        ...DEFAULT_CONFIG.offline.consolidator,
        ...rawConfig.offline?.consolidator,
      },
      reflector: {
        ...DEFAULT_CONFIG.offline.reflector,
        ...rawConfig.offline?.reflector,
      },
      associator: {
        ...DEFAULT_CONFIG.offline.associator,
        ...rawConfig.offline?.associator,
      },
      proceduralSynthesizer: {
        ...DEFAULT_CONFIG.offline.proceduralSynthesizer,
        ...rawConfig.offline?.proceduralSynthesizer,
      },
      curator: {
        ...DEFAULT_CONFIG.offline.curator,
        ...rawConfig.offline?.curator,
      },
      overseer: {
        ...DEFAULT_CONFIG.offline.overseer,
        ...rawConfig.offline?.overseer,
      },
      reviewResolver: {
        ...DEFAULT_CONFIG.offline.reviewResolver,
        ...rawConfig.offline?.reviewResolver,
      },
      ruminator: {
        ...DEFAULT_CONFIG.offline.ruminator,
        ...rawConfig.offline?.ruminator,
      },
      selfNarrator: {
        ...DEFAULT_CONFIG.offline.selfNarrator,
        ...rawConfig.offline?.selfNarrator,
      },
      livedExperienceDaySummarizer: {
        ...DEFAULT_CONFIG.offline.livedExperienceDaySummarizer,
        ...rawConfig.offline?.livedExperienceDaySummarizer,
      },
      beliefReviser: {
        ...DEFAULT_CONFIG.offline.beliefReviser,
        ...rawConfig.offline?.beliefReviser,
      },
      creatorDirectiveReconciler: {
        ...DEFAULT_CONFIG.offline.creatorDirectiveReconciler,
        ...rawConfig.offline?.creatorDirectiveReconciler,
      },
      commitmentReconciler: {
        ...DEFAULT_CONFIG.offline.commitmentReconciler,
        ...rawConfig.offline?.commitmentReconciler,
      },
      semanticExtractor: {
        ...DEFAULT_CONFIG.offline.semanticExtractor,
        ...rawConfig.offline?.semanticExtractor,
      },
    },
    autonomy: {
      ...DEFAULT_CONFIG.autonomy,
      ...rawConfig.autonomy,
      executiveFocus: {
        ...DEFAULT_CONFIG.autonomy.executiveFocus,
        ...rawConfig.autonomy?.executiveFocus,
      },
      triggers: {
        ...DEFAULT_CONFIG.autonomy.triggers,
        ...rawConfig.autonomy?.triggers,
        commitmentExpiring: {
          ...DEFAULT_CONFIG.autonomy.triggers.commitmentExpiring,
          ...rawConfig.autonomy?.triggers?.commitmentExpiring,
        },
        openQuestionDormant: {
          ...DEFAULT_CONFIG.autonomy.triggers.openQuestionDormant,
          ...rawConfig.autonomy?.triggers?.openQuestionDormant,
        },
        scheduledReflection: {
          ...DEFAULT_CONFIG.autonomy.triggers.scheduledReflection,
          ...rawConfig.autonomy?.triggers?.scheduledReflection,
        },
        scheduledWake: {
          ...DEFAULT_CONFIG.autonomy.triggers.scheduledWake,
          ...rawConfig.autonomy?.triggers?.scheduledWake,
        },
      },
    },
  });
}

export function createMigrations(): Migration[] {
  return composeMigrations(
    episodicMigrations,
    selfMigrations,
    executiveMigrations,
    identityMigrations,
    affectiveMigrations,
    retrievalMigrations,
    semanticMigrations,
    commitmentMigrations,
    sharedStateMigrations,
    socialMigrations,
    proceduralMigrations,
    relationalSlotMigrations,
    actionMigrations,
    offlineMigrations,
    autonomyMigrations,
    streamWatermarkMigrations,
    streamEntryIndexMigrations,
    attachmentMigrations,
    imagePerceptionMigrations,
    promptOverrideMigrations,
    sessionMigrations,
    creatorDirectiveMigrations,
    activityMigrations,
    selfDecisionMigrations,
    observedEventMigrations,
    trainOfThoughtMigrations,
    promptSurfaceHistoryMigrations,
    operatorAttentionMigrations,
    agentDeliveryMigrations,
    closingPageSourcesMigrations,
  );
}

// The SQLite bank file inside a tenant's dataDir. Exported because tenant
// DISCOVERY (BorgPool.listTenantIds) keys on its presence to tell a real bank
// apart from an unrelated directory that happens to sit under the pool root.
export const BANK_DB_FILENAME = "borg.db";

export function openBorgStorage(config: Config): BorgStorage {
  return {
    sqlite: openDatabase(join(config.dataDir, BANK_DB_FILENAME), {
      migrations: createMigrations(),
    }),
    lance: new LanceDbStore({
      uri: join(config.dataDir, "lancedb"),
    }),
  };
}

export async function openBorgLanceTables(options: {
  lance: LanceDbStore;
  embeddingDimensions: number;
}): Promise<BorgLanceTables> {
  const episodesTable = await options.lance.openTable({
    name: "episodes",
    schema: createEpisodesTableSchema(options.embeddingDimensions),
  });
  const semanticNodesTable = await options.lance.openTable({
    name: "semantic_nodes",
    schema: createSemanticNodesTableSchema(options.embeddingDimensions),
  });
  const openQuestionsTable = await options.lance.openTable({
    name: "open_questions",
    schema: createOpenQuestionsTableSchema(options.embeddingDimensions),
  });
  const skillsTable = await options.lance.openTable({
    name: "skills",
    schema: createSkillsTableSchema(options.embeddingDimensions),
  });
  const actionRecordsTable = await options.lance.openTable({
    name: "action_records",
    schema: createActionRecordsTableSchema(options.embeddingDimensions),
  });
  const imagePerceptionsTable = await options.lance.openTable({
    name: "image_perception_embeddings",
    schema: createImagePerceptionTableSchema(options.embeddingDimensions),
  });
  const observedEventsTable = await options.lance.openTable({
    name: "observed_events",
    schema: createObservedEventsTableSchema(options.embeddingDimensions),
  });

  return {
    episodesTable,
    semanticNodesTable,
    openQuestionsTable,
    skillsTable,
    actionRecordsTable,
    imagePerceptionsTable,
    observedEventsTable,
  };
}
