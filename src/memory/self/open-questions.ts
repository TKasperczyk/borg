import { openQuestionReviewSchema } from "./open-question-review.js";
import type { ReviewLookup } from "../review-queue/review-lookup.js";
import { FailureReportTracker } from "../../util/failure-reports.js";
import {
  MAX_RESOLUTION_CORRECTIONS,
  correctionEvidenceKey,
  formatResolutionCorrections,
  openQuestionResolutionIdentity,
  isSameOpenQuestionResolution,
  resolutionCorrectionFieldsSchema,
  resolutionCorrectionSchema,
  type ResolutionCorrectionFields,
  type ResolutionCorrectionWriter,
} from "./resolution-corrections.js";
import type { IdentityEventRepository } from "../identity/repository.js";
import {
  identityEventAction,
  recordIdentityEvent,
  runIdentityWrite,
} from "./shared/identity-events.js";
import { createHash } from "node:crypto";

import { z } from "zod";

import type { EmbeddingClient } from "../../embeddings/index.js";
import {
  LanceDbTable,
  float64Field,
  schema,
  utf8Field,
  vectorField,
} from "../../storage/lancedb/index.js";
import { getDistance, toSimilarity } from "../../storage/lancedb/vector-results.js";
import {
  quoteSqlString,
  toFloat32Array,
  type Float32ArrayCodecOptions,
} from "../../storage/codecs.js";
import { SqliteDatabase } from "../../storage/sqlite/index.js";
import { tableExists } from "../../storage/sqlite/migrations-utils.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { dedupePreservingOrder } from "../../util/collections.js";
import { ProvenanceError, StorageError } from "../../util/errors.js";
import { clamp } from "../../util/math.js";
import {
  createOpenQuestionId,
  maintenanceRunIdHelpers,
  openQuestionIdHelpers,
  parseOpenQuestionId,
  type EntityId,
  type SharedStateEntryId,
  type GoalId,
  type MaintenanceRunId,
  type OpenQuestionId,
} from "../../util/ids.js";
import { assertJsonValue, serializeJsonValue, type JsonValue } from "../../util/json-value.js";
import { episodeIdSchema } from "../episodic/types.js";
import { semanticNodeIdSchema } from "../semantic/types.js";
import {
  assertIdentityCasUpdated,
  expectedRecordVersion,
  nextRecordVersion,
  type IdentityCasOptions,
} from "../common/cas.js";
import {
  combineMemoryDisclosureLabels,
  parseMemoryDisclosureLabel,
  renderMemoryDisclosureLabelForModel,
  unknownMemoryDisclosureLabel,
  type MemoryDisclosureLabel,
} from "../common/disclosure-label.js";
import {
  parseStoredProvenance,
  provenanceSchema,
  toStoredProvenance,
  type Provenance,
} from "../common/provenance.js";
import {
  OPEN_QUESTION_SOURCES,
  OPEN_QUESTION_STATUSES,
  goalIdSchema,
  openQuestionAudienceEntityIdSchema,
  openQuestionIdSchema,
  openQuestionPatchSchema,
  openQuestionRecordSchema,
  openQuestionResolvedByArtifactEntryIdSchema,
  openQuestionResolutionStreamEntryIdSchema,
  openQuestionSchema,
  openQuestionSourceSchema,
  openQuestionStatusSchema,
  type OpenQuestion,
  type OpenQuestionGoalLookupOptions,
  type OpenQuestionHandleLookupOptions,
  type OpenQuestionListOptions,
  type OpenQuestionPatch,
  type OpenQuestionSearchCandidate,
  type OpenQuestionSimilarLookupOptions,
  type OpenQuestionSource,
  type OpenQuestionStatus,
} from "./types.js";

export {
  OPEN_QUESTION_SOURCES,
  OPEN_QUESTION_STATUSES,
  openQuestionAudienceEntityIdSchema,
  openQuestionIdSchema,
  openQuestionPatchSchema,
  openQuestionRecordSchema,
  openQuestionResolvedByArtifactEntryIdSchema,
  openQuestionResolutionStreamEntryIdSchema,
  openQuestionSchema,
  openQuestionSourceSchema,
  openQuestionStatusSchema,
};
export type {
  OpenQuestion,
  OpenQuestionGoalLookupOptions,
  OpenQuestionHandleLookupOptions,
  OpenQuestionListOptions,
  OpenQuestionPatch,
  OpenQuestionSearchCandidate,
  OpenQuestionSimilarLookupOptions,
  OpenQuestionSource,
  OpenQuestionStatus,
} from "./types.js";

export type OpenQuestionEmbeddingBackfillReport = {
  scanned: number;
  embedded: number;
  skipped: number;
  failed: number;
};

export type OpenQuestionEmbeddingFailureDetails = {
  operation: "insert" | "update" | "metadata_sync" | "backfill";
  questionId: OpenQuestionId;
  question: string;
};

export type OpenQuestionResolveOptions = IdentityCasOptions & {
  resolvedByArtifactEntryId?: SharedStateEntryId | null;
  auditContext?: {
    provenance: Provenance;
    reason?: string | null;
    reviewItemId?: number | null;
    identityEventRepository?: IdentityEventRepository;
  };
};

export type OpenQuestionRumination = {
  id: number;
  open_question_id: OpenQuestionId;
  note: string;
  tensions: string[];
  connected_open_question_ids: OpenQuestionId[];
  evidence_episode_ids: z.infer<typeof episodeIdSchema>[];
  evidence_stream_entry_ids: z.infer<typeof openQuestionResolutionStreamEntryIdSchema>[];
  source_process: string;
  source_run_id: MaintenanceRunId | null;
  source_turn_id: string | null;
  provenance: Provenance;
  created_at: number;
};

export type OpenQuestionRuminationInput = {
  open_question_id: OpenQuestionId;
  note: string;
  tensions?: readonly string[];
  connected_open_question_ids?: readonly OpenQuestionId[];
  evidence_episode_ids?: readonly z.infer<typeof episodeIdSchema>[];
  evidence_stream_entry_ids?: readonly z.infer<typeof openQuestionResolutionStreamEntryIdSchema>[];
  source_process: string;
  source_run_id?: MaintenanceRunId | null;
  source_turn_id?: string | null;
  provenance: Provenance;
  created_at?: number;
};

export type OpenQuestionRuminationListOptions = {
  limit?: number;
};

export type OpenQuestionRuminationRangeOptions = {
  sinceMs: number;
  untilMs: number;
  openQuestionId?: OpenQuestionId;
  limit?: number;
};

export type OpenQuestionRuminationRunStampResult = {
  question: OpenQuestion;
  stamped: boolean;
  rumination: OpenQuestionRumination | null;
};

export type OpenQuestionRuminationRunStampInput = {
  open_question_id: OpenQuestionId;
  source_run_id: MaintenanceRunId;
  next_unresolved_rumination_ticks: number;
  rumination?: Omit<OpenQuestionRuminationInput, "open_question_id" | "source_run_id"> | null;
};

export type OpenQuestionDuplicateMergeReferenceCounts = {
  ruminations: number;
  rumination_connections: number;
  rumination_stamps: number;
  actions: number;
  shared_state_entries: number;
  review_queue_items: number;
  recall_states: number;
  stream_watermarks: number;
};

export type OpenQuestionDuplicateMergeResult = {
  primary: OpenQuestion;
  duplicate: OpenQuestion;
  reparented: OpenQuestionDuplicateMergeReferenceCounts;
};

export type OpenQuestionDuplicateMergeOptions = {
  expectedPrimaryVersion?: number;
  expectedDuplicateVersion?: number;
};

type OpenQuestionVectorRow = {
  id: string;
  question: string;
  status: string;
  audience_entity_id: string | null;
  related_semantic_node_ids: string;
  urgency: number;
  created_at: number;
  last_touched: number;
  embedding: number[];
  _distance?: number;
};

const maintenanceRunIdSchema = z
  .string()
  .refine((value) => maintenanceRunIdHelpers.is(value), {
    message: "Invalid maintenance run id",
  })
  .transform((value) => value as MaintenanceRunId);

export type OpenQuestionReversalOptions = IdentityCasOptions & {
  auditContext?: { reason: string; provenance: Provenance };
};

export type OpenQuestionsRepositoryOptions = {
  identityEventRepository?: IdentityEventRepository;
  reviewLookup?: ReviewLookup;
  db: SqliteDatabase;
  table?: LanceDbTable;
  embeddingClient?: EmbeddingClient;
  clock?: Clock;
  onEmbeddingFailure?: (
    error: unknown,
    details: OpenQuestionEmbeddingFailureDetails,
  ) => void | Promise<void>;
};

const OPEN_QUESTION_VECTOR_CODEC = {
  arrayLikeErrorMessage: "Open question embedding must be array-like",
  nonFiniteErrorMessage: "Open question embedding contains a non-finite value",
  errorCode: "OPEN_QUESTION_INVALID",
} satisfies Float32ArrayCodecOptions;

export function createOpenQuestionsTableSchema(dimensions: number) {
  return schema([
    utf8Field("id"),
    utf8Field("question"),
    utf8Field("status"),
    utf8Field("audience_entity_id", true),
    utf8Field("related_semantic_node_ids"),
    float64Field("urgency"),
    float64Field("created_at"),
    float64Field("last_touched"),
    vectorField("embedding", dimensions),
  ]);
}

function parseIdArray<T>(value: string, schema: z.ZodType<T>, label: string): T[] {
  let parsed: unknown;

  try {
    parsed = JSON.parse(value) as unknown;
  } catch (error) {
    throw new StorageError(`Failed to parse ${label}`, {
      cause: error,
      code: "OPEN_QUESTION_INVALID",
    });
  }

  const result = z.array(schema).safeParse(parsed);

  if (!result.success) {
    throw new StorageError(`Invalid ${label}`, {
      cause: result.error,
      code: "OPEN_QUESTION_INVALID",
    });
  }

  return result.data;
}

function normalizeQuestionForDedupe(text: string): string {
  return text.normalize("NFKC").trim().toLowerCase().replace(/\s+/gu, " ");
}

function isVisibleToAudience(
  question: OpenQuestion,
  audienceEntityId: EntityId | null | undefined,
): boolean {
  if (audienceEntityId === null || audienceEntityId === undefined) {
    return question.audience_entity_id === null;
  }

  return question.audience_entity_id === null || question.audience_entity_id === audienceEntityId;
}

function buildVectorVisibilityWhereClause(
  audienceEntityId: EntityId | null | undefined,
): string | undefined {
  if (audienceEntityId === undefined) {
    return undefined;
  }

  if (audienceEntityId === null) {
    return "audience_entity_id IS NULL";
  }

  return `(audience_entity_id IS NULL OR audience_entity_id = ${quoteSqlString(audienceEntityId)})`;
}

function vectorRowFromQuestion(
  question: OpenQuestion,
  embedding: Float32Array,
): OpenQuestionVectorRow {
  return {
    id: question.id,
    question: question.question,
    status: question.status,
    audience_entity_id: question.audience_entity_id,
    related_semantic_node_ids: serializeJsonValue(question.related_semantic_node_ids),
    urgency: question.urgency,
    created_at: question.created_at,
    last_touched: question.last_touched,
    embedding: Array.from(embedding),
  };
}

export function buildOpenQuestionDedupeKey(input: {
  question: string;
  relatedEpisodeIds: readonly z.infer<typeof episodeIdSchema>[];
  relatedSemanticNodeIds: readonly z.infer<typeof semanticNodeIdSchema>[];
  audienceEntityId?: EntityId | null;
}): string {
  const relatedIdsPayload = JSON.stringify({
    relatedEpisodeIds: [...input.relatedEpisodeIds].sort(),
    relatedSemanticNodeIds: [...input.relatedSemanticNodeIds].sort(),
    ...(input.audienceEntityId === null || input.audienceEntityId === undefined
      ? {}
      : {
          audienceEntityId: input.audienceEntityId,
        }),
  });

  const questionHash = createHash("sha1")
    .update(normalizeQuestionForDedupe(input.question))
    .digest("hex");
  const relatedHash = createHash("sha1").update(relatedIdsPayload).digest("hex");

  return `v2:${questionHash}|${relatedHash}`;
}

export function mapOpenQuestionRow(row: Record<string, unknown>): OpenQuestion {
  const disclosureLabel =
    row.disclosure_label === null ||
    row.disclosure_label === undefined ||
    row.disclosure_label === ""
      ? undefined
      : parseMemoryDisclosureLabel(row.disclosure_label);
  const parsed = openQuestionRecordSchema.safeParse({
    id: row.id,
    record_version: Number(row.record_version ?? 1),
    question: row.question,
    urgency: Number(row.urgency),
    status: row.status,
    ...(row.review_id == null ? {} : { review_id: Number(row.review_id) }),
    goal_id: row.goal_id === null || row.goal_id === undefined ? null : row.goal_id,
    audience_entity_id:
      row.audience_entity_id === null || row.audience_entity_id === undefined
        ? null
        : row.audience_entity_id,
    related_episode_ids: parseIdArray(
      String(row.related_episode_ids ?? "[]"),
      episodeIdSchema,
      "open question related_episode_ids",
    ),
    related_semantic_node_ids: parseIdArray(
      String(row.related_semantic_node_ids ?? "[]"),
      semanticNodeIdSchema,
      "open question related_semantic_node_ids",
    ),
    ...(disclosureLabel === undefined ? {} : { disclosure_label: disclosureLabel }),
    provenance:
      row.provenance_kind === null || row.provenance_kind === undefined
        ? null
        : parseStoredProvenance({
            provenance_kind: row.provenance_kind,
            provenance_episode_ids: row.provenance_episode_ids,
            provenance_process: row.provenance_process,
          }),
    source: row.source,
    created_at: Number(row.created_at),
    last_touched: Number(row.last_touched),
    resolution_evidence_episode_ids: parseIdArray(
      String(row.resolution_evidence_episode_ids ?? "[]"),
      episodeIdSchema,
      "open question resolution_evidence_episode_ids",
    ),
    resolution_evidence_stream_entry_ids: parseIdArray(
      String(row.resolution_evidence_stream_entry_ids ?? "[]"),
      openQuestionResolutionStreamEntryIdSchema,
      "open question resolution_evidence_stream_entry_ids",
    ),
    resolution_disclosure_label: parseMemoryDisclosureLabel(row.resolution_disclosure_label),
    resolution_corrections: parseIdArray(
      String(row.resolution_corrections ?? "[]"),
      resolutionCorrectionSchema,
      "open question resolution corrections",
    ),
    resolution_note:
      row.resolution_note === null || row.resolution_note === undefined
        ? null
        : String(row.resolution_note),
    resolved_at:
      row.resolved_at === null || row.resolved_at === undefined ? null : Number(row.resolved_at),
    resolution_version: row.resolution_version == null ? null : Number(row.resolution_version),
    abandoned_reason:
      row.abandoned_reason === null || row.abandoned_reason === undefined
        ? null
        : String(row.abandoned_reason),
    abandoned_at:
      row.abandoned_at === null || row.abandoned_at === undefined ? null : Number(row.abandoned_at),
    resolved_by_artifact_entry_id:
      row.resolved_by_artifact_entry_id === null || row.resolved_by_artifact_entry_id === undefined
        ? null
        : String(row.resolved_by_artifact_entry_id),
    unresolved_rumination_ticks:
      row.unresolved_rumination_ticks === null || row.unresolved_rumination_ticks === undefined
        ? 0
        : Number(row.unresolved_rumination_ticks),
    last_ruminated_at:
      row.last_ruminated_at === null || row.last_ruminated_at === undefined
        ? null
        : Number(row.last_ruminated_at),
    consecutive_refusals: Number(row.consecutive_refusals ?? 0),
    last_rumination_attempt_outcome: row.last_rumination_attempt_outcome ?? null,
    last_rumination_attempt_at: row.last_rumination_attempt_at ?? null,
    refusal_backoff_until: row.refusal_backoff_until ?? null,
  });

  if (!parsed.success) {
    throw new StorageError("Open question row failed validation", {
      cause: parsed.error,
      code: "OPEN_QUESTION_INVALID",
    });
  }

  return parsed.data;
}

export function mapOpenQuestionRuminationRow(row: Record<string, unknown>): OpenQuestionRumination {
  const parsed = z
    .object({
      id: z.number().int().positive(),
      open_question_id: openQuestionIdSchema,
      note: z.string().min(1),
      tensions: z.array(z.string()),
      connected_open_question_ids: z.array(openQuestionIdSchema),
      evidence_episode_ids: z.array(episodeIdSchema),
      evidence_stream_entry_ids: z.array(openQuestionResolutionStreamEntryIdSchema),
      source_process: z.string().min(1),
      source_run_id: maintenanceRunIdSchema.nullable(),
      source_turn_id: z.string().min(1).nullable(),
      provenance: provenanceSchema,
      created_at: z.number().int().nonnegative(),
    })
    .safeParse({
      id: Number(row.id),
      open_question_id: row.open_question_id,
      note: row.note,
      tensions: parseIdArray(
        String(row.tensions ?? "[]"),
        z.string(),
        "open question rumination tensions",
      ),
      connected_open_question_ids: parseIdArray(
        String(row.connected_open_question_ids ?? "[]"),
        openQuestionIdSchema,
        "open question rumination connected_open_question_ids",
      ),
      evidence_episode_ids: parseIdArray(
        String(row.evidence_episode_ids ?? "[]"),
        episodeIdSchema,
        "open question rumination evidence_episode_ids",
      ),
      evidence_stream_entry_ids: parseIdArray(
        String(row.evidence_stream_entry_ids ?? "[]"),
        openQuestionResolutionStreamEntryIdSchema,
        "open question rumination evidence_stream_entry_ids",
      ),
      source_process: row.source_process,
      source_run_id:
        row.source_run_id === null || row.source_run_id === undefined ? null : row.source_run_id,
      source_turn_id:
        row.source_turn_id === null || row.source_turn_id === undefined ? null : row.source_turn_id,
      provenance: parseStoredProvenance({
        provenance_kind: row.provenance_kind,
        provenance_episode_ids: row.provenance_episode_ids,
        provenance_process: row.provenance_process,
      }),
      created_at: Number(row.created_at),
    });

  if (!parsed.success) {
    throw new StorageError("Open question rumination row failed validation", {
      cause: parsed.error,
      code: "OPEN_QUESTION_RUMINATION_INVALID",
    });
  }

  return parsed.data;
}

function uniqueNonEmptyStrings(values: readonly string[] | undefined): string[] {
  return [...new Set((values ?? []).filter((value) => value.length > 0))];
}

function parseJsonColumn(value: unknown, label: string): JsonValue {
  try {
    const parsed = JSON.parse(String(value)) as unknown;
    assertJsonValue(parsed);
    return parsed;
  } catch (error) {
    throw new StorageError(`Failed to parse ${label}`, {
      cause: error,
      code: "OPEN_QUESTION_REFERENCE_INVALID",
    });
  }
}

// Open-question ids and recall-handle keys are machine-generated source handles.
// Moving an exact handle is structural bookkeeping, not an interpretation of text.
function reparentOpenQuestionHandles(
  value: JsonValue,
  duplicateId: OpenQuestionId,
  primaryId: OpenQuestionId,
): JsonValue {
  const duplicateRecallKey = `open_question:${duplicateId}`;
  const primaryRecallKey = `open_question:${primaryId}`;

  if (typeof value === "string") {
    if (value === duplicateId) {
      return primaryId;
    }

    return value === duplicateRecallKey ? primaryRecallKey : value;
  }

  if (value === null || typeof value !== "object") {
    return value;
  }

  if (Array.isArray(value)) {
    return value.map((item) => reparentOpenQuestionHandles(item, duplicateId, primaryId));
  }

  const result: { [key: string]: JsonValue } = {};
  const entries = Object.entries(value).sort(([leftKey], [rightKey]) => {
    const leftIsDuplicate = leftKey === duplicateId || leftKey === duplicateRecallKey;
    const rightIsDuplicate = rightKey === duplicateId || rightKey === duplicateRecallKey;
    return Number(leftIsDuplicate) - Number(rightIsDuplicate);
  });

  for (const [key, nestedValue] of entries) {
    const nextKey =
      key === duplicateId ? primaryId : key === duplicateRecallKey ? primaryRecallKey : key;
    const nextValue = reparentOpenQuestionHandles(nestedValue, duplicateId, primaryId);
    const existing = result[nextKey];

    // The only expected key collision is recall-state suppression expiry. Keep
    // the later expiry; otherwise preserve the value already held by the primary.
    if (typeof existing === "number" && typeof nextValue === "number") {
      result[nextKey] = Math.max(existing, nextValue);
    } else if (existing === undefined) {
      result[nextKey] = nextValue;
    }
  }

  return result;
}

const OPEN_QUESTION_MERGE_TOMBSTONE_PREFIX = "merged:";
const OPEN_QUESTION_MERGE_TOMBSTONE_INFIX = ":into:";

function openQuestionMergeTombstoneDedupeKey(
  duplicateId: OpenQuestionId,
  primaryId: OpenQuestionId,
): string {
  return `${OPEN_QUESTION_MERGE_TOMBSTONE_PREFIX}${duplicateId}${OPEN_QUESTION_MERGE_TOMBSTONE_INFIX}${primaryId}`;
}

// Inverse of the key above. The grammar is machine-minted by the merge itself and carries only
// ids, so reading it back is a source-handle lookup, not an interpretation of the row's prose.
function parseOpenQuestionMergeTombstoneDedupeKey(
  dedupeKey: string | null,
): { duplicateId: OpenQuestionId; primaryId: OpenQuestionId } | null {
  if (dedupeKey === null || !dedupeKey.startsWith(OPEN_QUESTION_MERGE_TOMBSTONE_PREFIX)) {
    return null;
  }

  const infixIndex = dedupeKey.indexOf(
    OPEN_QUESTION_MERGE_TOMBSTONE_INFIX,
    OPEN_QUESTION_MERGE_TOMBSTONE_PREFIX.length,
  );

  if (infixIndex === -1) {
    return null;
  }

  const duplicateId = openQuestionIdSchema.safeParse(
    dedupeKey.slice(OPEN_QUESTION_MERGE_TOMBSTONE_PREFIX.length, infixIndex),
  );
  const primaryId = openQuestionIdSchema.safeParse(
    dedupeKey.slice(infixIndex + OPEN_QUESTION_MERGE_TOMBSTONE_INFIX.length),
  );

  if (!duplicateId.success || !primaryId.success) {
    return null;
  }

  return { duplicateId: duplicateId.data, primaryId: primaryId.data };
}

export class OpenQuestionsRepository {
  private readonly clock: Clock;
  private readonly pendingEmbeddingTasks = new Set<Promise<unknown>>();
  private readonly failureReports = new FailureReportTracker("open-question embedding failure");

  constructor(private readonly options: OpenQuestionsRepositoryOptions) {
    this.clock = options.clock ?? new SystemClock();
  }

  private get db(): SqliteDatabase {
    return this.options.db;
  }

  private get table(): LanceDbTable | undefined {
    return this.options.table;
  }

  private get embeddingClient(): EmbeddingClient | undefined {
    return this.options.embeddingClient;
  }

  private hasVectorStorage(): boolean {
    return this.table !== undefined && this.embeddingClient !== undefined;
  }

  private enqueueEmbeddingTask(task: Promise<void>): void {
    this.pendingEmbeddingTasks.add(task);
    void task.finally(() => {
      this.pendingEmbeddingTasks.delete(task);
    });
  }

  private async reportEmbeddingFailure(
    error: unknown,
    details: OpenQuestionEmbeddingFailureDetails,
  ): Promise<void> {
    await this.failureReports.report(() => this.options.onEmbeddingFailure?.(error, details));
  }

  private async readStoredEmbedding(id: OpenQuestionId): Promise<Float32Array | null> {
    const table = this.table;

    if (table === undefined) {
      return null;
    }

    const [row] = await table.list({
      where: `id = ${quoteSqlString(id)}`,
      limit: 1,
      columns: ["embedding"],
    });

    if (row === undefined) {
      return null;
    }

    return toFloat32Array(row.embedding, OPEN_QUESTION_VECTOR_CODEC);
  }

  private async upsertQuestionVector(
    question: OpenQuestion,
    operation: OpenQuestionEmbeddingFailureDetails["operation"],
    options: { forceEmbed?: boolean; skipIfMissing?: boolean } = {},
  ): Promise<void> {
    const table = this.table;
    const embeddingClient = this.embeddingClient;

    if (table === undefined || embeddingClient === undefined) {
      return;
    }

    try {
      const storedEmbedding =
        options.forceEmbed === true ? null : await this.readStoredEmbedding(question.id);

      if (options.skipIfMissing === true && storedEmbedding === null) {
        return;
      }

      const embedding = storedEmbedding ?? (await embeddingClient.embed(question.question));

      await table.upsert([vectorRowFromQuestion(question, embedding)], {
        on: "id",
      });
    } catch (error) {
      await this.reportEmbeddingFailure(error, {
        operation,
        questionId: question.id,
        question: question.question,
      });
    }
  }

  private scheduleQuestionVectorUpsert(
    question: OpenQuestion,
    operation: OpenQuestionEmbeddingFailureDetails["operation"],
    options: { forceEmbed?: boolean; skipIfMissing?: boolean } = {},
  ): void {
    if (!this.hasVectorStorage()) {
      return;
    }

    this.enqueueEmbeddingTask(this.upsertQuestionVector(question, operation, options));
  }

  async waitForPendingEmbeddings(): Promise<void> {
    while (this.pendingEmbeddingTasks.size > 0) {
      await Promise.allSettled([...this.pendingEmbeddingTasks]);
    }
    await this.failureReports.flush();
  }

  async getEmbeddedQuestionIds(ids: readonly OpenQuestionId[]): Promise<Set<OpenQuestionId>> {
    const table = this.table;
    const uniqueIds = [...new Set(ids)];

    if (table === undefined || uniqueIds.length === 0) {
      return new Set();
    }

    const rows = await table.list({
      where: `id IN (${uniqueIds.map((id) => quoteSqlString(id)).join(", ")})`,
      columns: ["id"],
    });

    return new Set(
      rows
        .map((row) => String(row.id))
        .filter((id) => openQuestionIdHelpers.is(id))
        .map((id) => parseOpenQuestionId(id)),
    );
  }

  async searchByVector(
    vector: Float32Array,
    options: {
      status?: OpenQuestionStatus;
      visibleToAudienceEntityId?: EntityId | null;
      limit?: number;
      minSimilarity?: number;
    } = {},
  ): Promise<OpenQuestionSearchCandidate[]> {
    const table = this.table;

    if (table === undefined) {
      return [];
    }

    const limit = Math.max(1, options.limit ?? 10);
    const clauses: string[] = [];

    if (options.status !== undefined) {
      clauses.push(`status = ${quoteSqlString(openQuestionStatusSchema.parse(options.status))}`);
    }

    const visibilityWhere = buildVectorVisibilityWhereClause(options.visibleToAudienceEntityId);

    if (visibilityWhere !== undefined) {
      clauses.push(visibilityWhere);
    }

    const rows = await table.search(Array.from(vector), {
      limit: Math.max(limit * 5, 20),
      vectorColumn: "embedding",
      distanceType: "cosine",
      where: clauses.length === 0 ? undefined : clauses.join(" AND "),
    });
    const results: OpenQuestionSearchCandidate[] = [];
    const ids = [...new Set(rows.map((row) => String(row.id)).filter(openQuestionIdHelpers.is))];
    if (ids.length === 0) return results;
    const storedRows = this.db
      .prepare("SELECT * FROM open_questions WHERE id IN (SELECT value FROM json_each(?))")
      .all(JSON.stringify(ids)) as Record<string, unknown>[];
    const questions = new Map(this.mapRows(storedRows).map((question) => [question.id, question]));

    for (const row of rows) {
      const id = String(row.id);

      if (!openQuestionIdHelpers.is(id)) {
        continue;
      }

      const question = questions.get(parseOpenQuestionId(id));

      if (question === undefined) {
        continue;
      }

      if (options.status !== undefined && question.status !== options.status) {
        continue;
      }

      if (
        options.visibleToAudienceEntityId !== undefined &&
        !isVisibleToAudience(question, options.visibleToAudienceEntityId)
      ) {
        continue;
      }

      const similarity = toSimilarity(getDistance(row));

      if (options.minSimilarity !== undefined && similarity < options.minSimilarity) {
        continue;
      }

      results.push({
        question,
        similarity,
      });

      if (results.length >= limit) {
        break;
      }
    }

    return results;
  }

  async searchByText(
    text: string,
    options: {
      status?: OpenQuestionStatus;
      limit?: number;
      minSimilarity?: number;
    } = {},
  ): Promise<OpenQuestionSearchCandidate[]> {
    const embeddingClient = this.embeddingClient;

    if (embeddingClient === undefined) {
      return [];
    }

    return this.searchByVector(await embeddingClient.embed(text), options);
  }

  async searchSimilar(
    question: OpenQuestion,
    options: {
      limit?: number;
      minSimilarity?: number;
    } = {},
  ): Promise<OpenQuestionSearchCandidate[]> {
    const embeddingClient = this.embeddingClient;

    if (embeddingClient === undefined) {
      return [];
    }

    const vector =
      (await this.readStoredEmbedding(question.id)) ??
      (await embeddingClient.embed(question.question));

    return (
      await this.searchByVector(vector, {
        status: "open",
        limit: options.limit,
        minSimilarity: options.minSimilarity,
      })
    ).filter((candidate) => candidate.question.id !== question.id);
  }

  // Insert-time dedup is exact-normalized-text only -- semantic merging is the
  // ruminator's job. Vector matching here would risk collapsing distinct
  // questions that share wording but differ on a numeric/entity specific
  // (e.g. two ceiling-amount questions). Scans all open questions, not
  // a top-N urgency window, so exact matches can't slip through outside the cap.
  async findSimilarOpenQuestion(
    input: OpenQuestionSimilarLookupOptions,
  ): Promise<OpenQuestionSearchCandidate | null> {
    const normalizedQuestion = normalizeQuestionForDedupe(input.question);
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_questions
          WHERE status = 'open'
        `,
      )
      .all() as Record<string, unknown>[];

    for (const row of rows) {
      if (normalizeQuestionForDedupe(String(row.question ?? "")) === normalizedQuestion) {
        return { question: this.mapRow(row), similarity: 1 };
      }
    }

    return null;
  }

  async backfillMissingEmbeddings(
    options: { limit?: number } = {},
  ): Promise<OpenQuestionEmbeddingBackfillReport> {
    const task = this.runEmbeddingBackfill(options);
    this.pendingEmbeddingTasks.add(task);
    try {
      return await task;
    } finally {
      this.pendingEmbeddingTasks.delete(task);
    }
  }

  private async runEmbeddingBackfill(options: {
    limit?: number;
  }): Promise<OpenQuestionEmbeddingBackfillReport> {
    const table = this.table;
    const embeddingClient = this.embeddingClient;
    const report: OpenQuestionEmbeddingBackfillReport = {
      scanned: 0,
      embedded: 0,
      skipped: 0,
      failed: 0,
    };

    if (table === undefined || embeddingClient === undefined) {
      return report;
    }

    const limitClause = options.limit === undefined ? "" : "LIMIT ?";
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_questions
          ORDER BY created_at ASC, id ASC
          ${limitClause}
        `,
      )
      .all(...(options.limit === undefined ? [] : [Math.max(1, options.limit)])) as Record<
      string,
      unknown
    >[];
    const questions = this.mapRows(rows);
    const existingIds = await this.getEmbeddedQuestionIds(questions.map((question) => question.id));

    for (const question of questions) {
      report.scanned += 1;

      if (existingIds.has(question.id)) {
        report.skipped += 1;
        continue;
      }

      try {
        const embedding = await embeddingClient.embed(question.question);
        await table.upsert([vectorRowFromQuestion(question, embedding)], {
          on: "id",
        });
        report.embedded += 1;
      } catch (error) {
        report.failed += 1;
        await this.reportEmbeddingFailure(error, {
          operation: "backfill",
          questionId: question.id,
          question: question.question,
        });
      }
    }

    return report;
  }

  getByDedupeKey(key: string): OpenQuestion | null {
    const row = this.db
      .prepare("SELECT * FROM open_questions WHERE dedupe_key = ? LIMIT 1")
      .get(key) as Record<string, unknown> | undefined;

    return row === undefined ? null : this.mapRow(row);
  }

  private mapRow(row: Record<string, unknown>): OpenQuestion {
    return this.withReview(mapOpenQuestionRow(row));
  }

  private mapRows(rows: Record<string, unknown>[]): OpenQuestion[] {
    return this.withReviews(rows.map(mapOpenQuestionRow));
  }

  private withReview(question: OpenQuestion): OpenQuestion {
    return this.withReviews([question])[0]!;
  }

  private withReviews(questions: OpenQuestion[]): OpenQuestion[] {
    const lookup = this.options.reviewLookup;
    if (lookup === undefined) return questions;
    const ids = [
      ...new Set(
        questions.flatMap((question) => (question.review_id == null ? [] : [question.review_id])),
      ),
    ];
    if (ids.length === 0) return questions;
    // The injected reader owns review storage. These are labels only; review
    // status neither closes the question nor changes its eligibility.
    const reviews = new Map(lookup.getByIds(ids).map((review) => [review.id, review]));
    return questions.map((question) => {
      if (question.review_id == null) return question;
      const review = openQuestionReviewSchema.parse(
        reviews.get(question.review_id) ?? {
          id: question.review_id,
          kind: null,
          status: "missing",
        },
      );
      return { ...question, review };
    });
  }

  add(input: {
    id?: OpenQuestionId;
    review_id?: number | null;
    question: string;
    urgency: number;
    related_episode_ids?: readonly z.infer<typeof episodeIdSchema>[];
    related_semantic_node_ids?: readonly z.infer<typeof semanticNodeIdSchema>[];
    goal_id?: GoalId | null;
    audience_entity_id?: EntityId | null;
    disclosure_label?: MemoryDisclosureLabel | null;
    provenance?: z.infer<typeof provenanceSchema> | null;
    source: OpenQuestionSource;
    created_at?: number;
    last_touched?: number;
  }): OpenQuestion {
    const relatedEpisodeIds = input.related_episode_ids ?? [];
    const relatedSemanticNodeIds = input.related_semantic_node_ids ?? [];
    if (
      relatedEpisodeIds.length === 0 &&
      relatedSemanticNodeIds.length === 0 &&
      input.provenance === undefined
    ) {
      throw new ProvenanceError("Open question requires related ids or explicit provenance", {
        code: "PROVENANCE_REQUIRED",
      });
    }
    const nowMs = this.clock.now();
    const question = openQuestionRecordSchema.parse({
      id: input.id ?? createOpenQuestionId(),
      record_version: 1,
      question: input.question,
      urgency: input.urgency,
      status: "open",
      ...(input.review_id == null ? {} : { review_id: input.review_id }),
      goal_id: input.goal_id ?? null,
      audience_entity_id: input.audience_entity_id ?? null,
      related_episode_ids: relatedEpisodeIds,
      related_semantic_node_ids: relatedSemanticNodeIds,
      ...(input.disclosure_label == null ? {} : { disclosure_label: input.disclosure_label }),
      provenance: input.provenance ?? null,
      source: input.source,
      created_at: input.created_at ?? nowMs,
      last_touched: input.last_touched ?? nowMs,
      resolution_evidence_episode_ids: [],
      resolution_evidence_stream_entry_ids: [],
      resolution_disclosure_label: unknownMemoryDisclosureLabel(),
      resolution_note: null,
      resolution_version: null,
      resolution_corrections: [],
      resolved_at: null,
      abandoned_reason: null,
      abandoned_at: null,
      resolved_by_artifact_entry_id: null,
      unresolved_rumination_ticks: 0,
      last_ruminated_at: null,
    });
    const key = buildOpenQuestionDedupeKey({
      question: question.question,
      relatedEpisodeIds: question.related_episode_ids,
      relatedSemanticNodeIds: question.related_semantic_node_ids,
      audienceEntityId: question.audience_entity_id,
    });
    const existing = this.getByDedupeKey(key);

    if (existing !== null) {
      return existing;
    }
    const storedProvenance =
      question.provenance === null ? null : toStoredProvenance(question.provenance);

    this.db
      .prepare(
        `
          INSERT INTO open_questions (
            id, question, dedupe_key, urgency, status, goal_id, audience_entity_id,
            related_episode_ids, related_semantic_node_ids, provenance_kind,
            provenance_episode_ids, provenance_process, source, disclosure_label, created_at, last_touched,
            resolution_evidence_episode_ids, resolution_evidence_stream_entry_ids,
            resolution_disclosure_label, resolution_note, resolved_at, abandoned_reason, abandoned_at,
            resolved_by_artifact_entry_id, unresolved_rumination_ticks, last_ruminated_at, review_id
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `,
      )
      .run(
        question.id,
        question.question,
        key,
        question.urgency,
        question.status,
        question.goal_id,
        question.audience_entity_id,
        serializeJsonValue(question.related_episode_ids),
        serializeJsonValue(question.related_semantic_node_ids),
        storedProvenance?.provenance_kind ?? null,
        storedProvenance?.provenance_episode_ids ?? null,
        storedProvenance?.provenance_process ?? null,
        question.source,
        question.disclosure_label === undefined
          ? null
          : serializeJsonValue(question.disclosure_label),
        question.created_at,
        question.last_touched,
        serializeJsonValue(question.resolution_evidence_episode_ids),
        serializeJsonValue(question.resolution_evidence_stream_entry_ids),
        serializeJsonValue(question.resolution_disclosure_label),
        question.resolution_note,
        question.resolved_at,
        question.abandoned_reason,
        question.abandoned_at,
        question.resolved_by_artifact_entry_id,
        question.unresolved_rumination_ticks,
        question.last_ruminated_at,
        question.review_id ?? null,
      );

    this.scheduleQuestionVectorUpsert(question, "insert", {
      forceEmbed: true,
    });

    return this.withReview(question);
  }

  findByHandles(options: OpenQuestionHandleLookupOptions): OpenQuestion[] {
    const streamEntryIds = uniqueNonEmptyStrings(options.streamEntryIds);
    const episodeIds = uniqueNonEmptyStrings(options.episodeIds);
    const semanticNodeIds = uniqueNonEmptyStrings(options.semanticNodeIds);

    if (streamEntryIds.length === 0 && episodeIds.length === 0 && semanticNodeIds.length === 0) {
      return [];
    }

    const filters: string[] = [];
    const values: unknown[] = [];

    if (options.statuses !== undefined) {
      const statuses = [
        ...new Set(options.statuses.map((status) => openQuestionStatusSchema.parse(status))),
      ];

      if (statuses.length === 0) {
        return [];
      }

      filters.push(`status IN (${statuses.map(() => "?").join(", ")})`);
      values.push(...statuses);
    }

    if (options.visibleToAudienceEntityId !== undefined) {
      if (options.visibleToAudienceEntityId === null) {
        filters.push("audience_entity_id IS NULL");
      } else {
        filters.push("(audience_entity_id IS NULL OR audience_entity_id = ?)");
        values.push(openQuestionAudienceEntityIdSchema.parse(options.visibleToAudienceEntityId));
      }
    }

    const handleFilters: string[] = [];

    if (streamEntryIds.length > 0) {
      const placeholders = streamEntryIds.map(() => "?").join(", ");

      handleFilters.push(
        `EXISTS (
          SELECT 1 FROM json_each(open_questions.resolution_evidence_stream_entry_ids)
          WHERE value IN (${placeholders})
        )`,
      );
      values.push(...streamEntryIds);
    }

    if (episodeIds.length > 0) {
      const placeholders = episodeIds.map(() => "?").join(", ");

      handleFilters.push(
        `EXISTS (
          SELECT 1 FROM json_each(open_questions.related_episode_ids)
          WHERE value IN (${placeholders})
        )`,
        `EXISTS (
          SELECT 1 FROM json_each(open_questions.resolution_evidence_episode_ids)
          WHERE value IN (${placeholders})
        )`,
        `EXISTS (
          SELECT 1 FROM json_each(COALESCE(open_questions.provenance_episode_ids, '[]'))
          WHERE value IN (${placeholders})
        )`,
      );
      values.push(...episodeIds, ...episodeIds, ...episodeIds);
    }

    // A contradiction-sourced row can carry node ids and nothing else. The open-row draw reaches it
    // through node overlap, so without this arm its closure is also the last time any page shows it.
    if (semanticNodeIds.length > 0) {
      handleFilters.push(
        `EXISTS (
          SELECT 1 FROM json_each(open_questions.related_semantic_node_ids)
          WHERE value IN (${semanticNodeIds.map(() => "?").join(", ")})
        )`,
      );
      values.push(...semanticNodeIds);
    }

    filters.push(`(${handleFilters.join(" OR ")})`);

    const whereClause = `WHERE ${filters.join(" AND ")}`;
    const limitClause = options.limit === undefined ? "" : "LIMIT ?";
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_questions
          ${whereClause}
          ORDER BY urgency DESC, last_touched DESC, created_at DESC
          ${limitClause}
        `,
      )
      .all(
        ...values,
        ...(options.limit === undefined ? [] : [Math.max(1, options.limit)]),
      ) as Record<string, unknown>[];

    return this.mapRows(rows);
  }

  listByGoal(options: OpenQuestionGoalLookupOptions): OpenQuestion[] {
    const statuses =
      options.statuses === undefined
        ? undefined
        : [...new Set(options.statuses.map((status) => openQuestionStatusSchema.parse(status)))];
    const filters = ["goal_id = ?"];
    const values: unknown[] = [goalIdSchema.parse(options.goalId)];

    if (statuses !== undefined) {
      if (statuses.length === 0) {
        return [];
      }

      filters.push(`status IN (${statuses.map(() => "?").join(", ")})`);
      values.push(...statuses);
    }

    const limit = options.limit === undefined ? 50 : Math.max(1, Math.floor(options.limit));
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_questions
          WHERE ${filters.join(" AND ")}
          ORDER BY urgency DESC, last_touched DESC, created_at DESC
          LIMIT ?
        `,
      )
      .all(...values, limit) as Record<string, unknown>[];

    return this.mapRows(rows);
  }

  list(options: OpenQuestionListOptions = {}): OpenQuestion[] {
    const filters: string[] = [];
    const values: unknown[] = [];

    if (options.status !== undefined) {
      openQuestionStatusSchema.parse(options.status);
      filters.push("status = ?");
      values.push(options.status);
    }

    if (options.source !== undefined) {
      openQuestionSourceSchema.parse(options.source);
      filters.push("source = ?");
      values.push(options.source);
    }

    if (options.minUrgency !== undefined) {
      filters.push("urgency >= ?");
      values.push(options.minUrgency);
    }

    if (options.visibleToAudienceEntityId !== undefined) {
      if (options.visibleToAudienceEntityId === null) {
        filters.push("audience_entity_id IS NULL");
      } else {
        filters.push("(audience_entity_id IS NULL OR audience_entity_id = ?)");
        values.push(openQuestionAudienceEntityIdSchema.parse(options.visibleToAudienceEntityId));
      }
    }

    const whereClause = filters.length === 0 ? "" : `WHERE ${filters.join(" AND ")}`;
    const limit = options.limit ?? 50;
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_questions
          ${whereClause}
          ORDER BY urgency DESC, last_touched DESC, created_at DESC
          LIMIT ?
        `,
      )
      .all(...values, limit) as Record<string, unknown>[];

    return this.mapRows(rows);
  }

  listAllOpen(): OpenQuestion[] {
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_questions
          WHERE status = 'open'
          ORDER BY urgency DESC, last_touched DESC, created_at DESC, id ASC
        `,
      )
      .all() as Record<string, unknown>[];

    return this.mapRows(rows);
  }

  // The population of the register, which every reader of it so far has had to infer from a draw.
  // Both draws that reach a page are small and scored, so a short draw is consistent with a short
  // register and with a long one, and nothing else in this repository answers "how many". Every
  // status in the enum is seeded to zero so a status the table holds no rows of reads as a measured
  // zero rather than as a key this query forgot; a row whose status the enum does not contain is
  // skipped, which no writer here can produce because status is schema-parsed on every write.
  countByStatus(): Record<OpenQuestionStatus, number> {
    const counts = Object.fromEntries(
      OPEN_QUESTION_STATUSES.map((status) => [status, 0]),
    ) as Record<OpenQuestionStatus, number>;
    const rows = this.db
      .prepare("SELECT status AS status, count(*) AS total FROM open_questions GROUP BY status")
      .all() as { status?: unknown; total?: unknown }[];

    for (const row of rows) {
      const status = row.status as OpenQuestionStatus;

      if (!(OPEN_QUESTION_STATUSES as readonly string[]).includes(status)) {
        continue;
      }

      counts[status] = Number(row.total ?? 0);
    }

    return counts;
  }

  get(id: OpenQuestionId): OpenQuestion | null {
    const row = this.db.prepare("SELECT * FROM open_questions WHERE id = ?").get(id) as
      | Record<string, unknown>
      | undefined;

    return row === undefined ? null : this.mapRow(row);
  }

  recordRumination(input: OpenQuestionRuminationInput): OpenQuestionRumination {
    const openQuestionId = openQuestionIdSchema.parse(input.open_question_id);
    const existing = this.get(openQuestionId);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${openQuestionId}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    const note = z.string().min(1).parse(input.note.trim());
    const tensions = uniqueNonEmptyStrings(input.tensions);
    const connectedOpenQuestionIds = [
      ...new Set(z.array(openQuestionIdSchema).parse(input.connected_open_question_ids ?? [])),
    ].filter((connectedId) => {
      const connected = this.get(connectedId);

      return connectedId !== openQuestionId && connected?.status === "open";
    });
    const evidenceEpisodeIds = [
      ...new Set(z.array(episodeIdSchema).parse(input.evidence_episode_ids ?? [])),
    ];
    const evidenceStreamEntryIds = [
      ...new Set(
        z
          .array(openQuestionResolutionStreamEntryIdSchema)
          .parse(input.evidence_stream_entry_ids ?? []),
      ),
    ];
    const sourceProcess = z.string().min(1).parse(input.source_process);
    const sourceRunId =
      input.source_run_id === null || input.source_run_id === undefined
        ? null
        : maintenanceRunIdSchema.parse(input.source_run_id);
    const sourceTurnId =
      input.source_turn_id === null || input.source_turn_id === undefined
        ? null
        : z.string().min(1).parse(input.source_turn_id);
    const provenance = provenanceSchema.parse(input.provenance);
    const storedProvenance = toStoredProvenance(provenance);
    const createdAt = z
      .number()
      .int()
      .nonnegative()
      .parse(input.created_at ?? this.clock.now());
    const result = this.db
      .prepare(
        `
          INSERT INTO open_question_ruminations (
            open_question_id, note, tensions, connected_open_question_ids,
            evidence_episode_ids, evidence_stream_entry_ids, source_process,
            source_run_id, source_turn_id, provenance_kind, provenance_episode_ids,
            provenance_process, created_at
          )
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `,
      )
      .run(
        openQuestionId,
        note,
        serializeJsonValue(tensions),
        serializeJsonValue(connectedOpenQuestionIds),
        serializeJsonValue(evidenceEpisodeIds),
        serializeJsonValue(evidenceStreamEntryIds),
        sourceProcess,
        sourceRunId,
        sourceTurnId,
        storedProvenance.provenance_kind,
        storedProvenance.provenance_episode_ids,
        storedProvenance.provenance_process,
        createdAt,
      );

    return {
      id: Number(result.lastInsertRowid),
      open_question_id: openQuestionId,
      note,
      tensions,
      connected_open_question_ids: connectedOpenQuestionIds,
      evidence_episode_ids: evidenceEpisodeIds,
      evidence_stream_entry_ids: evidenceStreamEntryIds,
      source_process: sourceProcess,
      source_run_id: sourceRunId,
      source_turn_id: sourceTurnId,
      provenance,
      created_at: createdAt,
    };
  }

  listRecentRuminations(
    openQuestionId: OpenQuestionId,
    options: OpenQuestionRuminationListOptions = {},
  ): OpenQuestionRumination[] {
    const parsedId = openQuestionIdSchema.parse(openQuestionId);
    const limit = Math.max(1, Math.min(50, Math.floor(options.limit ?? 5)));
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_question_ruminations
          WHERE open_question_id = ?
          ORDER BY created_at DESC, id DESC
          LIMIT ?
        `,
      )
      .all(parsedId, limit) as Record<string, unknown>[];

    return rows.map((row) => mapOpenQuestionRuminationRow(row));
  }

  // How many notes the store actually holds for this question. listRecentRuminations returns a
  // capped tail, so a reader shown that tail cannot tell it apart from the whole record; this is
  // the quantity that distinguishes them.
  countRuminations(openQuestionId: OpenQuestionId): number {
    const parsedId = openQuestionIdSchema.parse(openQuestionId);
    const row = this.db
      .prepare(
        `
          SELECT count(*) AS total
          FROM open_question_ruminations
          WHERE open_question_id = ?
        `,
      )
      .get(parsedId) as { total: number } | undefined;

    return row?.total ?? 0;
  }

  // Where a merged-away question's record went. A merge moves the duplicate's notes, stamps and
  // handles onto the primary and leaves the pointer in dedupe_key, so a reader holding the
  // duplicate's id otherwise sees an empty record and cannot tell it apart from a question the
  // loop never worked. One hop: the primary may itself be a tombstone.
  mergeTombstonePrimaryId(openQuestionId: OpenQuestionId): OpenQuestionId | null {
    const parsedId = openQuestionIdSchema.parse(openQuestionId);
    const row = this.db
      .prepare("SELECT dedupe_key FROM open_questions WHERE id = ?")
      .get(parsedId) as { dedupe_key: string | null } | undefined;

    if (row === undefined) {
      return null;
    }

    const parsed = parseOpenQuestionMergeTombstoneDedupeKey(row.dedupe_key);

    // The key names the duplicate it was minted for. A key naming some other row is not this row's
    // pointer and is not read as one.
    return parsed === null || parsed.duplicateId !== parsedId ? null : parsed.primaryId;
  }

  // Time-range browse over ruminations regardless of the question's current status: a note written
  // against a question that has since resolved or been abandoned stays readable, because the record
  // of how a question was reached is what survives the question closing.
  listRuminationsInRange(options: OpenQuestionRuminationRangeOptions): OpenQuestionRumination[] {
    const sinceMs = z.number().int().finite().parse(options.sinceMs);
    const untilMs = z.number().int().finite().parse(options.untilMs);
    // The tool caps its page size, but requests one extra row for lookahead.
    const limit = z
      .number()
      .int()
      .positive()
      .parse(options.limit ?? 20);
    const openQuestionId =
      options.openQuestionId === undefined
        ? null
        : openQuestionIdSchema.parse(options.openQuestionId);
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM open_question_ruminations
          WHERE created_at >= ? AND created_at <= ?
            AND (? IS NULL OR open_question_id = ?)
          ORDER BY created_at DESC, id DESC
          LIMIT ?
        `,
      )
      .all(sinceMs, untilMs, openQuestionId, openQuestionId, limit) as Record<string, unknown>[];

    return rows.map((row) => mapOpenQuestionRuminationRow(row));
  }

  private reparentKnownOpenQuestionReferences(
    duplicateId: OpenQuestionId,
    primaryId: OpenQuestionId,
  ): OpenQuestionDuplicateMergeReferenceCounts {
    // Saved maintenance plans are external files, while maintenance_audit and
    // identity_events are immutable history. They intentionally retain the old
    // handle, which remains valid because the duplicate row is abandoned rather
    // than deleted. The tables below are mutable current-state references.
    const counts: OpenQuestionDuplicateMergeReferenceCounts = {
      ruminations: 0,
      rumination_connections: 0,
      rumination_stamps: 0,
      actions: 0,
      shared_state_entries: 0,
      review_queue_items: 0,
      recall_states: 0,
      stream_watermarks: 0,
    };
    const ruminationRows = this.db
      .prepare(
        `
          SELECT id, open_question_id, connected_open_question_ids
          FROM open_question_ruminations
          WHERE open_question_id = ?
             OR instr(connected_open_question_ids, ?) > 0
        `,
      )
      .all(duplicateId, duplicateId) as Array<{
      id: number;
      open_question_id: string;
      connected_open_question_ids: string;
    }>;

    for (const row of ruminationRows) {
      const currentOwnerId = openQuestionIdSchema.parse(row.open_question_id);
      const nextOwnerId = currentOwnerId === duplicateId ? primaryId : currentOwnerId;
      const currentConnectedIds = parseIdArray(
        row.connected_open_question_ids,
        openQuestionIdSchema,
        "open question rumination connected_open_question_ids",
      );
      const nextConnectedIds = dedupePreservingOrder(
        currentConnectedIds.map((id) => (id === duplicateId ? primaryId : id)),
      ).filter((id) => id !== nextOwnerId);

      this.db
        .prepare(
          `
            UPDATE open_question_ruminations
            SET open_question_id = ?, connected_open_question_ids = ?
            WHERE id = ?
          `,
        )
        .run(nextOwnerId, serializeJsonValue(nextConnectedIds), row.id);

      if (currentOwnerId === duplicateId) {
        counts.ruminations += 1;
      }
      if (serializeJsonValue(currentConnectedIds) !== serializeJsonValue(nextConnectedIds)) {
        counts.rumination_connections += 1;
      }
    }

    if (tableExists(this.db, "open_question_rumination_stamps")) {
      const stampCount = this.db
        .prepare(
          "SELECT COUNT(*) AS count FROM open_question_rumination_stamps WHERE open_question_id = ?",
        )
        .get(duplicateId) as { count: number } | undefined;
      counts.rumination_stamps = Number(stampCount?.count ?? 0);
      this.db
        .prepare(
          `
            INSERT OR IGNORE INTO open_question_rumination_stamps (
              open_question_id, source_run_id, stamped_at
            )
            SELECT ?, source_run_id, stamped_at
            FROM open_question_rumination_stamps
            WHERE open_question_id = ?
          `,
        )
        .run(primaryId, duplicateId);
      this.db
        .prepare("DELETE FROM open_question_rumination_stamps WHERE open_question_id = ?")
        .run(duplicateId);
    }

    if (tableExists(this.db, "action_records")) {
      counts.actions = this.db
        .prepare("UPDATE action_records SET open_question_id = ? WHERE open_question_id = ?")
        .run(primaryId, duplicateId).changes;
    }

    if (tableExists(this.db, "shared_state_entries")) {
      const rows = this.db
        .prepare(
          `
            SELECT id, canonicalizes
            FROM shared_state_entries
            WHERE instr(canonicalizes, ?) > 0
          `,
        )
        .all(duplicateId) as Array<{ id: string; canonicalizes: string }>;

      for (const row of rows) {
        const canonicalizes = parseJsonColumn(row.canonicalizes, "shared state canonicalizes");

        if (
          canonicalizes === null ||
          typeof canonicalizes !== "object" ||
          Array.isArray(canonicalizes)
        ) {
          throw new StorageError("Shared state canonicalizes must be an object", {
            code: "OPEN_QUESTION_REFERENCE_INVALID",
          });
        }

        const openQuestionIds = z
          .array(openQuestionIdSchema)
          .parse(canonicalizes.open_question_ids ?? []);
        const nextOpenQuestionIds = dedupePreservingOrder(
          openQuestionIds.map((id) => (id === duplicateId ? primaryId : id)),
        );

        if (serializeJsonValue(openQuestionIds) === serializeJsonValue(nextOpenQuestionIds)) {
          continue;
        }

        this.db.prepare("UPDATE shared_state_entries SET canonicalizes = ? WHERE id = ?").run(
          serializeJsonValue({
            ...canonicalizes,
            open_question_ids: nextOpenQuestionIds,
          }),
          row.id,
        );
        counts.shared_state_entries += 1;
      }
    }

    if (tableExists(this.db, "review_queue")) {
      const rows = this.db
        .prepare("SELECT id, refs FROM review_queue WHERE instr(refs, ?) > 0")
        .all(duplicateId) as Array<{ id: number; refs: string }>;

      for (const row of rows) {
        const refs = parseJsonColumn(row.refs, "review queue refs");
        const nextRefs = reparentOpenQuestionHandles(refs, duplicateId, primaryId);

        this.db
          .prepare("UPDATE review_queue SET refs = ? WHERE id = ?")
          .run(serializeJsonValue(nextRefs), row.id);
        counts.review_queue_items += 1;
      }
    }

    if (tableExists(this.db, "recall_state")) {
      const rows = this.db
        .prepare("SELECT scope_key, state_json FROM recall_state WHERE instr(state_json, ?) > 0")
        .all(duplicateId) as Array<{ scope_key: string; state_json: string }>;

      for (const row of rows) {
        const state = parseJsonColumn(row.state_json, "recall state");
        const nextState = reparentOpenQuestionHandles(state, duplicateId, primaryId);

        this.db
          .prepare("UPDATE recall_state SET state_json = ? WHERE scope_key = ?")
          .run(serializeJsonValue(nextState), row.scope_key);
        counts.recall_states += 1;
      }
    }

    if (tableExists(this.db, "stream_watermarks")) {
      const rows = this.db
        .prepare(
          `
            SELECT process_name, session_id, last_ts, last_entry_id, updated_at, metadata_json
            FROM stream_watermarks
            WHERE instr(process_name, ?) > 0 OR instr(COALESCE(metadata_json, ''), ?) > 0
          `,
        )
        .all(duplicateId, duplicateId) as Array<{
        process_name: string;
        session_id: string;
        last_ts: number;
        last_entry_id: string;
        updated_at: number;
        metadata_json: string | null;
      }>;

      for (const row of rows) {
        const nextProcessName = row.process_name.replaceAll(duplicateId, primaryId);
        const nextMetadataJson =
          row.metadata_json === null
            ? null
            : serializeJsonValue(
                reparentOpenQuestionHandles(
                  parseJsonColumn(row.metadata_json, "stream watermark metadata"),
                  duplicateId,
                  primaryId,
                ),
              );

        if (nextProcessName === row.process_name) {
          this.db
            .prepare(
              `
                UPDATE stream_watermarks
                SET metadata_json = ?
                WHERE process_name = ? AND session_id = ?
              `,
            )
            .run(nextMetadataJson, row.process_name, row.session_id);
          counts.stream_watermarks += 1;
          continue;
        }

        const target = this.db
          .prepare(
            `
              SELECT process_name, session_id, last_ts, last_entry_id, updated_at, metadata_json
              FROM stream_watermarks
              WHERE process_name = ? AND session_id = ?
            `,
          )
          .get(nextProcessName, row.session_id) as
          | {
              process_name: string;
              session_id: string;
              last_ts: number;
              last_entry_id: string;
              updated_at: number;
              metadata_json: string | null;
            }
          | undefined;

        if (target === undefined) {
          this.db
            .prepare(
              `
                UPDATE stream_watermarks
                SET process_name = ?, metadata_json = ?
                WHERE process_name = ? AND session_id = ?
              `,
            )
            .run(nextProcessName, nextMetadataJson, row.process_name, row.session_id);
        } else {
          const sourceIsNewer = row.updated_at > target.updated_at;
          const targetMetadataJson =
            target.metadata_json === null
              ? null
              : serializeJsonValue(
                  reparentOpenQuestionHandles(
                    parseJsonColumn(target.metadata_json, "stream watermark metadata"),
                    duplicateId,
                    primaryId,
                  ),
                );
          this.db
            .prepare(
              `
                UPDATE stream_watermarks
                SET last_ts = ?, last_entry_id = ?, updated_at = ?, metadata_json = ?
                WHERE process_name = ? AND session_id = ?
              `,
            )
            .run(
              sourceIsNewer ? row.last_ts : target.last_ts,
              sourceIsNewer ? row.last_entry_id : target.last_entry_id,
              sourceIsNewer ? row.updated_at : target.updated_at,
              sourceIsNewer ? nextMetadataJson : targetMetadataJson,
              nextProcessName,
              row.session_id,
            );
          this.db
            .prepare("DELETE FROM stream_watermarks WHERE process_name = ? AND session_id = ?")
            .run(row.process_name, row.session_id);
        }
        counts.stream_watermarks += 1;
      }
    }

    return counts;
  }

  mergeDuplicate(
    primaryId: OpenQuestionId,
    duplicateId: OpenQuestionId,
    primaryPatch: OpenQuestionPatch,
    abandonedReason: string,
    options: OpenQuestionDuplicateMergeOptions = {},
  ): OpenQuestionDuplicateMergeResult {
    const parsedPrimaryId = openQuestionIdSchema.parse(primaryId);
    const parsedDuplicateId = openQuestionIdSchema.parse(duplicateId);
    const parsedPatch = openQuestionPatchSchema.parse(primaryPatch);
    const reason = z.string().trim().min(1).parse(abandonedReason);

    if (parsedPrimaryId === parsedDuplicateId) {
      throw new StorageError("Cannot merge an open question into itself", {
        code: "OPEN_QUESTION_INVALID_TRANSITION",
      });
    }

    return this.db.transaction(() => {
      const primary = this.get(parsedPrimaryId);
      const duplicate = this.get(parsedDuplicateId);

      if (primary === null || duplicate === null) {
        throw new StorageError("Open question duplicate merge target is missing", {
          code: "OPEN_QUESTION_NOT_FOUND",
        });
      }
      if (primary.status !== "open" || duplicate.status !== "open") {
        throw new StorageError("Open question duplicate merge requires two open questions", {
          code: "OPEN_QUESTION_INVALID_TRANSITION",
        });
      }

      const primaryExpectedVersion =
        options.expectedPrimaryVersion ?? expectedRecordVersion(primary);
      const duplicateExpectedVersion =
        options.expectedDuplicateVersion ?? expectedRecordVersion(duplicate);

      if (primaryExpectedVersion !== expectedRecordVersion(primary)) {
        assertIdentityCasUpdated({
          result: { changes: 0 },
          recordType: "open_question",
          recordId: primary.id,
          expectedVersion: primaryExpectedVersion,
        });
      }
      if (duplicateExpectedVersion !== expectedRecordVersion(duplicate)) {
        assertIdentityCasUpdated({
          result: { changes: 0 },
          recordType: "open_question",
          recordId: duplicate.id,
          expectedVersion: duplicateExpectedVersion,
        });
      }

      const reparented = this.reparentKnownOpenQuestionReferences(duplicate.id, primary.id);
      const tombstoneKeyResult = this.db
        .prepare(
          `
            UPDATE open_questions
            SET dedupe_key = ?
            WHERE id = ? AND record_version = ? AND status = 'open'
          `,
        )
        .run(
          openQuestionMergeTombstoneDedupeKey(duplicate.id, primary.id),
          duplicate.id,
          duplicateExpectedVersion,
        );
      assertIdentityCasUpdated({
        result: tombstoneKeyResult,
        recordType: "open_question",
        recordId: duplicate.id,
        expectedVersion: duplicateExpectedVersion,
      });

      const updatedPrimary = this.update(primary.id, parsedPatch, {
        expectedVersion: primaryExpectedVersion,
      });
      const abandonedDuplicate = this.abandon(duplicate.id, reason, {
        expectedVersion: duplicateExpectedVersion,
      });

      return {
        primary: updatedPrimary,
        duplicate: abandonedDuplicate,
        reparented,
      };
    })();
  }

  update(
    id: OpenQuestionId,
    patch: OpenQuestionPatch,
    options: IdentityCasOptions = {},
  ): OpenQuestion {
    return this.db.raw.transaction(() => {
      const existing = this.get(id);

      if (existing === null) {
        throw new StorageError(`Unknown open question id: ${id}`, {
          code: "OPEN_QUESTION_NOT_FOUND",
        });
      }

      const parsedPatch = openQuestionPatchSchema.parse(patch);
      const expectedVersion = expectedRecordVersion(existing, options);
      const next = openQuestionRecordSchema.parse({
        ...existing,
        ...parsedPatch,
        record_version: nextRecordVersion(expectedVersion),
        last_touched: this.clock.now(),
      });
      const changesResolution =
        next.status === "resolved"
          ? !isSameOpenQuestionResolution(existing, openQuestionResolutionIdentity(next))
          : existing.status === "resolved";
      if (changesResolution) {
        if (
          (existing.resolution_corrections?.length ?? 0) > 0 &&
          this.options.identityEventRepository === undefined
        ) {
          throw new StorageError(
            "Changing a corrected resolution requires an identity audit repository",
            {
              code: "OPEN_QUESTION_CORRECTION_AUDIT_REQUIRED",
            },
          );
        }
        next.resolution_corrections = [];
        next.resolution_version =
          next.status === "resolved" ? nextRecordVersion(expectedVersion) : null;
        if (next.status !== "resolved") {
          next.resolution_note = null;
          next.resolved_at = null;
          next.resolution_evidence_episode_ids = [];
          next.resolution_evidence_stream_entry_ids = [];
          next.resolution_disclosure_label = unknownMemoryDisclosureLabel();
          next.resolved_by_artifact_entry_id = null;
        }
      }
      const dedupeKey = buildOpenQuestionDedupeKey({
        question: next.question,
        relatedEpisodeIds: next.related_episode_ids,
        relatedSemanticNodeIds: next.related_semantic_node_ids,
        audienceEntityId: next.audience_entity_id,
      });
      const storedProvenance =
        next.provenance === null ? null : toStoredProvenance(next.provenance);

      const result = this.db
        .prepare(
          `
            UPDATE open_questions
            SET question = ?, urgency = ?, status = ?, goal_id = ?, audience_entity_id = ?,
                related_episode_ids = ?, related_semantic_node_ids = ?, provenance_kind = ?,
                provenance_episode_ids = ?, provenance_process = ?, source = ?, last_touched = ?,
                disclosure_label = ?, resolution_evidence_episode_ids = ?, resolution_evidence_stream_entry_ids = ?,
                resolution_disclosure_label = ?, resolution_note = ?, resolved_at = ?,
                resolution_version = ?, resolution_corrections = ?, abandoned_reason = ?, abandoned_at = ?,
                resolved_by_artifact_entry_id = ?, dedupe_key = ?,
                unresolved_rumination_ticks = ?, last_ruminated_at = ?,
                record_version = record_version + 1
            WHERE id = ? AND record_version = ?
          `,
        )
        .run(
          next.question,
          next.urgency,
          next.status,
          next.goal_id,
          next.audience_entity_id,
          serializeJsonValue(next.related_episode_ids),
          serializeJsonValue(next.related_semantic_node_ids),
          storedProvenance?.provenance_kind ?? null,
          storedProvenance?.provenance_episode_ids ?? null,
          storedProvenance?.provenance_process ?? null,
          next.source,
          next.last_touched,
          next.disclosure_label === undefined ? null : serializeJsonValue(next.disclosure_label),
          serializeJsonValue(next.resolution_evidence_episode_ids),
          serializeJsonValue(next.resolution_evidence_stream_entry_ids),
          serializeJsonValue(next.resolution_disclosure_label),
          next.resolution_note,
          next.resolved_at,
          next.resolution_version ?? null,
          serializeJsonValue(next.resolution_corrections ?? []),
          next.abandoned_reason,
          next.abandoned_at,
          next.resolved_by_artifact_entry_id ?? null,
          dedupeKey,
          next.unresolved_rumination_ticks,
          next.last_ruminated_at,
          id,
          expectedVersion,
        );
      assertIdentityCasUpdated({
        result,
        recordType: "open_question",
        recordId: id,
        expectedVersion,
      });

      if (changesResolution) {
        recordIdentityEvent(this.options.identityEventRepository, {
          record_type: "open_question",
          record_id: id,
          action: "update_resolution",
          old_value: existing,
          new_value: next,
          reason: "open_question_patch",
          provenance: next.provenance ?? { kind: "system" },
        });
      }

      this.scheduleQuestionVectorUpsert(next, next.status === "open" ? "update" : "metadata_sync", {
        forceEmbed: parsedPatch.question !== undefined,
        skipIfMissing: next.status !== "open",
      });

      return next;
    })();
  }

  restore(question: OpenQuestion, options: OpenQuestionReversalOptions = {}): OpenQuestion {
    return this.db.raw.transaction(() => {
      const snapshot = openQuestionRecordSchema.parse(question);
      const current = this.get(snapshot.id);
      if (current === null)
        throw new StorageError(`Unknown open question id: ${snapshot.id}`, {
          code: "OPEN_QUESTION_NOT_FOUND",
        });
      const expectedVersion = expectedRecordVersion(current, options);
      const sameResolution =
        snapshot.status === "resolved" &&
        isSameOpenQuestionResolution(current, openQuestionResolutionIdentity(snapshot));
      const parsed = {
        ...snapshot,
        resolution_version: snapshot.resolution_version ?? null,
        // A stale snapshot cannot splice its evidence/label into a still-current
        // resolution. Keep the entire resolution together with its corrections.
        ...(sameResolution
          ? {
              ...openQuestionResolutionIdentity(current),
              resolution_evidence_episode_ids: current.resolution_evidence_episode_ids,
              resolution_evidence_stream_entry_ids: current.resolution_evidence_stream_entry_ids,
              resolution_disclosure_label: current.resolution_disclosure_label,
              resolved_by_artifact_entry_id: current.resolved_by_artifact_entry_id,
            }
          : {}),
        resolution_corrections: sameResolution
          ? (current.resolution_corrections ?? [])
          : snapshot.status === "resolved"
            ? (snapshot.resolution_corrections ?? [])
            : [],
        record_version: nextRecordVersion(expectedVersion),
        last_touched: this.clock.now(),
      };
      if (
        this.options.identityEventRepository === undefined &&
        ((!sameResolution && (current.resolution_corrections?.length ?? 0) > 0) ||
          JSON.stringify(current.resolution_corrections ?? []) !==
            JSON.stringify(parsed.resolution_corrections))
      ) {
        throw new StorageError("Restoring corrections requires an identity audit repository", {
          code: "OPEN_QUESTION_CORRECTION_AUDIT_REQUIRED",
        });
      }
      const dedupeKey = buildOpenQuestionDedupeKey({
        question: parsed.question,
        relatedEpisodeIds: parsed.related_episode_ids,
        relatedSemanticNodeIds: parsed.related_semantic_node_ids,
        audienceEntityId: parsed.audience_entity_id,
      });
      const storedProvenance =
        parsed.provenance === null ? null : toStoredProvenance(parsed.provenance);

      const result = this.db
        .prepare(
          `
          UPDATE open_questions
          SET question = ?, dedupe_key = ?, urgency = ?, status = ?, goal_id = ?,
              audience_entity_id = ?,
              related_episode_ids = ?, related_semantic_node_ids = ?, provenance_kind = ?,
              provenance_episode_ids = ?, provenance_process = ?, source = ?, created_at = ?,
              disclosure_label = ?, last_touched = ?, resolution_evidence_episode_ids = ?,
              resolution_evidence_stream_entry_ids = ?, resolution_disclosure_label = ?,
              resolution_note = ?, resolution_corrections = ?, resolved_at = ?, resolution_version = ?,
              abandoned_reason = ?, abandoned_at = ?, resolved_by_artifact_entry_id = ?,
              unresolved_rumination_ticks = ?, last_ruminated_at = ?,
              consecutive_refusals = ?, last_rumination_attempt_outcome = ?,
              last_rumination_attempt_at = ?, refusal_backoff_until = ?,
              record_version = record_version + 1
          WHERE id = ? AND record_version = ?
        `,
        )
        .run(
          parsed.question,
          dedupeKey,
          parsed.urgency,
          parsed.status,
          parsed.goal_id,
          parsed.audience_entity_id,
          serializeJsonValue(parsed.related_episode_ids),
          serializeJsonValue(parsed.related_semantic_node_ids),
          storedProvenance?.provenance_kind ?? null,
          storedProvenance?.provenance_episode_ids ?? null,
          storedProvenance?.provenance_process ?? null,
          parsed.source,
          parsed.created_at,
          parsed.disclosure_label === undefined
            ? null
            : serializeJsonValue(parsed.disclosure_label),
          parsed.last_touched,
          serializeJsonValue(parsed.resolution_evidence_episode_ids),
          serializeJsonValue(parsed.resolution_evidence_stream_entry_ids),
          serializeJsonValue(parsed.resolution_disclosure_label),
          parsed.resolution_note,
          serializeJsonValue(parsed.resolution_corrections ?? []),
          parsed.resolved_at,
          parsed.resolution_version,
          parsed.abandoned_reason,
          parsed.abandoned_at,
          parsed.resolved_by_artifact_entry_id ?? null,
          parsed.unresolved_rumination_ticks,
          parsed.last_ruminated_at,
          parsed.consecutive_refusals,
          parsed.last_rumination_attempt_outcome,
          parsed.last_rumination_attempt_at,
          parsed.refusal_backoff_until,
          parsed.id,
          expectedVersion,
        );
      assertIdentityCasUpdated({
        result,
        recordType: "open_question",
        recordId: parsed.id,
        expectedVersion,
      });
      recordIdentityEvent(this.options.identityEventRepository, {
        record_type: "open_question",
        record_id: parsed.id,
        action: "restore",
        old_value: current,
        new_value: parsed,
        reason: options.auditContext?.reason ?? "open_question_restore",
        provenance: options.auditContext?.provenance ?? { kind: "system" },
      });

      this.scheduleQuestionVectorUpsert(
        parsed,
        parsed.status === "open" ? "update" : "metadata_sync",
        {
          skipIfMissing: parsed.status !== "open",
        },
      );

      return parsed;
    })();
  }

  async delete(id: OpenQuestionId, options: IdentityCasOptions = {}): Promise<boolean> {
    const existing = this.get(id);

    if (existing === null) {
      if (options.expectedVersion !== undefined) {
        assertIdentityCasUpdated({
          result: { changes: 0 },
          recordType: "open_question",
          recordId: id,
          expectedVersion: options.expectedVersion,
        });
      }

      return false;
    }

    const expectedVersion = expectedRecordVersion(existing, options);
    const result = this.db
      .prepare("DELETE FROM open_questions WHERE id = ? AND record_version = ?")
      .run(id, expectedVersion);
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });

    if (result.changes > 0 && this.table !== undefined) {
      await this.table.remove(`id = ${quoteSqlString(id)}`);
    }

    return result.changes > 0;
  }

  touch(
    id: OpenQuestionId,
    now = this.clock.now(),
    options: IdentityCasOptions = {},
  ): OpenQuestion {
    const existing = this.get(id);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${id}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    const nextUrgency =
      existing.status === "open" ? clamp(existing.urgency + 0.02, 0, 1) : existing.urgency;
    const expectedVersion = expectedRecordVersion(existing, options);
    const result = this.db
      .prepare(
        "UPDATE open_questions SET urgency = ?, last_touched = ?, record_version = record_version + 1 WHERE id = ? AND record_version = ?",
      )
      .run(nextUrgency, now, id, expectedVersion);
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });

    const touched = {
      ...existing,
      record_version: nextRecordVersion(expectedVersion),
      urgency: nextUrgency,
      last_touched: now,
    };

    this.scheduleQuestionVectorUpsert(touched, "metadata_sync", {
      skipIfMissing: true,
    });

    return touched;
  }

  correctResolution(
    id: OpenQuestionId,
    input: ResolutionCorrectionFields,
    writer: ResolutionCorrectionWriter,
    disclosureLabel: MemoryDisclosureLabel,
    options: IdentityCasOptions = {},
  ): OpenQuestion {
    const existing = this.get(id);
    if (existing === null) {
      throw new StorageError(
        `Unknown open question id: ${id}. Use an existing resolved question.`,
        {
          code: "OPEN_QUESTION_NOT_FOUND",
        },
      );
    }
    if (existing.status !== "resolved") {
      throw new StorageError(
        `Question is ${existing.status}. Only resolved questions accept corrections.`,
        {
          code: "OPEN_QUESTION_CORRECTION_NOT_RESOLVED",
        },
      );
    }
    const parsed = resolutionCorrectionFieldsSchema.parse(input);
    const corrections = existing.resolution_corrections ?? [];
    const targetSeq = parsed.targets_correction_seq ?? null;
    const target = targetSeq === null ? null : corrections.find((item) => item.seq === targetSeq);
    if (targetSeq !== null && target === undefined) {
      throw new StorageError(
        `Correction ${targetSeq} does not exist. Target the original note with null or an existing correction sequence.`,
        {
          code: "OPEN_QUESTION_CORRECTION_TARGET_NOT_FOUND",
        },
      );
    }
    const targetedText = targetSeq === null ? (existing.resolution_note ?? "") : target!.text;
    // Literal quotation integrity requested by the author; this does not interpret either text.
    if (parsed.corrects_span !== undefined && !targetedText.includes(parsed.corrects_span)) {
      const targetLabel =
        target === null
          ? combineMemoryDisclosureLabels([
              existing.disclosure_label ?? unknownMemoryDisclosureLabel(),
              existing.resolution_disclosure_label ?? unknownMemoryDisclosureLabel(),
            ])
          : target!.disclosure_label;
      throw new StorageError(
        `The quoted span does not occur verbatim. Quote from the full targeted text or omit corrects_span. Target: ${JSON.stringify(formatResolutionCorrections({ text: targetedText, disclosure_label: targetLabel, disclosure: renderMemoryDisclosureLabelForModel(targetLabel), resolution_corrections: existing.resolution_corrections }))}`,
        {
          code: "OPEN_QUESTION_CORRECTION_SPAN_NOT_FOUND",
        },
      );
    }
    if (
      corrections.some(
        (item) =>
          item.text === parsed.correction_note &&
          item.corrects_span === parsed.corrects_span &&
          item.targets_correction_seq === targetSeq &&
          correctionEvidenceKey(item.evidence) === correctionEvidenceKey(parsed.evidence),
      )
    )
      return existing;
    if (corrections.length >= MAX_RESOLUTION_CORRECTIONS) {
      throw new StorageError(
        `This question already has ${MAX_RESOLUTION_CORRECTIONS} corrections. No further corrections can be appended.`,
        {
          code: "OPEN_QUESTION_CORRECTION_LIMIT",
        },
      );
    }
    const now = this.clock.now();
    const correction = resolutionCorrectionSchema.parse({
      seq: corrections.length + 1,
      created_at: now,
      text: parsed.correction_note,
      ...(parsed.corrects_span === undefined ? {} : { corrects_span: parsed.corrects_span }),
      targets_correction_seq: targetSeq,
      evidence: [...new Map(parsed.evidence.map((item) => [JSON.stringify(item), item])).values()],
      writer,
      disclosure_label: disclosureLabel,
    });
    const expectedVersion = expectedRecordVersion(existing, options);
    const next = [...corrections, correction];
    const result = this.db
      .prepare(
        `
      UPDATE open_questions SET resolution_corrections = ?, last_touched = ?,
        record_version = record_version + 1 WHERE id = ? AND record_version = ?
    `,
      )
      .run(serializeJsonValue(next), now, id, expectedVersion);
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });
    const corrected = {
      ...existing,
      resolution_corrections: next,
      last_touched: now,
      record_version: nextRecordVersion(expectedVersion),
    };
    this.scheduleQuestionVectorUpsert(corrected, "metadata_sync", { skipIfMissing: true });
    return corrected;
  }

  resolve(
    id: OpenQuestionId,
    input: {
      resolution_evidence_episode_ids?: readonly z.infer<typeof episodeIdSchema>[];
      resolution_evidence_stream_entry_ids?: readonly z.infer<
        typeof openQuestionResolutionStreamEntryIdSchema
      >[];
      resolution_disclosure_label?: MemoryDisclosureLabel;
      resolution_note: string;
    },
    options: OpenQuestionResolveOptions = {},
  ): OpenQuestion {
    const existing = this.get(id);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${id}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    if (existing.status !== "open") {
      throw new StorageError(`Cannot resolve open question in status ${existing.status}`, {
        code: "OPEN_QUESTION_INVALID_TRANSITION",
      });
    }

    const resolutionEvidenceEpisodeIds = [...new Set(input.resolution_evidence_episode_ids ?? [])];
    const resolutionEvidenceStreamEntryIds = [
      ...new Set(input.resolution_evidence_stream_entry_ids ?? []),
    ];

    if (
      resolutionEvidenceEpisodeIds.length === 0 &&
      resolutionEvidenceStreamEntryIds.length === 0
    ) {
      throw new StorageError(
        "Open question resolution requires episode or stream evidence: set resolution_evidence_episode_ids or resolution_evidence_stream_entry_ids, either one alone",
        {
          code: "OPEN_QUESTION_RESOLUTION_EVIDENCE_REQUIRED",
        },
      );
    }

    const resolvedAt = this.clock.now();
    const expectedVersion = expectedRecordVersion(existing, options);
    const disclosureLabel = input.resolution_disclosure_label ?? unknownMemoryDisclosureLabel();
    const artifactEntryId = options.resolvedByArtifactEntryId ?? null;
    const nextVersion = nextRecordVersion(expectedVersion);
    const resolved: OpenQuestion = {
      ...existing,
      record_version: nextVersion,
      status: "resolved",
      resolution_evidence_episode_ids: resolutionEvidenceEpisodeIds,
      resolution_evidence_stream_entry_ids: resolutionEvidenceStreamEntryIds,
      resolution_disclosure_label: disclosureLabel,
      resolution_note: input.resolution_note,
      resolution_version: nextVersion,
      resolution_corrections: [],
      resolved_at: resolvedAt,
      abandoned_reason: null,
      abandoned_at: null,
      resolved_by_artifact_entry_id: artifactEntryId,
      last_touched: resolvedAt,
      unresolved_rumination_ticks: 0,
      last_ruminated_at: null,
      consecutive_refusals: 0,
      last_rumination_attempt_outcome: null,
      last_rumination_attempt_at: null,
      refusal_backoff_until: null,
    };

    const audit = options.auditContext;
    const identityEvents =
      audit === undefined
        ? undefined
        : (audit.identityEventRepository ?? this.options.identityEventRepository);
    runIdentityWrite(identityEvents, () => {
      // Rumination counters describe the active open lifecycle. Terminal states
      // keep their own timestamps/events, so reset the active-loop metadata.
      const result = this.db
        .prepare(
          `
            UPDATE open_questions
            SET status = 'resolved', resolution_evidence_episode_ids = ?,
                resolution_evidence_stream_entry_ids = ?, resolution_disclosure_label = ?,
                resolution_note = ?, resolution_corrections = '[]', resolved_at = ?,
                resolution_version = record_version + 1,
                abandoned_reason = NULL, abandoned_at = NULL, last_touched = ?,
                resolved_by_artifact_entry_id = ?,
                unresolved_rumination_ticks = 0, last_ruminated_at = NULL,
                consecutive_refusals = 0, last_rumination_attempt_outcome = NULL,
                last_rumination_attempt_at = NULL, refusal_backoff_until = NULL,
                record_version = record_version + 1
            WHERE id = ? AND record_version = ?
          `,
        )
        .run(
          serializeJsonValue(resolutionEvidenceEpisodeIds),
          serializeJsonValue(resolutionEvidenceStreamEntryIds),
          serializeJsonValue(disclosureLabel),
          input.resolution_note,
          resolvedAt,
          resolvedAt,
          artifactEntryId,
          id,
          expectedVersion,
        );
      assertIdentityCasUpdated({
        result,
        recordType: "open_question",
        recordId: id,
        expectedVersion,
      });

      if (audit !== undefined) {
        recordIdentityEvent(identityEvents, {
          record_type: "open_question",
          record_id: id,
          action: identityEventAction("resolve", audit),
          old_value: existing,
          new_value: resolved,
          reason: audit.reason,
          provenance: audit.provenance,
          review_item_id: audit.reviewItemId,
        });
      }
    });

    this.scheduleQuestionVectorUpsert(resolved, "metadata_sync", {
      skipIfMissing: true,
    });

    return resolved;
  }

  abandon(id: OpenQuestionId, reason: string, options: IdentityCasOptions = {}): OpenQuestion {
    const existing = this.get(id);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${id}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    if (existing.status !== "open") {
      throw new StorageError(`Cannot abandon open question in status ${existing.status}`, {
        code: "OPEN_QUESTION_INVALID_TRANSITION",
      });
    }

    const abandonedAt = this.clock.now();
    const expectedVersion = expectedRecordVersion(existing, options);
    // Preserve the counter and last pass that explain the abandonment decision.
    const result = this.db
      .prepare(
        `
          UPDATE open_questions
          SET status = 'abandoned', abandoned_reason = ?, abandoned_at = ?,
              resolution_evidence_episode_ids = '[]', resolution_evidence_stream_entry_ids = '[]',
              resolution_disclosure_label = ?, resolution_note = NULL, resolved_at = NULL, last_touched = ?,
              resolved_by_artifact_entry_id = NULL,
              record_version = record_version + 1
          WHERE id = ? AND record_version = ?
        `,
      )
      .run(
        reason,
        abandonedAt,
        serializeJsonValue(unknownMemoryDisclosureLabel()),
        abandonedAt,
        id,
        expectedVersion,
      );
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });

    const abandoned: OpenQuestion = {
      ...existing,
      record_version: nextRecordVersion(expectedVersion),
      status: "abandoned",
      resolution_evidence_episode_ids: [],
      resolution_evidence_stream_entry_ids: [],
      resolution_disclosure_label: unknownMemoryDisclosureLabel(),
      resolution_note: null,
      resolved_at: null,
      abandoned_reason: reason,
      abandoned_at: abandonedAt,
      resolved_by_artifact_entry_id: null,
      last_touched: abandonedAt,
    };

    this.scheduleQuestionVectorUpsert(abandoned, "metadata_sync", {
      skipIfMissing: true,
    });

    return abandoned;
  }

  bumpUrgency(id: OpenQuestionId, delta: number, options: IdentityCasOptions = {}): OpenQuestion {
    const existing = this.get(id);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${id}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    const nextUrgency = clamp(existing.urgency + delta, 0, 1);
    const nowMs = this.clock.now();
    const expectedVersion = expectedRecordVersion(existing, options);
    const result = this.db
      .prepare(
        "UPDATE open_questions SET urgency = ?, last_touched = ?, record_version = record_version + 1 WHERE id = ? AND record_version = ?",
      )
      .run(nextUrgency, nowMs, id, expectedVersion);
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });

    const bumped = {
      ...existing,
      record_version: nextRecordVersion(expectedVersion),
      urgency: nextUrgency,
      last_touched: nowMs,
    };

    this.scheduleQuestionVectorUpsert(bumped, "metadata_sync", {
      skipIfMissing: true,
    });

    return bumped;
  }

  setUrgency(id: OpenQuestionId, urgency: number, options: IdentityCasOptions = {}): OpenQuestion {
    const existing = this.get(id);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${id}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    const nextUrgency = clamp(urgency, 0, 1);
    const nowMs = this.clock.now();
    const expectedVersion = expectedRecordVersion(existing, options);
    const result = this.db
      .prepare(
        "UPDATE open_questions SET urgency = ?, last_touched = ?, record_version = record_version + 1 WHERE id = ? AND record_version = ?",
      )
      .run(nextUrgency, nowMs, id, expectedVersion);
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });

    const updated = {
      ...existing,
      record_version: nextRecordVersion(expectedVersion),
      urgency: nextUrgency,
      last_touched: nowMs,
    };

    this.scheduleQuestionVectorUpsert(updated, "metadata_sync", {
      skipIfMissing: true,
    });

    return updated;
  }

  markRuminated(
    id: OpenQuestionId,
    nextUnresolvedRuminationTicks: number,
    options: IdentityCasOptions = {},
  ): OpenQuestion {
    const existing = this.get(id);

    if (existing === null) {
      throw new StorageError(`Unknown open question id: ${id}`, {
        code: "OPEN_QUESTION_NOT_FOUND",
      });
    }

    const parsedTicks = z.number().int().nonnegative().parse(nextUnresolvedRuminationTicks);
    const nowMs = this.clock.now();
    const currentVersion = expectedRecordVersion(existing);
    const expectedVersion = options.expectedVersion ?? currentVersion;

    if (expectedVersion !== currentVersion) {
      assertIdentityCasUpdated({
        result: { changes: 0 },
        recordType: "open_question",
        recordId: id,
        expectedVersion,
      });
    }

    if (existing.status !== "open" || existing.unresolved_rumination_ticks >= parsedTicks) {
      return existing;
    }

    const result = this.db
      .prepare(
        `
          UPDATE open_questions
          SET unresolved_rumination_ticks = ?, last_ruminated_at = ?,
              record_version = record_version + 1
          WHERE id = ? AND status = 'open' AND unresolved_rumination_ticks < ?
            AND record_version = ?
        `,
      )
      .run(parsedTicks, nowMs, id, parsedTicks, expectedVersion);
    assertIdentityCasUpdated({
      result,
      recordType: "open_question",
      recordId: id,
      expectedVersion,
    });

    const updated = {
      ...existing,
      record_version: nextRecordVersion(expectedVersion),
      unresolved_rumination_ticks: parsedTicks,
      last_ruminated_at: nowMs,
    };

    this.scheduleQuestionVectorUpsert(updated, "metadata_sync", {
      skipIfMissing: true,
    });

    return updated;
  }

  // Separate from deliberation stamps: a provider refusal is not a no-traction tick.
  recordRuminationAttemptForRun(
    input: {
      open_question_id: OpenQuestionId;
      source_run_id: MaintenanceRunId;
      outcome: "completed" | "refused";
      attempted_at: number;
      maxConsecutiveRefusals: number;
      refusalBackoffMs: number;
    },
    options: IdentityCasOptions = {},
  ): { question: OpenQuestion; recorded: boolean } {
    const id = openQuestionIdSchema.parse(input.open_question_id);
    const runId = maintenanceRunIdSchema.parse(input.source_run_id);
    const outcome = z.enum(["completed", "refused"]).parse(input.outcome);
    const attemptedAt = z.number().finite().parse(input.attempted_at);
    const threshold = z.number().int().positive().parse(input.maxConsecutiveRefusals);
    const backoffMs = z.number().positive().parse(input.refusalBackoffMs);
    return this.db.transaction(() => {
      const existing = this.get(id);
      if (existing === null) {
        throw new StorageError(`Unknown open question id: ${id}`, {
          code: "OPEN_QUESTION_NOT_FOUND",
        });
      }
      if (
        this.db
          .prepare(
            `
              SELECT 1 FROM open_question_rumination_attempts
              WHERE open_question_id = ? AND source_run_id = ?
            `,
          )
          .get(id, runId) !== undefined
      ) {
        return { question: existing, recorded: false };
      }
      const expectedVersion = expectedRecordVersion(existing, options);
      const streak = outcome === "refused" ? existing.consecutive_refusals + 1 : 0;
      const until = outcome === "refused" && streak >= threshold ? attemptedAt + backoffMs : null;
      const result = this.db
        .prepare(
          `
            UPDATE open_questions
            SET consecutive_refusals = ?, last_rumination_attempt_outcome = ?,
                last_rumination_attempt_at = ?, refusal_backoff_until = ?,
                record_version = record_version + 1
            WHERE id = ? AND record_version = ?
          `,
        )
        .run(streak, outcome, attemptedAt, until, id, expectedVersion);
      assertIdentityCasUpdated({
        result,
        recordType: "open_question",
        recordId: id,
        expectedVersion,
      });
      this.db
        .prepare(
          `
            INSERT INTO open_question_rumination_attempts
              (open_question_id, source_run_id, attempted_at, outcome)
            VALUES (?, ?, ?, ?)
          `,
        )
        .run(id, runId, attemptedAt, outcome);
      const question: OpenQuestion = {
        ...existing,
        record_version: nextRecordVersion(expectedVersion),
        consecutive_refusals: streak,
        last_rumination_attempt_outcome: outcome,
        last_rumination_attempt_at: attemptedAt,
        refusal_backoff_until: until,
      };
      this.scheduleQuestionVectorUpsert(question, "metadata_sync", { skipIfMissing: true });
      return { question, recorded: true };
    })();
  }

  stampRuminationForRun(
    input: OpenQuestionRuminationRunStampInput,
    options: IdentityCasOptions = {},
  ): OpenQuestionRuminationRunStampResult {
    const openQuestionId = openQuestionIdSchema.parse(input.open_question_id);
    const sourceRunId = maintenanceRunIdSchema.parse(input.source_run_id);
    const plannedTicks = z
      .number()
      .int()
      .nonnegative()
      .parse(input.next_unresolved_rumination_ticks);

    return this.db.transaction(() => {
      const existing = this.get(openQuestionId);

      if (existing === null) {
        throw new StorageError(`Unknown open question id: ${openQuestionId}`, {
          code: "OPEN_QUESTION_NOT_FOUND",
        });
      }

      const priorStamp = this.db
        .prepare(
          `
            SELECT stamped_at
            FROM open_question_rumination_stamps
            WHERE open_question_id = ? AND source_run_id = ?
          `,
        )
        .get(openQuestionId, sourceRunId);

      if (priorStamp !== undefined || existing.status !== "open") {
        return {
          question: existing,
          stamped: false,
          rumination: null,
        };
      }

      const expectedVersion = options.expectedVersion ?? expectedRecordVersion(existing);

      if (expectedVersion !== expectedRecordVersion(existing)) {
        assertIdentityCasUpdated({
          result: { changes: 0 },
          recordType: "open_question",
          recordId: existing.id,
          expectedVersion,
        });
      }

      const stampedAt = this.clock.now();
      this.db
        .prepare(
          `
            INSERT INTO open_question_rumination_stamps (
              open_question_id, source_run_id, stamped_at
            ) VALUES (?, ?, ?)
          `,
        )
        .run(openQuestionId, sourceRunId, stampedAt);

      const rumination =
        input.rumination === undefined || input.rumination === null
          ? null
          : this.recordRumination({
              ...input.rumination,
              open_question_id: openQuestionId,
              source_run_id: sourceRunId,
            });
      let question: OpenQuestion;

      if (rumination === null) {
        const result = this.db
          .prepare(
            `
              UPDATE open_questions
              SET last_ruminated_at = ?, record_version = record_version + 1
              WHERE id = ? AND status = 'open' AND record_version = ?
            `,
          )
          .run(stampedAt, openQuestionId, expectedVersion);
        assertIdentityCasUpdated({
          result,
          recordType: "open_question",
          recordId: openQuestionId,
          expectedVersion,
        });
        question = {
          ...existing,
          record_version: nextRecordVersion(expectedVersion),
          last_ruminated_at: stampedAt,
        };
        this.scheduleQuestionVectorUpsert(question, "metadata_sync", {
          skipIfMissing: true,
        });
      } else {
        const nextTicks = Math.max(plannedTicks, existing.unresolved_rumination_ticks + 1);
        question = this.markRuminated(openQuestionId, nextTicks, {
          expectedVersion,
        });
      }

      return {
        question,
        stamped: true,
        rumination,
      };
    })();
  }

  reopenForReversal(
    id: OpenQuestionId,
    urgency?: number,
    options: OpenQuestionReversalOptions = {},
  ): OpenQuestion {
    return this.db.raw.transaction(() => {
      const existing = this.get(id);

      if (existing === null) {
        throw new StorageError(`Unknown open question id: ${id}`, {
          code: "OPEN_QUESTION_NOT_FOUND",
        });
      }

      if (
        (existing.resolution_corrections?.length ?? 0) > 0 &&
        this.options.identityEventRepository === undefined
      ) {
        throw new StorageError(
          "Reopening a corrected resolution requires an identity audit repository",
          {
            code: "OPEN_QUESTION_CORRECTION_AUDIT_REQUIRED",
          },
        );
      }
      const nowMs = this.clock.now();
      const nextUrgency = clamp(urgency ?? existing.urgency, 0, 1);
      const expectedVersion = expectedRecordVersion(existing, options);
      // A reversal/reopen starts a new active open lifecycle, so stale
      // unresolved-attempt metadata should not carry into the revived question.
      const result = this.db
        .prepare(
          `
          UPDATE open_questions
          SET status = 'open', urgency = ?, last_touched = ?,
              resolution_evidence_episode_ids = '[]',
              resolution_evidence_stream_entry_ids = '[]', resolution_disclosure_label = ?,
              resolution_note = NULL, resolution_corrections = '[]', resolution_version = NULL,
              resolved_at = NULL, abandoned_reason = NULL, abandoned_at = NULL,
              resolved_by_artifact_entry_id = NULL,
              unresolved_rumination_ticks = 0, last_ruminated_at = NULL,
              consecutive_refusals = 0, last_rumination_attempt_outcome = NULL,
              last_rumination_attempt_at = NULL, refusal_backoff_until = NULL,
              record_version = record_version + 1
          WHERE id = ? AND record_version = ?
        `,
        )
        .run(
          nextUrgency,
          nowMs,
          serializeJsonValue(unknownMemoryDisclosureLabel()),
          id,
          expectedVersion,
        );
      assertIdentityCasUpdated({
        result,
        recordType: "open_question",
        recordId: id,
        expectedVersion,
      });

      const reopened: OpenQuestion = {
        ...existing,
        record_version: nextRecordVersion(expectedVersion),
        status: "open",
        urgency: nextUrgency,
        last_touched: nowMs,
        resolution_evidence_episode_ids: [],
        resolution_evidence_stream_entry_ids: [],
        resolution_disclosure_label: unknownMemoryDisclosureLabel(),
        resolution_note: null,
        resolution_version: null,
        resolution_corrections: [],
        resolved_at: null,
        abandoned_reason: null,
        abandoned_at: null,
        resolved_by_artifact_entry_id: null,
        unresolved_rumination_ticks: 0,
        last_ruminated_at: null,
        consecutive_refusals: 0,
        last_rumination_attempt_outcome: null,
        last_rumination_attempt_at: null,
        refusal_backoff_until: null,
      };

      recordIdentityEvent(this.options.identityEventRepository, {
        record_type: "open_question",
        record_id: id,
        action: "reopen",
        old_value: existing,
        new_value: reopened,
        reason: options.auditContext?.reason ?? "open_question_reversal",
        provenance: options.auditContext?.provenance ?? { kind: "system" },
      });
      this.scheduleQuestionVectorUpsert(reopened, "update");

      return reopened;
    })();
  }
}
