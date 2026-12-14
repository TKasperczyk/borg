import type { EntityRepository } from "../memory/commitments/repository.js";
import { closeSync, existsSync, fstatSync, openSync, readSync, readdirSync } from "node:fs";

import { type Migration, type SqliteDatabase } from "../storage/sqlite/index.js";
import { tableExists, tableHasColumn } from "../storage/sqlite/migrations-utils.js";
import { StorageError } from "../util/errors.js";
import {
  parseSessionId,
  streamEntryIdHelpers,
  type EntityId,
  type StreamEntryId,
} from "../util/ids.js";
import { serializeJsonValue } from "../util/json-value.js";
import { ANSWERED_WINDOW_TERMINAL_KINDS, type AnsweredWindowEvidence } from "./answered-window.js";

import { getSessionStreamPath, getStreamDirectory } from "./path.js";
import {
  frameAnomalyAnnotationFromEntry,
  frameAnomalyAnnotationFields,
  frameAnomalyAnnotationSchema,
  type FrameAnomalyAnnotation,
} from "./frame-anomaly.js";
import {
  type SessionId,
  type StreamCursor,
  type StreamEntry,
  type StreamEntryKind,
  type StreamSourceMessageKey,
  type StreamTurnStatus,
  streamEntryReadSchema,
} from "./types.js";
import {
  collectInactiveStreamEntryRefs,
  collectQuarantineRestorations,
  isAbortedTurnMarker,
  isQuarantinedUserEntryMarker,
  quarantinedUserEntrySourceIds,
  streamEntryIsActive,
} from "./turn-status.js";

type LoggerLike = Pick<Console, "error" | "warn">;

const FORWARD_SCAN_CHUNK_SIZE_BYTES = 64 * 1024;
const NEWLINE_BYTE = 0x0a;
const ANSWERED_WINDOW_TERMINAL_KINDS_SQL = ANSWERED_WINDOW_TERMINAL_KINDS.map(
  (kind) => `'${kind}'`,
).join(", ");

export const streamEntryIndexMigrations: Migration[] = [
  {
    id: 1,
    name: "stream_entry_index_baseline",
    up: (db) => {
      db.exec(`
        CREATE TABLE stream_entry_index (
          entry_id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL,
          byte_offset INTEGER NOT NULL,
          timestamp INTEGER NOT NULL,
          kind TEXT NULL,
          sender_entity_id TEXT NULL,
          turn_id TEXT NULL,
          turn_status TEXT NULL,
          active INTEGER NOT NULL DEFAULT 1,
          receipt_pending INTEGER NOT NULL DEFAULT 0,
          entry_index INTEGER NULL,
          source_message_key_source_type TEXT NULL,
          source_message_key_source_external_id TEXT NULL,
          source_message_key_external_message_id TEXT NULL,
          response_to_kind TEXT NULL,
          response_to_from_cursor_ts INTEGER NULL,
          response_to_from_cursor_entry_id TEXT NULL,
          response_to_through_cursor_ts INTEGER NULL,
          response_to_through_cursor_entry_id TEXT NULL,
          response_to_source_entry_ids TEXT NULL,
          response_to_count INTEGER NULL
        );
        CREATE INDEX idx_stream_entry_active
        ON stream_entry_index(active);
        CREATE INDEX idx_stream_entry_session
      ON stream_entry_index(session_id)
    ;
        CREATE INDEX idx_stream_entry_session_entry_index
        ON stream_entry_index(session_id, entry_index);
        CREATE INDEX idx_stream_entry_session_kind
        ON stream_entry_index(session_id, kind);
        CREATE UNIQUE INDEX idx_stream_entry_source_message_key
        ON stream_entry_index(
          source_message_key_source_type,
          source_message_key_source_external_id,
          source_message_key_external_message_id
        )
        WHERE kind = 'user_msg'
          AND source_message_key_source_type IS NOT NULL
          AND source_message_key_source_external_id IS NOT NULL
          AND source_message_key_external_message_id IS NOT NULL;
        CREATE INDEX idx_stream_entry_response_to_through_cursor
        ON stream_entry_index(
          response_to_kind,
          response_to_through_cursor_ts,
          response_to_through_cursor_entry_id
        )
        WHERE response_to_through_cursor_entry_id IS NOT NULL;
        CREATE TABLE stream_quarantine_refs (
        marker_entry_id TEXT NOT NULL,
        marker_session_id TEXT NOT NULL,
        referenced_entry_id TEXT NOT NULL,
        timestamp INTEGER NOT NULL,
        PRIMARY KEY (marker_entry_id, referenced_entry_id)
      );
        CREATE INDEX idx_stream_quarantine_refs_referenced
      ON stream_quarantine_refs(referenced_entry_id);
        CREATE INDEX idx_stream_quarantine_refs_session
      ON stream_quarantine_refs(marker_session_id);
      `);
    },
  },
  {
    id: 2,
    name: "corrective_preference_ingestion_receipts",
    up: (db) => {
      db.exec(`
        CREATE TABLE corrective_preference_ingestion_receipts (
          source_entry_id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status IN ('processed', 'retryable', 'dead_letter')),
          failure_count INTEGER NOT NULL DEFAULT 0,
          last_error TEXT NULL,
          updated_at INTEGER NOT NULL
        );
        CREATE INDEX idx_corrective_preference_receipts_session_status
        ON corrective_preference_ingestion_receipts(session_id, status);
      `);
    },
  },
  {
    id: 3,
    name: "stream_entry_index_kind_active_time",
    up: (db) => {
      db.exec(`
        CREATE INDEX IF NOT EXISTS idx_stream_entry_kind_active_time
        ON stream_entry_index(kind, active, timestamp DESC, entry_id DESC);
      `);
    },
  },
  {
    id: 4,
    name: "stream_entry_blocker_and_answered_edge_lookups",
    up: (db) => {
      db.exec(`
        CREATE INDEX idx_stream_entry_blocker_inbound
        ON stream_entry_index(sender_entity_id, timestamp, byte_offset)
        WHERE active = 1 AND receipt_pending = 0
          AND kind IN ('user_msg', 'user_image_attachment', 'agent_observed');
        CREATE INDEX idx_stream_entry_latest_answered_edge
        ON stream_entry_index(session_id, byte_offset DESC)
        WHERE response_to_kind = 'stream_backlog' AND active = 1 AND receipt_pending = 0
          AND kind IN ('agent_msg', 'agent_suppressed', 'internal_event');
      `);
    },
  },
  {
    id: 5,
    name: "stream_entry_observed_answered_edges",
    up: (db) => {
      db.exec(`
        DROP INDEX idx_stream_entry_latest_answered_edge;
        CREATE INDEX idx_stream_entry_latest_answered_edge
        ON stream_entry_index(session_id, byte_offset DESC)
        WHERE response_to_kind = 'stream_backlog' AND active = 1 AND receipt_pending = 0
          AND kind IN (${ANSWERED_WINDOW_TERMINAL_KINDS_SQL});
      `);
    },
  },
  {
    id: 6,
    name: "stream_entry_response_lane",
    up: `CREATE INDEX idx_stream_entry_response_lane
      ON stream_entry_index(session_id, response_to_kind, byte_offset)
      WHERE response_to_kind IS NOT NULL;`,
  },
  {
    id: 7,
    name: "stream_entry_internal_source_message_key",
    up: `CREATE INDEX idx_stream_entry_internal_source_message_key
      ON stream_entry_index(source_message_key_source_type,
        source_message_key_source_external_id, source_message_key_external_message_id)
      WHERE kind = 'internal_event';`,
  },
  {
    id: 8,
    name: "stream_frame_anomaly_annotations",
    up: `CREATE TABLE stream_frame_anomaly_annotations (
      annotation_entry_id TEXT PRIMARY KEY,
      source_stream_entry_id TEXT NOT NULL,
      session_id TEXT NOT NULL,
      timestamp INTEGER NOT NULL,
      annotation_json TEXT NOT NULL
    );
    CREATE INDEX idx_stream_frame_anomaly_source
      ON stream_frame_anomaly_annotations(source_stream_entry_id, timestamp, annotation_entry_id);
    CREATE INDEX idx_stream_frame_anomaly_session
      ON stream_frame_anomaly_annotations(session_id);`,
  },
  {
    id: 9,
    name: "stream_quarantine_restoration_applications",
    up: `CREATE TABLE stream_quarantine_restoration_applications (
      source_stream_entry_id TEXT NOT NULL,
      marker_entry_id TEXT NOT NULL,
      PRIMARY KEY (source_stream_entry_id, marker_entry_id)
    );`,
  },
];

export type CorrectivePreferenceIngestionReceiptStatus = "processed" | "retryable" | "dead_letter";

export type CorrectivePreferenceIngestionReceipt = {
  source_entry_id: StreamEntryId;
  session_id: SessionId;
  status: CorrectivePreferenceIngestionReceiptStatus;
  failure_count: number;
  last_error: string | null;
  updated_at: number;
};

export type StreamEntryIndexRecord = {
  entry_id: string;
  session_id: SessionId;
  byte_offset: number;
  entry_index: number | null;
  timestamp: number;
  kind: StreamEntryKind | null;
  sender_entity_id: EntityId | null;
  turn_id: string | null;
  turn_status: StreamTurnStatus | null;
  active: boolean;
  receipt_pending: boolean;
  source_message_key_source_type: string | null;
  source_message_key_source_external_id: string | null;
  source_message_key_external_message_id: string | null;
  response_to_kind: string | null;
  response_to_from_cursor_ts: number | null;
  response_to_from_cursor_entry_id: StreamEntryId | null;
  response_to_through_cursor_ts: number | null;
  response_to_through_cursor_entry_id: StreamEntryId | null;
  response_to_source_entry_ids: string | null;
  response_to_count: number | null;
};

export type IndexedEntryFacts = Pick<
  StreamEntryIndexRecord,
  "entry_id" | "session_id" | "timestamp" | "kind" | "turn_id" | "turn_status" | "active"
>;

type StreamEntryIndexRow = {
  entry_id: string;
  session_id: string;
  byte_offset: number;
  entry_index?: number | null;
  timestamp: number;
  kind?: string | null;
  sender_entity_id: string | null;
  turn_id?: string | null;
  turn_status?: string | null;
  active?: number | null;
  receipt_pending?: number | null;
  source_message_key_source_type?: string | null;
  source_message_key_source_external_id?: string | null;
  source_message_key_external_message_id?: string | null;
  response_to_kind?: string | null;
  response_to_from_cursor_ts?: number | null;
  response_to_from_cursor_entry_id?: string | null;
  response_to_through_cursor_ts?: number | null;
  response_to_through_cursor_entry_id?: string | null;
  response_to_source_entry_ids?: string | null;
  response_to_count?: number | null;
};

type SessionEntryCountRow = {
  entry_count: number;
};

type MissingKindCountRow = {
  missing_kind_count: number;
};

type MissingKindSampleRow = {
  entry_id: string;
};

type NextEntryIndexRow = {
  next_entry_index: number;
};

type QuarantineRefRow = {
  referenced_entry_id: string;
};

type SessionIdRow = {
  session_id: string;
};

type CorrectivePreferenceIngestionReceiptRow = {
  source_entry_id: string;
  session_id: string;
  status: string;
  failure_count: number;
  last_error: string | null;
  updated_at: number;
};

export type StreamEntryIndexRepositoryOptions = {
  db: SqliteDatabase;
  dataDir: string;
  logger?: LoggerLike;
  entityRepository?: Pick<EntityRepository, "resolveReferences">;
};

export type LegacyMissingKindRowsReport = {
  count: number;
  sampleEntryIds: string[];
};

export type LookupSessionStreamBacklogResponseStampsInput = {
  sessionId: SessionId;
  terminalKinds: readonly StreamEntryKind[];
};

export type LookupExactStreamBacklogResponseStampInput = {
  sessionId: SessionId;
  terminalKinds: readonly StreamEntryKind[];
  fromCursorExclusive: StreamCursor | null;
  throughCursorInclusive: StreamCursor;
  sourceEntryIds: readonly StreamEntryId[];
  count: number;
};

export type ListActiveStreamEntriesByKindRangeInput = {
  kinds: readonly StreamEntryKind[];
  sinceTs: number;
  untilTs: number;
  limit: number;
  sessionId?: SessionId;
  cursor?: {
    timestamp: number;
    entryId: string;
  };
};

type StreamEntryIndexStampColumns = Pick<
  StreamEntryIndexRecord,
  | "source_message_key_source_type"
  | "source_message_key_source_external_id"
  | "source_message_key_external_message_id"
  | "response_to_kind"
  | "response_to_from_cursor_ts"
  | "response_to_from_cursor_entry_id"
  | "response_to_through_cursor_ts"
  | "response_to_through_cursor_entry_id"
  | "response_to_source_entry_ids"
  | "response_to_count"
>;

const EMPTY_STAMP_COLUMNS: StreamEntryIndexStampColumns = {
  source_message_key_source_type: null,
  source_message_key_source_external_id: null,
  source_message_key_external_message_id: null,
  response_to_kind: null,
  response_to_from_cursor_ts: null,
  response_to_from_cursor_entry_id: null,
  response_to_through_cursor_ts: null,
  response_to_through_cursor_entry_id: null,
  response_to_source_entry_ids: null,
  response_to_count: null,
};

function stampColumnsFromEntry(entry: StreamEntry): StreamEntryIndexStampColumns {
  const sourceMessageKey = entry.source_message_key;
  const responseTo = entry.response_to?.kind === "stream_backlog" ? entry.response_to : undefined;

  return {
    source_message_key_source_type: sourceMessageKey?.source_type ?? null,
    source_message_key_source_external_id: sourceMessageKey?.source_external_id ?? null,
    source_message_key_external_message_id: sourceMessageKey?.external_message_id ?? null,
    response_to_kind: entry.response_to?.kind ?? entry.opaque_response_to?.kind ?? null,
    response_to_from_cursor_ts: responseTo?.from_cursor_exclusive?.ts ?? null,
    response_to_from_cursor_entry_id: responseTo?.from_cursor_exclusive?.entryId ?? null,
    response_to_through_cursor_ts: responseTo?.through_cursor_inclusive.ts ?? null,
    response_to_through_cursor_entry_id: responseTo?.through_cursor_inclusive.entryId ?? null,
    response_to_source_entry_ids:
      responseTo === undefined ? null : serializeJsonValue(responseTo.source_entry_ids),
    response_to_count: responseTo?.count ?? null,
  };
}

function parseIndexedStreamLine(
  line: string,
  streamPath: string,
  logger: LoggerLike,
): StreamEntry | null {
  if (line.trim() === "") {
    return null;
  }

  try {
    const raw = JSON.parse(line) as unknown;
    const parsed = streamEntryReadSchema.safeParse(raw);

    if (!parsed.success) {
      logger.error(`Skipping invalid stream line in ${streamPath}`);
      return null;
    }

    return parsed.data;
  } catch (error) {
    logger.error(`Skipping unreadable stream line in ${streamPath}`);
    logger.error(error instanceof Error ? error.message : String(error));
    return null;
  }
}

function recordFromRow(row: StreamEntryIndexRow): StreamEntryIndexRecord {
  return {
    entry_id: row.entry_id,
    session_id: row.session_id as SessionId,
    byte_offset: row.byte_offset,
    entry_index: row.entry_index ?? null,
    timestamp: row.timestamp,
    kind: row.kind === null || row.kind === undefined ? null : (row.kind as StreamEntryKind),
    sender_entity_id:
      row.sender_entity_id === null || row.sender_entity_id === undefined
        ? null
        : (row.sender_entity_id as EntityId),
    turn_id: row.turn_id ?? null,
    turn_status:
      row.turn_status === null || row.turn_status === undefined
        ? null
        : (row.turn_status as StreamTurnStatus),
    active: row.active === null || row.active === undefined ? true : row.active !== 0,
    receipt_pending:
      row.receipt_pending === null || row.receipt_pending === undefined
        ? false
        : row.receipt_pending !== 0,
    source_message_key_source_type: row.source_message_key_source_type ?? null,
    source_message_key_source_external_id: row.source_message_key_source_external_id ?? null,
    source_message_key_external_message_id: row.source_message_key_external_message_id ?? null,
    response_to_kind: row.response_to_kind ?? null,
    response_to_from_cursor_ts: row.response_to_from_cursor_ts ?? null,
    response_to_from_cursor_entry_id:
      row.response_to_from_cursor_entry_id === null ||
      row.response_to_from_cursor_entry_id === undefined
        ? null
        : (row.response_to_from_cursor_entry_id as StreamEntryId),
    response_to_through_cursor_ts: row.response_to_through_cursor_ts ?? null,
    response_to_through_cursor_entry_id:
      row.response_to_through_cursor_entry_id === null ||
      row.response_to_through_cursor_entry_id === undefined
        ? null
        : (row.response_to_through_cursor_entry_id as StreamEntryId),
    response_to_source_entry_ids: row.response_to_source_entry_ids ?? null,
    response_to_count: row.response_to_count ?? null,
  };
}

function factsFromRecord(record: StreamEntryIndexRecord): IndexedEntryFacts {
  return {
    entry_id: record.entry_id,
    session_id: record.session_id,
    timestamp: record.timestamp,
    kind: record.kind,
    turn_id: record.turn_id,
    turn_status: record.turn_status,
    active: record.active,
  };
}

function collectQuarantinedSharedStateArtifactRefs(entry: StreamEntry): StreamEntryId[] {
  return quarantinedUserEntrySourceIds(entry).filter(streamEntryIdHelpers.is);
}

function forwardLineToString(
  carryChunks: readonly Buffer[],
  carryLength: number,
  lineSegment: Buffer,
): string {
  if (carryChunks.length === 0) {
    return lineSegment.toString("utf8");
  }

  if (lineSegment.length === 0) {
    return Buffer.concat(carryChunks, carryLength).toString("utf8");
  }

  return Buffer.concat([...carryChunks, lineSegment], carryLength + lineSegment.length).toString(
    "utf8",
  );
}

function scanForwardStreamEntries(
  fileDescriptor: number,
  fileSize: number,
  streamPath: string,
  logger: LoggerLike,
  onEntry: (entry: StreamEntry, byteOffset: number) => void,
): number {
  let position = 0;
  const carryChunks: Buffer[] = [];
  let carryLength = 0;
  let currentLineOffset = 0;
  let scannedEntries = 0;

  while (position < fileSize) {
    const chunkSize = Math.min(FORWARD_SCAN_CHUNK_SIZE_BYTES, fileSize - position);
    const chunk = Buffer.allocUnsafe(chunkSize);
    const bytesRead = readSync(fileDescriptor, chunk, 0, chunkSize, position);

    if (bytesRead <= 0) {
      break;
    }

    const chunkBytes = bytesRead === chunkSize ? chunk : chunk.subarray(0, bytesRead);
    let lineStart = 0;

    if (carryLength === 0) {
      currentLineOffset = position;
    }

    for (let index = 0; index < chunkBytes.length; index += 1) {
      if (chunkBytes[index] !== NEWLINE_BYTE) {
        continue;
      }

      const entry = parseIndexedStreamLine(
        forwardLineToString(carryChunks, carryLength, chunkBytes.subarray(lineStart, index)),
        streamPath,
        logger,
      );

      if (entry !== null) {
        scannedEntries += 1;
        onEntry(entry, currentLineOffset);
      }

      carryChunks.length = 0;
      carryLength = 0;
      lineStart = index + 1;
      currentLineOffset = position + lineStart;
    }

    if (lineStart < chunkBytes.length) {
      if (carryLength === 0) {
        currentLineOffset = position + lineStart;
      }

      const remainder = chunkBytes.subarray(lineStart);
      carryChunks.push(remainder);
      carryLength += remainder.length;
    }

    position += bytesRead;
  }

  if (carryLength > 0) {
    const entry = parseIndexedStreamLine(
      Buffer.concat(carryChunks, carryLength).toString("utf8"),
      streamPath,
      logger,
    );

    if (entry !== null) {
      scannedEntries += 1;
      onEntry(entry, currentLineOffset);
    }
  }

  return scannedEntries;
}

type StreamEntryRangeFilters = {
  sessionId?: SessionId;
  sinceTs?: number;
  untilTs?: number;
  senderEntityId?: EntityId;
  turnId?: string;
  kinds?: readonly StreamEntryKind[];
  cursor?: StreamCursor;
};

type StreamEntryRangeRecord = {
  entry_id: StreamEntryId;
  session_id: SessionId;
  timestamp: number;
  sender_entity_id: EntityId | null;
  active: boolean;
};

function streamEntryRangeFilters(input: StreamEntryRangeFilters): {
  filters: string[];
  values: (string | number)[];
} {
  const filters: string[] = [];
  const values: (string | number)[] = [];

  if (input.sessionId !== undefined) {
    filters.push("session_id = ?");
    values.push(input.sessionId);
  }

  if (input.sinceTs !== undefined) {
    filters.push("timestamp >= ?");
    values.push(input.sinceTs);
  }

  if (input.untilTs !== undefined) {
    filters.push("timestamp <= ?");
    values.push(input.untilTs);
  }

  if (input.senderEntityId !== undefined) {
    filters.push("sender_entity_id = ?");
    values.push(input.senderEntityId);
  }

  if (input.turnId !== undefined) {
    filters.push("turn_id = ?");
    values.push(input.turnId);
  }

  if (input.kinds !== undefined) {
    filters.push(`kind IN (${input.kinds.map(() => "?").join(", ")})`);
    values.push(...input.kinds);
  }

  if (input.cursor !== undefined) {
    filters.push("(timestamp, entry_id) < (?, ?)");
    values.push(input.cursor.ts, input.cursor.entryId);
  }

  return { filters, values };
}

export class StreamEntryIndexRepository {
  private readonly db: SqliteDatabase;
  private readonly dataDir: string;
  private readonly logger: LoggerLike;
  private readonly entityRepository?: Pick<EntityRepository, "resolveReferences">;
  private readonly poisonedSessions = new Set<SessionId>();

  constructor(options: StreamEntryIndexRepositoryOptions) {
    this.entityRepository = options.entityRepository;
    this.db = options.db;
    this.dataDir = options.dataDir;
    this.logger = options.logger ?? console;
  }

  resolveEntityReferences<T>(value: T): T {
    return this.entityRepository?.resolveReferences(value) ?? value;
  }

  private recordFromRow(row: StreamEntryIndexRow): StreamEntryIndexRecord {
    return this.resolveEntityReferences(recordFromRow(row));
  }

  getCorrectivePreferenceIngestionReceipt(
    sourceEntryId: StreamEntryId,
  ): CorrectivePreferenceIngestionReceipt | null {
    const row = this.db
      .prepare(
        `SELECT source_entry_id, session_id, status, failure_count, last_error, updated_at
         FROM corrective_preference_ingestion_receipts
         WHERE source_entry_id = ?`,
      )
      .get(sourceEntryId) as CorrectivePreferenceIngestionReceiptRow | undefined;

    if (row === undefined) {
      return null;
    }

    return {
      source_entry_id: row.source_entry_id as StreamEntryId,
      session_id: row.session_id as SessionId,
      status: row.status as CorrectivePreferenceIngestionReceiptStatus,
      failure_count: row.failure_count,
      last_error: row.last_error,
      updated_at: row.updated_at,
    };
  }

  recordCorrectivePreferenceIngestionProcessed(input: {
    sourceEntryId: StreamEntryId;
    sessionId: SessionId;
    updatedAt: number;
  }): CorrectivePreferenceIngestionReceipt {
    this.db
      .prepare(
        `INSERT INTO corrective_preference_ingestion_receipts (
           source_entry_id, session_id, status, failure_count, last_error, updated_at
         ) VALUES (?, ?, 'processed', 0, NULL, ?)
         ON CONFLICT (source_entry_id) DO UPDATE SET
           session_id = excluded.session_id,
           status = 'processed',
           last_error = NULL,
           updated_at = excluded.updated_at
         WHERE corrective_preference_ingestion_receipts.status != 'dead_letter'`,
      )
      .run(input.sourceEntryId, input.sessionId, input.updatedAt);

    const receipt = this.getCorrectivePreferenceIngestionReceipt(input.sourceEntryId);

    if (receipt === null) {
      throw new Error("Failed to read corrective-preference ingestion receipt after write");
    }

    return receipt;
  }

  recordCorrectivePreferenceIngestionFailure(input: {
    sourceEntryId: StreamEntryId;
    sessionId: SessionId;
    error: string;
    updatedAt: number;
    maxFailures: number;
    deadLetterImmediately?: boolean;
  }): CorrectivePreferenceIngestionReceipt {
    const recordFailure = this.db.transaction(() => {
      const previous = this.getCorrectivePreferenceIngestionReceipt(input.sourceEntryId);

      if (previous?.status === "processed" || previous?.status === "dead_letter") {
        return previous;
      }

      const failureCount = (previous?.failure_count ?? 0) + 1;
      const status: CorrectivePreferenceIngestionReceiptStatus =
        input.deadLetterImmediately === true || failureCount >= input.maxFailures
          ? "dead_letter"
          : "retryable";

      this.db
        .prepare(
          `INSERT INTO corrective_preference_ingestion_receipts (
             source_entry_id, session_id, status, failure_count, last_error, updated_at
           ) VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT (source_entry_id) DO UPDATE SET
             session_id = excluded.session_id,
             status = excluded.status,
             failure_count = excluded.failure_count,
             last_error = excluded.last_error,
             updated_at = excluded.updated_at`,
        )
        .run(
          input.sourceEntryId,
          input.sessionId,
          status,
          failureCount,
          input.error,
          input.updatedAt,
        );

      const receipt = this.getCorrectivePreferenceIngestionReceipt(input.sourceEntryId);

      if (receipt === null) {
        throw new Error("Failed to read corrective-preference ingestion receipt after failure");
      }

      return receipt;
    });

    return recordFailure();
  }

  record(
    entryId: string,
    sessionId: SessionId,
    byteOffset: number,
    entryIndex: number | null,
    timestamp: number,
    kind: StreamEntryKind | null = null,
    senderEntityId: EntityId | null = null,
    turnId: string | null = null,
    turnStatus: StreamTurnStatus | null = null,
    active = true,
    receiptPending = false,
    stampColumns: StreamEntryIndexStampColumns = EMPTY_STAMP_COLUMNS,
  ): void {
    this.db
      .prepare(
        `INSERT INTO stream_entry_index (
           entry_id, session_id, byte_offset, entry_index, timestamp, kind, sender_entity_id,
           turn_id, turn_status, active, receipt_pending,
           source_message_key_source_type, source_message_key_source_external_id,
           source_message_key_external_message_id, response_to_kind, response_to_from_cursor_ts,
           response_to_from_cursor_entry_id, response_to_through_cursor_ts,
           response_to_through_cursor_entry_id, response_to_source_entry_ids, response_to_count
         )
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT (entry_id) DO UPDATE SET
           session_id = excluded.session_id,
           byte_offset = excluded.byte_offset,
           entry_index = excluded.entry_index,
           timestamp = excluded.timestamp,
           kind = excluded.kind,
           sender_entity_id = excluded.sender_entity_id,
           turn_id = excluded.turn_id,
           turn_status = excluded.turn_status,
           active = excluded.active,
           receipt_pending = excluded.receipt_pending,
           source_message_key_source_type = excluded.source_message_key_source_type,
           source_message_key_source_external_id = excluded.source_message_key_source_external_id,
           source_message_key_external_message_id = excluded.source_message_key_external_message_id,
           response_to_kind = excluded.response_to_kind,
           response_to_from_cursor_ts = excluded.response_to_from_cursor_ts,
           response_to_from_cursor_entry_id = excluded.response_to_from_cursor_entry_id,
           response_to_through_cursor_ts = excluded.response_to_through_cursor_ts,
           response_to_through_cursor_entry_id = excluded.response_to_through_cursor_entry_id,
           response_to_source_entry_ids = excluded.response_to_source_entry_ids,
           response_to_count = excluded.response_to_count`,
      )
      .run(
        entryId,
        sessionId,
        byteOffset,
        entryIndex,
        timestamp,
        kind,
        senderEntityId,
        turnId,
        turnStatus,
        active ? 1 : 0,
        receiptPending ? 1 : 0,
        stampColumns.source_message_key_source_type,
        stampColumns.source_message_key_source_external_id,
        stampColumns.source_message_key_external_message_id,
        stampColumns.response_to_kind,
        stampColumns.response_to_from_cursor_ts,
        stampColumns.response_to_from_cursor_entry_id,
        stampColumns.response_to_through_cursor_ts,
        stampColumns.response_to_through_cursor_entry_id,
        stampColumns.response_to_source_entry_ids,
        stampColumns.response_to_count,
      );
  }

  recordEntry(entry: StreamEntry, byteOffset: number): void {
    const inactiveRefs = collectInactiveStreamEntryRefs([entry]);

    this.record(
      entry.id,
      entry.session_id,
      byteOffset,
      entry.entry_index ?? null,
      entry.timestamp,
      entry.kind,
      entry.sender_entity_id,
      entry.turn_id ?? null,
      entry.turn_status ?? "active",
      streamEntryIsActive(entry, inactiveRefs),
      entry.receipt_pending === true,
      stampColumnsFromEntry(entry),
    );

    if (inactiveRefs.streamEntryIds.size > 0) {
      const ids = [...inactiveRefs.streamEntryIds];

      this.db
        .prepare(
          `UPDATE stream_entry_index
           SET active = 0
           WHERE entry_id IN (${ids.map(() => "?").join(", ")})`,
        )
        .run(...ids);
    }

    if (inactiveRefs.turnIds.size > 0) {
      const turnIds = [...inactiveRefs.turnIds];

      this.db
        .prepare(
          `UPDATE stream_entry_index
           SET active = 0
           WHERE session_id = ? AND turn_id IN (${turnIds.map(() => "?").join(", ")})`,
        )
        .run(entry.session_id, ...turnIds);
    }

    this.recordQuarantineRefs(entry);
    const annotation = this.recordFrameAnomalyAnnotation(entry);
    if (annotation !== null && annotation.restores_quarantine_marker_ids.length > 0) {
      // Reuse replay's lifecycle calculation: an annotation cannot undo an abort.
      this.rebuildSessionProjection(entry.session_id, [annotation.source_stream_entry_id]);
    }
  }

  private recordFrameAnomalyAnnotation(entry: StreamEntry): FrameAnomalyAnnotation | null {
    const annotation = frameAnomalyAnnotationFromEntry(entry);
    if (annotation === null) return null;
    this.db
      .prepare(
        `INSERT INTO stream_frame_anomaly_annotations
      (annotation_entry_id, source_stream_entry_id, session_id, timestamp, annotation_json)
      VALUES (?, ?, ?, ?, ?) ON CONFLICT(annotation_entry_id) DO NOTHING`,
      )
      .run(
        entry.id,
        annotation.source_stream_entry_id,
        entry.session_id,
        entry.timestamp,
        JSON.stringify(annotation),
      );
    // An annotation can reverse a citation from a marker in another session too.
    const removeRef = this.db.prepare(
      "DELETE FROM stream_quarantine_refs WHERE marker_entry_id = ? AND referenced_entry_id = ?",
    );
    for (const markerId of annotation.restores_quarantine_marker_ids)
      removeRef.run(markerId, annotation.source_stream_entry_id);
    return annotation;
  }

  frameAnomalyAnnotations(entryId: string): FrameAnomalyAnnotation[] {
    const rows = this.db
      .prepare(
        `SELECT annotation_json FROM stream_frame_anomaly_annotations
      WHERE source_stream_entry_id = ? ORDER BY timestamp, annotation_entry_id`,
      )
      .all(entryId) as { annotation_json: string }[];
    return rows.map((row) => frameAnomalyAnnotationSchema.parse(JSON.parse(row.annotation_json)));
  }

  annotateFrameAnomalies(entry: StreamEntry): StreamEntry {
    return {
      ...entry,
      ...frameAnomalyAnnotationFields([
        ...this.frameAnomalyAnnotations(entry.id),
        ...quarantinedUserEntrySourceIds(entry).flatMap((id) =>
          this.frameAnomalyAnnotations(id).filter((annotation) =>
            annotation.restores_quarantine_marker_ids.includes(entry.id),
          ),
        ),
      ]),
    };
  }

  nextEntryIndex(sessionId: SessionId): number {
    const row = this.db
      .prepare(
        `SELECT MAX(COALESCE(MAX(entry_index) + 1, 0), COUNT(*)) AS next_entry_index
         FROM stream_entry_index
         WHERE session_id = ?`,
      )
      .get(sessionId) as NextEntryIndexRow;

    return row.next_entry_index;
  }

  isPoisoned(sessionId: SessionId): boolean {
    return this.poisonedSessions.has(sessionId);
  }

  markPoisoned(sessionId: SessionId): void {
    this.poisonedSessions.add(sessionId);
  }

  clearPoisoned(sessionId: SessionId): void {
    this.poisonedSessions.delete(sessionId);
  }

  setReceiptPending(entryId: StreamEntryId, pending: boolean): void {
    this.db
      .prepare(
        `UPDATE stream_entry_index
         SET receipt_pending = ?
         WHERE entry_id = ?`,
      )
      .run(pending ? 1 : 0, entryId);
  }

  private recordQuarantineRefs(entry: StreamEntry): void {
    const refs = collectQuarantinedSharedStateArtifactRefs(entry);

    if (refs.length === 0) {
      return;
    }

    const insert = this.db.prepare(
      `INSERT OR IGNORE INTO stream_quarantine_refs (
         marker_entry_id, marker_session_id, referenced_entry_id, timestamp
       )
       VALUES (?, ?, ?, ?)`,
    );

    const insertRefs = this.db.transaction(() => {
      for (const ref of refs) {
        if (
          !this.frameAnomalyAnnotations(ref).some((annotation) =>
            annotation.restores_quarantine_marker_ids.includes(entry.id),
          )
        )
          insert.run(entry.id, entry.session_id, ref, entry.timestamp);
      }
    });

    insertRefs();
  }

  private refreshQuarantineRefsForSession(
    entries: readonly StreamEntry[],
    sessionId: SessionId,
    restorations = collectQuarantineRestorations(entries),
  ): void {
    const deleteSessionRefs = this.db.prepare(
      `DELETE FROM stream_quarantine_refs
       WHERE marker_session_id = ?`,
    );
    const insert = this.db.prepare(
      `INSERT OR IGNORE INTO stream_quarantine_refs (
         marker_entry_id, marker_session_id, referenced_entry_id, timestamp
       )
       VALUES (?, ?, ?, ?)`,
    );

    const refresh = this.db.transaction(() => {
      deleteSessionRefs.run(sessionId);

      for (const entry of entries) {
        for (const ref of collectQuarantinedSharedStateArtifactRefs(entry)) {
          if (
            !restorations.get(ref)?.has(entry.id) &&
            !this.frameAnomalyAnnotations(ref).some((annotation) =>
              annotation.restores_quarantine_marker_ids.includes(entry.id),
            )
          )
            insert.run(entry.id, sessionId, ref, entry.timestamp);
        }
      }
    });

    refresh();
  }

  lookup(entryId: string): StreamEntryIndexRecord | null {
    const row = this.db
      .prepare(
        `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE entry_id = ?`,
      )
      .get(entryId) as StreamEntryIndexRow | undefined;

    return row === undefined ? null : this.recordFromRow(row);
  }

  lookupBySourceMessageKey(
    key: StreamSourceMessageKey,
    kind: "user_msg" | "internal_event" = "user_msg",
  ): StreamEntryIndexRecord | null {
    const row = this.db
      .prepare(
        `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE source_message_key_source_type = ?
           AND source_message_key_source_external_id = ?
           AND source_message_key_external_message_id = ?
           AND kind = ?`,
      )
      .get(key.source_type, key.source_external_id, key.external_message_id, kind) as
      | StreamEntryIndexRow
      | undefined;

    if (row === undefined) {
      return null;
    }

    const record = this.recordFromRow(row);

    if (
      record.kind !== kind ||
      record.source_message_key_source_type !== key.source_type ||
      record.source_message_key_source_external_id !== key.source_external_id ||
      record.source_message_key_external_message_id !== key.external_message_id
    ) {
      return null;
    }

    return record;
  }

  listSessionIdsWithTaskEvents(): SessionId[] {
    return (
      this.db
        .prepare("SELECT DISTINCT session_id FROM stream_entry_index WHERE kind = 'internal_event'")
        .all() as { session_id: SessionId }[]
    ).map((row) => row.session_id);
  }

  listSessionIdsWithPendingResponseBacklog(): SessionId[] {
    const rows = this.db
      .prepare(
        `SELECT DISTINCT session_id
         FROM stream_entry_index
         WHERE kind = 'user_msg'
           AND turn_id IS NULL
         ORDER BY session_id ASC`,
      )
      .all() as SessionIdRow[];

    return rows.map((row) => row.session_id as SessionId);
  }

  lookupMany(entryIds: readonly string[]): Map<string, StreamEntryIndexRecord> {
    const uniqueIds = [...new Set(entryIds)];

    if (uniqueIds.length === 0) {
      return new Map();
    }

    const rows = this.db
      .prepare(
        `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE entry_id IN (${uniqueIds.map(() => "?").join(", ")})`,
      )
      .all(...uniqueIds) as StreamEntryIndexRow[];

    return new Map(rows.map((row) => [row.entry_id, this.recordFromRow(row)]));
  }

  lookupEntriesById(entryIds: readonly string[]): Map<string, IndexedEntryFacts> {
    return new Map(
      [...this.lookupMany(entryIds)].map(([entryId, record]) => [entryId, factsFromRecord(record)]),
    );
  }

  listActiveEntriesByKindRange(
    input: ListActiveStreamEntriesByKindRangeInput,
  ): StreamEntryIndexRecord[] {
    if (!Number.isInteger(input.limit) || input.limit <= 0) {
      throw new StorageError("Stream entry range limit must be a positive integer", {
        code: "STREAM_ENTRY_RANGE_LIMIT_INVALID",
      });
    }

    const kinds = [...new Set(input.kinds)];

    if (kinds.length === 0 || input.sinceTs > input.untilTs) {
      return [];
    }

    const filters = [
      "active = 1",
      `kind IN (${kinds.map(() => "?").join(", ")})`,
      "timestamp >= ?",
      "timestamp <= ?",
    ];
    const values: unknown[] = [...kinds, input.sinceTs, input.untilTs];

    if (input.sessionId !== undefined) {
      filters.push("session_id = ?");
      values.push(input.sessionId);
    }

    if (input.cursor !== undefined) {
      filters.push("(timestamp < ? OR (timestamp = ? AND entry_id < ?))");
      values.push(input.cursor.timestamp, input.cursor.timestamp, input.cursor.entryId);
    }

    values.push(input.limit);

    const rows = this.db
      .prepare(
        `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE ${filters.join(" AND ")}
         ORDER BY timestamp DESC, entry_id DESC
         LIMIT ?`,
      )
      .all(...values) as StreamEntryIndexRow[];

    return rows.map((row) => this.recordFromRow(row));
  }

  hasEntriesForSession(sessionId: SessionId): boolean {
    return (
      this.db
        .prepare("SELECT 1 FROM stream_entry_index WHERE session_id = ? LIMIT 1")
        .get(sessionId) !== undefined
    );
  }

  listSessionEntriesInRange(
    input: StreamEntryRangeFilters & {
      sessionId: SessionId;
      limit: number;
    },
  ): {
    records: Array<{
      entry_id: StreamEntryId;
      timestamp: number;
      sender_entity_id: EntityId | null;
      active: boolean;
    }>;
    remainingCount: number;
  } {
    const { filters, values } = streamEntryRangeFilters(input);

    // Count the matching suffix on the same snapshot as the page.
    const rows = this.db
      .prepare(
        `SELECT entry_id, timestamp, sender_entity_id, active, COUNT(*) OVER () AS match_count
         FROM stream_entry_index
         WHERE ${filters.join(" AND ")}
         ORDER BY timestamp DESC, entry_id DESC
         LIMIT ?`,
      )
      .all(...values, input.limit) as Array<{
      entry_id: StreamEntryId;
      timestamp: number;
      sender_entity_id: EntityId | null;
      active: number;
      match_count: number;
    }>;

    return {
      records: rows.map(({ entry_id, timestamp, sender_entity_id, active }) => ({
        entry_id,
        timestamp,
        sender_entity_id,
        active: active !== 0,
      })),
      remainingCount: (rows[0]?.match_count ?? 0) - rows.length,
    };
  }

  /** One page of indexed records in either active state, newest first, in every session unless one is named. */
  listEntriesNewestFirst(
    input: StreamEntryRangeFilters & {
      kinds: readonly StreamEntryKind[];
      excludeEntryId?: StreamEntryId;
      limit: number;
    },
  ): StreamEntryRangeRecord[] {
    if (input.kinds.length === 0) {
      return [];
    }

    const { filters, values } = streamEntryRangeFilters(input);
    // The page walks idx_stream_entry_kind_active_time from the cursor down within each
    // (kind, active) pair; naming both active states makes the cursor a range there. Left to
    // itself, a session-scoped query takes the (session_id, kind) index and sorts every row of the
    // session's kinds for each page.
    filters.push("active IN (0, 1)");

    if (input.excludeEntryId !== undefined) {
      filters.push("entry_id != ?");
      values.push(input.excludeEntryId);
    }

    const rows = this.db
      .prepare(
        `SELECT entry_id, session_id, timestamp, sender_entity_id, active
         FROM stream_entry_index INDEXED BY idx_stream_entry_kind_active_time
         WHERE ${filters.join(" AND ")}
         ORDER BY timestamp DESC, entry_id DESC
         LIMIT ?`,
      )
      .all(...values, input.limit) as Array<
      Omit<StreamEntryRangeRecord, "active"> & { active: number }
    >;

    return rows.map((row) => ({ ...row, active: row.active !== 0 }));
  }

  lookupSessionEntriesByKind(input: {
    sessionId: SessionId;
    kind: StreamEntryKind;
  }): StreamEntryIndexRecord[] {
    const rows = this.db
      .prepare(
        `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE session_id = ? AND kind = ?
         ORDER BY byte_offset ASC`,
      )
      .all(input.sessionId, input.kind) as StreamEntryIndexRow[];

    return rows.map((row) => this.recordFromRow(row));
  }

  lookupSessionStreamBacklogResponseStamps(
    input: LookupSessionStreamBacklogResponseStampsInput,
  ): StreamEntryIndexRecord[] {
    return this.lookupSessionResponseStamps(input, "stream_backlog");
  }

  lookupSessionTaskEventResponseStamps(sessionId: SessionId): StreamEntryIndexRecord[] {
    return this.lookupSessionResponseStamps(
      { sessionId, terminalKinds: ["agent_msg"] },
      "task_event",
    );
  }

  private lookupSessionResponseStamps(
    input: LookupSessionStreamBacklogResponseStampsInput,
    responseKind: "stream_backlog" | "task_event",
  ): StreamEntryIndexRecord[] {
    const terminalKinds = [...new Set(input.terminalKinds)];

    if (terminalKinds.length === 0) {
      return [];
    }

    const rows = this.db
      .prepare(
        `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE session_id = ?
           AND response_to_kind = ?
           AND kind IN (${terminalKinds.map(() => "?").join(", ")})
         ORDER BY byte_offset ASC`,
      )
      .all(input.sessionId, responseKind, ...terminalKinds) as StreamEntryIndexRow[];

    return rows.map((row) => this.recordFromRow(row));
  }

  /** Exact durable basis and counts; no payload scan, cap, or estimated census. */
  describeAnsweredWindow(sessionId: SessionId, observedAt: number): AnsweredWindowEvidence {
    const response = this.db
      .prepare(
        `SELECT * FROM stream_entry_index
      WHERE session_id = ? AND response_to_kind = 'stream_backlog'
        AND kind IN (${ANSWERED_WINDOW_TERMINAL_KINDS_SQL})
        AND active = 1 AND receipt_pending = 0 AND timestamp <= ?
      ORDER BY byte_offset DESC LIMIT 1`,
      )
      .get(sessionId, observedAt) as StreamEntryIndexRow | undefined;
    const unavailable = (): AnsweredWindowEvidence => ({
      session_id: sessionId,
      observed_at: observedAt,
      state: "basis_records_unavailable",
      basis: null,
      outside: {
        state: "unavailable",
        arrived_after_edge: null,
        unselected_within_window: null,
        before_window: null,
        without_edge: null,
      },
    });
    if (response === undefined) {
      const count = this.db
        .prepare(
          "SELECT COUNT(*) AS n FROM stream_entry_index WHERE session_id = ? AND kind = 'user_msg' AND timestamp <= ?",
        )
        .get(sessionId, observedAt) as { n: number };
      return {
        session_id: sessionId,
        observed_at: observedAt,
        state: "no_answered_edge",
        basis: null,
        outside: {
          state: "no_answered_edge",
          arrived_after_edge: null,
          unselected_within_window: null,
          before_window: null,
          without_edge: count.n,
        },
      };
    }
    const stamp = this.recordFromRow(response);
    if (
      stamp.response_to_source_entry_ids === null ||
      stamp.response_to_through_cursor_entry_id === null
    )
      return unavailable();
    const sourceIds: string[] = JSON.parse(stamp.response_to_source_entry_ids);
    const sources = this.lookupMany(sourceIds);
    const last = sources.get(stamp.response_to_through_cursor_entry_id);
    const from =
      stamp.response_to_from_cursor_entry_id === null
        ? null
        : this.lookupMany([stamp.response_to_from_cursor_entry_id]).get(
            stamp.response_to_from_cursor_entry_id,
          );
    if (
      sources.size !== new Set(sourceIds).size ||
      last === undefined ||
      last.session_id !== sessionId ||
      last.timestamp !== stamp.response_to_through_cursor_ts ||
      from === undefined ||
      [...sources.values()].some(
        (entry) =>
          entry.session_id !== sessionId ||
          entry.byte_offset > last.byte_offset ||
          entry.byte_offset >= stamp.byte_offset,
      )
    )
      return unavailable();
    const counts = this.db
      .prepare(
        `SELECT
        COALESCE(SUM(byte_offset > ?), 0) AS after_edge,
        COALESCE(SUM(byte_offset <= ? AND byte_offset > ?), 0) AS within_window,
        COALESCE(SUM(byte_offset <= ?), 0) AS before_window
      FROM stream_entry_index WHERE session_id = ? AND kind = 'user_msg' AND timestamp <= ?
        AND entry_id NOT IN (SELECT value FROM json_each(?))`,
      )
      .get(
        last.byte_offset,
        last.byte_offset,
        from?.byte_offset ?? -1,
        from?.byte_offset ?? -1,
        sessionId,
        observedAt,
        stamp.response_to_source_entry_ids,
      ) as { after_edge: number; within_window: number; before_window: number };
    return {
      session_id: sessionId,
      observed_at: observedAt,
      state: "recorded",
      basis: {
        turn_id: stamp.turn_id,
        response_entry_id: stamp.entry_id,
        response_at: stamp.timestamp,
        response_kind: stamp.kind!,
        last_answered_entry_id: last.entry_id,
        last_answered_at: last.timestamp,
        answered_entry_count: sources.size,
      },
      outside: {
        state:
          counts.after_edge > 0
            ? "arrived_after_edge"
            : counts.within_window + counts.before_window > 0
              ? "outside_answered_set"
              : "none",
        arrived_after_edge: counts.after_edge,
        unselected_within_window: counts.within_window,
        before_window: counts.before_window,
        without_edge: null,
      },
    };
  }

  lookupExactStreamBacklogResponseStamp(
    input: LookupExactStreamBacklogResponseStampInput,
  ): StreamEntryIndexRecord | null {
    const terminalKinds = [...new Set(input.terminalKinds)];

    if (terminalKinds.length === 0) {
      return null;
    }

    const serializedSourceEntryIds = serializeJsonValue(input.sourceEntryIds);
    const terminalKindPlaceholders = terminalKinds.map(() => "?").join(", ");
    const baseSql = `SELECT entry_id, session_id, byte_offset, timestamp
              , entry_index, kind, sender_entity_id, turn_id, turn_status, active, receipt_pending
              , source_message_key_source_type, source_message_key_source_external_id
              , source_message_key_external_message_id, response_to_kind
              , response_to_from_cursor_ts, response_to_from_cursor_entry_id
              , response_to_through_cursor_ts, response_to_through_cursor_entry_id
              , response_to_source_entry_ids, response_to_count
         FROM stream_entry_index
         WHERE response_to_kind = 'stream_backlog'
           AND response_to_through_cursor_ts = ?
           AND response_to_through_cursor_entry_id = ?
           AND session_id = ?
           AND kind IN (${terminalKindPlaceholders})`;
    const tailSql = `AND response_to_source_entry_ids = ?
           AND response_to_count = ?
         ORDER BY byte_offset ASC
         LIMIT 1`;
    const row =
      input.fromCursorExclusive === null
        ? (this.db
            .prepare(
              `${baseSql}
           AND response_to_from_cursor_ts IS NULL
           AND response_to_from_cursor_entry_id IS NULL
           ${tailSql}`,
            )
            .get(
              input.throughCursorInclusive.ts,
              input.throughCursorInclusive.entryId,
              input.sessionId,
              ...terminalKinds,
              serializedSourceEntryIds,
              input.count,
            ) as StreamEntryIndexRow | undefined)
        : (this.db
            .prepare(
              `${baseSql}
           AND response_to_from_cursor_ts = ?
           AND response_to_from_cursor_entry_id = ?
           ${tailSql}`,
            )
            .get(
              input.throughCursorInclusive.ts,
              input.throughCursorInclusive.entryId,
              input.sessionId,
              ...terminalKinds,
              input.fromCursorExclusive.ts,
              input.fromCursorExclusive.entryId,
              serializedSourceEntryIds,
              input.count,
            ) as StreamEntryIndexRow | undefined);

    return row === undefined ? null : this.recordFromRow(row);
  }

  quarantinedSharedStateArtifactRefs(): ReadonlySet<StreamEntryId> {
    const rows = this.db
      .prepare(
        `SELECT DISTINCT referenced_entry_id
         FROM stream_quarantine_refs
         ORDER BY timestamp ASC, marker_entry_id ASC, referenced_entry_id ASC`,
      )
      .all() as QuarantineRefRow[];

    return new Set(rows.map((row) => row.referenced_entry_id as StreamEntryId));
  }

  async backfillSession(
    sessionId: SessionId,
    reactivateOnlyEntryIds?: readonly string[],
  ): Promise<{ inserted: number }> {
    return this.rebuildSessionProjection(sessionId, reactivateOnlyEntryIds);
  }

  private readForeignLifecycleMarkers(sessionId: SessionId): StreamEntry[] {
    const markers: StreamEntry[] = [];
    // Reuse the replay scanner, including its legacy schema/corrupt-line handling.
    // Read JSONL rather than indexed offsets: a full rebuild may not have indexed
    // the session containing a foreign strike yet. Only lifecycle records are retained.
    for (const filename of readdirSync(getStreamDirectory(this.dataDir))) {
      if (!filename.endsWith(".jsonl")) continue;
      let foreignSessionId: SessionId;
      try {
        foreignSessionId = parseSessionId(filename.slice(0, -".jsonl".length));
      } catch {
        continue;
      }
      if (foreignSessionId === sessionId) continue;
      const path = getSessionStreamPath(this.dataDir, foreignSessionId);
      const fd = openSync(path, "r");
      try {
        scanForwardStreamEntries(fd, fstatSync(fd).size, path, this.logger, (entry) => {
          if (
            isAbortedTurnMarker(entry) ||
            isQuarantinedUserEntryMarker(entry) ||
            frameAnomalyAnnotationFromEntry(entry) !== null
          )
            markers.push(entry);
        });
      } finally {
        closeSync(fd);
      }
    }
    return markers;
  }

  private rebuildSessionProjection(
    sessionId: SessionId,
    reactivateOnlyEntryIds?: readonly string[],
  ): { inserted: number } {
    const streamPath = getSessionStreamPath(this.dataDir, sessionId);

    if (!existsSync(streamPath)) {
      this.clearPoisoned(sessionId);
      return { inserted: 0 };
    }

    const fileDescriptor = openSync(streamPath, "r");

    try {
      const fileSize = fstatSync(fileDescriptor).size;

      if (fileSize === 0) {
        this.clearPoisoned(sessionId);
        return { inserted: 0 };
      }

      const scannedEntries: { entry: StreamEntry; byteOffset: number; entryIndex: number }[] = [];
      scanForwardStreamEntries(
        fileDescriptor,
        fileSize,
        streamPath,
        this.logger,
        (entry, byteOffset) => {
          scannedEntries.push({
            entry,
            byteOffset,
            entryIndex: scannedEntries.length,
          });
        },
      );

      const localEntries = scannedEntries.map(({ entry }) => entry);
      const lifecycleEntries = [...localEntries, ...this.readForeignLifecycleMarkers(sessionId)];
      const restorations = collectQuarantineRestorations(lifecycleEntries);
      const markerSources = new Map(
        lifecycleEntries
          .filter(isQuarantinedUserEntryMarker)
          .map((entry) => [entry.id as string, new Set(quarantinedUserEntrySourceIds(entry))]),
      );
      const localEntryIds = new Set(localEntries.map((entry) => entry.id as string));
      const globalInactiveRefs = collectInactiveStreamEntryRefs(lifecycleEntries);
      const inactiveRefs = {
        // Turn membership is session-scoped; explicit source handles are global.
        turnIds: collectInactiveStreamEntryRefs(localEntries).turnIds,
        streamEntryIds: globalInactiveRefs.streamEntryIds,
      };

      const insertMissing = this.db.transaction((): number => {
        this.refreshQuarantineRefsForSession(localEntries, sessionId, restorations);
        this.db
          .prepare("DELETE FROM stream_frame_anomaly_annotations WHERE session_id = ?")
          .run(sessionId);
        for (const { entry } of scannedEntries) this.recordFrameAnomalyAnnotation(entry);
        const insert = this.db.prepare(
          `INSERT INTO stream_entry_index (
             entry_id, session_id, byte_offset, entry_index, timestamp, kind, sender_entity_id,
             turn_id, turn_status, active, receipt_pending,
             source_message_key_source_type, source_message_key_source_external_id,
             source_message_key_external_message_id, response_to_kind, response_to_from_cursor_ts,
             response_to_from_cursor_entry_id, response_to_through_cursor_ts,
             response_to_through_cursor_entry_id, response_to_source_entry_ids, response_to_count
           )
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (entry_id) DO UPDATE SET
             session_id = excluded.session_id,
             byte_offset = excluded.byte_offset,
             entry_index = excluded.entry_index,
             timestamp = excluded.timestamp,
             kind = excluded.kind,
             sender_entity_id = excluded.sender_entity_id,
             turn_id = excluded.turn_id,
             turn_status = excluded.turn_status,
             active = excluded.active,
             receipt_pending = CASE
               WHEN stream_entry_index.receipt_pending = 0 THEN 0
               ELSE excluded.receipt_pending
             END,
             source_message_key_source_type = excluded.source_message_key_source_type,
             source_message_key_source_external_id = excluded.source_message_key_source_external_id,
             source_message_key_external_message_id = excluded.source_message_key_external_message_id,
             response_to_kind = excluded.response_to_kind,
             response_to_from_cursor_ts = excluded.response_to_from_cursor_ts,
             response_to_from_cursor_entry_id = excluded.response_to_from_cursor_entry_id,
             response_to_through_cursor_ts = excluded.response_to_through_cursor_ts,
             response_to_through_cursor_entry_id = excluded.response_to_through_cursor_entry_id,
             response_to_source_entry_ids = excluded.response_to_source_entry_ids,
             response_to_count = excluded.response_to_count
           WHERE stream_entry_index.session_id != excluded.session_id
              OR stream_entry_index.byte_offset != excluded.byte_offset
              OR stream_entry_index.entry_index IS NOT excluded.entry_index
              OR stream_entry_index.timestamp != excluded.timestamp
              OR stream_entry_index.kind IS NOT excluded.kind
              OR stream_entry_index.sender_entity_id IS NOT excluded.sender_entity_id
              OR stream_entry_index.turn_id IS NOT excluded.turn_id
              OR stream_entry_index.turn_status IS NOT excluded.turn_status
              OR stream_entry_index.active IS NOT excluded.active
              OR stream_entry_index.receipt_pending IS NOT excluded.receipt_pending
              OR stream_entry_index.source_message_key_source_type IS NOT excluded.source_message_key_source_type
              OR stream_entry_index.source_message_key_source_external_id IS NOT excluded.source_message_key_source_external_id
              OR stream_entry_index.source_message_key_external_message_id IS NOT excluded.source_message_key_external_message_id
              OR stream_entry_index.response_to_kind IS NOT excluded.response_to_kind
              OR stream_entry_index.response_to_from_cursor_ts IS NOT excluded.response_to_from_cursor_ts
              OR stream_entry_index.response_to_from_cursor_entry_id IS NOT excluded.response_to_from_cursor_entry_id
              OR stream_entry_index.response_to_through_cursor_ts IS NOT excluded.response_to_through_cursor_ts
              OR stream_entry_index.response_to_through_cursor_entry_id IS NOT excluded.response_to_through_cursor_entry_id
              OR stream_entry_index.response_to_source_entry_ids IS NOT excluded.response_to_source_entry_ids
              OR stream_entry_index.response_to_count IS NOT excluded.response_to_count`,
        );
        let inserted = 0;

        // An exact marker/source reversal is applied once, in the same transaction
        // as activity. Historical annotations are not perpetual permission to
        // reactivate a later index-only deactivation. Direct SQL active=0 has no
        // JSONL cause, so it survives backfill but cannot survive index deletion.
        const appliedRestoration = this.db.prepare(
          `SELECT 1 FROM stream_quarantine_restoration_applications
           WHERE source_stream_entry_id = ? AND marker_entry_id = ?`,
        );
        const pendingRestorations: { sourceId: string; markerId: string }[] = [];
        for (const [sourceId, markerIds] of restorations) {
          if (
            !localEntryIds.has(sourceId) ||
            (reactivateOnlyEntryIds !== undefined && !reactivateOnlyEntryIds.includes(sourceId))
          )
            continue;
          for (const markerId of markerIds) {
            if (
              markerSources.get(markerId)?.has(sourceId) &&
              appliedRestoration.get(sourceId, markerId) === undefined
            )
              pendingRestorations.push({ sourceId, markerId });
          }
        }
        const restorableIds = new Set(pendingRestorations.map(({ sourceId }) => sourceId));
        const previouslyInactive = new Set(
          (
            this.db
              .prepare(
                "SELECT entry_id FROM stream_entry_index WHERE session_id = ? AND active = 0",
              )
              .all(sessionId) as { entry_id: string }[]
          )
            .map((row) => row.entry_id)
            .filter((id) => !restorableIds.has(id)),
        );

        for (const { entry, byteOffset, entryIndex } of scannedEntries) {
          const stampColumns = stampColumnsFromEntry(entry);

          inserted += Number(
            insert.run(
              entry.id,
              sessionId,
              byteOffset,
              entryIndex,
              entry.timestamp,
              entry.kind,
              entry.sender_entity_id,
              entry.turn_id ?? null,
              entry.turn_status ?? "active",
              streamEntryIsActive(entry, inactiveRefs) && !previouslyInactive.has(entry.id) ? 1 : 0,
              entry.receipt_pending === true ? 1 : 0,
              stampColumns.source_message_key_source_type,
              stampColumns.source_message_key_source_external_id,
              stampColumns.source_message_key_external_message_id,
              stampColumns.response_to_kind,
              stampColumns.response_to_from_cursor_ts,
              stampColumns.response_to_from_cursor_entry_id,
              stampColumns.response_to_through_cursor_ts,
              stampColumns.response_to_through_cursor_entry_id,
              stampColumns.response_to_source_entry_ids,
              stampColumns.response_to_count,
            ).changes,
          );
        }

        // Replaying a foreign marker session must also invalidate already-indexed
        // sources outside this session (e.g. JSONL append committed before index failure).
        const deactivateSource = this.db.prepare(
          "UPDATE stream_entry_index SET active = 0 WHERE entry_id = ? AND active != 0",
        );
        for (const sourceId of globalInactiveRefs.streamEntryIds) deactivateSource.run(sourceId);
        const deactivateTurn = this.db.prepare(
          "UPDATE stream_entry_index SET active = 0 WHERE session_id = ? AND turn_id = ? AND active != 0",
        );
        for (const marker of lifecycleEntries) {
          if (!isAbortedTurnMarker(marker)) continue;
          for (const turnId of collectInactiveStreamEntryRefs([marker]).turnIds)
            deactivateTurn.run(marker.session_id, turnId);
        }
        const recordApplication = this.db.prepare(
          `INSERT OR IGNORE INTO stream_quarantine_restoration_applications
           (source_stream_entry_id, marker_entry_id) VALUES (?, ?)`,
        );
        for (const { sourceId, markerId } of pendingRestorations)
          recordApplication.run(sourceId, markerId);
        return inserted;
      });

      const inserted = insertMissing();

      this.clearPoisoned(sessionId);

      return {
        inserted,
      };
    } finally {
      closeSync(fileDescriptor);
    }
  }

  legacyRowsMissingKindReport(sampleLimit = 5): LegacyMissingKindRowsReport {
    const countRow = this.db
      .prepare(
        `SELECT COUNT(*) AS missing_kind_count
         FROM stream_entry_index
         WHERE kind IS NULL`,
      )
      .get() as MissingKindCountRow;
    const sampleRows = this.db
      .prepare(
        `SELECT entry_id
         FROM stream_entry_index
         WHERE kind IS NULL
         ORDER BY session_id ASC, byte_offset ASC, entry_id ASC
         LIMIT ?`,
      )
      .all(sampleLimit) as MissingKindSampleRow[];

    return {
      count: countRow.missing_kind_count,
      sampleEntryIds: sampleRows.map((row) => row.entry_id),
    };
  }

  warnLegacyRowsMissingKind(sampleLimit = 5): LegacyMissingKindRowsReport {
    const report = this.legacyRowsMissingKindReport(sampleLimit);

    if (report.count > 0) {
      this.logger.warn(
        `Stream entry index has ${report.count} legacy rows with kind IS NULL after startup backfill; sample_entry_ids=${report.sampleEntryIds.join(",")}`,
      );
    }

    return report;
  }

  countSessionEntriesByKind(input: {
    sessionId: SessionId;
    kind: StreamEntryKind;
    excludeEntryId?: string;
  }): number {
    const row =
      input.excludeEntryId === undefined
        ? (this.db
            .prepare(
              `SELECT COUNT(*) AS entry_count
               FROM stream_entry_index
               WHERE session_id = ? AND kind = ?`,
            )
            .get(input.sessionId, input.kind) as SessionEntryCountRow)
        : (this.db
            .prepare(
              `SELECT COUNT(*) AS entry_count
               FROM stream_entry_index
               WHERE session_id = ? AND kind = ? AND entry_id != ?`,
            )
            .get(input.sessionId, input.kind, input.excludeEntryId) as SessionEntryCountRow);

    return row.entry_count;
  }
}
