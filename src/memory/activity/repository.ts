import type { EntityRepository } from "../commitments/repository.js";
import { parseJsonArray, type JsonArrayCodecOptions } from "../../storage/codecs.js";
import type { SqliteDatabase } from "../../storage/sqlite/index.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { dedupePreservingOrder } from "../../util/collections.js";
import { StorageError } from "../../util/errors.js";
import { serializeJsonValue } from "../../util/json-value.js";
import {
  createActivityEventId,
  parseActivityEventId,
  type ActivityEventId,
  type EntityId,
  type SessionId,
  type StreamEntryId,
} from "../../util/ids.js";
import { timestampFromUtcDayKey } from "../../util/utc-day.js";
import {
  activityEventSchema,
  type ActivityEvent,
  type ActivityEventRecordInput,
  type ActivityEventKind,
  type ActivityProjectionSourceEvent,
} from "./types.js";

export type { ActivityProjectionSourceEvent } from "./types.js";

const ACTIVITY_JSON_ARRAY_CODEC = {
  errorCode: "ACTIVITY_EVENT_ROW_INVALID",
  errorMessage: (label: string) => `Failed to parse activity event ${label}`,
} satisfies JsonArrayCodecOptions;

export type ActivityAutobiographicalSourceEvent = {
  id: ActivityEventId;
  kind: ActivityEventKind;
  occurredAt: number;
  sessionId: SessionId;
  sessionSourceType: string;
  sessionAudienceRole: string;
  sessionLabel: string;
  participantLabel: string;
  audienceEntityId: EntityId | null;
  participantEntityIds: readonly EntityId[];
  sourceStreamEntryIds: readonly StreamEntryId[];
};

export type ActivityEventKindCounts = {
  userContact: number;
  borgReplied: number;
  turnCompleted: number;
};

export type ActivityDailyDensityRow = {
  dayKey: string;
  dayStartMs: number;
  sessionId: SessionId;
  sessionLabel: string;
  audienceLabel: string;
  audienceEntityId: EntityId | null;
  eventCount: number;
  conversationTurnCount: number;
  kindCounts: ActivityEventKindCounts;
  firstOccurredAt: number;
  lastOccurredAt: number;
};

export type ActivityGlobalDailyDensityRow = {
  dayKey: string;
  dayStartMs: number;
  eventCount: number;
  conversationTurnCount: number;
  distinctSessionCount: number;
  kindCounts: ActivityEventKindCounts;
  firstOccurredAt: number;
  lastOccurredAt: number;
};

export type ActivityContactMark = {
  occurredAt: number;
  sessionId: SessionId;
  audienceEntityId: EntityId | null;
  sourceStreamEntryIds: readonly StreamEntryId[];
};

export type ActivityCounterpartContactMarks = {
  entityId: EntityId;
  displayName: string | null;
  // The entity's own latest user_contact: the last message it sent.
  lastInbound: ActivityContactMark | null;
  // The latest borg_replied whose participants name the entity.
  lastReply: ActivityContactMark | null;
  // The latest turn_completed whose participants name the entity, replied or not.
  lastTurn: ActivityContactMark | null;
};

export type ActivityRepositoryOptions = {
  entityRepository?: Pick<EntityRepository, "get" | "resolveReferences">;
  db: SqliteDatabase;
  clock?: Clock;
};

function parseEntityIds(value: string, label: string): EntityId[] {
  return parseJsonArray<EntityId>(value, label, ACTIVITY_JSON_ARRAY_CODEC);
}

function parseStreamEntryIds(value: string, label: string): StreamEntryId[] {
  return parseJsonArray<StreamEntryId>(value, label, ACTIVITY_JSON_ARRAY_CODEC);
}

function uniqueEntityIds(values: readonly (EntityId | null | undefined)[]): EntityId[] {
  return dedupePreservingOrder(
    values.filter((value): value is EntityId => value !== null && value !== undefined),
  );
}

function uniqueStreamEntryIds(values: readonly StreamEntryId[]): StreamEntryId[] {
  return dedupePreservingOrder(values);
}

export function mapActivityRow(row: Record<string, unknown>): ActivityEvent {
  const parsed = activityEventSchema.safeParse({
    id: row.id,
    kind: row.kind,
    occurred_at: Number(row.occurred_at),
    session_id: row.session_id,
    turn_id: row.turn_id === null || row.turn_id === undefined ? null : row.turn_id,
    speaker_entity_id:
      row.speaker_entity_id === null || row.speaker_entity_id === undefined
        ? null
        : row.speaker_entity_id,
    actor_entity_id:
      row.actor_entity_id === null || row.actor_entity_id === undefined
        ? null
        : row.actor_entity_id,
    audience_entity_id:
      row.audience_entity_id === null || row.audience_entity_id === undefined
        ? null
        : row.audience_entity_id,
    participant_entity_ids: parseEntityIds(
      String(row.participant_entity_ids ?? "[]"),
      "participant_entity_ids",
    ),
    source_stream_entry_ids: parseStreamEntryIds(
      String(row.source_stream_entry_ids ?? "[]"),
      "source_stream_entry_ids",
    ),
    status: row.status,
    created_at: Number(row.created_at),
    updated_at: Number(row.updated_at),
  });

  if (!parsed.success) {
    throw new StorageError("Activity event row failed validation", {
      cause: parsed.error,
      code: "ACTIVITY_EVENT_ROW_INVALID",
    });
  }

  return parsed.data;
}

function mapProjectionRow(row: Record<string, unknown>): ActivityProjectionSourceEvent {
  return {
    kind: row.kind as ActivityEventKind,
    occurredAt: Number(row.occurred_at),
    sessionId: row.session_id as SessionId,
    conversationKind: row.conversation_kind as ActivityProjectionSourceEvent["conversationKind"],
    conversationName: String(row.conversation_name ?? ""),
    participantLabel: String(row.participant_label ?? "A participant"),
    audienceEntityId:
      row.audience_entity_id === null || row.audience_entity_id === undefined
        ? null
        : (row.audience_entity_id as EntityId),
    sourceStreamEntryIds: parseStreamEntryIds(
      String(row.source_stream_entry_ids ?? "[]"),
      "source_stream_entry_ids",
    ),
  };
}

function mapAutobiographicalRow(row: Record<string, unknown>): ActivityAutobiographicalSourceEvent {
  return {
    id: row.id as ActivityEventId,
    kind: row.kind as ActivityEventKind,
    occurredAt: Number(row.occurred_at),
    sessionId: row.session_id as SessionId,
    sessionSourceType: String(row.session_source_type ?? "unknown"),
    sessionAudienceRole: String(row.session_audience_role ?? "participant"),
    sessionLabel: String(row.session_label ?? "session"),
    participantLabel: String(row.participant_label ?? "A participant"),
    audienceEntityId:
      row.audience_entity_id === null || row.audience_entity_id === undefined
        ? null
        : (row.audience_entity_id as EntityId),
    participantEntityIds: parseEntityIds(
      String(row.participant_entity_ids ?? "[]"),
      "participant_entity_ids",
    ),
    sourceStreamEntryIds: parseStreamEntryIds(
      String(row.source_stream_entry_ids ?? "[]"),
      "source_stream_entry_ids",
    ),
  };
}

function mapDailyDensityRow(row: Record<string, unknown>): ActivityDailyDensityRow {
  const dayKey = String(row.day_key);

  return {
    dayKey,
    dayStartMs: timestampFromUtcDayKey(dayKey),
    sessionId: row.session_id as SessionId,
    sessionLabel: String(row.session_label ?? "session"),
    audienceLabel: String(row.audience_label ?? "A participant"),
    audienceEntityId:
      row.audience_entity_id === null || row.audience_entity_id === undefined
        ? null
        : (row.audience_entity_id as EntityId),
    eventCount: Number(row.event_count),
    conversationTurnCount: Number(row.conversation_turn_count ?? 0),
    kindCounts: {
      userContact: Number(row.user_contact_count ?? 0),
      borgReplied: Number(row.borg_replied_count ?? 0),
      turnCompleted: Number(row.turn_completed_count ?? 0),
    },
    firstOccurredAt: Number(row.first_occurred_at),
    lastOccurredAt: Number(row.last_occurred_at),
  };
}

function mapGlobalDailyDensityRow(row: Record<string, unknown>): ActivityGlobalDailyDensityRow {
  const dayKey = String(row.day_key);

  return {
    dayKey,
    dayStartMs: timestampFromUtcDayKey(dayKey),
    eventCount: Number(row.event_count),
    conversationTurnCount: Number(row.conversation_turn_count ?? 0),
    distinctSessionCount: Number(row.distinct_session_count ?? 0),
    kindCounts: {
      userContact: Number(row.user_contact_count ?? 0),
      borgReplied: Number(row.borg_replied_count ?? 0),
      turnCompleted: Number(row.turn_completed_count ?? 0),
    },
    firstOccurredAt: Number(row.first_occurred_at),
    lastOccurredAt: Number(row.last_occurred_at),
  };
}

export class ActivityRepository {
  private readonly clock: Clock;
  private readonly entities: ActivityRepositoryOptions["entityRepository"];

  constructor(private readonly options: ActivityRepositoryOptions) {
    this.clock = options.clock ?? new SystemClock();
    this.entities = options.entityRepository;
  }

  private project<T>(value: T): T {
    return this.entities?.resolveReferences(value) ?? value;
  }

  private get db(): SqliteDatabase {
    return this.options.db;
  }

  record(input: ActivityEventRecordInput): ActivityEvent {
    input = this.project(input);
    const sourceStreamEntryIds = uniqueStreamEntryIds(input.sourceStreamEntryIds);

    if (sourceStreamEntryIds.length === 0) {
      throw new StorageError("Activity event requires at least one source stream entry id", {
        code: "ACTIVITY_EVENT_SOURCE_REQUIRED",
      });
    }

    const now = input.now ?? this.clock.now();
    const id = input.id ?? createActivityEventId();
    const participantEntityIds = uniqueEntityIds([
      ...(input.participantEntityIds ?? []),
      input.speakerEntityId ?? null,
      input.actorEntityId ?? null,
      input.audienceEntityId ?? null,
    ]);
    const participantEntityIdsJson = serializeJsonValue(participantEntityIds);
    const sourceStreamEntryIdsJson = serializeJsonValue(sourceStreamEntryIds);

    this.db
      .prepare(
        `
          INSERT INTO activity_events (
            id, kind, occurred_at, session_id, turn_id, speaker_entity_id, actor_entity_id,
            audience_entity_id, participant_entity_ids, source_stream_entry_ids, status,
            created_at, updated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(kind, source_stream_entry_ids) DO UPDATE SET
            occurred_at = excluded.occurred_at,
            session_id = excluded.session_id,
            turn_id = excluded.turn_id,
            speaker_entity_id = excluded.speaker_entity_id,
            actor_entity_id = excluded.actor_entity_id,
            audience_entity_id = excluded.audience_entity_id,
            participant_entity_ids = excluded.participant_entity_ids,
            status = excluded.status,
            updated_at = excluded.updated_at
        `,
      )
      .run(
        id,
        input.kind,
        input.occurredAt,
        input.sessionId,
        input.turnId ?? null,
        input.speakerEntityId ?? null,
        input.actorEntityId ?? null,
        input.audienceEntityId ?? null,
        participantEntityIdsJson,
        sourceStreamEntryIdsJson,
        input.status ?? "active",
        now,
        now,
      );

    const stored = this.getByKindAndSource(input.kind, sourceStreamEntryIds);

    if (stored === null) {
      throw new StorageError(`Activity event ${id} was not stored`, {
        code: "ACTIVITY_EVENT_STORE_FAILED",
      });
    }

    return stored;
  }

  get(id: ActivityEventId): ActivityEvent | null {
    const row = this.db
      .prepare(
        `
          SELECT
            id, kind, occurred_at, session_id, turn_id, speaker_entity_id, actor_entity_id,
            audience_entity_id, participant_entity_ids, source_stream_entry_ids, status,
            created_at, updated_at
          FROM activity_events
          WHERE id = ?
        `,
      )
      .get(parseActivityEventId(id)) as Record<string, unknown> | undefined;

    return row === undefined ? null : this.project(mapActivityRow(row));
  }

  getByKindAndSource(
    kind: ActivityEventKind,
    sourceStreamEntryIds: readonly StreamEntryId[],
  ): ActivityEvent | null {
    const row = this.db
      .prepare(
        `
          SELECT
            id, kind, occurred_at, session_id, turn_id, speaker_entity_id, actor_entity_id,
            audience_entity_id, participant_entity_ids, source_stream_entry_ids, status,
            created_at, updated_at
          FROM activity_events
          WHERE kind = ? AND source_stream_entry_ids = ?
        `,
      )
      .get(kind, serializeJsonValue(uniqueStreamEntryIds(sourceStreamEntryIds))) as
      | Record<string, unknown>
      | undefined;

    return row === undefined ? null : this.project(mapActivityRow(row));
  }

  listRecentOtherActiveSessionEvents(input: {
    currentSessionId: SessionId;
    sinceMs: number;
    limit: number;
    kinds?: readonly ActivityEventKind[];
  }): ActivityProjectionSourceEvent[] {
    const kinds = input.kinds === undefined ? undefined : dedupePreservingOrder(input.kinds);
    if (kinds?.length === 0) {
      return [];
    }
    const rows = this.db
      .prepare(
        `
          SELECT
            e.kind,
            e.occurred_at,
            e.session_id,
            e.audience_entity_id,
            e.source_stream_entry_ids,
            s.conversation_kind,
            s.audience_label AS conversation_name,
            COALESCE(speaker.canonical_name, audience.canonical_name, s.audience_label)
              AS participant_label
          FROM activity_events e
          INNER JOIN sessions s ON s.session_id = e.session_id
          LEFT JOIN resolved_entities speaker ON speaker.lookup_id = e.speaker_entity_id
          LEFT JOIN resolved_entities audience ON audience.lookup_id = e.audience_entity_id
          WHERE
            e.status = 'active'
            AND s.status = 'active'
            AND e.session_id <> ?
            AND e.occurred_at >= ?
            ${kinds === undefined ? "" : `AND e.kind IN (${kinds.map(() => "?").join(", ")})`}
            AND (
              e.kind IN ('user_contact', 'borg_replied')
              OR EXISTS (
                SELECT 1
                FROM activity_events engaged
                WHERE
                  engaged.status = 'active'
                  AND engaged.session_id = e.session_id
                  AND engaged.kind IN ('user_contact', 'borg_replied')
                  AND strftime('%Y-%m-%d', engaged.occurred_at / 1000, 'unixepoch') =
                    strftime('%Y-%m-%d', e.occurred_at / 1000, 'unixepoch')
              )
            )
          ORDER BY
            CASE e.kind
              WHEN 'user_contact' THEN 0
              WHEN 'borg_replied' THEN 1
              ELSE 2
            END ASC,
            e.occurred_at DESC,
            e.id ASC
          LIMIT ?
        `,
      )
      .all(input.currentSessionId, input.sinceMs, ...(kinds ?? []), input.limit) as Record<
      string,
      unknown
    >[];

    return rows.map((row) => this.project(mapProjectionRow(row)));
  }

  listObservedGroupAudienceEntityIdsForSpeaker(speakerEntityId: EntityId): EntityId[] {
    const rows = this.db
      .prepare(
        `
          SELECT DISTINCT audience.id AS audience_entity_id
          FROM activity_events e
          INNER JOIN resolved_entities audience ON audience.lookup_id = e.audience_entity_id
          WHERE
            e.status = 'active'
            AND e.kind = 'user_contact'
            AND COALESCE((SELECT id FROM resolved_entities WHERE lookup_id = e.speaker_entity_id), e.speaker_entity_id) = ?
            AND audience.kind = 'group'
          ORDER BY e.audience_entity_id ASC
        `,
      )
      .all(this.entities?.get(speakerEntityId)?.id ?? speakerEntityId) as Array<{
      audience_entity_id: EntityId;
    }>;

    return rows.map((row) => row.audience_entity_id);
  }

  getMostRecentOtherActiveSessionEventOccurredAt(input: {
    currentSessionId: SessionId;
    sinceMs: number;
  }): number | null {
    const row = this.db
      .prepare(
        `
          SELECT MAX(e.occurred_at) AS occurred_at
          FROM activity_events e
          INNER JOIN sessions s ON s.session_id = e.session_id
          WHERE
            e.status = 'active'
            AND s.status = 'active'
            AND e.session_id <> ?
            AND e.occurred_at >= ?
        `,
      )
      .get(input.currentSessionId, input.sinceMs) as { occurred_at: number | null } | undefined;

    return row === undefined || row.occurred_at === null ? null : Number(row.occurred_at);
  }

  listDailyOtherActiveSessionDensity(input: {
    currentSessionId: SessionId;
    sinceMs: number;
    untilMs?: number;
    limit: number;
  }): ActivityDailyDensityRow[] {
    const filters = [
      "e.status = 'active'",
      "s.status = 'active'",
      "e.session_id <> ?",
      "e.occurred_at >= ?",
    ];
    const values: unknown[] = [input.currentSessionId, input.sinceMs];

    if (input.untilMs !== undefined) {
      filters.push("e.occurred_at <= ?");
      values.push(input.untilMs);
    }

    values.push(Math.max(1, Math.floor(input.limit)));

    const rows = this.db
      .prepare(
        `
          SELECT
            strftime('%Y-%m-%d', e.occurred_at / 1000, 'unixepoch') AS day_key,
            e.session_id,
            s.label AS session_label,
            s.audience_label,
            s.audience_entity_id,
            COUNT(*) AS event_count,
            SUM(CASE WHEN e.kind = 'user_contact' THEN 1 ELSE 0 END) AS user_contact_count,
            SUM(CASE WHEN e.kind = 'borg_replied' THEN 1 ELSE 0 END) AS borg_replied_count,
            SUM(CASE WHEN e.kind = 'turn_completed' THEN 1 ELSE 0 END) AS turn_completed_count,
            COUNT(DISTINCT CASE
              WHEN e.kind IN ('user_contact', 'borg_replied') THEN COALESCE(e.turn_id, e.id)
              ELSE NULL
            END) AS conversation_turn_count,
            MIN(e.occurred_at) AS first_occurred_at,
            MAX(e.occurred_at) AS last_occurred_at
          FROM activity_events e
          INNER JOIN sessions s ON s.session_id = e.session_id
          WHERE ${filters.join(" AND ")}
          GROUP BY day_key, e.session_id
          HAVING user_contact_count > 0 OR borg_replied_count > 0
          ORDER BY last_occurred_at DESC, e.session_id ASC
          LIMIT ?
        `,
      )
      .all(...values) as Record<string, unknown>[];

    return rows.map((row) => this.project(mapDailyDensityRow(row)));
  }

  countOtherActiveSessionConversationTurns(input: {
    currentSessionId: SessionId;
    sinceMs: number;
    untilMs?: number;
  }): number {
    const filters = [
      "e.status = 'active'",
      "s.status = 'active'",
      "e.session_id <> ?",
      "e.occurred_at >= ?",
    ];
    const values: unknown[] = [input.currentSessionId, input.sinceMs];

    if (input.untilMs !== undefined) {
      filters.push("e.occurred_at <= ?");
      values.push(input.untilMs);
    }

    const row = this.db
      .prepare(
        `
          SELECT
            COUNT(DISTINCT CASE
              WHEN e.kind IN ('user_contact', 'borg_replied') THEN COALESCE(e.turn_id, e.id)
              ELSE NULL
            END) AS conversation_turn_count
          FROM activity_events e
          INNER JOIN sessions s ON s.session_id = e.session_id
          WHERE ${filters.join(" AND ")}
        `,
      )
      .get(...values) as { conversation_turn_count: number | null } | undefined;

    return row === undefined || row.conversation_turn_count === null
      ? 0
      : Number(row.conversation_turn_count);
  }

  listDailyGlobalActiveDensity(input: {
    sinceMs: number;
    untilMs?: number;
    limit: number;
  }): ActivityGlobalDailyDensityRow[] {
    const filters = ["e.status = 'active'", "s.status = 'active'", "e.occurred_at >= ?"];
    const values: unknown[] = [input.sinceMs];

    if (input.untilMs !== undefined) {
      filters.push("e.occurred_at <= ?");
      values.push(input.untilMs);
    }

    values.push(Math.max(1, Math.floor(input.limit)));

    const rows = this.db
      .prepare(
        `
          SELECT
            strftime('%Y-%m-%d', e.occurred_at / 1000, 'unixepoch') AS day_key,
            COUNT(*) AS event_count,
            COUNT(DISTINCT e.session_id) AS distinct_session_count,
            SUM(CASE WHEN e.kind = 'user_contact' THEN 1 ELSE 0 END) AS user_contact_count,
            SUM(CASE WHEN e.kind = 'borg_replied' THEN 1 ELSE 0 END) AS borg_replied_count,
            SUM(CASE WHEN e.kind = 'turn_completed' THEN 1 ELSE 0 END) AS turn_completed_count,
            COUNT(DISTINCT CASE
              WHEN e.kind IN ('user_contact', 'borg_replied') THEN
                e.session_id || '|' || COALESCE(e.turn_id, e.id)
              ELSE NULL
            END) AS conversation_turn_count,
            MIN(e.occurred_at) AS first_occurred_at,
            MAX(e.occurred_at) AS last_occurred_at
          FROM activity_events e
          INNER JOIN sessions s ON s.session_id = e.session_id
          WHERE ${filters.join(" AND ")}
          GROUP BY day_key
          HAVING user_contact_count > 0 OR borg_replied_count > 0
          ORDER BY last_occurred_at DESC
          LIMIT ?
        `,
      )
      .all(...values) as Record<string, unknown>[];

    return rows.map(mapGlobalDailyDensityRow);
  }

  /**
   * Latest contact marks per entity across every session, archived ones included. An inbound mark
   * is credited to its speaker. A reply or turn mark is credited to the participants it names other
   * than the session's audience (the senders it answered and its reply target); when it names no
   * one else (a message I started, or a one-to-one session whose audience is the sender), it is
   * credited to the session's audience. Rows are grouped by the stored participant array and
   * audience before the ids are split, so the scan returns one row per distinct pair rather than
   * one per event. Ids resolve through entity merges; the self entity is never credited. The
   * session and source ids are bare columns: with MAX as the only min/max aggregate in the select,
   * SQLite takes them from a row that holds the group's latest time.
   */
  listCounterpartContactMarks(input: { untilMs: number }): ActivityCounterpartContactMarks[] {
    const rows = this.db
      .prepare(
        `
          SELECT
            e.kind,
            CASE WHEN e.kind = 'user_contact' THEN json_array(e.speaker_entity_id)
              ELSE e.participant_entity_ids END AS entity_ids,
            MAX(e.occurred_at) AS occurred_at,
            e.session_id,
            e.audience_entity_id,
            e.source_stream_entry_ids
          FROM activity_events e
          WHERE
            e.status = 'active'
            AND e.occurred_at <= ?
            AND (
              (e.kind = 'user_contact' AND e.speaker_entity_id IS NOT NULL)
              OR e.kind IN ('borg_replied', 'turn_completed')
            )
          GROUP BY
            e.kind,
            CASE WHEN e.kind = 'user_contact' THEN e.speaker_entity_id
              ELSE e.participant_entity_ids END,
            e.audience_entity_id
        `,
      )
      .all(input.untilMs) as Array<{
      kind: ActivityEventKind;
      entity_ids: string;
      occurred_at: number;
      session_id: string;
      audience_entity_id: string | null;
      source_stream_entry_ids: string;
    }>;
    const markKey = {
      user_contact: "lastInbound",
      borg_replied: "lastReply",
      turn_completed: "lastTurn",
    } as const satisfies Record<ActivityEventKind, keyof ActivityCounterpartContactMarks>;
    const byEntity = new Map<EntityId, ActivityCounterpartContactMarks>();
    const entityCache = new Map<EntityId, ReturnType<NonNullable<typeof this.entities>["get"]>>();
    const resolveEntity = (entityId: EntityId) => {
      if (!entityCache.has(entityId))
        entityCache.set(entityId, this.entities?.get(entityId) ?? null);
      return entityCache.get(entityId) ?? null;
    };

    for (const row of rows) {
      const mark: ActivityContactMark = this.project({
        occurredAt: Number(row.occurred_at),
        sessionId: row.session_id as SessionId,
        audienceEntityId: row.audience_entity_id as EntityId | null,
        sourceStreamEntryIds: parseStreamEntryIds(
          row.source_stream_entry_ids,
          "source_stream_entry_ids",
        ),
      });

      const named = uniqueEntityIds(
        parseEntityIds(row.entity_ids, "entity_ids").map((entityId) => {
          const entity = resolveEntity(entityId);
          return entity?.kind === "self" ? null : (entity?.id ?? entityId);
        }),
      );
      const audience = mark.audienceEntityId;
      const others = named.filter((entityId) => entityId !== audience);
      const audienceCredit =
        audience === null || resolveEntity(audience)?.kind === "self" ? [] : [audience];
      const credited =
        row.kind === "user_contact" ? named : others.length > 0 ? others : audienceCredit;

      for (const entityId of credited) {
        const marks = byEntity.get(entityId) ?? {
          entityId,
          displayName: resolveEntity(entityId)?.canonical_name ?? null,
          lastInbound: null,
          lastReply: null,
          lastTurn: null,
        };
        const key = markKey[row.kind];
        const previous = marks[key];
        if (previous === null || mark.occurredAt > previous.occurredAt) marks[key] = mark;
        byEntity.set(entityId, marks);
      }
    }

    return [...byEntity.values()];
  }

  listRecentGlobalEvents(input: {
    sinceMs: number;
    untilMs?: number;
    limit: number;
  }): ActivityAutobiographicalSourceEvent[] {
    const filters = ["e.status = 'active'", "e.occurred_at >= ?"];
    const values: unknown[] = [input.sinceMs];

    if (input.untilMs !== undefined) {
      filters.push("e.occurred_at <= ?");
      values.push(input.untilMs);
    }

    values.push(Math.max(1, Math.floor(input.limit)));

    const rows = this.db
      .prepare(
        `
          SELECT
            e.id,
            e.kind,
            e.occurred_at,
            e.session_id,
            e.audience_entity_id,
            e.participant_entity_ids,
            e.source_stream_entry_ids,
            s.source_type AS session_source_type,
            s.audience_role AS session_audience_role,
            s.label AS session_label,
            COALESCE(speaker.canonical_name, audience.canonical_name, s.audience_label)
              AS participant_label
          FROM activity_events e
          INNER JOIN sessions s ON s.session_id = e.session_id
          LEFT JOIN resolved_entities speaker ON speaker.lookup_id = e.speaker_entity_id
          LEFT JOIN resolved_entities audience ON audience.lookup_id = e.audience_entity_id
          WHERE ${filters.join(" AND ")}
          ORDER BY e.occurred_at DESC, e.id ASC
          LIMIT ?
        `,
      )
      .all(...values) as Record<string, unknown>[];

    return rows.map((row) => this.project(mapAutobiographicalRow(row)));
  }
}
