import { z } from "zod";

import {
  resolveSpeakerDisplayName,
  type SpeakerEntityRepository,
} from "../../cognition/speaker-tags.js";
import { memoryDisclosureLabelMetadataSchema } from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import type { SourceStreamAudienceDisclosureResolver } from "../../memory/common/source-stream-audience-disclosure.js";
import type { SessionsRepository } from "../../sessions/index.js";
import {
  hydrateStreamEntriesById,
  STREAM_ENTRY_KINDS,
  streamCursorSchema,
  streamEntryEntityIdSchema,
  streamEntryKindSchema,
  type StreamEntry,
  type StreamEntryIndexRepository,
} from "../../stream/index.js";
import { ToolError } from "../../util/errors.js";
import { sessionIdSchema, streamEntryIdSchema } from "../../util/id-schemas.js";
import type { EntityId } from "../../util/ids.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import { stringifyPromptContent } from "../../util/token-estimate.js";
import { utf16SafePrefix } from "../../util/utf16-boundary.js";
import type { ToolDefinition } from "../dispatcher.js";

export const STREAM_LIST_TOOL_NAME = "tool.stream.list";
export const STREAM_LIST_TOOL_MENU_SUMMARY =
  "List raw stream records by session and time, with short previews and IDs to open with tool.stream.get.";

// Shared with tool.stream.search, which pages the same rows across sessions.
export const MAX_STREAM_PAGE_ROWS = 20;
export const MAX_STREAM_ROW_CONTENT_CHARS = 160;
export const STREAM_TIME_BOUND_FORMAT =
  "Use an ISO 8601 date-time with a UTC offset, such as 2026-01-31T09:30:00+02:00 or 2026-01-31T07:30:00Z.";
const isoDateTimeSchema = z.iso.datetime({ offset: true });
export const streamTimeBoundSchema = z
  .string()
  .refine((value) => isoDateTimeSchema.safeParse(value).success, STREAM_TIME_BOUND_FORMAT)
  .meta({ format: "date-time" });
export const streamKindsFilterSchema = z
  .array(streamEntryKindSchema)
  .min(1)
  .max(STREAM_ENTRY_KINDS.length);
export const streamPageLimitSchema = z.number().int().positive().max(MAX_STREAM_PAGE_ROWS);

export function refineStreamTimeBounds(
  { since, until }: { since?: string; until?: string },
  context: z.RefinementCtx,
): void {
  if (since !== undefined && until !== undefined && Date.parse(since) > Date.parse(until)) {
    context.addIssue({
      code: "custom",
      message: "since must be earlier than or equal to until",
      path: ["since"],
    });
  }
}

const inputSchema = z
  .object({
    session_id: sessionIdSchema,
    since: streamTimeBoundSchema.optional(),
    until: streamTimeBoundSchema.optional(),
    sender_entity_id: streamEntryEntityIdSchema.optional(),
    turn_id: z.string().min(1).optional(),
    kinds: streamKindsFilterSchema.optional(),
    limit: streamPageLimitSchema.optional(),
    cursor: streamCursorSchema.strict().optional(),
  })
  .strict()
  .superRefine(refineStreamTimeBounds);

export const streamRecordRowSchema = z.object({
  id: streamEntryIdSchema,
  kind: streamEntryKindSchema,
  timestamp: z.number(),
  timestamp_iso: z.string().nullable(),
  sender_entity_id: streamEntryEntityIdSchema.nullable(),
  sender_display_name: z.string().nullable(),
  active: z.boolean(),
  content: z.string().max(MAX_STREAM_ROW_CONTENT_CHARS),
  content_total_chars: z.number().int().nonnegative(),
  frame_anomaly_labels: z.array(z.string()),
  audience: z.string().nullable(),
  disclosure: z.string(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
});

const outputSchema = z.object({
  records: z.array(streamRecordRowSchema).max(MAX_STREAM_PAGE_ROWS),
  remaining_count: z.number().int().nonnegative(),
  next_cursor: streamCursorSchema.nullable(),
});

export type StreamRecordRowOptions = {
  entityRepository: SpeakerEntityRepository;
  sourceStreamAudienceDisclosureResolver: Pick<
    SourceStreamAudienceDisclosureResolver,
    "resolveStreamEntryLabel"
  >;
};

/**
 * One stream record as the stream readers page it. `content` is the part of the record's text the
 * row shows; content_total_chars is the length of the whole text. Sender and active state are the
 * index's facts for the record.
 */
export function streamRecordRow(
  options: StreamRecordRowOptions,
  entry: StreamEntry,
  indexed: { sender_entity_id: EntityId | null; active: boolean },
  content: string,
  totalChars: number,
): z.infer<typeof streamRecordRowSchema> {
  return {
    id: entry.id,
    kind: entry.kind,
    timestamp: entry.timestamp,
    timestamp_iso: epochMsToIso(entry.timestamp),
    sender_entity_id: indexed.sender_entity_id,
    sender_display_name: resolveSpeakerDisplayName(
      options.entityRepository,
      indexed.sender_entity_id,
    ),
    active: indexed.active,
    content,
    content_total_chars: totalChars,
    frame_anomaly_labels: entry.frame_anomalies?.map((annotation) => annotation.label) ?? [],
    audience: entry.audience ?? null,
    ...memoryDisclosurePayloadFields(
      options.sourceStreamAudienceDisclosureResolver.resolveStreamEntryLabel(entry),
    ),
  };
}

export function createStreamListTool(
  options: StreamRecordRowOptions & {
    dataDir: string;
    entryIndex: Pick<
      StreamEntryIndexRepository,
      | "listSessionEntriesInRange"
      | "hasEntriesForSession"
      | "lookupMany"
      | "resolveEntityReferences"
      | "annotateFrameAnomalies"
    >;
    sessionsRepository: Pick<SessionsRepository, "get">;
  },
): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: STREAM_LIST_TOOL_NAME,
    description:
      STREAM_LIST_TOOL_MENU_SUMMARY +
      " Pages are newest first, with optional inclusive since and until bounds, recorded sender ID, and kinds. " +
      `${STREAM_TIME_BOUND_FORMAT} ` +
      "turn_id lists the records written with that turn's id, such as a closing-step writing that was not sent; a message that arrived before the turn began carries no turn id. " +
      `Each page holds up to ${MAX_STREAM_PAGE_ROWS} records, including inactive records. ` +
      `Each content preview has up to ${MAX_STREAM_ROW_CONTENT_CHARS} characters. content_total_chars gives the full length.` +
      " remaining_count counts matches after this page. Pass next_cursor as cursor with the same filters to continue.",
    menuSummary: STREAM_LIST_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [
      { path: "session_id", kinds: ["session"] },
      { path: "sender_entity_id", kinds: ["entity"] },
      { path: "cursor.entryId", kinds: ["stream_entry"] },
    ],
    outputSchema,
    async invoke(input) {
      const { records, remainingCount } = options.entryIndex.listSessionEntriesInRange({
        sessionId: input.session_id,
        sinceTs: input.since === undefined ? undefined : Date.parse(input.since),
        untilTs: input.until === undefined ? undefined : Date.parse(input.until),
        senderEntityId: input.sender_entity_id,
        turnId: input.turn_id,
        kinds: input.kinds,
        limit: input.limit ?? MAX_STREAM_PAGE_ROWS,
        cursor: input.cursor,
      });
      // Some streams have indexed records without a session-table row.
      if (
        records.length === 0 &&
        !options.entryIndex.hasEntriesForSession(input.session_id) &&
        options.sessionsRepository.get(input.session_id) === null
      ) {
        throw new ToolError("tool.stream.list session_id was not found", {
          code: "SESSION_NOT_FOUND",
        });
      }

      const entries = await hydrateStreamEntriesById({
        dataDir: options.dataDir,
        sessionId: input.session_id,
        streamEntryIds: records.map((record) => record.entry_id),
        entryIndex: options.entryIndex,
      });
      const last = records.at(-1);
      return {
        records: records.map((record) => {
          const entry = entries.get(record.entry_id);
          if (entry?.session_id !== input.session_id) {
            throw new ToolError("Could not read an indexed stream record on this page", {
              code: "STREAM_LIST_RECORD_UNREADABLE",
            });
          }

          const text = stringifyPromptContent(entry.content);
          return streamRecordRow(
            options,
            entry,
            record,
            utf16SafePrefix(text, MAX_STREAM_ROW_CONTENT_CHARS),
            text.length,
          );
        }),
        remaining_count: remainingCount,
        next_cursor:
          remainingCount > 0 && last !== undefined
            ? { ts: last.timestamp, entryId: last.entry_id }
            : null,
      };
    },
  };
}
