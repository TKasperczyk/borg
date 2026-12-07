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
  type StreamEntryIndexRepository,
} from "../../stream/index.js";
import { ToolError } from "../../util/errors.js";
import { sessionIdSchema, streamEntryIdSchema } from "../../util/id-schemas.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import { stringifyPromptContent } from "../../util/token-estimate.js";
import { utf16SafePrefix } from "../../util/utf16-boundary.js";
import type { ToolDefinition } from "../dispatcher.js";

export const STREAM_LIST_TOOL_NAME = "tool.stream.list";
export const STREAM_LIST_TOOL_MENU_SUMMARY =
  "List raw stream records by session and time, with short previews and IDs to open with tool.stream.get.";

const MAX_STREAM_LIST_ROWS = 20;
const MAX_STREAM_LIST_HEAD_CHARS = 160;
const TIME_BOUND_FORMAT =
  "Use an ISO 8601 date-time with a UTC offset, such as 2026-01-31T09:30:00+02:00 or 2026-01-31T07:30:00Z.";
const isoDateTimeSchema = z.iso.datetime({ offset: true });
const timeSchema = z
  .string()
  .refine((value) => isoDateTimeSchema.safeParse(value).success, TIME_BOUND_FORMAT)
  .meta({ format: "date-time" });

const inputSchema = z
  .object({
    session_id: sessionIdSchema,
    since: timeSchema.optional(),
    until: timeSchema.optional(),
    sender_entity_id: streamEntryEntityIdSchema.optional(),
    kinds: z.array(streamEntryKindSchema).min(1).max(STREAM_ENTRY_KINDS.length).optional(),
    limit: z.number().int().positive().max(MAX_STREAM_LIST_ROWS).optional(),
    cursor: streamCursorSchema.strict().optional(),
  })
  .strict()
  .superRefine(({ since, until }, context) => {
    if (since !== undefined && until !== undefined && Date.parse(since) > Date.parse(until)) {
      context.addIssue({
        code: "custom",
        message: "since must be earlier than or equal to until",
        path: ["since"],
      });
    }
  });

const recordSchema = z.object({
  id: streamEntryIdSchema,
  kind: streamEntryKindSchema,
  timestamp: z.number(),
  timestamp_iso: z.string().nullable(),
  sender_entity_id: streamEntryEntityIdSchema.nullable(),
  sender_display_name: z.string().nullable(),
  active: z.boolean(),
  content: z.string().max(MAX_STREAM_LIST_HEAD_CHARS),
  content_total_chars: z.number().int().nonnegative(),
  frame_anomaly_labels: z.array(z.string()),
  audience: z.string().nullable(),
  disclosure: z.string(),
  disclosure_label: memoryDisclosureLabelMetadataSchema,
});

const outputSchema = z.object({
  records: z.array(recordSchema).max(MAX_STREAM_LIST_ROWS),
  remaining_count: z.number().int().nonnegative(),
  next_cursor: streamCursorSchema.nullable(),
});

export function createStreamListTool(options: {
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
  entityRepository: SpeakerEntityRepository;
  sourceStreamAudienceDisclosureResolver: Pick<
    SourceStreamAudienceDisclosureResolver,
    "resolveStreamEntryLabel"
  >;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: STREAM_LIST_TOOL_NAME,
    description:
      STREAM_LIST_TOOL_MENU_SUMMARY +
      " Pages are newest first, with optional inclusive since and until bounds, recorded sender ID, and kinds. " +
      `${TIME_BOUND_FORMAT} ` +
      `Each page holds up to ${MAX_STREAM_LIST_ROWS} records, including inactive records. ` +
      `Each content preview has up to ${MAX_STREAM_LIST_HEAD_CHARS} characters. content_total_chars gives the full length.` +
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
        kinds: input.kinds,
        limit: input.limit ?? MAX_STREAM_LIST_ROWS,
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
          return {
            id: entry.id,
            kind: entry.kind,
            timestamp: entry.timestamp,
            timestamp_iso: epochMsToIso(entry.timestamp),
            sender_entity_id: record.sender_entity_id,
            sender_display_name: resolveSpeakerDisplayName(
              options.entityRepository,
              record.sender_entity_id,
            ),
            active: record.active,
            content: utf16SafePrefix(text, MAX_STREAM_LIST_HEAD_CHARS),
            content_total_chars: text.length,
            frame_anomaly_labels:
              entry.frame_anomalies?.map((annotation) => annotation.label) ?? [],
            audience: entry.audience ?? null,
            ...memoryDisclosurePayloadFields(
              options.sourceStreamAudienceDisclosureResolver.resolveStreamEntryLabel(entry),
            ),
          };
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
