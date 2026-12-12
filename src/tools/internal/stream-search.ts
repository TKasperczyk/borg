import { setImmediate as yieldToEventLoop } from "node:timers/promises";

import { z } from "zod";

import type { SessionsRepository } from "../../sessions/index.js";
import {
  hydrateStreamEntriesById,
  NARRATIVE_STREAM_ENTRY_KINDS,
  streamCursorSchema,
  streamEntryEntityIdSchema,
  streamEntryKindSchema,
  type StreamCursor,
  type StreamEntryIndexRepository,
} from "../../stream/index.js";
import { ToolError } from "../../util/errors.js";
import { sessionIdSchema } from "../../util/id-schemas.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import { stringifyPromptContent } from "../../util/token-estimate.js";
import { utf16SafePrefixEnd, utf16SafeSuffixStart } from "../../util/utf16-boundary.js";
import type { ToolDefinition } from "../dispatcher.js";
import {
  MAX_STREAM_PAGE_ROWS,
  MAX_STREAM_ROW_CONTENT_CHARS,
  refineStreamTimeBounds,
  STREAM_TIME_BOUND_FORMAT,
  streamKindsFilterSchema,
  streamPageLimitSchema,
  streamRecordRow,
  streamRecordRowSchema,
  streamTimeBoundSchema,
  type StreamRecordRowOptions,
} from "./stream-list.js";

export const STREAM_SEARCH_TOOL_NAME = "tool.stream.search";
export const STREAM_SEARCH_TOOL_MENU_SUMMARY =
  "Find raw stream records in any session whose text contains a literal string, newest first, with an excerpt around the match and IDs to open with tool.stream.get.";

// One character can be a whole word in some scripts.
const MIN_QUERY_CHARS = 1;
const MAX_QUERY_CHARS = 100;
// Bounds one call's work: past it the call returns a cursor instead of running longer. Sized well
// above the user_msg and agent_msg records of the live-size store it was measured on (about nine
// thousand, read in about two seconds), so a search over them stays one call as the store grows: a
// second model round trip costs more than the extra reading.
const MAX_EXAMINED_RECORDS_PER_CALL = 25_000;
// Records read between yields to the event loop. Small, because one tool_result can hold megabytes.
const EXAMINE_BATCH_SIZE = 25;

const inputSchema = z
  .object({
    query: z.string().trim().min(MIN_QUERY_CHARS).max(MAX_QUERY_CHARS),
    session_id: sessionIdSchema.optional(),
    since: streamTimeBoundSchema.optional(),
    until: streamTimeBoundSchema.optional(),
    sender_entity_id: streamEntryEntityIdSchema.optional(),
    kinds: streamKindsFilterSchema.optional(),
    limit: streamPageLimitSchema.optional(),
    cursor: streamCursorSchema.strict().optional(),
  })
  .strict()
  .superRefine(refineStreamTimeBounds);

const recordSchema = streamRecordRowSchema.extend({
  session_id: sessionIdSchema,
  content_start: z.number().int().nonnegative(),
  match_start: z.number().int().nonnegative(),
});

const outputSchema = z.object({
  records: z.array(recordSchema).max(MAX_STREAM_PAGE_ROWS),
  next_cursor: streamCursorSchema.nullable(),
  searched: z.object({
    kinds: z.array(streamEntryKindSchema),
    since: z.string().nullable(),
    until: z.string().nullable(),
    examined: z.number().int().nonnegative(),
    complete: z.boolean(),
  }),
});

const foldedCharacters = new Map<string, string>();

// Each code point folds on its own through the locale-independent Unicode case mappings, upper
// then lower, so that for example σ and ς, or ſ and s, fold together. A code point whose folded
// form would have another length keeps its own form, so a position in the folded text is the same
// position in the original.
function foldCharacter(character: string): string {
  let folded = foldedCharacters.get(character);

  if (folded === undefined) {
    folded =
      [character.toUpperCase().toLowerCase(), character.toLowerCase()].find(
        (candidate) => candidate.length === character.length && [...candidate].length === 1,
      ) ?? character;
    foldedCharacters.set(character, folded);
  }

  return folded;
}

const FOLDABLE_CHARACTER = /[A-Z\u0080-\u{10FFFF}]/gu;

function foldCase(text: string): string {
  return text.replace(FOLDABLE_CHARACTER, foldCharacter);
}

// The excerpt centres the match and fills the row's character budget from both sides of it.
function excerptAround(
  text: string,
  matchStart: number,
  matchLength: number,
): { content: string; contentStart: number } {
  const lead = Math.floor((MAX_STREAM_ROW_CONTENT_CHARS - matchLength) / 2);
  const contentStart = utf16SafeSuffixStart(
    text,
    Math.max(0, Math.min(matchStart - lead, text.length - MAX_STREAM_ROW_CONTENT_CHARS)),
  );
  const contentEnd = utf16SafePrefixEnd(text, contentStart + MAX_STREAM_ROW_CONTENT_CHARS);

  return { content: text.slice(contentStart, contentEnd), contentStart };
}

export function createStreamSearchTool(
  options: StreamRecordRowOptions & {
    dataDir: string;
    entryIndex: Pick<
      StreamEntryIndexRepository,
      | "listEntriesNewestFirst"
      | "hasEntriesForSession"
      | "lookupMany"
      | "resolveEntityReferences"
      | "annotateFrameAnomalies"
    >;
    sessionsRepository: Pick<SessionsRepository, "get">;
    maxExaminedRecordsPerCall?: number;
  },
): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  const maxExamined = options.maxExaminedRecordsPerCall ?? MAX_EXAMINED_RECORDS_PER_CALL;

  return {
    name: STREAM_SEARCH_TOOL_NAME,
    description:
      STREAM_SEARCH_TOOL_MENU_SUMMARY +
      " The match is a literal substring of the record's text that ignores letter case and nothing else, so accents and spelling must match exactly." +
      " It is not a word or meaning match; a shorter fragment also finds longer words that contain it." +
      " A record with structured content is matched on its JSON text, as tool.stream.get shows it." +
      ` kinds defaults to ${NARRATIVE_STREAM_ENTRY_KINDS.join(" and ")}; inactive records are included.` +
      " Optional filters: session_id, inclusive since and until bounds, and recorded sender ID. " +
      `${STREAM_TIME_BOUND_FORMAT} ` +
      `Each page holds up to ${MAX_STREAM_PAGE_ROWS} matching records. ` +
      `content has up to ${MAX_STREAM_ROW_CONTENT_CHARS} characters around the first match; content_start is where it begins and match_start where the match begins, both in the full text, whose length is content_total_chars.` +
      ` One call examines up to ${maxExamined} records. searched gives the kinds and time bounds, how many records this call examined, and complete, which is false while records under the filters remain unexamined; an empty page says nothing about those.` +
      " Pass next_cursor as cursor with the same query and filters to continue.",
    menuSummary: STREAM_SEARCH_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    // A call over every kind reads megabytes of tool results and can outlast the default timeout.
    timeoutClass: "search",
    inputSchema,
    recordIdInputs: [
      { path: "session_id", kinds: ["session"] },
      { path: "sender_entity_id", kinds: ["entity"] },
      { path: "cursor.entryId", kinds: ["stream_entry"] },
    ],
    outputSchema,
    async invoke(input, context) {
      const kinds = [...new Set(input.kinds ?? NARRATIVE_STREAM_ENTRY_KINDS)];
      const limit = input.limit ?? MAX_STREAM_PAGE_ROWS;
      const query = foldCase(input.query);
      const sinceTs = input.since === undefined ? undefined : Date.parse(input.since);
      const untilTs = input.until === undefined ? undefined : Date.parse(input.until);
      const filters = {
        sessionId: input.session_id,
        sinceTs,
        untilTs,
        senderEntityId: input.sender_entity_id,
        kinds,
        // This call's own tool_call record already carries the query.
        excludeEntryId: context.toolCallEntryId,
      };
      const records: z.infer<typeof recordSchema>[] = [];
      let cursor: StreamCursor | undefined = input.cursor;
      let examined = 0;

      while (records.length < limit && examined < maxExamined) {
        context.signal?.throwIfAborted();
        const candidates = options.entryIndex.listEntriesNewestFirst({
          ...filters,
          cursor,
          limit: Math.min(EXAMINE_BATCH_SIZE, maxExamined - examined),
        });

        if (candidates.length === 0) {
          break;
        }

        const entries = await hydrateStreamEntriesById({
          dataDir: options.dataDir,
          // Names only the fallback reader, which this read does not use.
          sessionId: candidates[0]!.session_id,
          streamEntryIds: candidates.map((candidate) => candidate.entry_id),
          entryIndex: options.entryIndex,
        });

        for (const candidate of candidates) {
          const entry = entries.get(candidate.entry_id);
          if (entry === undefined) {
            throw new ToolError(
              `Could not read indexed stream record ${candidate.entry_id} ` +
                `(${epochMsToIso(candidate.timestamp) ?? candidate.timestamp}) while searching`,
              { code: "STREAM_SEARCH_RECORD_UNREADABLE" },
            );
          }

          examined += 1;
          cursor = { ts: candidate.timestamp, entryId: candidate.entry_id };
          const text = stringifyPromptContent(entry.content);
          const matchStart = foldCase(text).indexOf(query);

          if (matchStart !== -1) {
            const excerpt = excerptAround(text, matchStart, query.length);
            records.push({
              ...streamRecordRow(options, entry, candidate, excerpt.content, text.length),
              session_id: entry.session_id,
              content_start: excerpt.contentStart,
              match_start: matchStart,
            });

            if (records.length === limit) {
              break;
            }
          }
        }

        await yieldToEventLoop();
      }

      // Some streams have indexed records without a session-table row.
      if (
        examined === 0 &&
        input.session_id !== undefined &&
        !options.entryIndex.hasEntriesForSession(input.session_id) &&
        options.sessionsRepository.get(input.session_id) === null
      ) {
        throw new ToolError("tool.stream.search session_id was not found", {
          code: "SESSION_NOT_FOUND",
        });
      }

      const complete =
        options.entryIndex.listEntriesNewestFirst({ ...filters, cursor, limit: 1 }).length === 0;

      return {
        records,
        next_cursor: complete ? null : (cursor ?? null),
        searched: {
          kinds,
          since: sinceTs === undefined ? null : epochMsToIso(sinceTs),
          until: untilTs === undefined ? null : epochMsToIso(untilTs),
          examined,
          complete,
        },
      };
    },
  };
}
