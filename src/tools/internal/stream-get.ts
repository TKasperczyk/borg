import {
  frameAnomalyAnnotationSchema,
  frameAnomalyAnnotationFields,
} from "../../stream/frame-anomaly.js";
import { z } from "zod";
import {
  memoryDisclosureLabelMetadataSchema,
  selfPrivateMemoryDisclosureLabel,
  type MemoryDisclosureLabel,
} from "../../memory/common/disclosure-label.js";
import { memoryDisclosurePayloadFields } from "../../memory/common/disclosure-serializers.js";
import type { StreamEntry } from "../../stream/index.js";
import { streamEntryIdSchema } from "../../util/id-schemas.js";
import type { StreamEntryId } from "../../util/ids.js";
import { epochMsToIso } from "../../util/iso-instant.js";
import { stringifyPromptContent } from "../../util/token-estimate.js";
import type { ToolDefinition } from "../dispatcher.js";
import {
  closingPageSourcesSchema,
  type ClosingPageSourcesRepository,
} from "../../cognition/persistence/closing-page-sources.js";

const CLOSING_PAGE_SOURCE_SCOPE =
  "A handle means text of that record was rendered, in whole or in part, in that part of the closing page. Handles under shortened come from rows the page budget cut, so their text may be missing. In verification_retrieval, shown sources were rendered with their text and listed sources were named without it. This document covers only the evidence block (shared audience state and the ledger sections) and the plan-requested verification retrieval. A list at its bound reports how many handles it left out, and a record that is not listed here may still have been elsewhere on the page.";

const CLOSING_PAGE_SOURCES_NOT_RECORDED =
  "No closing-page sources are recorded for the turn that wrote this record. Turns from before this record-keeping existed have none, and neither does a record without a turn or a turn that ended before its closing step. This says nothing about what was on that page.";

const inputSchema = z
  .object({
    stream_entry_id: streamEntryIdSchema,
    include_closing_page_sources: z
      .boolean()
      .optional()
      .describe(
        "Also return the handles of the records whose text was on the closing page of this record's turn (shared audience state, evidence ledger sections, plan-requested verification retrieval). Older turns have no such record.",
      ),
  })
  .strict();
const recordedToolCallSchema = z.object({
  name: z.string().nullable(),
  input: z.unknown(),
  ok: z.boolean().nullable(),
});
const outputSchema = z.object({
  entry: z
    .object({
      id: z.string(),
      session_id: z.string(),
      kind: z.string(),
      timestamp: z.number(),
      timestamp_iso: z.string().nullable(),
      text: z.string(),
      active: z.boolean(),
      turn_id: z.string().nullable(),
      turn_status: z.string().nullable(),
      audience: z.string().nullable(),
      sender_entity_id: z.string().nullable(),
      persistence_class: z.string().nullable(),
      disclosure: z.string(),
      disclosure_label: memoryDisclosureLabelMetadataSchema,
      frame_anomalies: z.array(frameAnomalyAnnotationSchema).optional(),
      tool_calls: z.array(recordedToolCallSchema).optional(),
      closing_page_sources: z
        .union([
          closingPageSourcesSchema.extend({
            recorded: z.literal(true),
            scope: z.string(),
            disclosure: z.string(),
            disclosure_label: memoryDisclosureLabelMetadataSchema,
          }),
          z.object({ recorded: z.literal(false), scope: z.string() }),
        ])
        .optional(),
    })
    .nullable(),
});

// A message row can carry the tool-call records of the turn that wrote it. Keep one item per
// record with its name, input and ok flag, and drop the output, which can be far larger than the
// message; a read's content can be fetched again from its input. A field not in the recorded
// shape becomes null instead of being guessed.
function recordedToolCalls(calls: readonly unknown[]): z.infer<typeof recordedToolCallSchema>[] {
  return calls.map((call) => {
    const record: Record<string, unknown> =
      typeof call === "object" && call !== null ? (call as Record<string, unknown>) : {};

    return {
      name: typeof record.name === "string" ? record.name : null,
      input: record.input ?? null,
      ok: typeof record.ok === "boolean" ? record.ok : null,
    };
  });
}

export function createStreamGetTool(options: {
  closingPageSourcesRepository?: Pick<ClosingPageSourcesRepository, "get">;
  readEntry: (id: StreamEntryId) => Promise<{
    entry: StreamEntry;
    active: boolean;
    disclosureLabel: MemoryDisclosureLabel;
  } | null>;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: "tool.stream.get",
    description:
      "Read the full text of one stream record by id; use when an excerpt was cut. Includes origin, turn id, lifecycle, and disclosure labels.",
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [
      {
        path: "stream_entry_id",
        kinds: ["stream_entry"],
      },
    ],
    outputSchema,
    async invoke(input) {
      const result = await options.readEntry(input.stream_entry_id);
      if (result === null) return { entry: null };
      const { entry } = result;
      // Asked for and absent is an answer of its own: an omitted key would read as an empty page.
      const closingPageSources =
        input.include_closing_page_sources !== true
          ? undefined
          : ((entry.turn_id === undefined
              ? undefined
              : options.closingPageSourcesRepository?.get(entry.turn_id, entry.session_id)) ??
            null);
      return {
        entry: {
          id: entry.id,
          session_id: entry.session_id,
          kind: entry.kind,
          timestamp: entry.timestamp,
          timestamp_iso: epochMsToIso(entry.timestamp),
          text: stringifyPromptContent(entry.content),
          ...frameAnomalyAnnotationFields(entry.frame_anomalies),
          active: result.active,
          turn_id: entry.turn_id ?? null,
          turn_status: entry.turn_status ?? null,
          audience: entry.audience ?? null,
          sender_entity_id: entry.sender_entity_id ?? null,
          persistence_class: entry.persistence_class ?? null,
          ...(entry.tool_calls === undefined
            ? {}
            : { tool_calls: recordedToolCalls(entry.tool_calls) }),
          ...(closingPageSources === undefined
            ? {}
            : {
                closing_page_sources:
                  closingPageSources === null
                    ? { recorded: false as const, scope: CLOSING_PAGE_SOURCES_NOT_RECORDED }
                    : {
                        recorded: true as const,
                        ...closingPageSources,
                        scope: CLOSING_PAGE_SOURCE_SCOPE,
                        ...memoryDisclosurePayloadFields(selfPrivateMemoryDisclosureLabel()),
                      },
              }),
          ...memoryDisclosurePayloadFields(result.disclosureLabel),
        },
      };
    },
  };
}
