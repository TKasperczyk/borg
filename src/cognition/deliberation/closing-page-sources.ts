import {
  MAX_CLOSING_PAGE_SOURCES_PER_LIST,
  type ClosingPageSourceList,
  type ClosingPageSources,
} from "../persistence/closing-page-sources.js";
import type { EvidenceItem } from "../../retrieval/index.js";
import { RECORD_ID_STORES } from "../../tools/record-id-resolver.js";
import {
  activityEventIdHelpers,
  livedExperienceDaySummaryIdHelpers,
  streamEntryIdHelpers,
} from "../../util/ids.js";
import type { EvidenceLedger, EvidenceLedgerEntry } from "../evidence-ledger/types.js";
import { objectHandle } from "../evidence-ledger/provenance-dedupe.js";

const ledgerRecordKinds = [
  ["activity", activityEventIdHelpers],
  ["lived_experience_day_summary", livedExperienceDaySummaryIdHelpers],
  ["stream", streamEntryIdHelpers],
  ...Object.entries(RECORD_ID_STORES)
    .filter(([kind]) => kind !== "entity" && kind !== "session" && kind !== "stream_entry")
    .map(([kind, { helper }]) => [kind, helper] as const),
] as const;

function renderedObjectHandles(entry: EvidenceLedgerEntry): readonly string[] {
  if (
    (entry.text === undefined && entry.value === undefined) ||
    entry.omission_accounting !== undefined
  ) {
    return [];
  }
  if (entry.closing_page_object_handles !== undefined) return entry.closing_page_object_handles;

  const handle = objectHandle(entry);
  if (handle !== null) return [handle];

  const metadata = entry.state_metadata;
  // Stream ids are the payload handles of raw recall rows (including multi-record rows).
  // Elsewhere, source_stream_ids and source_episode_ids cite evidence for the rendered object.
  if (entry.id.startsWith("retrieved_stream:") || entry.id.startsWith("retrieved_evidence:")) {
    const ids = metadata?.stream_ids;
    return Array.isArray(ids)
      ? ids.filter((id): id is string => typeof id === "string").map((id) => `stream:${id}`)
      : [];
  }

  // Compacted transcript markers can carry a row id for their position in the stream.
  if (entry.omission_counts !== undefined) return [];

  const rowId = entry.id.slice(entry.id.lastIndexOf(":") + 1);
  const objectId =
    metadata?.current_action_id ??
    metadata?.summary_id ??
    metadata?.autobiographical_period_id ??
    rowId;
  if (typeof objectId !== "string") return [];
  if (entry.id.startsWith("review_queue:")) return [entry.id];

  // Ledger wrappers carry typed record ids as their final component. Use the same
  // identifier grammar as the read tools and leave derived rows without a record id empty.
  const record = ledgerRecordKinds.find(([, helper]) => helper.is(objectId));
  return record === undefined ? [] : [`${record[0]}:${objectId}`];
}

export function collectClosingPageLedgerSources(
  ledger: EvidenceLedger | null | undefined,
): ClosingPageSources["ledger_sections"] {
  const sections: ClosingPageSources["ledger_sections"] = {};
  for (const section of ledger?.sections ?? []) {
    if (section.omitted_from_prompt) continue;

    const sources = emptyClosingPageSourceList();
    for (const entry of section.entries) {
      for (const handle of renderedObjectHandles(entry)) {
        addClosingPageSource(sources, handle);
      }
    }
    sections[section.id] = sources;
  }
  return sections;
}

export function emptyClosingPageSourceList(): ClosingPageSourceList {
  return { handles: [], omitted_count: 0 };
}

export function addClosingPageSource(list: ClosingPageSourceList, handle: string): void {
  if (list.handles.length < MAX_CLOSING_PAGE_SOURCES_PER_LIST) {
    list.handles.push(handle);
  } else {
    list.omitted_count += 1;
  }
}

export function evidenceItemClosingPageSources(item: EvidenceItem): string[] {
  const provenance = item.provenance;
  const id =
    provenance?.episodeId ??
    provenance?.edgeId ??
    provenance?.nodeId ??
    provenance?.commitmentId ??
    provenance?.openQuestionId ??
    provenance?.imagePerceptionId;
  // Stream ids on an episode row are citations. On a raw row they are the payload's source.
  const ids = id === undefined ? provenance?.streamIds : [id];
  return (ids?.length ? ids : [item.id]).map((id) => `${item.source}:${id}`);
}
