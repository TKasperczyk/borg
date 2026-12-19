import { renderedAnnotationHandles } from "../../memory/common/evidence-prompt.js";
import { RENDERED_RECORD_HANDLES } from "../../util/rendered-record-handles.js";
import {
  MAX_CLOSING_PAGE_SOURCES_PER_LIST,
  type ClosingPageSourceList,
  type ClosingPageSources,
} from "../persistence/closing-page-sources.js";
import {
  LEDGER_ROW_BUDGET_SHORTENED,
  type EvidenceLedger,
  type EvidenceLedgerEntry,
} from "../evidence-ledger/types.js";
import { objectHandle } from "../evidence-ledger/provenance-dedupe.js";
import { frameAnomalyRecordHandles } from "../record-evidence.js";
import type { SharedStateRenderedSources } from "../shared-state/render.js";

function renderedObjectHandles(entry: EvidenceLedgerEntry): readonly string[] {
  const ordinaryBody =
    entry.omission_accounting === undefined &&
    (entry.text !== undefined || entry.value !== undefined);
  const object =
    ordinaryBody && entry[RENDERED_RECORD_HANDLES] === undefined ? objectHandle(entry) : null;
  return [
    ...(ordinaryBody ? (entry[RENDERED_RECORD_HANDLES] ?? (object === null ? [] : [object])) : []),
    ...renderedAnnotationHandles(entry.evidence_context),
    ...frameAnomalyRecordHandles(entry.frame_anomalies),
  ];
}

export function collectClosingPageLedgerSources(
  ledger: EvidenceLedger | null | undefined,
): ClosingPageSources["ledger_sections"] {
  const sections: ClosingPageSources["ledger_sections"] = {};
  for (const section of ledger?.sections ?? []) {
    if (section.omitted_from_prompt) continue;

    const sources = emptyClosingPageSourceList();
    const shortened = emptyClosingPageSourceList();
    for (const entry of section.entries) {
      const list = entry[LEDGER_ROW_BUDGET_SHORTENED] ? shortened : sources;
      for (const handle of renderedObjectHandles(entry)) {
        addClosingPageSource(list, handle);
      }
    }
    sections[section.id] = shortened.handles.length === 0 ? sources : { ...sources, shortened };
  }
  return sections;
}

export function collectClosingPageSharedStateSources(
  sources: SharedStateRenderedSources | undefined,
): ClosingPageSources["shared_audience_state"] {
  if (sources === undefined) return undefined;
  const listFor = (ids: readonly string[]): ClosingPageSourceList => {
    const list = emptyClosingPageSourceList();
    for (const id of ids) addClosingPageSource(list, `shared_state_entry:${id}`);
    return list;
  };
  return { expanded: listFor(sources.expanded), index_excerpts: listFor(sources.indexExcerpts) };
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
