import { frameAnomalyAnnotationFields } from "../../../stream/frame-anomaly.js";
import { RENDERED_RECORD_HANDLES } from "../../../util/rendered-record-handles.js";
import { currentUserMessageStateMetadata, optionalStateMetadata } from "../entry-metadata.js";
import { CURRENT_USER_TRUST_RANK, addEntry } from "../section-buckets.js";
import type { BuilderSectionContext } from "../builder-context.js";

export function addCurrentUserMessageSection(context: BuilderSectionContext): void {
  const stateMetadata = currentUserMessageStateMetadata(context.input, context.repos.entities);
  const entries = context.input.currentUserEntries;
  const sources = entries?.length
    ? entries
    : context.input.currentUserEntry === undefined
      ? []
      : [context.input.currentUserEntry];

  addEntry(context.buckets, "current_user_message", {
    id: `current_user_message:${context.input.currentUserEntry?.id ?? context.input.turnId ?? "unpersisted"}`,
    source_type: "current_user_message",
    session_scope: "current_session",
    actor: "user",
    trust_rank: CURRENT_USER_TRUST_RANK,
    text: context.input.currentUserMessage,
    [RENDERED_RECORD_HANDLES]: sources.map(({ id }) => `stream:${id}`),
    ...frameAnomalyAnnotationFields(
      (
        context.input.currentUserEntries ??
        (context.input.currentUserEntry === undefined ? [] : [context.input.currentUserEntry])
      ).flatMap((entry) => entry.frame_anomalies ?? []),
    ),
    ...optionalStateMetadata(stateMetadata),
    stream_index:
      context.input.currentUserEntry === undefined
        ? undefined
        : context.resolver.streamOrderById.get(context.input.currentUserEntry.id),
    taint:
      context.input.frameAnomaly === null ||
      context.input.frameAnomaly === undefined ||
      (context.input.currentUserEntry?.frame_anomalies?.length ?? 0) > 0
        ? "none"
        : "quarantined",
  });
}

export function addCurrentSessionTranscriptSection(context: BuilderSectionContext): void {
  for (const entry of context.transcript.entries) {
    addEntry(context.buckets, "current_session_transcript", entry);
  }
}
