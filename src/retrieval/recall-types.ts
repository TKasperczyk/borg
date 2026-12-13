import type {
  CommitmentId,
  EpisodeId,
  OpenQuestionId,
  SemanticEdgeId,
  SemanticNodeId,
  SessionId,
  StreamEntryId,
  AttachmentId,
  ImagePerceptionId,
} from "../util/ids.js";
import type {
  CommitmentCriticalDomain,
  CommitmentEnforcementClass,
} from "../memory/commitments/index.js";
import type { MemoryDisclosureLabel } from "./recall-context.js";
import type { StreamEntryKind } from "../stream/types.js";
import type { FrameAnomalyAnnotation } from "../stream/frame-anomaly.js";

export const RECALL_INTENT_KINDS = [
  "raw_text",
  "semantic_query",
  "known_term",
  "time",
  "recent",
  "commitment",
  "open_question",
] as const;

export type RecallIntentKind = (typeof RECALL_INTENT_KINDS)[number];

export type RecallIntentSource =
  | "raw-user-message"
  | "llm-expansion"
  | "perception-entities"
  | "audience-aliases"
  | "temporal-cue"
  | "recency";

export type RecallTimeRange = {
  start: number;
  end: number;
};

export type RecallIntent = {
  id: string;
  kind: RecallIntentKind;
  query: string;
  terms: string[];
  timeRange?: RecallTimeRange;
  strictTime?: boolean;
  priority: number;
  source: RecallIntentSource;
};

export type EvidenceSource =
  | "raw_stream"
  | "recent_raw_stream"
  | "episode"
  | "semantic_node"
  | "semantic_edge"
  | "commitment"
  | "open_question"
  | "working_state"
  | "image_perception"
  | "warm_recall";

export type RecallEvidenceHandle =
  | { source: "episode"; episodeId: EpisodeId }
  | { source: "raw_stream"; streamIds: StreamEntryId[]; parentEpisodeId?: EpisodeId }
  | { source: "semantic_node"; nodeId: SemanticNodeId }
  | { source: "semantic_edge"; edgeId: SemanticEdgeId; nodeId?: SemanticNodeId }
  | { source: "commitment"; commitmentId: CommitmentId }
  | { source: "open_question"; openQuestionId: OpenQuestionId }
  | { source: "image_perception"; perceptionId: ImagePerceptionId; attachmentId: AttachmentId };

export type EvidenceProvenance = {
  streamIds?: StreamEntryId[];
  parentEpisodeId?: EpisodeId;
  episodeId?: EpisodeId;
  nodeId?: SemanticNodeId;
  edgeId?: SemanticEdgeId;
  commitmentId?: CommitmentId;
  openQuestionId?: OpenQuestionId;
  imagePerceptionId?: ImagePerceptionId;
  attachmentId?: AttachmentId;
};

export type EvidenceScoreBreakdown = {
  lexical?: number;
  vector?: number;
  recency?: number;
  salience?: number;
  provenance?: number;
  exactTerm?: number;
};

export type EvidenceItem = {
  review?: import("../memory/self/open-question-review.js").OpenQuestionReview;
  evidence_context?: import("../memory/common/evidence-prompt.js").EpisodeEvidenceContext;
  frame_anomalies?: FrameAnomalyAnnotation[];
  id: string;
  source: EvidenceSource;
  text: string;
  provenance?: EvidenceProvenance;
  recallIntentId: string;
  matchedTerms: string[];
  score: number;
  // Pre-clamp fusion value for episode evidence; used to break dedup ties
  // between saturated variants of the same episode. On a raw-stream copy of an
  // episode's source it is the best citing episode's value, which orders the
  // copies. Absent on other sources.
  rawScore?: number;
  scoreBreakdown: EvidenceScoreBreakdown;
  source_episode_ids?: EpisodeId[];
  partial_source_visibility?: boolean;
  source_visibility_fraction?: number;
  imageAttachmentId?: AttachmentId;
  imageLabel?: string;
  imageOriginFrame?: string;
  citationType?: "original_image" | "generated_perception_text" | "parent_user_message";
  imageUnavailableReason?: "budget" | "inactive";
  // Set where a row holds one stream entry's text (raw-stream hits, single-entry
  // warm recalls): the recalled entry's own kind and instant. This
  // payload is verbatim stream content, so a recalled entry that quotes a
  // rendered block arrives byte-identical to that block -- and every other
  // field on the row (score, disclosure, stream id) is true of both cases. The
  // ledger's sibling lane already resolves an actor onto its
  // `retrieved_raw_stream_evidence` rows; the verification lane renders the
  // same text with neither an author nor a date, so nothing on it separates
  // recalled prose from a live surface. Carried here because the constructing
  // site holds the whole StreamEntry and drops both.
  streamEntryKind?: StreamEntryKind;
  streamEntryAtMs?: number;
  // Set where a row holds one episode (episode hits, warm recalls of an episode): that episode's
  // end_time, which the ledger prints on episode rows as occurred_at. The constructing site holds
  // the whole episode; the ledger otherwise has it only for projected episodes, whose evidence
  // rows provenance dedupe folds into the episode's own row.
  episodeEndAtMs?: number;
  // Same reason, one field further: the ledger's raw-stream lane resolves scope and
  // actor out of the builder's entry map, which holds this session's reverse scan plus
  // recalled episodes' citation chains -- and a recalled entry is often in neither. The
  // miss is silent, because the values a miss produces (`global`, `memory`) are also
  // values a determined lookup produces. The session is on the entry this item was
  // built from; carry it so the lane has a second source rather than a default.
  streamEntrySessionId?: SessionId;
  disclosureLabel?: MemoryDisclosureLabel;
  commitment_enforcement_class?: CommitmentEnforcementClass;
  commitment_critical_domain?: CommitmentCriticalDomain | null;
  // Length of the underlying `commitment.directive`, before `text` composes it
  // as `${type}: ${directive}`. Carried so the verification block can print the
  // canonical record's own char count next to the composed payload's, instead of
  // leaving a reader to infer the type prefix from an offset. Commitment evidence only.
  commitment_directive_chars?: number;
};

export type EvidencePool = {
  intents: RecallIntent[];
  items: EvidenceItem[];
};
