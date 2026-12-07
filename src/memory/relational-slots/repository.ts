import { parseJsonArray, type JsonArrayCodecOptions } from "../../storage/codecs.js";
import { SqliteDatabase } from "../../storage/sqlite/index.js";
import { SystemClock, type Clock } from "../../util/clock.js";
import { dedupePreservingOrder } from "../../util/collections.js";
import { StorageError } from "../../util/errors.js";
import { serializeJsonValue } from "../../util/json-value.js";
import {
  createRelationalSlotId,
  parseRelationalSlotId,
  type EntityId,
  type RelationalSlotId,
  type StreamEntryId,
} from "../../util/ids.js";
import {
  RELATIONAL_SLOT_STATES,
  relationalSlotAssertionSchema,
  relationalSlotNegationSchema,
  relationalSlotSchema,
  relationalSlotStateSchema,
  type RelationalSlotAssertionConfirmation,
  type RelationalSlot,
  type RelationalSlotAlternateValue,
  type RelationalSlotAssertion,
  type RelationalSlotNegation,
  type RelationalSlotNameProvenance,
  type RelationalSlotState,
} from "./types.js";

const RELATIONAL_SLOT_JSON_CODEC = {
  errorCode: "RELATIONAL_SLOT_ROW_INVALID",
  errorMessage: (label: string) => `Failed to parse relational slot ${label}`,
} satisfies JsonArrayCodecOptions;

export type RelationalSlotRepositoryOptions = {
  db: SqliteDatabase;
  clock?: Clock;
};

export type RelationalSlotListOptions = {
  subjectEntityId?: EntityId;
  states?: readonly RelationalSlotState[];
  limit?: number;
};

export type RelationalSlotApplyResult = {
  previous: RelationalSlot | null;
  slot: RelationalSlot;
  constrained: boolean;
  neutral_phrase: string;
  values_to_neutralize: string[];
};

export type RelationalSlotCountByState = Record<RelationalSlotState, number>;

function uniqueTrimmed(values: readonly string[]): string[] {
  const unique: string[] = [];

  for (const value of values) {
    const trimmed = value.trim();

    if (trimmed.length === 0) {
      continue;
    }

    if (unique.some((existing) => existing === trimmed)) {
      continue;
    }

    unique.push(trimmed);
  }

  return unique;
}

function uniqueStreamEntryIds(values: readonly StreamEntryId[]): StreamEntryId[] {
  return dedupePreservingOrder(values);
}

const NAME_PROVENANCE_RANK: Record<RelationalSlotNameProvenance, number> = {
  unknown: 0,
  assistant_seeded: 1,
  creator_directive: 2,
  config_default_user: 2,
  transport_audience_label: 2,
  transport_sender: 3,
  user_confirmed: 3,
  user_declared: 4,
};

function nameProvenanceForAssertion(
  confirmation: RelationalSlotAssertionConfirmation,
  explicit?: RelationalSlotNameProvenance,
): RelationalSlotNameProvenance {
  if (explicit !== undefined) {
    return explicit;
  }

  switch (confirmation) {
    case "assistant_seeded":
      return "assistant_seeded";
    case "explicit":
      return "user_confirmed";
    case "direct":
      return "user_declared";
  }
}

function strongerNameProvenance(
  current: RelationalSlotNameProvenance | undefined,
  next: RelationalSlotNameProvenance,
): RelationalSlotNameProvenance {
  const currentValue = current ?? "unknown";

  return NAME_PROVENANCE_RANK[next] > NAME_PROVENANCE_RANK[currentValue] ? next : currentValue;
}

export function mapRelationalSlotRow(row: Record<string, unknown>): RelationalSlot {
  const parsed = relationalSlotSchema.safeParse({
    id: row.id,
    subject_entity_id: row.subject_entity_id,
    slot_key: row.slot_key,
    value: row.value,
    state: row.state,
    evidence_stream_entry_ids: parseJsonArray<StreamEntryId>(
      String(row.evidence_stream_entry_ids ?? "[]"),
      "evidence_stream_entry_ids",
      RELATIONAL_SLOT_JSON_CODEC,
    ),
    contradicted_by_stream_entry_ids: parseJsonArray<StreamEntryId>(
      String(row.contradicted_by_stream_entry_ids ?? "[]"),
      "contradicted_by_stream_entry_ids",
      RELATIONAL_SLOT_JSON_CODEC,
    ),
    retired_evidence_stream_entry_ids: parseJsonArray<StreamEntryId>(
      String(row.retired_evidence_stream_entry_ids ?? "[]"),
      "retired_evidence_stream_entry_ids",
      RELATIONAL_SLOT_JSON_CODEC,
    ),
    alternate_values: parseJsonArray<RelationalSlotAlternateValue>(
      String(row.alternate_values ?? "[]"),
      "alternate_values",
      RELATIONAL_SLOT_JSON_CODEC,
    ),
    name_provenance: row.name_provenance ?? "unknown",
    created_at: Number(row.created_at),
    updated_at: Number(row.updated_at),
  });

  if (!parsed.success) {
    throw new StorageError("Relational slot row failed validation", {
      cause: parsed.error,
      code: "RELATIONAL_SLOT_ROW_INVALID",
    });
  }

  return parsed.data;
}

function containsState(
  states: readonly RelationalSlotState[],
  state: RelationalSlotState,
): boolean {
  return states.some((candidate) => candidate === state);
}

function neutralPhraseForSlotKey(slotKey: string): string {
  const category = slotKey.trim().split(".")[0]?.trim() ?? "";
  return category.length === 0 ? "that relation" : `your ${category}`;
}

function allSlotValues(slot: RelationalSlot): string[] {
  return uniqueTrimmed([slot.value, ...slot.alternate_values.map((alternate) => alternate.value)]);
}

function allRetiredEvidenceIds(slot: RelationalSlot): StreamEntryId[] {
  return uniqueStreamEntryIds([
    ...(slot.retired_evidence_stream_entry_ids ?? []),
    ...slot.evidence_stream_entry_ids,
    ...slot.contradicted_by_stream_entry_ids,
    ...slot.alternate_values.flatMap((alternate) => alternate.evidence_stream_entry_ids),
  ]);
}

function addAlternateValue(
  alternates: readonly RelationalSlotAlternateValue[],
  value: string,
  evidenceStreamEntryIds: readonly StreamEntryId[],
): RelationalSlotAlternateValue[] {
  let found = false;
  const next = alternates.map((alternate) => {
    if (alternate.value !== value) {
      return alternate;
    }

    found = true;
    return {
      ...alternate,
      evidence_stream_entry_ids: uniqueStreamEntryIds([
        ...alternate.evidence_stream_entry_ids,
        ...evidenceStreamEntryIds,
      ]),
    };
  });

  if (found) {
    return next;
  }

  return [
    ...next,
    {
      value,
      evidence_stream_entry_ids: uniqueStreamEntryIds([...evidenceStreamEntryIds]),
    },
  ];
}

function removeAlternateValue(
  alternates: readonly RelationalSlotAlternateValue[],
  value: string,
): RelationalSlotAlternateValue[] {
  return alternates.filter((alternate) => alternate.value !== value);
}

function alternateEvidenceForValue(
  alternates: readonly RelationalSlotAlternateValue[],
  value: string,
): StreamEntryId[] {
  return alternates.find((alternate) => alternate.value === value)?.evidence_stream_entry_ids ?? [];
}

function hasKnownValue(slot: RelationalSlot, value: string): boolean {
  if (slot.value === value) {
    return true;
  }

  return slot.alternate_values.some((alternate) => alternate.value === value);
}

function distinctValueCount(slot: RelationalSlot): number {
  return allSlotValues(slot).length;
}

function buildResult(
  previous: RelationalSlot | null,
  slot: RelationalSlot,
): RelationalSlotApplyResult {
  const constrained = slot.state === "contested" || slot.state === "quarantined";

  return {
    previous,
    slot,
    constrained,
    neutral_phrase: neutralPhraseForSlotKey(slot.slot_key),
    values_to_neutralize: constrained ? allSlotValues(slot) : [],
  };
}

export class RelationalSlotRepository {
  private readonly clock: Clock;

  constructor(private readonly options: RelationalSlotRepositoryOptions) {
    this.clock = options.clock ?? new SystemClock();
  }

  private get db(): SqliteDatabase {
    return this.options.db;
  }

  private runSlotWrite<T>(callback: () => T): T {
    if (this.db.raw.inTransaction) {
      return callback();
    }

    return this.db.transaction(callback).immediate();
  }

  private upsert(slot: RelationalSlot): void {
    this.db
      .prepare(
        `
          INSERT INTO relational_slots (
            id, subject_entity_id, slot_key, value, state,
            evidence_stream_entry_ids, contradicted_by_stream_entry_ids,
            retired_evidence_stream_entry_ids,
            alternate_values, name_provenance, created_at, updated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(subject_entity_id, slot_key) DO UPDATE SET
            value = excluded.value,
            state = excluded.state,
            evidence_stream_entry_ids = excluded.evidence_stream_entry_ids,
            contradicted_by_stream_entry_ids = excluded.contradicted_by_stream_entry_ids,
            retired_evidence_stream_entry_ids = excluded.retired_evidence_stream_entry_ids,
            alternate_values = excluded.alternate_values,
            name_provenance = excluded.name_provenance,
            updated_at = excluded.updated_at
        `,
      )
      .run(
        slot.id,
        slot.subject_entity_id,
        slot.slot_key,
        slot.value,
        slot.state,
        serializeJsonValue(slot.evidence_stream_entry_ids),
        serializeJsonValue(slot.contradicted_by_stream_entry_ids),
        serializeJsonValue(slot.retired_evidence_stream_entry_ids ?? []),
        serializeJsonValue(slot.alternate_values),
        slot.name_provenance ?? "unknown",
        slot.created_at,
        slot.updated_at,
      );
  }

  get(id: RelationalSlotId): RelationalSlot | null {
    const row = this.db.prepare("SELECT * FROM relational_slots WHERE id = ?").get(id) as
      | Record<string, unknown>
      | undefined;

    return row === undefined ? null : mapRelationalSlotRow(row);
  }

  findBySubjectAndKey(subjectEntityId: EntityId, slotKey: string): RelationalSlot | null {
    const row = this.db
      .prepare(
        `
          SELECT *
          FROM relational_slots
          WHERE subject_entity_id = ? AND slot_key = ?
        `,
      )
      .get(subjectEntityId, slotKey.trim()) as Record<string, unknown> | undefined;

    return row === undefined ? null : mapRelationalSlotRow(row);
  }

  list(options: RelationalSlotListOptions = {}): RelationalSlot[] {
    const filters: string[] = [];
    const values: unknown[] = [];

    if (options.subjectEntityId !== undefined) {
      filters.push("subject_entity_id = ?");
      values.push(options.subjectEntityId);
    }

    if (options.states !== undefined && options.states.length > 0) {
      for (const state of options.states) {
        relationalSlotStateSchema.parse(state);
      }

      filters.push(`state IN (${options.states.map(() => "?").join(", ")})`);
      values.push(...options.states);
    }

    const limit = options.limit ?? 100;
    const whereClause = filters.length === 0 ? "" : `WHERE ${filters.join(" AND ")}`;
    const rows = this.db
      .prepare(
        `
          SELECT *
          FROM relational_slots
          ${whereClause}
          ORDER BY updated_at DESC, id ASC
          LIMIT ?
        `,
      )
      .all(...values, limit) as Record<string, unknown>[];

    return rows.map((row) => mapRelationalSlotRow(row));
  }

  listConstrained(options: Omit<RelationalSlotListOptions, "states"> = {}): RelationalSlot[] {
    return this.list({
      ...options,
      states: ["contested", "quarantined"],
    });
  }

  countByState(): RelationalSlotCountByState {
    const counts = Object.fromEntries(
      RELATIONAL_SLOT_STATES.map((state) => [state, 0]),
    ) as RelationalSlotCountByState;
    const rows = this.db
      .prepare(
        `
          SELECT state, COUNT(*) AS count
          FROM relational_slots
          GROUP BY state
        `,
      )
      .all() as Array<{ state: string; count: number }>;

    for (const row of rows) {
      const state = relationalSlotStateSchema.parse(row.state);
      counts[state] = Number(row.count);
    }

    return counts;
  }

  applyAssertion(assertion: RelationalSlotAssertion): RelationalSlotApplyResult {
    const normalized = relationalSlotAssertionSchema.parse({
      ...assertion,
      slot_key: assertion.slot_key.trim(),
      asserted_value: assertion.asserted_value.trim(),
    });
    const parsed = relationalSlotAssertionSchema.parse({
      ...normalized,
      source_stream_entry_ids: uniqueStreamEntryIds(normalized.source_stream_entry_ids),
    });

    return this.runSlotWrite(() => {
      const current = this.findBySubjectAndKey(parsed.subject_entity_id, parsed.slot_key);
      const nowMs = this.clock.now();
      const assertionNameProvenance = nameProvenanceForAssertion(
        parsed.confirmation,
        parsed.name_provenance,
      );

      if (current === null || current.state === "revoked") {
        const retiredIds = current === null ? [] : allRetiredEvidenceIds(current);
        const retiredEvidence = new Set(retiredIds);
        const evidence = parsed.source_stream_entry_ids.filter((id) => !retiredEvidence.has(id));
        if (current !== null && evidence.length === 0) return buildResult(current, current);

        const slot = relationalSlotSchema.parse({
          id: current?.id ?? createRelationalSlotId(),
          subject_entity_id: parsed.subject_entity_id,
          slot_key: parsed.slot_key,
          value: parsed.asserted_value,
          state: parsed.confirmation === "assistant_seeded" ? "quarantined" : "established",
          evidence_stream_entry_ids: evidence,
          contradicted_by_stream_entry_ids: [],
          retired_evidence_stream_entry_ids: retiredIds,
          alternate_values: [],
          name_provenance: assertionNameProvenance,
          created_at: current?.created_at ?? nowMs,
          updated_at: nowMs,
        });

        this.upsert(slot);
        return buildResult(current, slot);
      }

      const retiredEvidence = new Set(current.retired_evidence_stream_entry_ids ?? []);
      const sourceEvidence =
        retiredEvidence.size === 0
          ? parsed.source_stream_entry_ids
          : parsed.source_stream_entry_ids.filter((id) => !retiredEvidence.has(id));
      if (sourceEvidence.length === 0) {
        return buildResult(current, current);
      }

      let next = current;

      if (parsed.asserted_value === current.value) {
        next = relationalSlotSchema.parse({
          ...current,
          state: parsed.confirmation === "explicit" ? "established" : current.state,
          name_provenance: strongerNameProvenance(current.name_provenance, assertionNameProvenance),
          evidence_stream_entry_ids: uniqueStreamEntryIds([
            ...current.evidence_stream_entry_ids,
            ...sourceEvidence,
          ]),
          updated_at: nowMs,
        });
      } else {
        if (parsed.confirmation === "explicit") {
          const promotedEvidence = uniqueStreamEntryIds([
            ...alternateEvidenceForValue(current.alternate_values, parsed.asserted_value),
            ...sourceEvidence,
          ]);
          const alternateValues = addAlternateValue(
            removeAlternateValue(current.alternate_values, parsed.asserted_value),
            current.value,
            current.evidence_stream_entry_ids,
          );
          next = relationalSlotSchema.parse({
            ...current,
            value: parsed.asserted_value,
            state: "established",
            evidence_stream_entry_ids: promotedEvidence,
            alternate_values: alternateValues,
            name_provenance: assertionNameProvenance,
            contradicted_by_stream_entry_ids: uniqueStreamEntryIds([
              ...current.contradicted_by_stream_entry_ids,
              ...sourceEvidence,
            ]),
            updated_at: nowMs,
          });
          this.upsert(next);
          return buildResult(current, next);
        }

        const alternateValues = addAlternateValue(
          current.alternate_values,
          parsed.asserted_value,
          sourceEvidence,
        );
        const candidate = relationalSlotSchema.parse({
          ...current,
          state:
            parsed.confirmation === "assistant_seeded"
              ? "quarantined"
              : current.state === "established"
                ? "contested"
                : current.state,
          name_provenance: strongerNameProvenance(current.name_provenance, assertionNameProvenance),
          alternate_values: alternateValues,
          contradicted_by_stream_entry_ids: uniqueStreamEntryIds([
            ...current.contradicted_by_stream_entry_ids,
            ...sourceEvidence,
          ]),
          updated_at: nowMs,
        });
        next = relationalSlotSchema.parse({
          ...candidate,
          state: distinctValueCount(candidate) >= 3 ? "quarantined" : candidate.state,
        });
      }

      this.upsert(next);
      return buildResult(current, next);
    });
  }

  applyNegation(negation: RelationalSlotNegation): RelationalSlotApplyResult | null {
    const parsed = relationalSlotNegationSchema.parse({
      ...negation,
      slot_key: negation.slot_key.trim(),
      rejected_value: negation.rejected_value?.trim() ?? null,
      source_stream_entry_ids: uniqueStreamEntryIds(negation.source_stream_entry_ids),
    });

    return this.runSlotWrite(() => {
      const current = this.findBySubjectAndKey(parsed.subject_entity_id, parsed.slot_key);

      if (current === null || current.state === "revoked") {
        return null;
      }

      const retiredEvidence = new Set(current.retired_evidence_stream_entry_ids ?? []);
      const sourceEvidence =
        retiredEvidence.size === 0
          ? parsed.source_stream_entry_ids
          : parsed.source_stream_entry_ids.filter((id) => !retiredEvidence.has(id));
      if (sourceEvidence.length === 0) {
        return null;
      }

      if (parsed.rejected_value !== null && !hasKnownValue(current, parsed.rejected_value)) {
        return null;
      }

      const next = relationalSlotSchema.parse({
        ...current,
        state: containsState(RELATIONAL_SLOT_STATES, current.state) ? "quarantined" : current.state,
        contradicted_by_stream_entry_ids: uniqueStreamEntryIds([
          ...current.contradicted_by_stream_entry_ids,
          ...sourceEvidence,
        ]),
        updated_at: this.clock.now(),
      });

      this.upsert(next);
      return buildResult(current, next);
    });
  }

  restore(slot: RelationalSlot): RelationalSlot {
    const parsed = relationalSlotSchema.parse(slot);
    this.runSlotWrite(() => {
      this.upsert(parsed);
    });
    return parsed;
  }

  setState(id: RelationalSlotId | string, state: RelationalSlotState): RelationalSlot | null {
    const slotId = typeof id === "string" ? parseRelationalSlotId(id) : id;
    const current = this.get(slotId);

    if (current === null) {
      return null;
    }

    const next = relationalSlotSchema.parse({
      ...current,
      state,
      retired_evidence_stream_entry_ids:
        state === "revoked"
          ? allRetiredEvidenceIds(current)
          : (current.retired_evidence_stream_entry_ids ?? []),
      updated_at: this.clock.now(),
    });
    this.upsert(next);
    return next;
  }
}

export { neutralPhraseForSlotKey };
