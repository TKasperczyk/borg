import { describe, expect, it, vi } from "vitest";

import { openDatabase } from "../../storage/sqlite/index.js";
import { ManualClock } from "../../util/clock.js";
import { createEntityId, createStreamEntryId } from "../../util/ids.js";
import { relationalSlotMigrations } from "./migrations.js";
import { RelationalSlotRepository } from "./repository.js";

describe("relational slot repository", () => {
  it("keeps a revoked slot revoked when only alternate evidence is replayed", () => {
    const db = openDatabase(":memory:", { migrations: relationalSlotMigrations });
    const repo = new RelationalSlotRepository({ db, clock: new ManualClock(1_000) });
    const original = {
      subject_entity_id: createEntityId(),
      slot_key: "flight.seat",
      asserted_value: "Window",
      source_stream_entry_ids: [createStreamEntryId()],
    };

    try {
      const { slot } = repo.applyAssertion(original);
      repo.applyAssertion({
        ...original,
        asserted_value: "Aisle",
        source_stream_entry_ids: [createStreamEntryId()],
        confirmation: "explicit",
      });
      const revoked = repo.setState(slot.id, "revoked");
      expect(revoked?.alternate_values).toEqual([
        {
          value: original.asserted_value,
          evidence_stream_entry_ids: original.source_stream_entry_ids,
        },
      ]);
      expect(repo.applyAssertion(original).slot).toEqual(revoked);
    } finally {
      db.close();
    }
  });

  it("uses only fresh evidence when re-establishing a revoked slot", () => {
    const db = openDatabase(":memory:", { migrations: relationalSlotMigrations });
    const repo = new RelationalSlotRepository({ db, clock: new ManualClock(1_000) });
    const first = createStreamEntryId();
    const second = createStreamEntryId();
    const original = {
      subject_entity_id: createEntityId(),
      slot_key: "flight.seat",
      asserted_value: "Window",
      source_stream_entry_ids: [first],
    };

    try {
      const { slot } = repo.applyAssertion(original);
      const revoked = repo.setState(slot.id, "revoked");
      expect(repo.applyAssertion({ ...original, confirmation: "explicit" }).slot).toEqual(revoked);
      expect(
        repo.applyNegation({
          subject_entity_id: original.subject_entity_id,
          slot_key: original.slot_key,
          rejected_value: original.asserted_value,
          source_stream_entry_ids: [first],
        }),
      ).toBeNull();
      expect(
        repo.applyAssertion({
          ...original,
          asserted_value: "Aisle",
          source_stream_entry_ids: [first, second],
        }).slot,
      ).toMatchObject({
        id: slot.id,
        state: "established",
        value: "Aisle",
        evidence_stream_entry_ids: [second],
        retired_evidence_stream_entry_ids: [first],
        alternate_values: [],
        contradicted_by_stream_entry_ids: [],
      });
    } finally {
      db.close();
    }
  });

  it("carries retired evidence across revocations and re-establishes on fresh plain assertions", () => {
    const db = openDatabase(":memory:", { migrations: relationalSlotMigrations });
    const repo = new RelationalSlotRepository({ db, clock: new ManualClock(1_000) });
    const subject = createEntityId();
    const first = createStreamEntryId();
    const second = createStreamEntryId();
    const third = createStreamEntryId();

    try {
      const { slot } = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "flight.seat",
        asserted_value: "Window",
        source_stream_entry_ids: [first],
      });
      repo.setState(slot.id, "revoked");

      // Re-establishing with a plain user assertion and fresh evidence succeeds, carrying `first` as retired.
      const reestablished = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "flight.seat",
        asserted_value: "Window",
        source_stream_entry_ids: [second],
      }).slot;
      expect(reestablished).toMatchObject({
        id: slot.id,
        state: "established",
        value: "Window",
        evidence_stream_entry_ids: [second],
        retired_evidence_stream_entry_ids: [first],
      });

      // Replaying first-generation evidence (even explicit or negation) cannot alter the active slot.
      expect(
        repo.applyAssertion({
          subject_entity_id: subject,
          slot_key: "flight.seat",
          asserted_value: "Aisle",
          source_stream_entry_ids: [first],
          confirmation: "explicit",
        }).slot,
      ).toEqual(reestablished);
      expect(
        repo.applyNegation({
          subject_entity_id: subject,
          slot_key: "flight.seat",
          rejected_value: "Window",
          source_stream_entry_ids: [first],
        }),
      ).toBeNull();

      // Revoking a second time retires `second` alongside `first`, so replaying `first` still stays revoked.
      const revokedAgain = repo.setState(slot.id, "revoked");
      expect(revokedAgain?.retired_evidence_stream_entry_ids).toEqual([first, second]);
      expect(
        repo.applyAssertion({
          subject_entity_id: subject,
          slot_key: "flight.seat",
          asserted_value: "Window",
          source_stream_entry_ids: [first],
        }).slot,
      ).toEqual(revokedAgain);

      // Fresh third-generation evidence can still re-establish the slot cleanly.
      expect(
        repo.applyAssertion({
          subject_entity_id: subject,
          slot_key: "flight.seat",
          asserted_value: "Exit row",
          source_stream_entry_ids: [third],
        }).slot,
      ).toMatchObject({
        id: slot.id,
        state: "established",
        value: "Exit row",
        evidence_stream_entry_ids: [third],
        retired_evidence_stream_entry_ids: [first, second],
      });
    } finally {
      db.close();
    }
  });

  it("establishes slots and quarantines on the third distinct value", () => {
    const db = openDatabase(":memory:", {
      migrations: relationalSlotMigrations,
    });
    const clock = new ManualClock(1_000);
    const repo = new RelationalSlotRepository({ db, clock });
    const subject = createEntityId();
    const first = createStreamEntryId();
    const second = createStreamEntryId();
    const third = createStreamEntryId();

    try {
      const established = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Sarah",
        source_stream_entry_ids: [first],
      });
      clock.advance(10);
      const contested = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Maya",
        source_stream_entry_ids: [second],
      });
      clock.advance(10);
      const quarantined = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Clara",
        source_stream_entry_ids: [third],
      });

      expect(established.slot).toMatchObject({
        value: "Sarah",
        state: "established",
        evidence_stream_entry_ids: [first],
      });
      expect(contested.slot).toMatchObject({
        value: "Sarah",
        state: "contested",
        contradicted_by_stream_entry_ids: [second],
      });
      expect(contested.slot.alternate_values).toEqual([
        {
          value: "Maya",
          evidence_stream_entry_ids: [second],
        },
      ]);
      expect(quarantined.slot.state).toBe("quarantined");
      expect(quarantined.values_to_neutralize).toEqual(["Sarah", "Maya", "Clara"]);
      expect(repo.listConstrained()).toEqual([quarantined.slot]);
    } finally {
      db.close();
    }
  });

  it("quarantines a matching slot negation", () => {
    const db = openDatabase(":memory:", {
      migrations: relationalSlotMigrations,
    });
    const repo = new RelationalSlotRepository({ db, clock: new ManualClock(1_000) });
    const subject = createEntityId();
    const assertionEntry = createStreamEntryId();
    const negationEntry = createStreamEntryId();

    try {
      repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Sarah",
        source_stream_entry_ids: [assertionEntry],
      });
      const result = repo.applyNegation({
        subject_entity_id: subject,
        slot_key: "partner.name",
        rejected_value: "Sarah",
        source_stream_entry_ids: [negationEntry],
      });

      expect(result?.slot.state).toBe("quarantined");
      expect(result?.slot.contradicted_by_stream_entry_ids).toEqual([negationEntry]);
      expect(result?.neutral_phrase).toBe("your partner");
    } finally {
      db.close();
    }
  });

  it("derives the neutral phrase structurally from the slot-key category", () => {
    const db = openDatabase(":memory:", {
      migrations: relationalSlotMigrations,
    });
    const repo = new RelationalSlotRepository({ db, clock: new ManualClock(1_000) });
    const subject = createEntityId();
    const assertionEntry = createStreamEntryId();
    const negationEntry = createStreamEntryId();

    try {
      repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "spouse.name",
        asserted_value: "Robin",
        source_stream_entry_ids: [assertionEntry],
      });
      const result = repo.applyNegation({
        subject_entity_id: subject,
        slot_key: "spouse.name",
        rejected_value: "Robin",
        source_stream_entry_ids: [negationEntry],
      });

      expect(result?.slot.state).toBe("quarantined");
      expect(result?.neutral_phrase).toBe("your spouse");
    } finally {
      db.close();
    }
  });

  it("promotes an explicit different-value assertion and preserves the prior value as an alternate", () => {
    const db = openDatabase(":memory:", {
      migrations: relationalSlotMigrations,
    });
    const clock = new ManualClock(1_000);
    const repo = new RelationalSlotRepository({ db, clock });
    const subject = createEntityId();
    const first = createStreamEntryId();
    const second = createStreamEntryId();

    try {
      repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Sarah",
        source_stream_entry_ids: [first],
      });
      clock.advance(10);
      const promoted = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Maya",
        source_stream_entry_ids: [second],
        confirmation: "explicit",
      });

      expect(promoted.slot).toMatchObject({
        value: "Maya",
        state: "established",
        evidence_stream_entry_ids: [second],
        contradicted_by_stream_entry_ids: [second],
      });
      expect(promoted.slot.alternate_values).toEqual([
        {
          value: "Sarah",
          evidence_stream_entry_ids: [first],
        },
      ]);
      expect(repo.findBySubjectAndKey(subject, "partner.name")).toEqual(promoted.slot);
    } finally {
      db.close();
    }
  });

  it("rereads slots inside the write transaction before conflicting assertions", () => {
    const db = openDatabase(":memory:", {
      migrations: relationalSlotMigrations,
    });
    const clock = new ManualClock(1_000);
    const repo = new RelationalSlotRepository({ db, clock });
    const subject = createEntityId();
    const first = createStreamEntryId();
    const second = createStreamEntryId();
    const third = createStreamEntryId();

    try {
      repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Sarah",
        source_stream_entry_ids: [first],
      });
      const staleEstablished = repo.findBySubjectAndKey(subject, "partner.name");

      expect(staleEstablished).not.toBeNull();

      repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Maya",
        source_stream_entry_ids: [second],
      });

      const originalFindBySubjectAndKey = repo.findBySubjectAndKey.bind(repo);
      const findSpy = vi
        .spyOn(repo, "findBySubjectAndKey")
        .mockImplementation((subjectEntityId, slotKey) =>
          db.raw.inTransaction
            ? originalFindBySubjectAndKey(subjectEntityId, slotKey)
            : staleEstablished,
        );
      clock.advance(10);
      const quarantined = repo.applyAssertion({
        subject_entity_id: subject,
        slot_key: "partner.name",
        asserted_value: "Clara",
        source_stream_entry_ids: [third],
      });

      expect(findSpy).toHaveBeenCalled();
      expect(quarantined.slot.state).toBe("quarantined");
      expect(quarantined.values_to_neutralize).toEqual(["Sarah", "Maya", "Clara"]);
    } finally {
      db.close();
    }
  });
});
