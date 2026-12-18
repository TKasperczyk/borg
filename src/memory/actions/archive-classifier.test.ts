import { describe, expect, it } from "vitest";

import { classifyActionArchiveCandidate } from "./archive-classifier.js";

describe("scheduled action inactivity", () => {
  const archiveAfterTurns = 20;

  it.each([
    { state: "scheduled" as const, scheduled_at: 1_000 },
    { state: "scheduled" as const, scheduled_at: null },
    { state: "committed_to_do" as const, scheduled_at: 1_000 },
  ])(
    "ages $state rows with scheduled_at=$scheduled_at on the inactive-turn boundary",
    (schedule) => {
      const action = {
        ...schedule,
        actor: "user" as const,
        audience_entity_id: null,
        last_referenced_turn_counter: 99,
        last_referenced_turn_global: 10,
      };
      expect(
        classifyActionArchiveCandidate(action, {
          countInactiveTurns: () => archiveAfterTurns - 1,
          archiveAfterTurns,
        }),
      ).toEqual({
        status: "skipped",
        reason: "below_inactive_threshold",
        inactiveTurns: archiveAfterTurns - 1,
      });
      expect(
        classifyActionArchiveCandidate(action, {
          countInactiveTurns: () => archiveAfterTurns,
          archiveAfterTurns,
        }),
      ).toEqual({
        status: "eligible",
        inactiveTurns: archiveAfterTurns,
      });
    },
  );

  it("reports a missing global reference even when a session-local reference exists", () => {
    const action = {
      actor: "user" as const,
      audience_entity_id: null,
      last_referenced_turn_counter: 1,
      last_referenced_turn_global: null,
    };
    expect(
      classifyActionArchiveCandidate(action, {
        countInactiveTurns: () => archiveAfterTurns,
        archiveAfterTurns,
      }),
    ).toEqual({ status: "skipped", reason: "missing_reference_turn" });
  });
});
