import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { commitmentMigrations, EntityRepository } from "../commitments/index.js";
import { sessionMigrations, SessionsRepository } from "../../sessions/index.js";
import { composeMigrations, openDatabase } from "../../storage/sqlite/index.js";
import { FixedClock } from "../../util/clock.js";
import {
  createEntityId,
  createSessionId,
  createStreamEntryId,
  type ActivityEventId,
  type SessionId,
  type StreamEntryId,
} from "../../util/ids.js";
import { activityMigrations } from "./migrations.js";
import { selectCounterpartLastContacts } from "./projection.js";
import { ActivityRepository } from "./repository.js";
import type { ActivityEventKind } from "./types.js";

const tempDirs: string[] = [];

afterEach(() => {
  for (const tempDir of tempDirs.splice(0)) {
    rmSync(tempDir, { recursive: true, force: true });
  }
});

describe("ActivityRepository", () => {
  it("round-trips activity events and keeps source/kind writes idempotent", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: activityMigrations,
    });
    const repository = new ActivityRepository({
      db,
      clock: new FixedClock(2_000),
    });
    const sessionId = createSessionId();
    const speakerEntityId = createEntityId();
    const audienceEntityId = createEntityId();
    const sourceStreamEntryId = createStreamEntryId();

    const created = repository.record({
      kind: "user_contact",
      occurredAt: 1_000,
      sessionId,
      turnId: "turn-1",
      speakerEntityId,
      actorEntityId: speakerEntityId,
      audienceEntityId,
      participantEntityIds: [speakerEntityId, audienceEntityId, speakerEntityId],
      sourceStreamEntryIds: [sourceStreamEntryId],
    });
    const updated = repository.record({
      kind: "user_contact",
      occurredAt: 1_500,
      sessionId,
      turnId: "turn-1",
      speakerEntityId,
      actorEntityId: speakerEntityId,
      audienceEntityId,
      participantEntityIds: [audienceEntityId, speakerEntityId],
      sourceStreamEntryIds: [sourceStreamEntryId],
      status: "inactive",
      now: 3_000,
    });

    expect(repository.get(created.id as ActivityEventId)).toEqual(updated);
    expect(updated).toMatchObject({
      id: created.id,
      kind: "user_contact",
      occurred_at: 1_500,
      session_id: sessionId,
      turn_id: "turn-1",
      speaker_entity_id: speakerEntityId,
      actor_entity_id: speakerEntityId,
      audience_entity_id: audienceEntityId,
      participant_entity_ids: [audienceEntityId, speakerEntityId],
      source_stream_entry_ids: [sourceStreamEntryId],
      status: "inactive",
      created_at: 2_000,
      updated_at: 3_000,
    });
    expect(db.prepare("SELECT COUNT(*) AS count FROM activity_events").get()).toEqual({
      count: 1,
    });

    db.close();
  });

  it("lists cross-audience activity independently of observed membership, with an optional owner pass", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-visible-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(sessionMigrations, activityMigrations, commitmentMigrations),
    });
    const clock = new FixedClock(10_000);
    const entities = new EntityRepository({ db, clock });
    const sessions = new SessionsRepository({ db, clock });
    const repository = new ActivityRepository({ db, clock });
    const alice = entities.resolve("Alice", { kind: "person" });
    const bob = entities.resolve("Bob", { kind: "person" });
    const self = entities.ensureSelf("Borg").id;
    const group = entities.resolve("AI Ninjas", { kind: "group" });
    const unobservedGroup = entities.resolve("Hidden Group", { kind: "group" });
    const currentSessionId = createSessionId();
    const groupSessionId = createSessionId();
    const otherSourceGroupSessionId = createSessionId();
    const hiddenGroupSessionId = createSessionId();
    const bobSessionId = createSessionId();

    for (const input of [
      {
        session_id: currentSessionId,
        label: "Alice current",
        audience_label: "Alice",
        audience_entity_id: alice,
        conversation_kind: "dm" as const,
      },
      {
        session_id: groupSessionId,
        label: "AI Ninjas",
        audience_label: "AI Ninjas",
        audience_entity_id: group,
        conversation_kind: "thread" as const,
      },
      {
        session_id: otherSourceGroupSessionId,
        label: "AI Ninjas elsewhere",
        audience_label: "AI Ninjas",
        audience_entity_id: group,
        conversation_kind: "channel" as const,
        source_type: "botarena",
      },
      {
        session_id: hiddenGroupSessionId,
        label: "Hidden Group",
        audience_label: "Hidden Group",
        audience_entity_id: unobservedGroup,
        conversation_kind: "thread" as const,
      },
      {
        session_id: bobSessionId,
        label: "Bob private",
        audience_label: "Bob",
        audience_entity_id: bob,
        conversation_kind: "dm" as const,
      },
    ]) {
      sessions.ensure({
        ...input,
        source_type: input.source_type ?? "team_agent",
        audience_role: "participant",
        status: "active",
        created_at: 1_000,
        last_activity_at: 9_000,
      });
    }

    repository.record({
      kind: "user_contact",
      occurredAt: 2_000,
      sessionId: groupSessionId,
      speakerEntityId: alice,
      actorEntityId: alice,
      audienceEntityId: group,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "borg_replied",
      occurredAt: 4_000,
      sessionId: groupSessionId,
      speakerEntityId: self,
      actorEntityId: self,
      audienceEntityId: group,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: 4_500,
      sessionId: otherSourceGroupSessionId,
      speakerEntityId: alice,
      actorEntityId: alice,
      audienceEntityId: group,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: 5_000,
      sessionId: hiddenGroupSessionId,
      speakerEntityId: bob,
      actorEntityId: bob,
      audienceEntityId: unobservedGroup,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: 6_000,
      sessionId: bobSessionId,
      speakerEntityId: bob,
      actorEntityId: bob,
      audienceEntityId: bob,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: 7_000,
      sessionId: currentSessionId,
      speakerEntityId: alice,
      actorEntityId: alice,
      audienceEntityId: alice,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "borg_replied",
      occurredAt: 6_500,
      sessionId: bobSessionId,
      speakerEntityId: self,
      actorEntityId: self,
      audienceEntityId: bob,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: 8_000,
      sessionId: hiddenGroupSessionId,
      speakerEntityId: alice,
      actorEntityId: alice,
      audienceEntityId: unobservedGroup,
      status: "inactive",
      sourceStreamEntryIds: [createStreamEntryId()],
    });

    expect(repository.listObservedGroupAudienceEntityIdsForSpeaker(alice)).toEqual([group]);
    expect(
      repository.listRecentOtherActiveSessionEvents({
        currentSessionId,
        sinceMs: 1_500,
        limit: 12,
      }),
    ).toEqual([
      expect.objectContaining({
        kind: "user_contact",
        sessionId: bobSessionId,
        audienceEntityId: bob,
        participantLabel: "Bob",
      }),
      expect.objectContaining({
        kind: "user_contact",
        sessionId: hiddenGroupSessionId,
        audienceEntityId: unobservedGroup,
      }),
      expect.objectContaining({
        kind: "user_contact",
        occurredAt: 4_500,
        sessionId: otherSourceGroupSessionId,
        audienceEntityId: group,
        conversationKind: "channel",
        conversationName: "AI Ninjas",
        participantLabel: "Alice",
      }),
      expect.objectContaining({
        kind: "user_contact",
        occurredAt: 2_000,
        sessionId: groupSessionId,
        participantLabel: "Alice",
      }),
      expect.objectContaining({ kind: "borg_replied", sessionId: bobSessionId }),
      expect.objectContaining({
        kind: "borg_replied",
        occurredAt: 4_000,
        sessionId: groupSessionId,
        audienceEntityId: group,
        conversationKind: "thread",
        conversationName: "AI Ninjas",
        participantLabel: "Borg",
      }),
    ]);
    expect(
      repository.listRecentOtherActiveSessionEvents({
        currentSessionId,
        sinceMs: 1_500,
        limit: 12,
        kinds: ["borg_replied"],
      }),
    ).toEqual([
      expect.objectContaining({ kind: "borg_replied", sessionId: bobSessionId }),
      expect.objectContaining({
        kind: "borg_replied",
        occurredAt: 4_000,
        sessionId: groupSessionId,
        audienceEntityId: group,
      }),
    ]);
    expect(
      repository.listRecentOtherActiveSessionEvents({
        currentSessionId,
        sinceMs: 1_500,
        limit: 12,
        kinds: [],
      }),
    ).toEqual([]);
    expect(
      repository.listRecentOtherActiveSessionEvents({
        currentSessionId,
        sinceMs: 5_500,
        limit: 1,
      }),
    ).toEqual([expect.objectContaining({ kind: "user_contact", sessionId: bobSessionId })]);
    expect(
      repository.listRecentOtherActiveSessionEvents({
        currentSessionId,
        sinceMs: 5_500,
        limit: 1,
        kinds: ["borg_replied"],
      }),
    ).toEqual([expect.objectContaining({ kind: "borg_replied", sessionId: bobSessionId })]);

    db.close();
  });

  it("reads each counterpart's last message both ways across sessions, as of a time", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-contacts-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(activityMigrations, commitmentMigrations),
    });
    const clock = new FixedClock(10_000);
    const entities = new EntityRepository({ db, clock });
    const repository = new ActivityRepository({ db, clock, entityRepository: entities });
    const self = entities.ensureSelf("Borg").id;
    const peer = entities.resolve("Peer", { kind: "person" });
    const alice = entities.resolve("Alice", { kind: "person" });
    const aliceAlias = entities.resolve("Alice alias", { kind: "person" });
    entities.merge(aliceAlias, alice);
    const bob = entities.resolve("Bob", { kind: "person" });
    const room = entities.resolve("Room", { kind: "group" });
    const owner = entities.resolve("Owner", { kind: "person" });
    const operator = entities.resolve("Operator", { kind: "person" });
    const dmSessionId = createSessionId();
    const ownerSessionId = createSessionId();
    const roomSessionId = createSessionId();
    const sourceIds = new Map<string, readonly StreamEntryId[]>();
    const record = (
      kind: ActivityEventKind,
      occurredAt: number,
      sessionId: typeof dmSessionId,
      audienceEntityId: typeof peer,
      participantEntityIds: readonly (typeof peer)[],
      speakerEntityId: typeof peer | null = null,
      status: "active" | "inactive" = "active",
    ) => {
      const event = repository.record({
        kind,
        occurredAt,
        sessionId,
        turnId: `turn-${occurredAt}`,
        speakerEntityId,
        audienceEntityId,
        participantEntityIds,
        sourceStreamEntryIds: [createStreamEntryId()],
        status,
      });
      sourceIds.set(`${kind}@${occurredAt}`, event.source_stream_entry_ids);
    };

    record("user_contact", 100, dmSessionId, peer, [peer], peer);
    record("borg_replied", 110, dmSessionId, peer, [peer, self]);
    record("turn_completed", 110, dmSessionId, peer, [peer, self]);
    record("user_contact", 120, dmSessionId, peer, [peer], peer);
    record("turn_completed", 130, dmSessionId, peer, [peer]);
    record("user_contact", 140, dmSessionId, peer, [peer], peer, "inactive");
    record("user_contact", 200, roomSessionId, room, [aliceAlias, room], aliceAlias);
    record("borg_replied", 210, roomSessionId, room, [aliceAlias, room]);
    record("turn_completed", 210, roomSessionId, room, [aliceAlias, room]);
    record("user_contact", 220, roomSessionId, room, [bob, room], bob);
    record("turn_completed", 230, roomSessionId, room, [bob, room]);
    record("borg_replied", 240, roomSessionId, room, [room]);
    record("turn_completed", 240, roomSessionId, room, [room]);
    record("user_contact", 300, ownerSessionId, owner, [owner], owner);
    record("borg_replied", 310, ownerSessionId, owner, [owner]);
    record("user_contact", 320, ownerSessionId, owner, [operator, owner], operator);
    record("borg_replied", 330, ownerSessionId, owner, [operator, owner]);
    record("user_contact", 900, dmSessionId, peer, [peer], peer);

    const contacts = selectCounterpartLastContacts(
      repository.listCounterpartContactMarks({ untilMs: 800 }),
    );
    const markOf =
      (kind: ActivityEventKind) =>
      (occurredAt: number, sessionId: typeof dmSessionId, audience: typeof peer) => ({
        occurredAt,
        sessionId,
        audienceEntityId: audience,
        sourceStreamEntryIds: sourceIds.get(`${kind}@${occurredAt}`),
      });
    const theirs = markOf("user_contact");
    const mine = markOf("borg_replied");
    const turn = markOf("turn_completed");

    expect(contacts.map((contact) => contact.entityId)).toEqual([
      operator,
      owner,
      room,
      bob,
      alice,
      peer,
    ]);
    // A reply that answered someone else in the owner's session is credited to that sender only.
    expect(contacts.find((contact) => contact.entityId === owner)).toMatchObject({
      theirLastMessage: theirs(300, ownerSessionId, owner),
      myLastMessage: mine(310, ownerSessionId, owner),
    });
    expect(contacts.find((contact) => contact.entityId === operator)).toMatchObject({
      theirLastMessage: theirs(320, ownerSessionId, owner),
      myLastMessage: mine(330, ownerSessionId, owner),
    });
    expect(contacts.find((contact) => contact.entityId === peer)).toEqual({
      entityId: peer,
      displayName: "Peer",
      theirLastMessage: theirs(120, dmSessionId, peer),
      myLastMessage: mine(110, dmSessionId, peer),
      myLaterTurnWithoutReply: turn(130, dmSessionId, peer),
      disclosureLabel: {
        disclosureClass: "self_private",
        originAudienceEntityIds: [peer],
        privateToEntityIds: [peer],
        publicToEntityIds: [],
      },
    });
    expect(contacts.find((contact) => contact.entityId === alice)).toMatchObject({
      displayName: "Alice",
      theirLastMessage: theirs(200, roomSessionId, room),
      myLastMessage: mine(210, roomSessionId, room),
      myLaterTurnWithoutReply: null,
    });
    expect(contacts.find((contact) => contact.entityId === bob)).toMatchObject({
      theirLastMessage: theirs(220, roomSessionId, room),
      myLastMessage: null,
      myLaterTurnWithoutReply: turn(230, roomSessionId, room),
    });
    // The room is credited only with the message I started there, not with replies to its members.
    expect(contacts.find((contact) => contact.entityId === room)).toMatchObject({
      theirLastMessage: null,
      myLastMessage: mine(240, roomSessionId, room),
      myLaterTurnWithoutReply: null,
    });
    expect(
      selectCounterpartLastContacts(
        repository.listCounterpartContactMarks({ untilMs: 1_000 }),
      ).find((contact) => contact.entityId === peer)?.theirLastMessage,
    ).toEqual(theirs(900, dmSessionId, peer));

    db.close();
  });

  it("takes a contact mark's session and source record from the latest event in its group", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-contact-sources-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(activityMigrations, commitmentMigrations),
    });
    const clock = new FixedClock(10_000);
    const entities = new EntityRepository({ db, clock });
    const repository = new ActivityRepository({ db, clock, entityRepository: entities });
    const self = entities.ensureSelf("Borg").id;
    const silent = entities.resolve("Silent", { kind: "person" });
    const answered = entities.resolve("Answered", { kind: "person" });
    const record = (
      kind: ActivityEventKind,
      occurredAt: number,
      audienceEntityId: typeof silent,
      sessionId: SessionId,
      sourceStreamEntryId: StreamEntryId,
    ) =>
      repository.record({
        kind,
        occurredAt,
        sessionId,
        turnId: `turn-${occurredAt}`,
        speakerEntityId: null,
        audienceEntityId,
        participantEntityIds: [audienceEntityId, self],
        sourceStreamEntryIds: [sourceStreamEntryId],
      });
    const event = (occurredAt: number) => ({
      occurredAt,
      sessionId: createSessionId(),
      sourceStreamEntryId: createStreamEntryId(),
    });
    // Three turns in one group (same kind, participants and audience), each in its own session.
    // The latest is written between the other two, so neither the first nor the last row written
    // holds it.
    const earliest = event(100);
    const latest = event(300);
    const middle = event(200);
    const reply = event(400);

    record("borg_replied", 50, silent, earliest.sessionId, createStreamEntryId());
    for (const turn of [earliest, latest, middle]) {
      record("turn_completed", turn.occurredAt, silent, turn.sessionId, turn.sourceStreamEntryId);
    }
    record("borg_replied", 400, answered, reply.sessionId, reply.sourceStreamEntryId);
    record("turn_completed", 400, answered, reply.sessionId, reply.sourceStreamEntryId);

    const marks = repository.listCounterpartContactMarks({ untilMs: 1_000 });
    const latestTurn = {
      occurredAt: latest.occurredAt,
      sessionId: latest.sessionId,
      audienceEntityId: silent,
      sourceStreamEntryIds: [latest.sourceStreamEntryId],
    };
    const contacts = selectCounterpartLastContacts(marks);

    expect(marks.find((marked) => marked.entityId === silent)?.lastTurn).toEqual(latestTurn);
    expect(
      contacts.find((contact) => contact.entityId === silent)?.myLaterTurnWithoutReply,
    ).toEqual(latestTurn);
    // A last turn that posted a reply is not a later turn without one, so it carries no record.
    expect(contacts.find((contact) => contact.entityId === answered)).toMatchObject({
      myLastMessage: {
        occurredAt: reply.occurredAt,
        sessionId: reply.sessionId,
        sourceStreamEntryIds: [reply.sourceStreamEntryId],
      },
      myLaterTurnWithoutReply: null,
    });

    db.close();
  });

  it("lists global recent activity with session source metadata for autobiographical recall", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-autobiographical-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(sessionMigrations, activityMigrations, commitmentMigrations),
    });
    const sessions = new SessionsRepository({
      db,
      clock: new FixedClock(5_000),
    });
    const repository = new ActivityRepository({
      db,
      clock: new FixedClock(5_000),
    });
    const arenaSessionId = createSessionId();
    const oldSessionId = createSessionId();
    const audienceEntityId = createEntityId();
    const recentSourceStreamEntryId = createStreamEntryId();

    sessions.ensure({
      session_id: arenaSessionId,
      source_type: "botarena",
      label: "Arena thread",
      audience_label: "Arena",
      audience_entity_id: audienceEntityId,
      conversation_kind: "thread",
      audience_role: "participant",
      status: "active",
      created_at: 1_000,
      last_activity_at: 4_000,
    });
    sessions.ensure({
      session_id: oldSessionId,
      source_type: "demo",
      label: "Old thread",
      audience_label: "Old",
      conversation_kind: "demo",
      audience_role: "operator",
      status: "active",
      created_at: 1_000,
      last_activity_at: 1_500,
    });
    const recent = repository.record({
      kind: "turn_completed",
      occurredAt: 4_000,
      sessionId: arenaSessionId,
      turnId: "turn-arena",
      audienceEntityId,
      participantEntityIds: [audienceEntityId],
      sourceStreamEntryIds: [recentSourceStreamEntryId],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: 1_500,
      sessionId: oldSessionId,
      turnId: "turn-old",
      sourceStreamEntryIds: [createStreamEntryId()],
    });

    const rows = repository.listRecentGlobalEvents({
      sinceMs: 3_000,
      untilMs: 4_500,
      limit: 10,
    });

    expect(rows).toEqual([
      expect.objectContaining({
        id: recent.id,
        kind: "turn_completed",
        occurredAt: 4_000,
        sessionId: arenaSessionId,
        sessionSourceType: "botarena",
        sessionAudienceRole: "participant",
        sessionLabel: "Arena thread",
        participantLabel: "Arena",
        audienceEntityId,
        participantEntityIds: [audienceEntityId],
        sourceStreamEntryIds: [recentSourceStreamEntryId],
      }),
    ]);

    db.close();
  });

  it("aggregates daily density for other active sessions and returns true latest activity", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-density-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(sessionMigrations, activityMigrations, commitmentMigrations),
    });
    const sessions = new SessionsRepository({
      db,
      clock: new FixedClock(10_000),
    });
    const repository = new ActivityRepository({
      db,
      clock: new FixedClock(10_000),
    });
    const currentSessionId = createSessionId();
    const arenaSessionId = createSessionId();
    const autonomousSessionId = createSessionId();
    const archivedSessionId = createSessionId();
    const audienceEntityId = createEntityId();
    const autonomousAudienceEntityId = createEntityId();
    const firstAt = Date.UTC(2026, 5, 15, 10, 0, 0);
    const secondAt = Date.UTC(2026, 5, 15, 11, 30, 0);
    const latestAt = Date.UTC(2026, 5, 15, 12, 0, 0);

    sessions.ensure({
      session_id: currentSessionId,
      source_type: "demo",
      label: "Current",
      audience_label: "Tom",
      conversation_kind: "demo",
      audience_role: "operator",
      status: "active",
      created_at: firstAt,
      last_activity_at: latestAt,
    });
    sessions.ensure({
      session_id: arenaSessionId,
      source_type: "botarena",
      label: "Arena thread",
      audience_label: "BotArena group",
      audience_entity_id: audienceEntityId,
      conversation_kind: "thread",
      audience_role: "participant",
      status: "active",
      created_at: firstAt,
      last_activity_at: latestAt,
    });
    sessions.ensure({
      session_id: autonomousSessionId,
      source_type: "daemon",
      label: "Autonomous tick",
      audience_label: "Alice",
      audience_entity_id: autonomousAudienceEntityId,
      conversation_kind: "demo",
      audience_role: "participant",
      status: "active",
      created_at: firstAt,
      last_activity_at: latestAt,
    });
    sessions.ensure({
      session_id: archivedSessionId,
      source_type: "demo",
      label: "Archived",
      audience_label: "Archived",
      conversation_kind: "demo",
      audience_role: "participant",
      status: "archived",
      created_at: firstAt,
      last_activity_at: latestAt,
    });

    repository.record({
      kind: "user_contact",
      occurredAt: firstAt,
      sessionId: arenaSessionId,
      turnId: "arena-1",
      audienceEntityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "borg_replied",
      occurredAt: secondAt,
      sessionId: arenaSessionId,
      turnId: "arena-1",
      audienceEntityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: latestAt,
      sessionId: arenaSessionId,
      turnId: "arena-1",
      audienceEntityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: latestAt - 1,
      sessionId: autonomousSessionId,
      turnId: "autonomous-1",
      audienceEntityId: autonomousAudienceEntityId,
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: latestAt + 1,
      sessionId: currentSessionId,
      turnId: "current-1",
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: latestAt + 2,
      sessionId: archivedSessionId,
      turnId: "archived-1",
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: latestAt + 3,
      sessionId: arenaSessionId,
      turnId: "arena-inactive",
      audienceEntityId,
      status: "inactive",
      sourceStreamEntryIds: [createStreamEntryId()],
    });

    expect(
      repository.getMostRecentOtherActiveSessionEventOccurredAt({
        currentSessionId,
        sinceMs: firstAt - 1,
      }),
    ).toBe(latestAt);
    expect(
      repository
        .listRecentOtherActiveSessionEvents({
          currentSessionId,
          sinceMs: firstAt - 1,
          limit: 10,
        })
        .map((row) => row.sessionId),
    ).toEqual([arenaSessionId, arenaSessionId, arenaSessionId]);
    expect(
      repository.listDailyOtherActiveSessionDensity({
        currentSessionId,
        sinceMs: firstAt - 1,
        untilMs: latestAt + 10,
        limit: 10,
      }),
    ).toEqual([
      {
        dayKey: "2026-06-15",
        dayStartMs: Date.UTC(2026, 5, 15),
        sessionId: arenaSessionId,
        sessionLabel: "Arena thread",
        audienceLabel: "BotArena group",
        audienceEntityId,
        eventCount: 3,
        conversationTurnCount: 1,
        kindCounts: {
          userContact: 1,
          borgReplied: 1,
          turnCompleted: 1,
        },
        firstOccurredAt: firstAt,
        lastOccurredAt: latestAt,
      },
    ]);
    expect(
      repository.countOtherActiveSessionConversationTurns({
        currentSessionId,
        sinceMs: firstAt - 1,
        untilMs: latestAt + 10,
      }),
    ).toBe(1);

    db.close();
  });

  it("counts full-window conversational turns inside one capped density day", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-density-flood-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(sessionMigrations, activityMigrations, commitmentMigrations),
    });
    const sessions = new SessionsRepository({
      db,
      clock: new FixedClock(10_000),
    });
    const repository = new ActivityRepository({
      db,
      clock: new FixedClock(10_000),
    });
    const currentSessionId = createSessionId();
    const arenaSessionId = createSessionId();
    const audienceEntityId = createEntityId();
    const firstAt = Date.UTC(2026, 5, 15, 9, 0, 0);

    sessions.ensure({
      session_id: currentSessionId,
      source_type: "demo",
      label: "Current",
      audience_label: "Tom",
      conversation_kind: "demo",
      audience_role: "operator",
      status: "active",
      created_at: firstAt,
      last_activity_at: firstAt,
    });
    sessions.ensure({
      session_id: arenaSessionId,
      source_type: "botarena",
      label: "Arena thread",
      audience_label: "BotArena group",
      audience_entity_id: audienceEntityId,
      conversation_kind: "thread",
      audience_role: "participant",
      status: "active",
      created_at: firstAt,
      last_activity_at: firstAt + 80 * 60_000,
    });

    for (let index = 0; index < 80; index += 1) {
      const occurredAt = firstAt + index * 60_000;
      const turnId = `arena-${index}`;

      repository.record({
        kind: "user_contact",
        occurredAt,
        sessionId: arenaSessionId,
        turnId,
        audienceEntityId,
        sourceStreamEntryIds: [createStreamEntryId()],
      });
      repository.record({
        kind: "borg_replied",
        occurredAt: occurredAt + 10_000,
        sessionId: arenaSessionId,
        turnId,
        audienceEntityId,
        sourceStreamEntryIds: [createStreamEntryId()],
      });
      repository.record({
        kind: "turn_completed",
        occurredAt: occurredAt + 20_000,
        sessionId: arenaSessionId,
        turnId,
        audienceEntityId,
        sourceStreamEntryIds: [createStreamEntryId()],
      });
    }

    expect(
      repository.listDailyOtherActiveSessionDensity({
        currentSessionId,
        sinceMs: firstAt - 1,
        untilMs: firstAt + 90 * 60_000,
        limit: 1,
      }),
    ).toEqual([
      expect.objectContaining({
        dayKey: "2026-06-15",
        sessionId: arenaSessionId,
        eventCount: 240,
        conversationTurnCount: 80,
        kindCounts: {
          userContact: 80,
          borgReplied: 80,
          turnCompleted: 80,
        },
      }),
    ]);
    expect(
      repository.countOtherActiveSessionConversationTurns({
        currentSessionId,
        sinceMs: firstAt - 1,
        untilMs: firstAt + 90 * 60_000,
      }),
    ).toBe(80);

    db.close();
  });

  it("aggregates global daily active density without current-session filtering", () => {
    const tempDir = mkdtempSync(join(tmpdir(), "borg-activity-global-density-"));
    tempDirs.push(tempDir);
    const db = openDatabase(join(tempDir, "activity.db"), {
      migrations: composeMigrations(sessionMigrations, activityMigrations, commitmentMigrations),
    });
    const sessions = new SessionsRepository({
      db,
      clock: new FixedClock(10_000),
    });
    const repository = new ActivityRepository({
      db,
      clock: new FixedClock(10_000),
    });
    const firstSessionId = createSessionId();
    const secondSessionId = createSessionId();
    const archivedSessionId = createSessionId();
    const dayStart = Date.UTC(2026, 5, 15);
    const firstAt = dayStart + 60_000;
    const secondAt = dayStart + 120_000;
    const nextDayAt = Date.UTC(2026, 5, 16, 1, 0, 0);

    for (const [sessionId, status] of [
      [firstSessionId, "active"],
      [secondSessionId, "active"],
      [archivedSessionId, "archived"],
    ] as const) {
      sessions.ensure({
        session_id: sessionId,
        source_type: "demo",
        label: "Session",
        audience_label: "Audience",
        conversation_kind: "demo",
        audience_role: "participant",
        status,
        created_at: dayStart,
        last_activity_at: nextDayAt,
      });
    }

    repository.record({
      kind: "user_contact",
      occurredAt: firstAt,
      sessionId: firstSessionId,
      turnId: "turn-1",
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "borg_replied",
      occurredAt: secondAt,
      sessionId: secondSessionId,
      turnId: "turn-2",
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "turn_completed",
      occurredAt: secondAt + 1,
      sessionId: secondSessionId,
      turnId: "turn-2",
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: secondAt + 2,
      sessionId: archivedSessionId,
      turnId: "archived",
      sourceStreamEntryIds: [createStreamEntryId()],
    });
    repository.record({
      kind: "user_contact",
      occurredAt: nextDayAt,
      sessionId: firstSessionId,
      turnId: "next-day",
      sourceStreamEntryIds: [createStreamEntryId()],
    });

    expect(
      repository.listDailyGlobalActiveDensity({
        sinceMs: dayStart,
        untilMs: nextDayAt - 1,
        limit: 10,
      }),
    ).toEqual([
      {
        dayKey: "2026-06-15",
        dayStartMs: dayStart,
        eventCount: 3,
        conversationTurnCount: 2,
        distinctSessionCount: 2,
        kindCounts: {
          userContact: 1,
          borgReplied: 1,
          turnCompleted: 1,
        },
        firstOccurredAt: firstAt,
        lastOccurredAt: secondAt + 1,
      },
    ]);

    db.close();
  });
});
