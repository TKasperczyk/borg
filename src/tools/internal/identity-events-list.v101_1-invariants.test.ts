import { describe, expect, it } from "vitest";

import { ScheduledWakesRepository } from "../../autonomy/index.js";
import { buildToolDispatcher } from "../../borg/tools-setup.js";
import { PromptSurfaceHistoryRepository } from "../../cognition/prompts/prompt-surface-history.js";
import { SemanticGraph } from "../../memory/semantic/index.js";
import { TrainOfThoughtRepository } from "../../memory/train-of-thought/index.js";
import { createEpisodeFixture, createOfflineTestHarness } from "../../offline/test-support.js";
import { StreamEntryIndexRepository, StreamWriter } from "../../stream/index.js";
import { SourceStreamAudienceDisclosureResolver } from "../../memory/common/index.js";
import { ManualClock } from "../../util/clock.js";
import { DEFAULT_SESSION_ID } from "../../util/ids.js";

function createHarnessToolDispatcher(
  harness: Awaited<ReturnType<typeof createOfflineTestHarness>>,
) {
  const clock = new ManualClock(1_000_100);
  const semanticGraph = new SemanticGraph({
    nodeRepository: harness.semanticNodeRepository,
    edgeRepository: harness.semanticEdgeRepository,
  });
  const promptSurfaceHistoryRepository = new PromptSurfaceHistoryRepository({
    db: harness.db,
    clock,
  });
  promptSurfaceHistoryRepository.observeCurrent();
  const entryIndex = new StreamEntryIndexRepository({
    db: harness.db,
    dataDir: harness.tempDir,
  });

  return buildToolDispatcher({
    db: harness.db,
    dataDir: harness.tempDir,
    entryIndex,
    sessionsRepository: { get: () => null },
    sourceStreamAudienceDisclosureResolver: new SourceStreamAudienceDisclosureResolver({
      dataDir: harness.tempDir,
      entryIndex,
      sessionsRepository: { getMany: () => [] },
      entityRepository: harness.entityRepository,
    }),
    retrievalPipeline: harness.retrievalPipeline,
    episodicRepository: harness.episodicRepository,
    semanticNodeRepository: harness.semanticNodeRepository,
    semanticEdgeRepository: harness.semanticEdgeRepository,
    semanticGraph,
    commitmentRepository: harness.commitmentRepository,
    entityRepository: harness.entityRepository,
    observedEventRepository: { get: () => null },
    selfDecisionRepository: harness.selfDecisionRepository,
    goalsRepository: harness.goalsRepository,
    executiveStepsRepository: harness.executiveStepsRepository,
    openQuestionsRepository: harness.openQuestionsRepository,
    actionRepository: harness.actionRepository,
    identityService: harness.identityService,
    skillRepository: harness.skillRepository,
    trainOfThoughtRepository: new TrainOfThoughtRepository({ db: harness.db, clock }),
    scheduledWakesRepository: new ScheduledWakesRepository({ db: harness.db, clock }),
    promptSurfaceHistoryRepository,
    createStreamWriter: (sessionId) =>
      new StreamWriter({
        dataDir: harness.tempDir,
        sessionId,
        clock,
        entryIndex,
      }),
    clock,
  });
}

describe("v101.1 identity-events cognition-tool invariants", () => {
  it("returns a private identity event to Sol cognition with a disclosure label", async () => {
    const harness = await createOfflineTestHarness();
    const alice = "ent_aaaaaaaaaaaaaaaa" as never;
    const carol = "ent_cccccccccccccccc" as never;
    const episode = createEpisodeFixture({
      id: "ep_eeeeeeeeeeeeeeee" as never,
      title: "Alice private identity event source",
      audience_entity_id: alice,
      origin_audience_entity_ids: [alice],
      shared: false,
    });

    try {
      harness.identityEventRepository.record({
        record_type: "episode",
        record_id: episode.id,
        action: "correction_apply",
        old_value: null,
        new_value: {
          id: episode.id,
          title: episode.title,
          audience_entity_id: episode.audience_entity_id ?? null,
          origin_audience_entity_ids: episode.origin_audience_entity_ids ?? [],
          shared: episode.shared ?? false,
        },
        reason: "v101.1 invariant fixture",
        provenance: { kind: "manual" },
      });

      const dispatcher = createHarnessToolDispatcher(harness);
      const result = await dispatcher.dispatch({
        toolName: "tool.identityEvents.listForCognition",
        input: {
          recordType: "episode",
          limit: 10,
        },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: carol,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }
      const events = (result.output as { events: Array<{ record_id: string }> }).events;
      const returnedEvent = events.find((event) => event.record_id === episode.id);
      const eventJson = JSON.stringify(returnedEvent ?? {});

      expect(returnedEvent).toBeDefined();
      expect(eventJson).toContain("relationship_private");
      expect(eventJson).toContain(alice);
    } finally {
      await harness.cleanup();
    }
  });

  it("keeps source-derived commitment origin when an identity event embeds the row", async () => {
    const harness = await createOfflineTestHarness();
    const historicalAudience = "ent_aaaaaaaaaaaaaaaa" as never;
    const currentScope = "ent_cccccccccccccccc" as never;

    try {
      harness.entityRepository.add({
        id: historicalAudience,
        canonicalName: "Historical operator thread",
      });
      harness.entityRepository.add({ id: currentScope, canonicalName: "Continuous room" });
      const source = await harness.streamWriter.append({
        kind: "user_msg",
        content: "historical commitment source",
        audience: "Historical operator thread",
      });
      const commitment = harness.identityService.addCommitment({
        type: "boundary",
        kind: "boundary",
        directiveFamily: "identity_event_origin",
        directive: "Keep historical origin distinct from current scope.",
        priority: 10,
        restrictedAudience: currentScope,
        provenance: { kind: "manual" },
        sourceStreamEntryIds: [source.id],
      });
      const dispatcher = createHarnessToolDispatcher(harness);
      const result = await dispatcher.dispatch({
        toolName: "tool.identityEvents.listForCognition",
        input: { recordType: "commitment", limit: 10 },
        origin: "deliberator",
        sessionId: DEFAULT_SESSION_ID,
        audienceEntityId: currentScope,
      });

      expect(result.ok).toBe(true);
      if (!result.ok) {
        throw new Error(result.error);
      }
      const returnedEvent = (
        result.output as {
          events: Array<{
            record_id: string;
            disclosure_label: {
              origin_audience_entity_ids: string[];
              private_to_entity_ids: string[];
            };
          }>;
        }
      ).events.find((event) => event.record_id === commitment.id);

      expect(returnedEvent?.disclosure_label).toMatchObject({
        origin_audience_entity_ids: [historicalAudience],
        private_to_entity_ids: [currentScope],
      });
    } finally {
      await harness.cleanup();
    }
  });
});
