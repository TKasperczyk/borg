import { z } from "zod";

import { memoryDisclosureLabelFromEpisodeAccess } from "../../memory/common/disclosure-label.js";
import {
  episodeIdSchema,
  normalizeEpisodeAccess,
  type Episode,
  type EpisodicRepository,
} from "../../memory/episodic/index.js";
import { episodeAudienceEntityIdSchema } from "../../memory/episodic/types.js";
import type { SqliteDatabase } from "../../storage/sqlite/index.js";
import { StorageError } from "../../util/errors.js";
import { createMaintenanceRunId, type ConsolidationFamilyId } from "../../util/ids.js";
import { AuditLog, type ReverserRegistry } from "../audit-log.js";
import { FAIL_CLOSED_CONSOLIDATION_ACCESS, hasMixedPrivateEpisodeAudiences } from "./access.js";

const PROCESS = "consolidator";
const RELABEL_ACTION = "relabel-mixed-version";
const relabelReversalSchema = z.object({
  versionEpisodeId: episodeIdSchema,
  access: z.object({
    audience_entity_id: episodeAudienceEntityIdSchema.nullable(),
    origin_audience_entity_ids: z.array(episodeAudienceEntityIdSchema),
    shared: z.boolean(),
  }),
});

type RelabelReversal = z.infer<typeof relabelReversalSchema>;
type RelabelVersion = {
  versionEpisodeId: Episode["id"];
  oldAccess: RelabelReversal["access"];
  newAccess: RelabelReversal["access"];
};

export function registerConsolidationRelabelReverser(
  registry: ReverserRegistry,
  repository: EpisodicRepository,
): void {
  registry.register(PROCESS, RELABEL_ACTION, async ({ reversal }) => {
    const { versionEpisodeId, access } = relabelReversalSchema.parse(reversal);
    const version = await repository.get(versionEpisodeId, { includeArchived: true });
    if (version === null) {
      throw new StorageError(`Missing consolidation version ${versionEpisodeId}`, {
        code: "EPISODE_MISSING",
      });
    }
    await repository.upsertEpisodeBodyPreservingStats({ ...version, ...access });
  });
}

export async function relabelMixedConsolidationVersions(
  db: SqliteDatabase,
  repository: EpisodicRepository,
  apply: boolean,
) {
  const episodes = await repository.listAll();
  const episodesById = new Map(episodes.map((episode) => [episode.id, episode]));
  const mixedFamilyIds = new Set<ConsolidationFamilyId>();
  for (const { family_id } of repository.listConsolidationFamilies()) {
    const members = repository.listConsolidationMembers(family_id).map(({ raw_episode_id }) => {
      const member = episodesById.get(raw_episode_id);
      if (member === undefined) {
        throw new StorageError(
          `Consolidation family ${family_id} is missing raw ${raw_episode_id}`,
          {
            code: "EPISODE_MISSING",
          },
        );
      }
      return member;
    });
    if (hasMixedPrivateEpisodeAudiences(members)) mixedFamilyIds.add(family_id);
  }

  const changes = new Map<ConsolidationFamilyId, RelabelVersion[]>();
  const audit = new AuditLog({ db });
  const runId = apply ? createMaintenanceRunId() : null;

  // listAll includes inactive and archived versions as well as current versions.
  for (const version of episodes) {
    const familyId = version.consolidation_family_id;
    if (
      version.episode_kind !== "consolidation_version" ||
      familyId == null ||
      !mixedFamilyIds.has(familyId) ||
      memoryDisclosureLabelFromEpisodeAccess(version).disclosureClass === "unknown"
    ) {
      continue;
    }

    const versionEpisodeId = version.id;
    const { audience_entity_id, origin_audience_entity_ids, shared } =
      normalizeEpisodeAccess(version);
    const oldAccess = { audience_entity_id, origin_audience_entity_ids, shared };
    const newAccess = FAIL_CLOSED_CONSOLIDATION_ACCESS;

    if (runId !== null) {
      db.exec("BEGIN IMMEDIATE");
      let updated = false;
      try {
        audit.record({
          run_id: runId,
          process: PROCESS,
          action: RELABEL_ACTION,
          targets: { familyId, versionEpisodeId },
          reversal: { versionEpisodeId, access: oldAccess },
        });
        await repository.upsertEpisodeBodyPreservingStats({ ...version, ...newAccess });
        updated = true;
        db.exec("COMMIT");
      } catch (error) {
        if (db.raw.inTransaction) db.exec("ROLLBACK");
        if (updated) await repository.upsertEpisodeBodyPreservingStats(version);
        throw error;
      }
    }

    const versions = changes.get(familyId) ?? [];
    versions.push({ versionEpisodeId, oldAccess, newAccess });
    changes.set(familyId, versions);
  }

  return {
    dryRun: !apply,
    runId,
    families: Array.from(changes, ([familyId, versions]) => ({ familyId, versions })),
  };
}
