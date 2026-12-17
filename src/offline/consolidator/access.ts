import { normalizeEpisodeAccess, type EpisodeAccessLike } from "../../memory/episodic/index.js";
import type { EntityId } from "../../util/ids.js";

// Origins on the version would grant access and imply common ground for the whole text.
// The raw episodes retain their origins and are linked from the version's lineage.
export const FAIL_CLOSED_CONSOLIDATION_ACCESS = normalizeEpisodeAccess({ shared: false });

export function hasMixedPrivateEpisodeAudiences(episodes: readonly EpisodeAccessLike[]): boolean {
  let firstPrivateAudiences: ReadonlySet<EntityId> | undefined;

  for (const episode of episodes) {
    const { shared, origin_audience_entity_ids: origins } = normalizeEpisodeAccess(episode);
    if (shared) continue;

    const first = firstPrivateAudiences;
    if (first === undefined) {
      firstPrivateAudiences = new Set(origins);
    } else if (first.size !== origins.length || origins.some((id) => !first.has(id))) {
      return true;
    }
  }

  return false;
}
