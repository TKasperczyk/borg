import { SemanticError } from "../../../util/errors.js";
import type { Provenance } from "../../common/provenance.js";
import type { SemanticNode, SemanticNodePatch } from "../../semantic/types.js";
import type { ReviewHandlerContext, ReviewQueueItem } from "../review-queue.js";

export async function updateSemanticNodeFromReview(input: {
  ctx: ReviewHandlerContext;
  item: ReviewQueueItem;
  nodeId: SemanticNode["id"];
  patch: SemanticNodePatch;
  provenance: Provenance;
}): Promise<SemanticNode | null> {
  const { ctx, item, nodeId, patch, provenance } = input;
  const nodes = ctx.semanticNodeRepository!;

  if (patch.label === undefined && patch.description === undefined && patch.aliases === undefined) {
    return nodes.update(nodeId, patch);
  }

  const identityEvents = ctx.identityEventRepository;
  if (identityEvents === undefined) {
    throw new SemanticError(
      "Identity event repository is required to preserve replaced node text",
      {
        code: "REVIEW_QUEUE_REPAIR_UNSUPPORTED",
      },
    );
  }

  return nodes.update(nodeId, patch, {
    mutationRecorder: {
      nodeBefore(id, before) {
        if (before === null) return;

        // Keep the text and its sources before either store is written, so a failed
        // or interrupted review can retry without losing the text it replaced.
        const { label, description, aliases, source_episode_ids } = before;
        identityEvents.record({
          record_type: "semantic_node",
          record_id: id,
          action: "review_text_before_update",
          old_value: { label, description, aliases, source_episode_ids },
          reason: item.reason,
          provenance,
          review_item_id: item.id,
        });
      },
    },
  });
}
