import type { CommitmentRecord, CommitmentRepository } from "../../memory/commitments/index.js";
import {
  commitmentMemoryDisclosureLabel,
  memoryDisclosurePayloadFields,
} from "../../memory/common/disclosure-serializers.js";
import type { SourceStreamAudienceDisclosureResolver } from "../../memory/common/index.js";
import type { StreamWatermarkRepository } from "../../stream/index.js";
import type { Clock } from "../../util/clock.js";
import { DEFAULT_SESSION_ID, type SessionId } from "../../util/ids.js";
import type { AutonomyCondition, DueEvent } from "../types.js";

const CONDITION_NAME = "commitment_revoked" as const;
const WATERMARK_PREFIX = "autonomy:commitment-revoked";

export type CommitmentRevokedPayload = {
  commitment_id: CommitmentRecord["id"];
  directive: string;
  reason: string | null;
  revoked_at: number;
} & ReturnType<typeof memoryDisclosurePayloadFields>;

export type CommitmentRevokedConditionOptions = {
  commitmentRepository: CommitmentRepository;
  sourceStreamAudienceDisclosureResolver?: SourceStreamAudienceDisclosureResolver;
  watermarkRepository: StreamWatermarkRepository;
  clock?: Clock;
  sessionId?: SessionId;
};

type RevokedCommitment = CommitmentRecord & { revoked_at: number };

function isRevoked(commitment: CommitmentRecord): commitment is RevokedCommitment {
  return commitment.revoked_at !== null;
}

function watermarkProcessNameFor(commitment: RevokedCommitment): string {
  return `${WATERMARK_PREFIX}:${commitment.id}:${commitment.revoked_at}`;
}

export function createCommitmentRevokedCondition(
  options: CommitmentRevokedConditionOptions,
): AutonomyCondition<CommitmentRevokedPayload> {
  const sessionId = options.sessionId ?? DEFAULT_SESSION_ID;

  return {
    name: CONDITION_NAME,
    type: "condition",
    sourceCategory: "operational",
    async scan() {
      // Only revocations that have not fired need a label: resolving labels for every
      // commitment read each one's source stream entries on every scheduler tick.
      const unfired = options.commitmentRepository
        .list()
        .filter(isRevoked)
        .filter(
          (commitment) =>
            options.watermarkRepository.get(watermarkProcessNameFor(commitment), sessionId) ===
            null,
        );

      if (unfired.length === 0) {
        return [];
      }

      return (
        options.sourceStreamAudienceDisclosureResolver?.resolve({ commitments: unfired })
          .commitments ?? unfired
      )
        .filter(isRevoked)
        .sort((left, right) => left.revoked_at - right.revoked_at)
        .map<DueEvent<CommitmentRevokedPayload>>((commitment) => ({
          id: `${commitment.id}:${commitment.revoked_at}`,
          sourceName: CONDITION_NAME,
          sourceType: "condition",
          watermarkProcessName: watermarkProcessNameFor(commitment),
          sortTs: commitment.revoked_at,
          stateTs: commitment.revoked_at,
          payload: {
            commitment_id: commitment.id,
            directive: commitment.directive,
            reason: commitment.revoked_reason,
            revoked_at: commitment.revoked_at,
            ...memoryDisclosurePayloadFields(commitmentMemoryDisclosureLabel(commitment)),
          },
        }));
    },
    buildTurn(event) {
      return {
        audience: "self",
        stakes: "low",
        userMessage: "",
        autonomyTrigger: {
          source_name: event.sourceName,
          source_type: event.sourceType,
          event_id: event.id,
          sort_ts: event.sortTs,
          payload: event.payload,
        },
      };
    },
  };
}
