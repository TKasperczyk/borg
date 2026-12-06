import { z } from "zod";

import {
  isSessionId,
  selfDecisionEventIdHelpers,
  streamEntryIdHelpers,
  type SelfDecisionEventId,
  type SessionId,
  type StreamEntryId,
} from "../../util/ids.js";
import type { AutonomyWakeSourceType } from "../../autonomy/types.js";

export const SELF_DECISION_ORIGINS = ["autonomous"] as const;
export const SELF_DECISION_DISCLOSURE_CLASSES = ["self_private"] as const;

export const selfDecisionEventIdSchema = z
  .string()
  .refine((value) => selfDecisionEventIdHelpers.is(value), {
    message: "Invalid self decision event id",
  })
  .transform((value) => value as SelfDecisionEventId);

export const selfDecisionSessionIdSchema = z
  .string()
  .refine((value) => isSessionId(value), {
    message: "Invalid self decision session id",
  })
  .transform((value) => value as SessionId);

export const selfDecisionStreamEntryIdSchema = z
  .string()
  .refine((value) => streamEntryIdHelpers.is(value), {
    message: "Invalid self decision stream entry id",
  })
  .transform((value) => value as StreamEntryId);

export const selfDecisionOriginSchema = z.enum(SELF_DECISION_ORIGINS);
export const selfDecisionDisclosureClassSchema = z.enum(SELF_DECISION_DISCLOSURE_CLASSES);
export const selfDecisionTriggerTypeSchema = z.enum(["trigger", "condition"]);

export const selfDecisionActRecordIdSchema = z.union([
  z.string().min(1),
  z.number().int().positive(),
]);
const recordIdsSchema = z.array(selfDecisionActRecordIdSchema);
export const outboundPostUndeliveredStateSchema = z.enum([
  "suppressed",
  "not_emitted",
  "not_transportable",
  "transport_failed",
  "target_busy",
]);
// A post whose result carries no delivery outcome: it was attempted, and whether it arrived is unknown.
export const OUTBOUND_POST_DELIVERY_UNKNOWN = "delivery_unknown";
// Older results without a delivery outcome can still record a transport failure in this field.
export const OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD = "delivery.status";
// Acts reconstructed after the wake, from the tool calls and results its stream span holds.
export const SELF_DECISION_ACTS_DERIVED_FROM_STREAM = "derived_later_from_stream";
export const selfDecisionActsDerivationSchema = z.enum([SELF_DECISION_ACTS_DERIVED_FROM_STREAM]);
export const selfDecisionActsSchema = z.array(
  z.discriminatedUnion("kind", [
    z.object({
      kind: z.literal("tool_write"),
      tool_name: z.string().min(1),
      record_ids: recordIdsSchema,
      // The tool names its records' ids, but the stored result lacked the fields they are read from.
      ids_unrecovered: z.literal(true).optional(),
    }),
    z.object({ kind: z.literal("outbound_post"), record_ids: recordIdsSchema }),
    z.object({
      kind: z.literal("outbound_attempt"),
      delivery_state: z.enum([
        ...outboundPostUndeliveredStateSchema.options,
        "call_failed",
        "unknown_state",
        OUTBOUND_POST_DELIVERY_UNKNOWN,
      ]),
      // Set when the state was read from the older field instead of a delivery outcome.
      state_source: z.literal(OUTBOUND_POST_LEGACY_DELIVERY_STATUS_FIELD).optional(),
      record_ids: recordIdsSchema,
    }),
  ]),
);

export const selfDecisionEventSchema = z
  .object({
    id: selfDecisionEventIdSchema,
    occurred_at: z.number().int().finite(),
    session_id: selfDecisionSessionIdSchema,
    trigger_name: z.string().min(1),
    trigger_type: selfDecisionTriggerTypeSchema,
    source_event_id: z.string().min(1),
    fire_event_id: selfDecisionStreamEntryIdSchema,
    origin: selfDecisionOriginSchema,
    decision_summary: z.string(),
    decision_rationale: z.string().nullable(),
    decision_acts: selfDecisionActsSchema.nullable(),
    decision_acts_derivation: selfDecisionActsDerivationSchema.nullable(),
    turn_result_id: z.string().min(1).nullable(),
    source_stream_entry_ids: z.array(selfDecisionStreamEntryIdSchema).min(1),
    disclosure_class: selfDecisionDisclosureClassSchema,
    created_at: z.number().int().finite(),
    updated_at: z.number().int().finite(),
  })
  .strict();

export type SelfDecisionOrigin = z.infer<typeof selfDecisionOriginSchema>;
export type SelfDecisionDisclosureClass = z.infer<typeof selfDecisionDisclosureClassSchema>;
export type SelfDecisionAct = z.infer<typeof selfDecisionActsSchema>[number];
export type SelfDecisionActsDerivation = z.infer<typeof selfDecisionActsDerivationSchema>;
export type SelfDecisionOutboundAct = Extract<
  SelfDecisionAct,
  { kind: "outbound_post" | "outbound_attempt" }
>;
export type SelfDecisionEvent = z.infer<typeof selfDecisionEventSchema>;
export type SelfDecisionTriggerType = AutonomyWakeSourceType;
