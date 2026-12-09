import { z } from "zod";

import {
  resolveSpeakerDisplayName as resolveEntityDisplayName,
  type SpeakerEntityRepository,
} from "../../cognition/speaker-tags.js";
import { memoryDisclosureLabelMetadataSchema } from "../../memory/common/disclosure-label.js";
import {
  memoryDisclosurePayloadFields,
  observedEventMemoryDisclosureLabel,
} from "../../memory/common/disclosure-serializers.js";
import {
  observedEventIdSchema,
  observedEventSchema,
  type ObservedEventRepository,
} from "../../memory/observed-events/index.js";
import type { ToolDefinition } from "../dispatcher.js";

export const OBSERVED_EVENT_GET_TOOL_NAME = "tool.observedEvents.get";
export const OBSERVED_EVENT_GET_TOOL_MENU_SUMMARY =
  "Read an observed event by the id on its social standing or social memory row, with its full text, source stream IDs, and disclosure label.";

const inputSchema = z.object({ observed_event_id: observedEventIdSchema }).strict();
const outputSchema = z.object({
  observed_event: observedEventSchema
    .pick({
      id: true,
      session_id: true,
      interaction_text: true,
      recurrence_count: true,
      stance: true,
      taint: true,
      belief_effect: true,
      classification_kind: true,
      disclosure_class: true,
      speaker_entity_id: true,
      audience_entity_id: true,
      source_stream_entry_ids: true,
    })
    .extend({
      occurred_at: z.iso.datetime(),
      last_seen_at: z.iso.datetime(),
      speaker_display_name: z.string().nullable(),
      audience_display_name: z.string().nullable(),
      disclosure: z.string(),
      disclosure_label: memoryDisclosureLabelMetadataSchema,
    })
    .nullable(),
});

export function createObservedEventGetTool(options: {
  observedEventRepository: Pick<ObservedEventRepository, "get">;
  entityRepository: SpeakerEntityRepository;
}): ToolDefinition<z.infer<typeof inputSchema>, z.infer<typeof outputSchema>> {
  return {
    name: OBSERVED_EVENT_GET_TOOL_NAME,
    description:
      OBSERVED_EVENT_GET_TOOL_MENU_SUMMARY +
      " occurred_at and last_seen_at give the first and last occurrence in ISO time. Open source_stream_entry_ids with tool.stream.get.",
    menuSummary: OBSERVED_EVENT_GET_TOOL_MENU_SUMMARY,
    allowedOrigins: ["autonomous", "deliberator"],
    writeScope: "read",
    inputSchema,
    recordIdInputs: [{ path: "observed_event_id", kinds: ["observed_event"] }],
    outputSchema,
    async invoke(input) {
      const event = options.observedEventRepository.get(input.observed_event_id);
      if (event === null) return { observed_event: null };
      return {
        observed_event: {
          id: event.id,
          session_id: event.session_id,
          interaction_text: event.interaction_text,
          recurrence_count: event.recurrence_count,
          stance: event.stance,
          taint: event.taint,
          belief_effect: event.belief_effect,
          classification_kind: event.classification_kind,
          disclosure_class: event.disclosure_class,
          speaker_entity_id: event.speaker_entity_id,
          audience_entity_id: event.audience_entity_id,
          source_stream_entry_ids: event.source_stream_entry_ids,
          occurred_at: new Date(event.occurred_at).toISOString(),
          last_seen_at: new Date(event.last_seen_at).toISOString(),
          speaker_display_name: resolveEntityDisplayName(
            options.entityRepository,
            event.speaker_entity_id,
          ),
          audience_display_name: resolveEntityDisplayName(
            options.entityRepository,
            event.audience_entity_id,
          ),
          ...memoryDisclosurePayloadFields(
            observedEventMemoryDisclosureLabel({
              disclosureClass: event.disclosure_class,
              speakerEntityId: event.speaker_entity_id,
              audienceEntityId: event.audience_entity_id,
            }),
          ),
        },
      };
    },
  };
}
