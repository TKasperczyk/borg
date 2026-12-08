import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { beforeAll, describe, expect, it } from "vitest";
import fixture from "./__fixtures__/record-evidence-dev.json";
import { renderOrdinaryRecordSurfaces } from "./record-evidence-equivalence-test-support.js";
import type { createRecordEvidenceFixture } from "./record-evidence-test-support.js";
import {
  annotationPromptFields,
  EVIDENCE_GUIDANCE,
  evidencePromptFields,
  renderEvidencePromptJson,
  renderEvidencePromptLines,
} from "../memory/common/episode-evidence.js";

// The synthetic baseline comes from 87254783. The ledger fixtures include the current
// self-decision framing and its token counts. Comparisons cover the complete outputs.
describe("ordinary live surfaces against the record-evidence fixtures", () => {
  let actual: Record<string, string>;
  beforeAll(async () => {
    actual = await renderOrdinaryRecordSurfaces(
      fileURLToPath(new URL("../../", import.meta.url)).replace(/\/$/, ""),
      fixture.input as unknown as ReturnType<typeof createRecordEvidenceFixture>,
    );
  });
  for (const [name, expected] of Object.entries(fixture.outputs))
    it(`${name} matches the fixture byte for byte`, () => {
      expect(Buffer.from(actual[name]!)).toEqual(Buffer.from(expected));
    });
});

it("preserves operator-only record payload bytes from eaf0c3e8", async () => {
  const input = fixture.input as unknown as ReturnType<typeof createRecordEvidenceFixture>;
  const annotations = [
    {
      stream_entry_id: "synthetic-operator-1",
      text: "暫定の観察。 🧭",
      written_at: 1000,
      authority: "Synthetic operator",
    },
    {
      stream_entry_id: "synthetic-operator-2",
      text: "界".repeat(1201),
      written_at: 900,
      authority: null,
    },
  ];
  const live = await renderOrdinaryRecordSurfaces(
    fileURLToPath(new URL("../../", import.meta.url)).replace(/\/$/, ""),
    input,
    (target) =>
      [input.episodes[0]!.episode.id, input.node.id].some((id) => id === target.record_id)
        ? annotations
        : [],
  );
  // Hash the complete outputs, including the annotation clipping, counts, and ledger framing.
  expect(Object.keys(live)).toHaveLength(19);
  expect(createHash("sha256").update(JSON.stringify(live)).digest("hex")).toBe(
    "522b830ffc33d43d79159794eed8d13aa24f8c797d723bd3846118ca4696cbce",
  );
  const row = {
    id: input.node.id,
    description: "Synthetic description.",
    ...evidencePromptFields(annotationPromptFields(annotations)),
  };
  const packet = { guidance: EVIDENCE_GUIDANCE, rows: [row] };
  const envelopes = [
    renderEvidencePromptJson(packet),
    renderEvidencePromptJson(packet, { compact: true }),
    renderEvidencePromptLines([EVIDENCE_GUIDANCE, row]),
  ];
  expect(createHash("sha256").update(JSON.stringify(envelopes)).digest("hex")).toBe(
    "06ef82e0175ee9789a5dcb34009c1e7e1baa1b911036ec5decb1ee864b18ae97",
  );
});
