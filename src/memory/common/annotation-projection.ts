import {
  annotationTargetKey,
  recordCorrectionTextHash,
  type AnnotationTarget,
  type AuditedAnnotation,
} from "../identity/annotations.js";
import { utf16SafePrefixEnd } from "../../util/utf16-boundary.js";
import { RENDERED_RECORD_HANDLES } from "../../util/rendered-record-handles.js";
import { memoryDisclosurePayloadFields } from "./disclosure-serializers.js";
import { unknownMemoryDisclosureLabel, type MemoryDisclosureLabel } from "./disclosure-label.js";
import {
  INHERITED_CORRECTION_GUIDANCE,
  MAX_EVIDENCE_ANNOTATIONS_PER_RECORD,
  MAX_EVIDENCE_ANNOTATION_CHARS,
  MAX_EVIDENCE_AUTHORITY_CHARS,
  type AnnotationPromptFields,
} from "./evidence-prompt.js";

export function excerpt(text: string, limit: number): string {
  return text.length <= limit ? text : `${text.slice(0, utf16SafePrefixEnd(text, limit - 1))}…`;
}

export type AnnotationPromptOptions = {
  maxAnnotations?: number;
  maxChars?: number;
  wholeTextOnly?: boolean;
};

export type EvidenceAnnotation = AuditedAnnotation & { original_record?: AnnotationTarget };

export function selectAnnotationPromptRows(
  annotations: readonly EvidenceAnnotation[],
  options: AnnotationPromptOptions = {},
) {
  const maxAnnotations = options.maxAnnotations ?? MAX_EVIDENCE_ANNOTATIONS_PER_RECORD;
  const maxChars = options.maxChars ?? MAX_EVIDENCE_ANNOTATION_CHARS;
  const eligible = annotations.filter(
    (annotation) =>
      (annotation.self_correction === undefined && options.wholeTextOnly !== true) ||
      annotation.text.length <= maxChars,
  );
  const selfCorrectionCount = annotations.filter((row) => row.self_correction !== undefined).length;
  // Family annotations arrive in timestamp order. Sequences only order corrections on one target.
  const newestSelfCorrection = annotations.some((row) => row.original_record !== undefined)
    ? eligible.find((row) => row.self_correction !== undefined)
    : eligible.reduce<EvidenceAnnotation | undefined>(
        (newest, row) =>
          (row.self_correction?.seq ?? 0) > (newest?.self_correction?.seq ?? 0) ? row : newest,
        undefined,
      );
  const selected = (
    newestSelfCorrection === undefined
      ? eligible
      : [newestSelfCorrection, ...eligible.filter((row) => row !== newestSelfCorrection)]
  ).slice(0, maxAnnotations);
  return { selected, maxChars, selfCorrectionCount, totalCount: annotations.length };
}

export function annotationPromptFields(
  annotations: readonly AuditedAnnotation[],
  options: AnnotationPromptOptions & { currentText?: string } = {},
): AnnotationPromptFields {
  return renderSelectedAnnotations(
    selectAnnotationPromptRows(annotations, options),
    () => options.currentText,
  );
}

export function renderSelectedAnnotations(
  {
    selected,
    maxChars,
    selfCorrectionCount,
    totalCount,
  }: ReturnType<typeof selectAnnotationPromptRows>,
  readText: (annotation: EvidenceAnnotation) => string | undefined,
  readDisclosure?: (source: AnnotationTarget) => MemoryDisclosureLabel | undefined,
  familyTarget?: AnnotationTarget,
): AnnotationPromptFields {
  // target_changed compares the stored correction hash with the record text read for this page
  // build. A loaded body is reused, otherwise the reader batches the missing bodies for selected
  // self-written corrections. A failed lookup leaves the status null and is traced by the reader.
  // Quote status uses the same body or the earlier correction's text. A rewrite between retrieval
  // and annotation read can leave an older excerpt beside the status for the newer text. Each turn
  // reloads its records, including warm recall.
  const hashes = new Map<string, string>();
  const hashText = (source: AnnotationTarget, text: string) => {
    const key = annotationTargetKey(source);
    const hash = hashes.get(key) ?? recordCorrectionTextHash(text);
    hashes.set(key, hash);
    return hash;
  };
  return {
    ...(selected.some((annotation) => annotation.original_record !== undefined)
      ? { inherited_correction_guidance: INHERITED_CORRECTION_GUIDANCE }
      : {}),
    ...(selected.length === 0
      ? {}
      : {
          annotations: selected.map((annotation) => {
            const date =
              annotation.written_at === undefined ? undefined : new Date(annotation.written_at);
            const correction = annotation.self_correction;
            const currentText = correction === undefined ? undefined : readText(annotation);
            const currentTextHash =
              correction === undefined || currentText === undefined
                ? undefined
                : hashText(correction.original_record, currentText);
            const quotedText =
              correction?.targets_correction_seq == null
                ? currentText
                : annotation.quoted_correction_text;
            const targetChanged =
              currentTextHash === undefined
                ? null
                : currentTextHash !== correction?.target_text_hash;
            const row = {
              text: correction === undefined ? excerpt(annotation.text, maxChars) : annotation.text,
              ...(date === undefined || !Number.isFinite(date.getTime())
                ? {}
                : { written_at: date.toISOString() }),
              authority:
                annotation.authority === null || correction !== undefined
                  ? null
                  : excerpt(annotation.authority, MAX_EVIDENCE_AUTHORITY_CHARS),
              ...(annotation.original_record === undefined ? {} : { attached_to: familyTarget }),
              ...(familyTarget === undefined || annotation.target_ids === undefined
                ? {}
                : { target_ids: annotation.target_ids }),
              ...(correction === undefined
                ? annotation.original_record === undefined
                  ? {}
                  : {
                      original_record: annotation.original_record,
                      ...memoryDisclosurePayloadFields(
                        readDisclosure?.(annotation.original_record) ??
                          unknownMemoryDisclosureLabel(),
                      ),
                    }
                : {
                    author: correction.writer.author,
                    seq: correction.seq,
                    original_record: correction.original_record,
                    target_changed: targetChanged,
                    ...(correction.targets_correction_seq === null
                      ? {}
                      : { targets_correction_seq: correction.targets_correction_seq }),
                    ...(targetChanged !== false && correction.corrects_span !== undefined
                      ? {
                          quoted_span_present:
                            targetChanged === null || quotedText === undefined
                              ? null
                              : quotedText.includes(correction.corrects_span),
                        }
                      : {}),
                    ...memoryDisclosurePayloadFields(correction.disclosure_label),
                  }),
            } satisfies NonNullable<AnnotationPromptFields["annotations"]>[number];
            // These rows survive admission by reference. Keep the stream address off the
            // serialized correction and out of its existing shape comparisons.
            return Object.defineProperty(row, RENDERED_RECORD_HANDLES, {
              value: [`stream:${annotation.stream_entry_id}`],
            });
          }),
        }),
    ...(totalCount > selected.length ? { annotations_omitted: totalCount - selected.length } : {}),
    ...(selfCorrectionCount === 0 ? {} : { self_correction_count: selfCorrectionCount }),
  };
}
