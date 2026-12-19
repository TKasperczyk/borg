import { z } from "zod";
import type { Migration, SqliteDatabase } from "../../storage/sqlite/index.js";
import type { SessionId } from "../../util/ids.js";
import { EVIDENCE_LEDGER_SECTION_DEFINITIONS } from "../evidence-ledger/types.js";

export const MAX_CLOSING_PAGE_SOURCES_PER_LIST = 512;

const sourceListSchema = z.object({
  handles: z.array(z.string()).max(MAX_CLOSING_PAGE_SOURCES_PER_LIST),
  omitted_count: z.number().int().nonnegative(),
});

const closingPageSourcesDocumentSchema = z.object({
  ledger_sections: z.partialRecord(
    z.enum(EVIDENCE_LEDGER_SECTION_DEFINITIONS.map(({ id }) => id)),
    sourceListSchema.extend({ shortened: sourceListSchema.optional() }),
  ),
  shared_audience_state: z
    .object({
      expanded: sourceListSchema,
      index_excerpts: sourceListSchema,
    })
    .optional(),
  verification_retrieval: z
    .object({
      ran: z.boolean(),
      shown: sourceListSchema,
      listed: sourceListSchema,
    })
    .optional(),
});

const attemptSchema = z.enum(["initial", "invalid_tool_retry", "commitment_regeneration"]);
export const closingPageSourcesSchema = closingPageSourcesDocumentSchema.extend({
  attempt: attemptSchema,
});

export type ClosingPageSourceList = z.infer<typeof sourceListSchema>;
export type ClosingPageSources = z.infer<typeof closingPageSourcesSchema>;

export const closingPageSourcesMigrations = [
  {
    id: 1,
    name: "closing_page_sources",
    up: `
      CREATE TABLE closing_page_sources (
        turn_id TEXT PRIMARY KEY NOT NULL,
        session_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        attempt TEXT NOT NULL,
        document_json TEXT NOT NULL
      );
    `,
  },
] as const satisfies readonly Migration[];

export class ClosingPageSourcesRepository {
  constructor(private readonly db: SqliteDatabase) {}

  insert(input: {
    turnId: string;
    sessionId: SessionId;
    createdAt: number;
    sources: ClosingPageSources;
  }): void {
    const { attempt, ...document } = input.sources;
    this.db
      .prepare(
        `INSERT INTO closing_page_sources (turn_id, session_id, created_at, attempt, document_json)
         VALUES (?, ?, ?, ?, ?)`,
      )
      .run(input.turnId, input.sessionId, input.createdAt, attempt, JSON.stringify(document));
  }

  get(turnId: string, sessionId: SessionId): ClosingPageSources | undefined {
    const row = this.db
      .prepare(
        "SELECT attempt, document_json FROM closing_page_sources WHERE turn_id = ? AND session_id = ?",
      )
      .get(turnId, sessionId) as { attempt: string; document_json: string } | undefined;
    if (row === undefined) return undefined;
    return closingPageSourcesSchema.parse({
      ...JSON.parse(row.document_json),
      attempt: row.attempt,
    });
  }
}
