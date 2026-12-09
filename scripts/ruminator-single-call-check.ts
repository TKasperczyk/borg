import { createReadStream, existsSync, readdirSync, realpathSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { createGunzip } from "node:zlib";
import { z } from "zod";

import { createLlmFactory } from "../src/borg/clients.js";
import { loadConfig, type Config } from "../src/config/index.js";
import { getLlmErrorStopDetails, getLlmErrorStopReason } from "../src/llm/index.js";
import { EntityRepository } from "../src/memory/commitments/index.js";
import { episodeIdSchema, EpisodicRepository } from "../src/memory/episodic/index.js";
import { IdentityEventRepository } from "../src/memory/identity/index.js";
import { createReviewLookup } from "../src/memory/review-queue/review-lookup.js";
import { openQuestionIdSchema, OpenQuestionsRepository } from "../src/memory/self/index.js";
import {
  parseResolutionResponse,
  prepareResolutionRequest,
  RUMINATOR_TOOL,
  selectResolutionEvidence,
} from "../src/offline/ruminator/index.js";
import { LanceDbTable } from "../src/storage/lancedb/index.js";
import { countCompletePromptChars } from "../src/tracing/llm-call-trace.js";
import { SystemClock } from "../src/util/clock.js";
import type { OpenQuestionId } from "../src/util/ids.js";
import { openEpisodeTable, openSqliteSnapshot } from "./legacy-residue/bank.js";

const LIVE_DATA_MARKER = ".borg-data";
const TURN_TRACE = "turns.jsonl";
const TURN_TRACE_ARCHIVE = /^turns\.jsonl\.\d{8}-\d{6}(?:\.gz)?$/;
const retrievalRowsSchema = z.array(
  z.object({ episode_id: episodeIdSchema, score: z.number(), timestamp: z.number() }),
);

class CheckSetupError extends Error {}

function scratchPath(path: string): string {
  const rejectLivePath = (candidate: string) => {
    if (candidate.includes(LIVE_DATA_MARKER)) {
      throw new CheckSetupError("Use a scratch copy. Paths containing .borg-data are refused.");
    }
  };
  rejectLivePath(path);
  const realPath = realpathSync(path);
  rejectLivePath(realPath);
  return realPath;
}

type TraceRow = {
  ts: number;
  turnId: string;
  event: string;
  process_name?: string;
  label?: string;
  oq_id?: string;
  source_path?: string;
  decision?: string;
};

async function findRecallWindow(traceDir: string, runId: string, questionId: OpenQuestionId) {
  const names = readdirSync(traceDir);
  const archives = names
    .filter((name) => TURN_TRACE_ARCHIVE.test(name))
    .sort()
    .reverse();
  const files = names.includes(TURN_TRACE) ? [TURN_TRACE, ...archives] : archives;
  const resolutionPrefix = `${runId}:ruminator:resolution:`;

  for (const name of files) {
    const path = scratchPath(join(traceDir, name));
    const file = createReadStream(path);
    const input = name.endsWith(".gz") ? file.pipe(createGunzip()) : file;
    if (input !== file) file.on("error", (error) => input.destroy(error));
    const lines = createInterface({ input, crlfDelay: Infinity });
    let lowerBound: number | undefined;
    try {
      for await (const line of lines) {
        if (!line.includes(runId)) continue;
        const row = JSON.parse(line) as TraceRow;
        if (row.turnId !== runId || !Number.isFinite(row.ts)) continue;
        const evidenceMatch =
          row.event === "open_question_resolution.started" &&
          row.source_path === "retrieval_evidence_match";
        if (
          evidenceMatch &&
          row.oq_id === questionId &&
          row.decision === "matched" &&
          lowerBound !== undefined
        ) {
          return { lowerBound, matchedAt: row.ts };
        }
        if (
          evidenceMatch ||
          (row.event === "offline_process.started" && row.process_name === "ruminator") ||
          (row.event === "llm_call.completed" && row.label?.startsWith(resolutionPrefix))
        ) {
          lowerBound = row.ts;
        }
      }
    } finally {
      lines.close();
      input.destroy();
      file.destroy();
    }
  }
  throw new CheckSetupError("The latest resolution attempt is missing its recall trace window.");
}

async function loadRequest(dataDir: string, config: Config, questionId: OpenQuestionId) {
  const snapshot = openSqliteSnapshot(dataDir);
  try {
    const { db } = snapshot;
    const identityEventRepository = new IdentityEventRepository({ db });
    const openQuestionsRepository = new OpenQuestionsRepository({
      db,
      identityEventRepository,
      reviewLookup: createReviewLookup(db),
    });
    const allOpen = openQuestionsRepository.listAllOpen();
    const question = allOpen.find(({ id }) => id === questionId);
    if (question === undefined) throw new CheckSetupError("The question must exist and be open.");

    const attempt = db
      .prepare(
        `SELECT source_run_id FROM open_question_rumination_attempts
         WHERE open_question_id = ? ORDER BY attempted_at DESC LIMIT 1`,
      )
      .get(questionId);
    if (typeof attempt?.source_run_id !== "string") {
      throw new CheckSetupError(
        "The question needs a recorded resolution attempt for recall replay.",
      );
    }

    // Fresh recall can call another model. Replay the ranked retrieval group in the trace window
    // for this attempt, then build the request from the scratch store's rows.
    const window = await findRecallWindow(
      scratchPath(join(dataDir, "traces")),
      attempt.source_run_id,
      questionId,
    );
    const rows = retrievalRowsSchema.parse(
      db
        .prepare(
          `SELECT episode_id, score, timestamp FROM retrieval_log
           WHERE timestamp BETWEEN ? AND ?
           ORDER BY rowid`,
        )
        .all(window.lowerBound, window.matchedAt),
    );
    const first = rows[0];
    if (first === undefined) {
      throw new CheckSetupError("No recorded retrieval group found for that resolution attempt.");
    }
    if (rows.some(({ timestamp }) => timestamp !== first.timestamp)) {
      throw new CheckSetupError("Multiple retrieval groups overlap the resolution trace window.");
    }

    const opened = await openEpisodeTable(dataDir);
    try {
      const episodicRepository = new EpisodicRepository({
        db,
        entityRepository: new EntityRepository({ db }),
        table: new LanceDbTable(opened.table),
      });
      const episodes = await episodicRepository.getMany(rows.map(({ episode_id }) => episode_id));
      if (episodes.length !== rows.length) {
        throw new CheckSetupError("A recorded retrieval episode is missing from this copy.");
      }
      const selection = selectResolutionEvidence(
        episodes.map((episode, index) => ({ episode, score: rows[index]!.score })),
        question,
      );
      if (selection === null) {
        throw new CheckSetupError(
          "The recorded recall has no episode newer than the question's last touch.",
        );
      }
      return await prepareResolutionRequest(
        { config, episodicRepository, identityEventRepository, openQuestionsRepository },
        question,
        selection.renderedEvidence,
        allOpen,
      );
    } finally {
      try {
        opened.table.close();
      } finally {
        opened.connection.close();
      }
    }
  } finally {
    snapshot.close();
  }
}

async function main() {
  // The SDK logs request and response bodies when debug logging is enabled; this check prints metadata only.
  delete process.env.ANTHROPIC_LOG;
  const [dataDirArg, questionIdArg, ...extra] = process.argv.slice(2);
  if (dataDirArg === undefined || questionIdArg === undefined || extra.length > 0) {
    throw new CheckSetupError(
      "Usage: tsx scripts/ruminator-single-call-check.ts <scratch-data-dir> <open-question-id>",
    );
  }
  const questionId = openQuestionIdSchema.safeParse(questionIdArg);
  if (!questionId.success) throw new CheckSetupError("Expected an open-question ID.");
  const dataDir = scratchPath(dataDirArg);
  scratchPath(join(dataDir, "borg.db"));
  scratchPath(join(dataDir, "lancedb", "episodes.lance"));
  for (const name of ["borg.db-wal", "config.json"]) {
    const path = join(dataDir, name);
    if (existsSync(path)) scratchPath(path);
  }
  const config = loadConfig({ dataDir });
  const { request, sectionChars } = await loadRequest(dataDir, config, questionId.data);
  const client = createLlmFactory(config, undefined, undefined, new SystemClock())();
  const report: {
    promptCharCount: number;
    sectionChars: Record<string, number>;
    stopReason: string | null;
    stopDetailsCategory?: string | null;
    stopDetailsExplanationChars?: number;
    outcome?: string;
    toolFieldChars?: Record<string, number>;
  } = {
    promptCharCount: countCompletePromptChars(request.system, request.messages),
    sectionChars,
    stopReason: null,
  };
  try {
    const result = await client.complete({ ...request, singleAttempt: true });
    report.stopReason = result.stop_reason;
    const tool = result.tool_calls.find(({ name }) => name === RUMINATOR_TOOL.name);
    if (tool === undefined || result.stop_reason_classification?.kind === "max_tokens") {
      process.exitCode = 1;
    } else {
      const parsed = parseResolutionResponse(tool.input);
      report.outcome = parsed.outcome;
      report.toolFieldChars = Object.fromEntries(
        Object.entries(parsed)
          .filter(([field]) => Object.hasOwn(tool.input as object, field))
          .map(([field, value]) => [
            field,
            typeof value === "string" ? value.length : JSON.stringify(value).length,
          ]),
      );
    }
  } catch (error) {
    const reason = getLlmErrorStopReason(error);
    report.stopReason ??= reason.raw;
    const details = getLlmErrorStopDetails(error);
    if (details !== undefined) {
      report.stopDetailsCategory = details.category;
      // The explanation is provider prose and can echo the request: report its length, never its text.
      const explanationChars = details.explanation_chars ?? details.explanation?.length;
      if (explanationChars !== undefined) report.stopDetailsExplanationChars = explanationChars;
    }
    if (reason.kind !== "refusal") process.exitCode = 1;
  }
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
}

try {
  await main();
} catch (error) {
  const message =
    error instanceof CheckSetupError
      ? error.message
      : "Could not prepare the resolution check from the scratch copy.";
  process.stderr.write(`${message}\n`);
  process.exitCode = 1;
}
