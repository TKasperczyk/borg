import type { EntityRepository } from "../memory/commitments/repository.js";
import { closeSync, existsSync, fstatSync, openSync, readSync } from "node:fs";
import { createReadStream } from "node:fs";
import { createInterface } from "node:readline";

import { StreamError } from "../util/errors.js";
import { isNodeError } from "../util/guards.js";
import { StreamFrameAnomalyReader } from "./frame-anomaly.js";

import type { StreamEntryIndexRepository } from "./entry-index.js";
import { getSessionStreamPath } from "./path.js";
import {
  DEFAULT_SESSION_ID,
  type SessionId,
  type StreamEntry,
  type StreamIterateOptions,
  streamEntryReadSchema,
} from "./types.js";

type LoggerLike = Pick<Console, "error">;

const DEFAULT_REVERSE_SCAN_MAX_ENTRIES = 500;
const DEFAULT_REVERSE_SCAN_MAX_BYTES = 512 * 1024;
const REVERSE_TAIL_CHUNK_SIZE_BYTES = 64 * 1024;
const NEWLINE_BYTE = 0x0a;

export type StreamReverseScanCap = "entries" | "bytes";

export type StreamReverseScanOptions = {
  maxEntries?: number;
  maxBytes?: number;
  filter?: (entry: StreamEntry) => boolean;
  budgetFilter?: (entry: StreamEntry) => boolean;
  stopScan?: (entry: StreamEntry) => boolean;
  stop?: (entries: StreamEntry[]) => boolean;
};

export type StreamReverseScanResult = {
  entries: StreamEntry[];
  scannedEntries: number;
  scannedBytes: number;
  capReached: StreamReverseScanCap | null;
};

function reverseLineToString(
  lineSegment: Buffer,
  carryChunks: readonly Buffer[],
  carryLength: number,
): string {
  if (carryChunks.length === 0) {
    return lineSegment.toString("utf8");
  }

  if (lineSegment.length === 0) {
    return Buffer.concat(carryChunks, carryLength).toString("utf8");
  }

  return Buffer.concat([lineSegment, ...carryChunks], lineSegment.length + carryLength).toString(
    "utf8",
  );
}

export type StreamReaderOptions = {
  dataDir: string;
  entityRepository?: Pick<EntityRepository, "resolveReferences">;
  sessionId?: SessionId;
  logger?: LoggerLike;
  entryIndex?: Pick<StreamEntryIndexRepository, "lookup"> &
    Partial<Pick<StreamEntryIndexRepository, "resolveEntityReferences" | "annotateFrameAnomalies">>;
};

export class StreamReader {
  private readonly frameAnomalyReader = new StreamFrameAnomalyReader();
  private readonly entityRepository?: Pick<EntityRepository, "resolveReferences">;
  private readonly dataDir: string;
  private readonly sessionId: SessionId;
  private readonly logger: LoggerLike;
  private readonly entryIndex?: Pick<StreamEntryIndexRepository, "lookup"> &
    Partial<Pick<StreamEntryIndexRepository, "resolveEntityReferences" | "annotateFrameAnomalies">>;

  constructor(options: StreamReaderOptions) {
    this.entityRepository = options.entityRepository;
    this.dataDir = options.dataDir;
    this.sessionId = options.sessionId ?? DEFAULT_SESSION_ID;
    this.logger = options.logger ?? console;
    this.entryIndex = options.entryIndex;
  }

  private get streamPath(): string {
    return getSessionStreamPath(this.dataDir, this.sessionId);
  }

  private parseLine(line: string): StreamEntry | undefined {
    if (line.trim() === "") {
      return undefined;
    }

    let sourceEntry: StreamEntry;
    try {
      const raw = JSON.parse(line) as unknown;
      const parsed = streamEntryReadSchema.safeParse(raw);

      if (!parsed.success) {
        this.logger.error(`Skipping invalid stream line in ${this.streamPath}`);
        return undefined;
      }

      sourceEntry = parsed.data;
    } catch (error) {
      this.logger.error(`Skipping unreadable stream line in ${this.streamPath}`);
      this.logger.error(error instanceof Error ? error.message : String(error));
      return undefined;
    }

    try {
      const resolved =
        this.entityRepository?.resolveReferences(sourceEntry) ??
        this.entryIndex?.resolveEntityReferences?.(sourceEntry) ??
        sourceEntry;
      const entry =
        this.entryIndex?.annotateFrameAnomalies?.(resolved) ??
        this.frameAnomalyReader.annotate(resolved, this.streamPath);
      if (entry.entry_index !== undefined || this.entryIndex === undefined) {
        return entry;
      }

      const indexedEntry = this.entryIndex.lookup(entry.id);
      return indexedEntry?.entry_index === null || indexedEntry?.entry_index === undefined
        ? entry
        : { ...entry, entry_index: indexedEntry.entry_index };
    } catch (error) {
      // Stream files remain readable after Borg closes SQLite. Preserve their
      // entries and labels via the existing JSONL projection; an index failure
      // is not a malformed source line. Other projection failures still surface.
      if (!isNodeError(error) || error.code !== "ERR_INVALID_STATE") throw error;
      this.logger.error(`Stream index unavailable; reading JSONL metadata in ${this.streamPath}`);
      this.logger.error(error.message);
      return this.frameAnomalyReader.annotate(sourceEntry, this.streamPath);
    }
  }

  private matchesFilters(
    entry: StreamEntry,
    options: StreamIterateOptions,
    allowedKinds: Set<StreamEntry["kind"]> | undefined,
  ): boolean {
    if (options.sinceTs !== undefined && entry.timestamp < options.sinceTs) {
      return false;
    }

    if (options.untilTs !== undefined && entry.timestamp > options.untilTs) {
      return false;
    }

    if (allowedKinds !== undefined && !allowedKinds.has(entry.kind)) {
      return false;
    }

    return true;
  }

  private resolveCursorBuffer(
    bufferedEntries: readonly StreamEntry[],
    cursorEntryId: StreamEntry["id"],
  ): StreamEntry[] {
    const cursorIndex = bufferedEntries.findIndex((entry) => entry.id === cursorEntryId);
    return cursorIndex === -1 ? [...bufferedEntries] : bufferedEntries.slice(cursorIndex + 1);
  }

  private matchesCursorLowerBound(entry: StreamEntry, cursorTs: number | undefined): boolean {
    return cursorTs === undefined || entry.timestamp >= cursorTs;
  }

  async *iterate(options: StreamIterateOptions = {}): AsyncGenerator<StreamEntry> {
    if (!existsSync(this.streamPath)) {
      return;
    }

    const allowedKinds =
      options.kinds === undefined ? undefined : new Set<StreamEntry["kind"]>(options.kinds);
    const filterOptions =
      options.sinceCursor === undefined ? options : { ...options, sinceTs: undefined };
    const cursor = options.sinceCursor;
    if (cursor !== undefined) {
      let head: StreamEntry | undefined;
      try {
        [head] = this.tail(1);
      } catch {
        // Let the forward scan apply its bounds and surface any read errors it encounters.
      }

      // The physical head wins even if timestamp disorder or an earlier copy
      // of the cursor entry would make the forward scan replay entries.
      if (head !== undefined && head.id === cursor.entryId && head.timestamp === cursor.ts) {
        return;
      }
    }

    const cursorTs = cursor?.ts;
    const untilCursor = options.untilCursor;
    let reachedUntilCursor = false;

    const isPastUntilBound = (entry: StreamEntry): boolean => {
      if (untilCursor === undefined) {
        return false;
      }

      if (reachedUntilCursor) {
        return true;
      }

      return entry.timestamp > untilCursor.ts;
    };

    const markUntilBound = (entry: StreamEntry): void => {
      if (
        untilCursor !== undefined &&
        entry.timestamp === untilCursor.ts &&
        entry.id === untilCursor.entryId
      ) {
        reachedUntilCursor = true;
      }
    };

    const isUntilBound = (entry: StreamEntry): boolean =>
      untilCursor !== undefined &&
      entry.timestamp === untilCursor.ts &&
      entry.id === untilCursor.entryId;

    const input = createReadStream(this.streamPath, { encoding: "utf8" });
    const lines = createInterface({ input, crlfDelay: Infinity });
    let emitted = 0;
    let passedCursor = cursor === undefined;
    let bufferingCursorTs = false;
    let cursorBuffer: StreamEntry[] = [];

    try {
      outer: for await (const line of lines) {
        const entry = this.parseLine(line);

        if (entry === undefined) {
          continue;
        }

        if (!passedCursor && cursor !== undefined) {
          if (entry.timestamp < cursor.ts) {
            continue;
          }

          if (entry.timestamp === cursor.ts) {
            bufferingCursorTs = true;
            cursorBuffer.push(entry);
            continue;
          }

          passedCursor = true;
          for (const bufferedEntry of this.resolveCursorBuffer(cursorBuffer, cursor.entryId)) {
            if (isPastUntilBound(bufferedEntry)) {
              break outer;
            }

            const isUntilEntry = isUntilBound(bufferedEntry);

            if (!this.matchesCursorLowerBound(bufferedEntry, cursorTs)) {
              if (isUntilEntry) {
                break outer;
              }
              continue;
            }

            if (!this.matchesFilters(bufferedEntry, filterOptions, allowedKinds)) {
              if (isUntilEntry) {
                break outer;
              }
              continue;
            }

            yield bufferedEntry;
            markUntilBound(bufferedEntry);
            emitted += 1;

            if (reachedUntilCursor || (options.limit !== undefined && emitted >= options.limit)) {
              break outer;
            }
          }

          cursorBuffer = [];
          bufferingCursorTs = false;
        }

        if (!this.matchesCursorLowerBound(entry, cursorTs)) {
          continue;
        }

        if (isPastUntilBound(entry)) {
          break;
        }

        const isUntilEntry = isUntilBound(entry);

        if (!this.matchesFilters(entry, filterOptions, allowedKinds)) {
          if (isUntilEntry) {
            break;
          }
          continue;
        }

        yield entry;
        markUntilBound(entry);
        emitted += 1;

        if (reachedUntilCursor || (options.limit !== undefined && emitted >= options.limit)) {
          break;
        }
      }

      if (
        !reachedUntilCursor &&
        !passedCursor &&
        cursor !== undefined &&
        (bufferingCursorTs || cursorBuffer.length > 0)
      ) {
        for (const bufferedEntry of this.resolveCursorBuffer(cursorBuffer, cursor.entryId)) {
          if (isPastUntilBound(bufferedEntry)) {
            break;
          }

          const isUntilEntry = isUntilBound(bufferedEntry);

          if (!this.matchesCursorLowerBound(bufferedEntry, cursorTs)) {
            if (isUntilEntry) {
              break;
            }
            continue;
          }

          if (!this.matchesFilters(bufferedEntry, filterOptions, allowedKinds)) {
            if (isUntilEntry) {
              break;
            }
            continue;
          }

          yield bufferedEntry;
          markUntilBound(bufferedEntry);
          emitted += 1;

          if (reachedUntilCursor || (options.limit !== undefined && emitted >= options.limit)) {
            break;
          }
        }
      }
    } catch (error) {
      throw new StreamError(`Failed to read stream ${this.streamPath}`, {
        cause: error,
      });
    } finally {
      lines.close();
      input.close();
    }
  }

  scanReverse(options: StreamReverseScanOptions = {}): StreamReverseScanResult {
    const maxEntries =
      options.maxEntries === undefined
        ? DEFAULT_REVERSE_SCAN_MAX_ENTRIES
        : Math.max(0, Math.floor(options.maxEntries));
    const maxBytes =
      options.maxBytes === undefined
        ? DEFAULT_REVERSE_SCAN_MAX_BYTES
        : Math.max(0, Math.floor(options.maxBytes));
    const entries: StreamEntry[] = [];
    let scannedEntries = 0;
    let scannedBytes = 0;
    let capReached: StreamReverseScanCap | null = null;

    if (maxEntries <= 0) {
      return { entries, scannedEntries, scannedBytes, capReached: "entries" };
    }

    if (maxBytes <= 0) {
      return { entries, scannedEntries, scannedBytes, capReached: "bytes" };
    }

    if (!existsSync(this.streamPath)) {
      return { entries, scannedEntries, scannedBytes, capReached };
    }

    const fileDescriptor = openSync(this.streamPath, "r");

    try {
      const fileSize = fstatSync(fileDescriptor).size;

      if (fileSize === 0) {
        return { entries, scannedEntries, scannedBytes, capReached };
      }

      let position = fileSize;
      const carryChunks: Buffer[] = [];
      let carryLength = 0;
      let shouldStop = false;

      const processLine = (lineSegment: Buffer): void => {
        const lineLength = lineSegment.length + carryLength;

        if (scannedBytes + lineLength > maxBytes) {
          scannedBytes = maxBytes;
          capReached = "bytes";
          shouldStop = true;
          return;
        }

        scannedBytes += lineLength;

        const entry = this.parseLine(reverseLineToString(lineSegment, carryChunks, carryLength));

        if (entry === undefined) {
          return;
        }

        const countsTowardEntryBudget = options.budgetFilter?.(entry) ?? true;

        if (countsTowardEntryBudget) {
          scannedEntries += 1;
        }

        const stopScan = options.stopScan?.(entry) === true;

        if (options.filter === undefined || options.filter(entry)) {
          entries.push(entry);

          if (options.stop?.(entries) === true) {
            shouldStop = true;
            return;
          }
        }

        if (stopScan) {
          shouldStop = true;
          return;
        }

        if (countsTowardEntryBudget && scannedEntries >= maxEntries) {
          capReached = "entries";
          shouldStop = true;
        }
      };

      while (position > 0 && !shouldStop) {
        const chunkSize = Math.min(REVERSE_TAIL_CHUNK_SIZE_BYTES, position);
        position -= chunkSize;

        const chunk = Buffer.allocUnsafe(chunkSize);
        const bytesRead = readSync(fileDescriptor, chunk, 0, chunkSize, position);
        if (bytesRead <= 0) {
          break;
        }

        const chunkBytes = bytesRead === chunkSize ? chunk : chunk.subarray(0, bytesRead);
        let lineEnd = chunkBytes.length;

        for (let index = chunkBytes.length - 1; index >= 0 && !shouldStop; index -= 1) {
          if (chunkBytes[index] !== NEWLINE_BYTE) {
            continue;
          }

          processLine(chunkBytes.subarray(index + 1, lineEnd));

          carryChunks.length = 0;
          carryLength = 0;
          lineEnd = index;
        }

        if (shouldStop) {
          break;
        }

        if (lineEnd > 0) {
          const remainder = chunkBytes.subarray(0, lineEnd);
          carryChunks.unshift(remainder);
          carryLength += remainder.length;

          if (carryLength > maxBytes) {
            scannedBytes = maxBytes;
            capReached = "bytes";
            shouldStop = true;
          }
        }
      }

      if (!shouldStop && carryLength > 0) {
        processLine(Buffer.alloc(0));
      }
    } finally {
      closeSync(fileDescriptor);
    }

    return {
      entries: entries.reverse(),
      scannedEntries,
      scannedBytes,
      capReached,
    };
  }

  tail(n: number): StreamEntry[] {
    return this.scanReverse({
      maxEntries: n,
      maxBytes: Number.MAX_SAFE_INTEGER,
    }).entries;
  }
}
