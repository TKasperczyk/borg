// Output formatting helpers shared by CLI command handlers.
import { formatHoursAndMinutes } from "../../util/relative-time.js";
import type { Output } from "../types.js";

export function writeLine(output: Output, line: string): void {
  output.write(`${line}\n`);
}

export function maskSecretTail(value: string): string {
  const trimmed = value.trim();
  const tail = trimmed.slice(-4);
  return `***${tail}`;
}

export function formatExpiryDelta(ms: number): string {
  if (ms <= 0) {
    return "expired";
  }

  return formatHoursAndMinutes(ms, { showZeroMinutes: true });
}
