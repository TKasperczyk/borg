import { describe, expect, it } from "vitest";

import {
  formatHoursAndMinutes,
  formatRelativeAge,
  formatRelativeDuration,
  formatRelativeUntil,
  MINUTE_MS,
} from "./relative-time.js";

describe("formatHoursAndMinutes", () => {
  it("preserves minutes and lets the CLI include zero minutes", () => {
    const twoHours = 120 * MINUTE_MS;
    expect(formatHoursAndMinutes(12 * MINUTE_MS)).toBe("12m");
    expect(formatHoursAndMinutes(twoHours + 5 * MINUTE_MS)).toBe("2h 5m");
    expect(formatHoursAndMinutes(twoHours)).toBe("2h");
    expect(formatHoursAndMinutes(twoHours, { showZeroMinutes: true })).toBe("2h 0m");
  });
});

describe("formatRelativeDuration", () => {
  it("formats second, minute, hour, and day buckets without an age suffix", () => {
    expect(formatRelativeDuration(41_000)).toBe("~41s");
    expect(formatRelativeDuration(5 * 60_000)).toBe("5m");
    expect(formatRelativeDuration(2 * 60 * 60_000)).toBe("2h");
    expect(formatRelativeDuration(24 * 60 * 60_000)).toBe("1d");
    expect(formatRelativeDuration(3 * 24 * 60 * 60_000)).toBe("3d");
  });
});

describe("formatRelativeUntil", () => {
  it("formats future timestamps without changing formatRelativeAge semantics", () => {
    expect(formatRelativeUntil(1_000_000 + 41_000, 1_000_000)).toBe("in ~41s");
    expect(formatRelativeUntil(1_000_000 + 5 * 60_000, 1_000_000)).toBe("in 5m");
    expect(formatRelativeAge(1_000_000 + 5 * 60_000, 1_000_000)).toBe("~0s ago");
  });
});
