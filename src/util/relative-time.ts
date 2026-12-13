export const MINUTE_MS = 60_000;

export function formatHoursAndMinutes(
  durationMs: number,
  { showZeroMinutes = false }: { showZeroMinutes?: boolean } = {},
): string {
  const totalMinutes = Math.floor(durationMs / MINUTE_MS);
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;

  if (hours <= 0) return `${minutes}m`;
  return minutes === 0 && !showZeroMinutes ? `${hours}h` : `${hours}h ${minutes}m`;
}

// An elapsed duration, not a calendar reading: anything from 24 to 47 hours reads "1d ago",
// however many midnights it crosses.
export function formatRelativeAge(timestampMs: number, nowMs: number): string {
  return `${formatRelativeDuration(Math.max(0, nowMs - timestampMs))} ago`;
}

export function formatRelativeUntil(timestampMs: number, nowMs: number): string {
  if (timestampMs <= nowMs) {
    return formatRelativeAge(timestampMs, nowMs);
  }

  return `in ${formatRelativeDuration(timestampMs - nowMs)}`;
}

export function formatRelativeDuration(durationMs: number): string {
  const elapsedMs = Math.max(0, durationMs);
  const elapsedSeconds = Math.floor(elapsedMs / 1_000);

  if (elapsedSeconds < 60) {
    return `~${elapsedSeconds}s`;
  }

  const elapsedMinutes = Math.floor(elapsedMs / 60_000);

  if (elapsedMinutes < 60) {
    return `${elapsedMinutes}m`;
  }

  const elapsedHours = Math.floor(elapsedMinutes / 60);

  if (elapsedHours < 24) {
    return `${elapsedHours}h`;
  }

  const elapsedDays = Math.floor(elapsedHours / 24);

  return `${Math.max(1, elapsedDays)}d`;
}
