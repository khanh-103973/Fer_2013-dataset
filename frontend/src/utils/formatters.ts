/** Shared numeric and time formatting utilities across FER Lab views. */

export function formatPercent(
  val: number | null | undefined,
  fractionDigits = 2
): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return `${(val * 100).toFixed(fractionDigits)}%`;
}

export function formatInteger(val: number | null | undefined): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return Math.round(val).toLocaleString("vi-VN");
}

export function formatDeltaPoints(
  a: number | null | undefined,
  b: number | null | undefined
): { text: string | null; positive: boolean | null } {
  if (
    typeof a !== "number" ||
    typeof b !== "number" ||
    !Number.isFinite(a) ||
    !Number.isFinite(b)
  ) {
    return { text: null, positive: null };
  }
  const diff = (b - a) * 100;
  const sign = diff > 0 ? "+" : "";
  return {
    text: `B - A: ${sign}${diff.toFixed(2)} đ%`,
    positive: diff > 0 ? true : diff < 0 ? false : null,
  };
}

export function formatSeconds(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00";
  const mins = Math.floor(sec / 60);
  const rem = Math.floor(sec % 60);
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}
