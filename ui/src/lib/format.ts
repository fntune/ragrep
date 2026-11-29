export const fmtInt = (n: number): string => Math.round(n).toLocaleString("en-US");

export const fmtPct = (n: number, d = 1): string => (n * 100).toFixed(d) + "%";

export const fmtMB = (mb: number): string =>
  mb < 1 ? (mb * 1024).toFixed(0) + " KB" : mb.toFixed(2) + " MB";

export const fmtBytesMB = (bytes: number): string => fmtMB(bytes / 1024 / 1024);

export function fmtUptime(sec: number): string {
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  return `${h}h ${String(m).padStart(2, "0")}m ${String(s).padStart(2, "0")}s`;
}

export function fmtClockMs(ms: number): string {
  return new Date(ms).toISOString().slice(11, 19);
}

export function fmtAgo(ms: number, nowMs: number): string {
  const sec = Math.max(0, Math.floor((nowMs - ms) / 1000));
  if (sec < 60) return `${sec}s ago`;
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m ago`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h ago`;
  return `${Math.floor(hr / 24)}d ago`;
}

export const MODE_COLOR: Record<string, string> = {
  hybrid: "var(--accent-500)",
  semantic: "var(--green-500)",
  grep: "var(--fg-4)",
};
