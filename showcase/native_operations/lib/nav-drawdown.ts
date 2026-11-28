import type { NavPoint } from "@/lib/api-types";

export type DrawdownIssue = "empty" | "scope" | "timestamps" | "currency" | "nonPositive" | "tooShort" | "partial";
export interface DrawdownRow { source: NavPoint; timestamp: number; nav: number | null; drawdown: number | null; segment: number; index: number }
export interface NavDrawdown {
  scopeId: string; currency: string | null; rows: DrawdownRow[]; issue: DrawdownIssue | null;
  partial: boolean; drawdownAvailable: boolean; current: number | null; maximum: number | null;
  navMin: number | null; navMax: number | null; validCount: number;
}
const DAY = 86_400_000;
// This is a display break, not an inferred missing trading session or valuation.
export const DISPLAY_GAP_MS = 3 * DAY;
function validDate(value: string): boolean {
  return /^\d{4}-\d{2}-\d{2}$/.test(value) && Number.isFinite(Date.parse(value + "T00:00:00Z")) && new Date(value + "T00:00:00Z").toISOString().slice(0, 10) === value;
}
function timestamp(value: unknown): number | null {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/.test(value) || !validDate(value.slice(0, 10))) return null;
  const result = Date.parse(value); return Number.isFinite(result) ? result : null;
}
export function deriveNavDrawdown(points: readonly NavPoint[], scopeId: string | undefined): NavDrawdown {
  const base: NavDrawdown = { scopeId: scopeId ?? "", currency: null, rows: [], issue: null, partial: false, drawdownAvailable: false, current: null, maximum: null, navMin: null, navMax: null, validCount: 0 };
  if (!scopeId?.trim()) return { ...base, issue: "scope" };
  if (!points.length) return { ...base, issue: "empty" };
  let previous = -Infinity, high = -Infinity, segment = 0, previousMissing = false;
  const currency = points[0]?.currency;
  if (typeof currency !== "string" || !/^[A-Z]{3}$/.test(currency) || points.some(p => p?.currency !== currency)) return { ...base, issue: "currency" };
  const rows: DrawdownRow[] = [];
  for (let index = 0; index < points.length; index++) {
    const point = points[index], time = timestamp(point?.as_of);
    if (time === null || time <= previous || !validDate(point?.date ?? "")) return { ...base, issue: "timestamps" };
    const nav = typeof point.net_liquidation === "number" && Number.isFinite(point.net_liquidation) && Math.abs(point.net_liquidation) <= Number.MAX_SAFE_INTEGER ? point.net_liquidation : null;
    if (previousMissing || nav === null || (previous !== -Infinity && time - previous > DISPLAY_GAP_MS)) segment++;
    if (nav !== null && nav > 0) high = Math.max(high, nav);
    rows.push({ source: point, timestamp: time, nav, drawdown: nav !== null && nav > 0 ? Math.min(0, (nav / high - 1) * 100) : null, segment, index });
    previousMissing = nav === null; previous = time;
  }
  const valid = rows.filter(r => r.nav !== null), partial = valid.length !== rows.length;
  const nonPositive = valid.some(r => r.nav! <= 0), available = !nonPositive && valid.length >= 2;
  if (!available) rows.forEach(r => { r.drawdown = null; });
  return { ...base, currency, rows, validCount: valid.length, partial, drawdownAvailable: available,
    issue: nonPositive ? "nonPositive" : valid.length < 2 ? "tooShort" : partial ? "partial" : null,
    current: available ? rows.at(-1)!.drawdown : null,
    maximum: available ? Math.min(...valid.map(r => r.drawdown!)) : null,
    navMin: valid.length ? Math.min(...valid.map(r => r.nav!)) : null,
    navMax: valid.length ? Math.max(...valid.map(r => r.nav!)) : null };
}

/** Soft display budget: preserve every local peak/trough, segment end and global extremum.
 * Pathologically oscillating data may exceed the budget rather than erase extremes. */
export function displayRows(rows: readonly DrawdownRow[], budget = 160): DrawdownRow[] {
  if (rows.length <= budget) return [...rows];
  const keep = new Set<number>([0, rows.length - 1]);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i], before = rows[i - 1], after = rows[i + 1];
    if (!before || !after || before.segment !== row.segment || after.segment !== row.segment || row.nav === null) { keep.add(i); continue; }
    for (const key of ["nav", "drawdown"] as const) {
      const a = before[key], b = row[key], c = after[key];
      if (a !== null && b !== null && c !== null && ((b >= a && b > c) || (b > a && b >= c) || (b <= a && b < c) || (b < a && b <= c))) keep.add(i);
    }
  }
  const stride = Math.max(1, Math.ceil(rows.length / Math.max(2, budget / 4)));
  for (let start = 0; start < rows.length; start += stride) {
    const bucket = rows.slice(start, start + stride);
    for (const key of ["nav", "drawdown"] as const) {
      const valid = bucket.filter(r => r[key] !== null);
      if (!valid.length) continue;
      keep.add(valid.reduce((a, b) => a[key]! <= b[key]! ? a : b).index);
      keep.add(valid.reduce((a, b) => a[key]! >= b[key]! ? a : b).index);
    }
  }
  return [...keep].sort((a, b) => a - b).map(i => rows[i]);
}
export function nearestObservation(rows: readonly DrawdownRow[], fraction: number): number {
  if (rows.length < 2) return 0;
  const target = rows[0].timestamp + Math.max(0, Math.min(1, fraction)) * (rows.at(-1)!.timestamp - rows[0].timestamp);
  let lo = 0, hi = rows.length - 1;
  while (lo < hi) { const mid = Math.floor((lo + hi) / 2); if (rows[mid].timestamp < target) lo = mid + 1; else hi = mid; }
  return lo > 0 && target - rows[lo - 1].timestamp <= rows[lo].timestamp - target ? lo - 1 : lo;
}
export function chartSegments(rows: readonly DrawdownRow[], field: "nav" | "drawdown"): DrawdownRow[][] {
  const segments: DrawdownRow[][] = [];
  for (const row of rows) {
    if (row[field] === null) continue;
    const last = segments.at(-1);
    if (!last || last.at(-1)!.segment !== row.segment) segments.push([row]); else last.push(row);
  }
  return segments;
}
