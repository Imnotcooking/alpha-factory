import market from "./synthetic-market.json";
import baseline from "./synthetic-replay.json";
import type { NavPoint } from "./api-types";

export { market };
export const fxRate = (date: string) => (market.fxEurPerUsd as Record<string, number>)[date];
export const disclosure = baseline.disclosure;
export const instruments = Object.fromEntries(market.instruments.map((item) => [item.symbol, item]));
export const evidence = Object.fromEntries(market.factors.map((item) => [item.id, item]));
export function researchLink(base: string | undefined, factor: string, symbol: string) {
  if (!base) return null;
  const query = new URLSearchParams({
    project: market.project, factor, record: factor, instrument: symbol, evidence: evidence[factor].evidence,
  });
  return `${base.replace(/\/$/, "")}/Results?${query}`;
}

export type PlanSide = "add" | "trim";
export type Draft = { side?: PlanSide; factor: string; reason: string; shares: [string, string]; limits: [string, string]; originalLimits: [string, string] };
type Level = { shares: number; limit: number; triggered: string | null; fill: { date: string; price: number } | null };
export type Plan = { side?: PlanSide; id: string; symbol: string; factor: string; reason: string; levels: Level[] };
export type Replay = {
  cursor: number; cash: number; realized: number; positions: typeof market.positions; plans: Plan[];
  points: NavPoint[]; drafts: Record<string, Draft>; watchlist?: string[]; notes?: Record<string, string>;
};

const price = (cursor: number, symbol: string) => (market.closes[cursor] as Record<string, number>)[symbol];
export const dateAt = (state: Replay) => market.dates[state.cursor];
export const closeAt = (state: Replay, symbol: string) => price(state.cursor, symbol);
export const filledShares = (plan: Plan) => plan.levels.reduce((sum, row) => sum + (row.fill ? row.shares : 0), 0);
export const targetShares = (plan: Plan) => plan.levels.reduce((sum, row) => sum + row.shares, 0);
export const status = (row: Level) => row.fill ? "Simulated-filled" : row.triggered ? "Triggered" : "Planned";
export const remainingCost = (plans: Plan[]) => plans.filter(plan => plan.side !== "trim").flatMap((plan) => plan.levels)
  .reduce((sum, row) => sum + (row.fill ? 0 : row.shares * row.limit), 0);

export const remainingTrimShares = (plans: Plan[], symbol: string) => plans.filter(plan => plan.side === "trim" && plan.symbol === symbol)
  .reduce((sum,plan) => sum + plan.levels.reduce((shares,row) => shares + (row.fill ? 0 : row.shares),0),0);

export function fresh(): Replay {
  return {
    cursor: 0, cash: market.cash, realized: market.realized, positions: market.positions,
    plans: [market.seedPlan], points: [...baseline.history, baseline.sessions[0].nav], drafts: {},
  };
}

export function holdings(state: Replay) {
  return state.positions.map((item) => {
    const close = closeAt(state, item.symbol);
    const value = item.shares * close;
    return { ...item, close, value, pnl: value - item.basis };
  });
}

export function advance(state: Replay): Replay {
  const cursor = state.cursor + 1;
  if (cursor === market.dates.length) return state;
  const date = market.dates[cursor];
  let cash = state.cash;
  let realized = state.realized;
  const positions = new Map(state.positions.map((row) => [row.symbol, { ...row }]));
  const plans = state.plans.map((plan) => ({
    ...plan, levels: plan.levels.map((row) => {
      const close = price(cursor, plan.symbol);
      const trim = plan.side === "trim";
      if (row.fill || (trim ? close < row.limit : close > row.limit)) return row;
      if (!row.triggered) return { ...row, triggered: date };
      const amount = close * row.shares;
      const holding = positions.get(plan.symbol) ?? { symbol: plan.symbol, shares: 0, basis: 0 };
      if (trim) {
        if (holding.shares < row.shares) return row;
        const basis = holding.basis * row.shares / holding.shares;
        realized += amount - basis;
        cash += amount;
        holding.shares -= row.shares;
        holding.basis -= basis;
      } else {
        if (amount > cash) return row;
        cash -= amount;
        holding.shares += row.shares;
        holding.basis += amount;
      }
      if (holding.shares) positions.set(plan.symbol, holding);
      else positions.delete(plan.symbol);
      return { ...row, fill: { date, price: close } };
    }),
  }));
  const positionRows = [...positions.values()];
  const nav = (cash + positionRows.reduce((sum, row) => sum + row.shares * price(cursor, row.symbol), 0)) / 100;
  const point = {
    date, as_of: `${date}T23:55:00Z`, currency: "USD", net_liquidation: nav, cash: cash / 100,
    daily_pnl: (Math.round(nav * 100) - Math.round(state.points.at(-1)!.net_liquidation * 100)) / 100,
    position_count: positionRows.length,
  };
  return { ...state, cursor, cash, realized, positions: positionRows, plans, points: [...state.points, point] };
}

export function initialDraft(state: Replay, symbol: string, factor = "momentum_12_1", side: PlanSide = "add"): Draft {
  const close = closeAt(state, symbol);
  const trim = side === "trim";
  const held = state.positions.find(row => row.symbol === symbol)?.shares ?? 0;
  const available = held - remainingTrimShares(state.plans,symbol);
  const level = trim ? Math.max(1, Math.min(10, Math.floor(available / 2))) : 10;
  const limits = (trim ? [close * 1.01, close * 1.02] : [close * .99, close * .98]).map((value) => (value / 100).toFixed(2)) as Draft["limits"];
  return {
    factor, side,
    reason: `Use ${evidence[factor].label.toLowerCase()} as context for testing staged exposure to ${instruments[symbol].name}.`,
    shares: [String(level),String(level)], limits, originalLimits: limits,
  };
}

const parseLimit = (value: string) => /^\d{1,6}(\.\d{1,2})?$/.test(value) ? Math.round(Number(value) * 100) : NaN;
export function review(state: Replay, symbol: string, draft: Draft): Plan | string {
  if (!Object.hasOwn(market.filings, symbol) || !Object.hasOwn(evidence, draft.factor)) return "Choose a valid issuer and research result.";
  const reason = draft.reason.trim();
  if (reason.length === 0 || reason.length > 500) return "Enter a research reason between 1 and 500 characters.";
  const shares = draft.shares.map((value) => /^\d{1,5}$/.test(value) ? Number(value) : NaN);
  const limits = draft.limits.map(parseLimit);
  if (!shares.every((n) => Number.isInteger(n) && n > 0 && n <= 10000)) return "Each level needs 1 to 10,000 whole shares.";
  const side = draft.side ?? "add";
  const trim = side === "trim";
  if (!limits.every((n) => Number.isSafeInteger(n) && n > 0) || (trim ? limits[0] >= limits[1] : limits[0] <= limits[1])) {
    return `Enter two positive USD limits with up to two decimals. The second must be ${trim ? "higher" : "lower"}.`;
  }
  if (trim && shares[0]+shares[1]+remainingTrimShares(state.plans,symbol) > (state.positions.find(row => row.symbol === symbol)?.shares ?? 0)) {
    return "Trim shares exceed available holdings after reserving open trim plans.";
  }
  const levels = shares.map((amount, i) => ({ shares: amount, limit: limits[i], triggered: null, fill: null }));
  const plan = { id: `plan-${state.plans.length}`, symbol, factor: draft.factor, side, reason, levels };
  if (remainingCost([...state.plans, plan]) > state.cash) return "The limits exceed cash after reserving existing plans.";
  return plan;
}
