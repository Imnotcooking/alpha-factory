import { describe, expect, it } from "vitest";
import baseline from "./synthetic-replay.json";
import { advance, dateAt, filledShares, fresh, holdings, initialDraft, market, remainingCost, review } from "./operations-replay";

describe("fictional Operations replay", () => {
  it("reproduces every canonical Python-ledger NAV and cash snapshot", () => {
    let state = fresh();
    for (const initial of baseline.sessions) {
      expect(state.points.at(-1)).toEqual(initial.nav);
      expect(filledShares(state.plans[0])).toEqual(initial.plan.filled);
      const positions = holdings(state);
      expect(state.cash + positions.reduce((sum, row) => sum + row.value, 0)).toBe(Math.round(initial.nav.net_liquidation * 100));
      expect(positions.map(({ symbol, shares, value }) => ({ symbol, shares, value: value / 100 }))).toEqual(initial.positions);
      state = advance(state);
    }
    expect(advance(state)).toBe(state);
  });

  it("triggers custom levels before filling and reconciles new costs", () => {
    const original = fresh();
    const symbol = market.seedPlan.symbol;
    const plan = review(original, symbol, initialDraft(original, symbol));
    if (typeof plan === "string") throw new Error(plan);
    let state = { ...original, plans: [...original.plans, plan] };
    state = advance(state);
    expect(plan.levels[0].triggered).toBeNull();
    expect(state.plans[1].levels[0].triggered).toBe(dateAt(state));
    expect(filledShares(state.plans[1])).toBe(0);
    while (state.cursor < market.dates.length - 1) state = advance(state);
    expect(filledShares(state.plans[1])).toBe(20);
    for (const row of state.plans[1].levels) {
      expect(row.fill!.date > row.triggered!).toBe(true);
      expect(row.fill!.price).toBeLessThanOrEqual(row.limit);
    }
    const fills = state.plans.flatMap((p) => p.levels).filter((row) => row.fill && row.fill.date > dateAt(original));
    expect(state.cash).toBe(original.cash - fills.reduce((sum, row) => sum + row.shares * row.fill!.price, 0));
    expect(remainingCost(state.plans)).toBe(0);
    expect(fresh()).toEqual(original);
  });

  it("rejects invalid shares, limits, empty reasons and insufficient cash", () => {
    const state = fresh();
    const symbol = market.seedPlan.symbol;
    const draft = initialDraft(state, symbol);
    for (const edits of [{ reason: "" }, { shares: ["1.5", "2"] }, { limits: ["1", "2"] }, { shares: ["10000", "10000"] }]) {
      expect(typeof review(state, symbol, { ...draft, ...edits } as typeof draft)).toBe("string");
    }
  });
});
