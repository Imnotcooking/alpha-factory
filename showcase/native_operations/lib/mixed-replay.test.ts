import { describe, expect, it } from "vitest";
import { activity } from "./analytics";
import { portfolioLookThrough } from "./fund-overlap";
import { advance, fresh, holdings, initialDraft, market, remainingCost, remainingTrimShares, review } from "./operations-replay";

describe("mixed synthetic portfolio", () => {
  it("reconciles the held fund and money invested through its constituents", () => {
    const state = fresh();
    const values = portfolioLookThrough(state);
    const total = (weights: Record<string,number>) => Object.values(weights).reduce((sum,weight)=>sum+weight,0);
    expect(values.funds[0].id).toBe("SIM-FUND-MARKET");
    expect(total(values.indirect)).toBeCloseTo(values.funds[0].weight,12);
    expect(total(values.direct)+total(values.indirect)+values.cash).toBeCloseTo(1,12);
    expect(Object.keys(values.direct).every(symbol=>values.indirect[symbol]>0)).toBe(true);
  });

  it("reserves trim shares, books signed sells and preserves NAV and realized P&L", () => {
    const start = fresh();
    const symbol = market.seedPlan.symbol;
    const initial = initialDraft(start,symbol,undefined,"trim");
    const plan = review(start,symbol,{...initial,shares:["1","1"],limits:["1","2"]});
    if (typeof plan === "string") throw new Error(plan);
    let state = {...start,plans:[...start.plans,plan]};
    expect(remainingTrimShares(state.plans,symbol)).toBe(2);
    expect(remainingCost(state.plans)).toEqual(remainingCost(start.plans));
    const held = start.positions.find(row=>row.symbol===symbol)!.shares;
    expect(review(state,symbol,{...initial,shares:[String(held-2),"1"]})).toMatch(/exceed/);
    state = advance(state);
    expect(state.plans.at(-1)!.levels.every(row=>row.triggered && !row.fill)).toBe(true);
    state = advance(state);
    expect(state.plans.at(-1)!.levels.every(row=>row.fill)).toBe(true);
    const trades = activity(state);
    const sells = trades.filter(row=>row.date===market.dates[2]&&row.shares<0);
    expect(sells.map(row=>row.shares)).toEqual([-1,-1]);
    const rows = holdings(state);
    expect(state.cash).toBe(market.capital-trades.reduce((sum,row)=>sum+row.shares*row.price+row.fee,0));
    expect(Math.round(100*state.points.at(-1)!.net_liquidation)-market.capital)
      .toBeCloseTo(rows.reduce((sum,row)=>sum+row.pnl,state.realized),7);
  });
});
