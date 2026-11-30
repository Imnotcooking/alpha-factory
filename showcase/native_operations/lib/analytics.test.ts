import { describe, expect, it } from "vitest";
import { activity, candidates, discountedValue, performance, risk } from "./analytics";
import { advance, fresh, holdings, market } from "./operations-replay";
import { events } from "./replay-records";

describe("expanded synthetic Operations", () => {
  it("reconciles transactions, marks and P&L for every replay date", () => {
    let state = fresh();
    for (const date of market.dates) {
      const rows = holdings(state);
      const trades = activity(state);
      const nav = Math.round(state.points.at(-1)!.net_liquidation * 100);
      expect(trades.every(row => row.date <= date)).toBe(true);
      expect(state.cash).toBe(market.capital - trades.reduce((sum,row) => sum + row.shares * row.price + row.fee,0));
      expect(nav).toBe(rows.reduce((sum,row) => sum + row.value,state.cash));
      expect(nav - market.capital).toBeCloseTo(rows.reduce((sum,row) => sum + row.pnl,market.realized),6);
      const result = performance(state);
      expect(result.points[0].portfolio).toBe(100);
      expect(result.points[0].benchmark).toBe(100);
      expect(result.points.at(-1)!.date).toBe(date);
      expect(result.points.at(-1)!.portfolio / 100 - 1).toBeCloseTo(result.total);
      expect(result.points.at(-1)!.benchmark / 100 - 1).toBeCloseTo(result.benchmarkReturn);
      state = advance(state);
    }
  });
  it("produces feasible frontier weights and symmetric correlations", () => {
    const result = risk(fresh());
    for (const [i,row] of result.correlation.entries()) {
      expect(row[i]).toBeCloseTo(1);
      for (const [j,value] of row.entries()) expect(value).toBeCloseTo(result.correlation[j][i]!);
    }
    let last = -Infinity;
    for (const point of result.frontier) {
      expect(point.weights.every(weight => weight >= 0)).toBe(true);
      expect(point.weights.reduce((sum,weight) => sum + weight,0)).toBe(1);
      expect(point.expected).toBeGreaterThan(last);
      last = point.expected;
    }
    expect(result.frontier.length).toBeGreaterThan(1);
  });
  it("guards valuation denominator and keeps scenario dividends outside the ledger", () => {
    expect(discountedValue(1000,100,.1,0,.1,0)).toBeCloseTo(10);
    expect(discountedValue(1000,100,.1,0,.02,.02)).toBeNull();
    const symbols = fresh().positions.map(row => row.symbol);
    const scenarios = events(symbols).filter(row => row.dividend);
    expect(scenarios.length).toBe(symbols.length);
    expect(scenarios.every(row => row.date > market.dates.at(-1)!)).toBe(true);
    expect(candidates(fresh())).toHaveLength(market.instruments.length);
  });
});
