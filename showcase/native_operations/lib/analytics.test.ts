import { describe, expect, it } from "vitest";
import { activity, candidates, performance, correlationFrom } from "./analytics";
import { advance, fresh, holdings, market } from "./operations-replay";
import { frontierInputs } from "./frontier-replay";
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
  it("produces symmetric correlations", () => {
    const result = correlationFrom(frontierInputs(fresh(),126).covariance_daily);
    for (const [i,row] of result.entries()) {
      expect(row[i]).toBeCloseTo(1);
      for (const [j,value] of row.entries()) expect(value).toBeCloseTo(result[j][i]!);
    }
  });
  it("keeps scenario dividends outside the ledger", () => {
    const symbols = fresh().positions.map(row => row.symbol);
    const scenarios = events(symbols).filter(row => row.dividend);
    expect(scenarios.length).toBe(symbols.filter(symbol=>Object.hasOwn(market.filings,symbol)).length);
    expect(scenarios.every(row => row.date > market.dates.at(-1)!)).toBe(true);
    expect(candidates(fresh())).toHaveLength(Object.keys(market.filings).length);
  });
});
