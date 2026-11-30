import { describe, expect, it } from "vitest";
import { performance, technicals } from "./analytics";
import { companyFinancials, replayCases, valuationBaseline } from "./company-replay";
import { equityWeights, fundWeights, overlap } from "./fund-overlap";
import { advance, dateAt, fresh, fxRate, initialDraft, market, review, type Replay } from "./operations-replay";
import { frontierInputs } from "./frontier-replay";
import { defaults, frontierModel } from "./portfolio-frontier";
import { calculate } from "./valuation";

describe("matched benchmarks, company and fund fixtures", () => {
  it("translates both benchmark legs using matching EUR dates", () => {
    const state = advance(fresh());
    for (const comparator of ["market","technology"] as const) {
      const base = performance(state,60,"USD",comparator);
      const euro = performance(state,60,"EUR",comparator);
      expect(euro.points.map(point => point.date)).toEqual(base.points.map(point => point.date));
      const factor = fxRate(euro.points.at(-1)!.date)/fxRate(euro.points[0].date);
      expect(1+euro.total).toBeCloseTo((1+base.total)*factor,12);
      expect(1+euro.benchmarkReturn).toBeCloseTo((1+base.benchmarkReturn)*factor,12);
    }
    expect(performance(state,60,"EUR","technology").benchmarkReturn)
      .not.toBeCloseTo(performance(state,60,"EUR","market").benchmarkReturn,4);
  });
  it("normalizes fund sleeves and reconciles their overlap", () => {
    const [broad,tech] = market.funds.map(fundWeights);
    for (const sleeve of [broad,tech,equityWeights(fresh())]) {
      expect(Object.values(sleeve).reduce((sum,w) => sum+w,0)).toBeCloseTo(1,12);
      expect(overlap(sleeve,sleeve)).toBeCloseTo(1,12);
    }
    expect(overlap(broad,tech)).toBeCloseTo(Object.keys(tech).length / Object.keys(market.filings).length);
    expect(overlap(tech,broad)).toBeCloseTo(overlap(broad,tech));
  });
  it("uses only available filings and validates every issuer’s default DCF", () => {
    const state = fresh();
    for (const issuer of market.instruments.filter(item=>Object.hasOwn(market.filings,item.symbol))) {
      const marketMarks = technicals(state, issuer.symbol);
      expect(marketMarks.fromHigh).toBeLessThanOrEqual(0);
      expect(marketMarks.rsi).toBeGreaterThanOrEqual(0);
      expect(marketMarks.rsi).toBeLessThanOrEqual(100);
      expect(companyFinancials(state,issuer.symbol).quarters.every(q => q.published <= dateAt(state))).toBe(true);
      const base = valuationBaseline(state,issuer.symbol);
      const cases = replayCases(base);
      for (const item of Object.values(cases)) {
        const result = calculate(base,item);
        if ("error" in result) throw new Error(`${issuer.symbol}: ${result.error}`);
        expect(result.rows).toHaveLength(5);
        expect(result.equity).toBeCloseTo(result.enterprise-result.netDebt,4);
        expect(result.perShare).toBeCloseTo(result.equity/base.diluted,10);
      }
      expect(calculate(base,{...cases.base,wacc:2,terminal:2})).toHaveProperty("error");
    }
  });
  it("optimizes a replay portfolio with more than six actual simulated holdings", () => {
    let state: Replay = fresh();
    const newNames = market.instruments.filter(issuer => !state.positions.some(row => row.symbol === issuer.symbol)).slice(0,4);
    for (const choice of newNames) {
      const plan = review(state,choice.symbol,{...initialDraft(state,choice.symbol),shares:["1","1"],limits:["400","350"]});
      if (typeof plan === "string") throw new Error(plan);
      state = {...state,plans:[...state.plans,plan]};
    }
    state = advance(advance(state));
    expect(state.positions.length).toBeGreaterThan(6);
    const input = frontierInputs(state,252);
    const result = frontierModel(input,defaults);
    expect(result.points[0].weights).toHaveLength(state.positions.length+1);
    expect(input.excluded).toEqual([]);
    const broken = {...input, covariance_daily: input.covariance_daily.map(row => row.map(_value => 0))};
    expect(() => frontierModel(broken,defaults)).toThrow("history");
  });
});
