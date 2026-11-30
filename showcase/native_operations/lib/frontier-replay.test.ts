import { describe, expect, it } from "vitest";
import { frontierInputs, fxRate } from "./frontier-replay";
import { defaults, frontierModel } from "./portfolio-frontier";
import { prices } from "./analytics";
import { advance, fresh } from "./operations-replay";
import { dot, gapTolerance, turnover } from "./frontier-optimizer";

describe("constrained EUR replay frontier", () => {
  it("reconciles all weight vectors, FX returns and variance", () => {
    for (const state of [fresh(), advance(advance(fresh()))]) {
      for (const window of [126,252]) {
        const input = frontierInputs(state, window);
        expect(input.diagnostic_series).toHaveLength(window);
        expect(input.end_date).toBe(state.points.at(-1)!.date);
        expect(input.assets.reduce((sum,asset) => sum + asset.nav_weight,0)).toBeCloseTo(1,10);
        const row = input.diagnostic_series.at(-1)!;
        expect(row.eur_returns.at(-1)).toBeCloseTo(fxRate(row.end_date) / fxRate(row.start_date) - 1, 12);
        for (const [i,covariance] of input.covariance_daily.entries()) {
          expect(covariance[i]).toBeGreaterThanOrEqual(0);
          for (const [j,value] of covariance.entries()) expect(value).toBeCloseTo(input.covariance_daily[j][i],12);
        }
        for (const shrinkCov of [false,true]) {
          const model = frontierModel(input, { ...defaults, shrinkCov });
          const multiplier = shrinkCov ? .8 : 1;
          const cash = input.assets.at(-1)!.nav_weight;
          const covariance = input.covariance_daily.map((series,i) => series.map((value,j) => 252*value*(i===j?1:multiplier)));
          expect(model.points.length).toBeGreaterThan(1);
          for (const point of [model.current,...model.points]) {
            expect(point.weights.reduce((sum,value) => sum+value,0)).toBeCloseTo(1,9);
            expect(point.weights.at(-1)).toBeCloseTo(cash,9);
            expect(turnover(point.weights,model.current.weights)).toBeLessThanOrEqual(defaults.turnover+1e-8);
            expect(point.weights.every((weight,i) => weight>=-1e-8 && (i === point.weights.length-1 || weight<=defaults.cap+1e-8))).toBe(true);
            expect(point.vol ** 2).toBeCloseTo(dot(point.weights,covariance.map(series => dot(series,point.weights))),12);
            if ("gap" in point) expect(point.gap).toBeLessThanOrEqual(gapTolerance);
          }
        }
      }
    }
  });
  it("normalizes a covered sleeve and rejects ambiguous coverage", () => {
    const input = frontierInputs(fresh(),252);
    const [omitted,...assets] = input.assets;
    const covered = {
      ...input, assets, covered_nav_weight:1-omitted.nav_weight,
      excluded:[{symbol:omitted.symbol,nav_weight:omitted.nav_weight,reason:"invalid_or_insufficient_history_or_fx"}],
      covariance_daily:input.covariance_daily.slice(1).map(values => values.slice(1)),
      diagnostic_series:input.diagnostic_series.map(row => ({...row,eur_returns:row.eur_returns.slice(1)})),
    };
    const result = frontierModel(covered,defaults);
    expect(result.current.weights).toHaveLength(assets.length);
    expect(result.current.weights.at(-1)).toBeCloseTo(assets.at(-1)!.nav_weight/covered.covered_nav_weight);
    expect(() => frontierModel({...covered,covered_nav_weight:1},defaults)).toThrow("coverage");
  });
  it("keeps the held fund fixed and excludes a holding with missing history", () => {
    const state = fresh();
    const complete = frontierInputs(state,252);
    const omitted = complete.assets.find(asset=>asset.kind==="equity")!;
    const missing = frontierInputs(state,252,(current,symbol)=>symbol===omitted.symbol?[]:prices(current,symbol));
    expect(missing.excluded[0].symbol).toBe(omitted.symbol);
    expect(missing.covered_nav_weight).toBeCloseTo(1-omitted.nav_weight,9);
    const idx = missing.assets.findIndex(asset=>asset.kind==="fund");
    expect(idx).toBeGreaterThanOrEqual(0);
    const model = frontierModel(missing,defaults);
    for (const point of model.points) expect(point.weights[idx]).toBeCloseTo(model.current.weights[idx],9);
  });
  it("supports fixed weights and rejects incompatible caps", () => {
    const input = frontierInputs(fresh(),126);
    const model = frontierModel(input,{...defaults,turnover:0});
    expect(model.points[0].weights).toEqual(model.current.weights);
    expect(() => frontierModel(input,{...defaults,cap:.01})).toThrow();
  });
});
