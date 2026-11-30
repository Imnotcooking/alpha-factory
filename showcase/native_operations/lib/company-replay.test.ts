import { describe, expect, it } from "vitest";
import { extendedTechnicals, companyFinancials, financialTrend, replayCases, technicalPlot, valuationBaseline } from "./company-replay";
import { advance, dateAt, fresh, market } from "./operations-replay";
import { prices } from "./analytics";
import { calculate } from "./valuation";

describe("company financial and technical views", () => {
  it("builds complete annual and trailing windows from published quarters", () => {
    const state = fresh();
    const {statements} = companyFinancials(state,market.seedPlan.symbol);
    for (const basis of ["quarterly","annual","ttm"] as const) {
      const rows = financialTrend(statements,basis);
      expect(rows.every(row => row.published <= dateAt(state))).toBe(true);
      if (basis === "annual") {
        expect(rows.length).toBeGreaterThanOrEqual(5);
        expect(rows.every(row => row.date.endsWith("-12-31"))).toBe(true);
      }
      if (basis === "ttm") {
        expect(rows.at(-1)?.sales).toBe(statements.slice(-4).reduce((sum,row) => sum + row.sales,0));
      }
    }
  });

  it("uses separate annual, quarterly and matching seasonal FCFF bases", () => {
    let state = fresh();
    for (let i=1;i<market.dates.length;i++) state = advance(state);
    const {statements} = companyFinancials(state,market.seedPlan.symbol);
    for (const basis of ["annual","quarterly","ttm"] as const) {
      const base = valuationBaseline(state,market.seedPlan.symbol,basis);
      const result = calculate(base,replayCases(base).base);
      if ("error" in result) throw new Error(result.error);
      if (basis === "annual") expect(result.rows).toHaveLength(5);
      else {
        expect(result.rows).toHaveLength(8);
        expect(Date.parse(base.forecast_quarter_ends![0])).toBeGreaterThan(Date.parse(dateAt(state)));
        expect(result.rows[0].remaining).toBeLessThanOrEqual(result.rows[0].fcff);
      }
      if (basis === "quarterly") expect(base.revenue).toBe(statements.at(-1)!.sales*4);
    }
  });

  it("reconciles the latest technical chart points to the readout", () => {
    const history = prices(fresh(),market.seedPlan.symbol);
    const technical = extendedTechnicals(history);
    expect(technicalPlot(history,60,"price").at(-1)?.values[1]).toBeCloseTo(technical.sma45!/100);
    expect(technicalPlot(history,60,"volatility").at(-1)?.values[1]).toBeCloseTo(technical.hv60!*100);
    expect(technicalPlot(history,60,"momentum").at(-1)?.values[0]).toBeCloseTo(technical.momentum!*100);
  });
});
