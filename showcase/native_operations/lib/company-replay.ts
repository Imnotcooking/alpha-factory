import { dateAt, type Replay } from "./operations-replay";
import { filings } from "./replay-records";
import { model, starterCases, type Baseline } from "./valuation";

export function companyFinancials(state: Replay, symbol: string) {
  const statements = filings(symbol).filter(row => row.published <= dateAt(state)).sort((a,b) => a.period.localeCompare(b.period));
  const quarters = statements.slice(-4);
  const last = quarters.at(-1)!;
  const sales = quarters.reduce((sum,row) => sum + row.sales,0);
  const earnings = quarters.reduce((sum,row) => sum + row.earnings,0);
  return {statements,quarters,last,sales,earnings,eps:earnings / last.shares};
}

export function valuationBaseline(state: Replay, symbol: string): Baseline {
  const {last,sales,earnings} = companyFinancials(state,symbol);
  const debt = last.assets * .16;
  const cash = last.assets * .08;
  const pretax = sales * .10; // Positive denominator pins the assumed effective tax at 21%.
  const ebit = earnings / .79 + debt * .04;
  return {
    id:`${symbol}:${last.period}`,ticker:symbol,model,currency:"USD",units:"USD",
    share_basis:"Latest synthetic shares outstanding",contract:{},year:Number(last.period.slice(0,4)),
    period_end:last.period,filed:last.published,revenue:sales,ebit,pretax,tax:.21 * pretax,
    operating_cash:0,capex:sales*.05,da:sales*.03,cash,short_investments:0,
    restricted_investments:0,other_financing:null,long_investments:null,debt,diluted:last.shares,sources:[],
  };
}
export function replayCases(base: Baseline) {
  const observed = Math.round(100 * base.ebit / base.revenue);
  const start = starterCases({...base,ebit:base.revenue*Math.min(65,Math.max(12,observed))/100});
  return start;
}
