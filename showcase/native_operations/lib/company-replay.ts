import { prices } from "./analytics";
import { dateAt, type Replay } from "./operations-replay";
import { filings } from "./replay-records";
import { model, ttmModel, starterCases, type Baseline } from "./valuation";

export type FinancialBasis = "annual" | "quarterly" | "ttm";
export const financialBasisLabels: Record<FinancialBasis, string> = {
  annual: "Annual", quarterly: "Quarterly", ttm: "Trailing twelve months",
};
export type PriceObservation = ReturnType<typeof prices>[number];
type Quarter = ReturnType<typeof filings>[number];

function summarize(quarters: Quarter[]) {
  const last = quarters.at(-1)!;
  return {
    date: last.period, published: quarters.reduce((latest, row) => row.published > latest ? row.published : latest, ""),
    sales: quarters.reduce((sum,row) => sum + row.sales,0),
    earnings: quarters.reduce((sum,row) => sum + row.earnings,0),
    equity: last.equity, assets: last.assets, shares: last.shares,
  };
}

export function companyFinancials(state: Replay, symbol: string) {
  const statements = filings(symbol).filter(row => row.published <= dateAt(state)).sort((a,b) => a.period.localeCompare(b.period));
  const quarters = statements.slice(-4);
  const {sales, earnings, shares} = summarize(quarters);
  return {statements,quarters,sales,earnings,eps:earnings / shares};
}

export function financialTrend(statements: Quarter[], basis: FinancialBasis) {
  if (basis === "quarterly") return statements.map(row => summarize([row]));
  if (basis === "ttm") return statements.slice(3).map((_, i) => summarize(statements.slice(i,i+4)));
  const years = [...new Set(statements.map(row => row.period.slice(0,4)))];
  return years.flatMap(year => {
    const complete = statements.filter(row => row.period.startsWith(year));
    return complete.length === 4 ? [summarize(complete)] : [];
  });
}

function nextQuarterEnds(asOf: string) {
  const date = new Date(asOf);
  const quarter = Math.floor(date.getUTCMonth() / 3);
  const year = date.getUTCFullYear();
  const currentEnd = new Date(Date.UTC(year, (quarter+1)*3, 0)).toISOString().slice(0,10);
  const start = quarter + (currentEnd === asOf ? 1 : 0);
  return Array.from({length:4}, (_, index) => new Date(Date.UTC(year, (start+index+1)*3, 0)).toISOString().slice(0,10));
}

export function valuationBaseline(state: Replay, symbol: string, basis: FinancialBasis = "annual"): Baseline {
  const {statements,quarters} = companyFinancials(state,symbol);
  const snapshot = financialTrend(statements,basis).at(-1)!;
  const debt = snapshot.assets * .16;
  const cash = snapshot.assets * .08;
  const annualization = basis === "quarterly" ? 4 : 1;
  const revenue = snapshot.sales * annualization;
  const pretax = revenue * .10; // Positive denominator pins the assumed effective tax at 21%.
  const ebit = snapshot.earnings * annualization / .79 + debt * .04;
  const asOf = dateAt(state);
  const ends = basis === "annual" ? [] : nextQuarterEnds(asOf);
  return {
    id:`${symbol}:${basis}:${snapshot.date}`,ticker:symbol,model:basis === "annual" ? model : ttmModel,currency:"USD",units:"USD",
    share_basis:"Latest synthetic shares outstanding for this baseline",contract:{},
    year:Number((ends.at(-1) ?? snapshot.date).slice(0,4)) - (ends.length ? 1 : 0),
    period_end:snapshot.date,filed:snapshot.published,revenue,ebit,pretax,tax:.21 * pretax,
    operating_cash:0,capex:revenue*.05,da:revenue*.03,cash,short_investments:0,
    restricted_investments:0,other_financing:null,long_investments:null,debt,diluted:snapshot.shares,sources:[],
    ...(ends.length ? {
      forecast_quarter_ends:ends,valuation_date:asOf,
      quarters:ends.map(end => {
        const quarter = Number(end.slice(5,7))/3;
        const previous = quarters.find(row => Number(row.period.slice(5,7))/3 === quarter)!;
        return {year:Number(previous.period.slice(0,4)),quarter,end:previous.period,
          revenue:basis === "quarterly" ? snapshot.sales : previous.sales,url:""};
      }),
    } : {}),
  };
}

export function replayCases(base: Baseline) {
  const observed = Math.round(100 * base.ebit / base.revenue);
  return starterCases({...base,ebit:base.revenue*Math.min(65,Math.max(12,observed))/100});
}

const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

function volatility(closes: number[], span: number) {
  if (closes.length < span + 1) return null;
  const window = closes.slice(-span - 1);
  const returns = window.slice(1).map((close, i) => Math.log(close / window[i]));
  const mean = average(returns);
  return Math.sqrt(252 * returns.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (span - 1));
}

export function extendedTechnicals(history: PriceObservation[]) {
  const closes = history.map(row => row.close);
  return {
    sma45: closes.length >= 45 ? average(closes.slice(-45)) : null,
    hv20: volatility(closes,20),
    hv60: volatility(closes,60),
    momentum: closes.length >= 253 ? closes.at(-22)! / closes.at(-253)! - 1 : null,
  };
}

export type TechnicalMetric = "price" | "momentum" | "volatility";
export function technicalPlot(history: PriceObservation[], window: number, metric: TechnicalMetric) {
  const closes = history.map(item => item.close);
  const start = Math.max(0,history.length-window);
  return history.slice(start).map((row, offset) => {
    const index = start + offset;
    const last = closes[index];
    if (metric === "price") {
      const moving = (span: number) => index >= span-1 ? average(closes.slice(index+1-span,index+1)) / 100 : null;
      return {date:row.date, values:[last/100,moving(45),moving(50),moving(200)]};
    }
    if (metric === "momentum") {
      return {date:row.date,values:[index >= 252 ? 100*(closes[index-21] / closes[index-252] - 1) : null]};
    }
    return {date:row.date,values:[20,60].map(span => {
      const hv=volatility(closes.slice(Math.max(0,index-span),index+1),span);
      return hv === null ? null : hv*100;
    })};
  });
}
