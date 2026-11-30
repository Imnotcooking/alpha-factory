import { market, dateAt, fxRate, type Replay } from "./operations-replay";

export const usd = (cents: number) => new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(cents / 100);
export const eur = (cents: number, rate = market.eurPerUsd) => new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR" }).format(cents * rate / 100);
export const percent = (value: number | null) => value === null ? "—" : `${(value * 100).toFixed(2)}%`;
export const number = (value: number | null) => value === null ? "—" : value.toFixed(2);
const mean = (xs: number[]) => xs.reduce((sum, value) => sum + value, 0) / xs.length;
const covariance = (a: number[], b: number[]) => {
  const x = mean(a), y = mean(b);
  return a.reduce((sum, value, i) => sum + (value - x) * (b[i] - y), 0) / (a.length - 1);
};
const deviation = (xs: number[]) => Math.sqrt(covariance(xs, xs));
const returns = (xs: number[]) => xs.slice(1).map((value, i) => value / xs[i] - 1);
const ratio = (top: number, bottom: number) => bottom > 0 ? top / bottom : null;

export type Benchmark = "market" | "technology";
export function performance(state: Replay, days?: number, currency: "USD" | "EUR" = "USD", comparator: Benchmark = "market") {
  const benchmark = (comparator === "market" ? market.benchmark : market.technologyBenchmark) as Record<string, number>;
  const translate = (date: string) => currency === "EUR" ? fxRate(date) : 1;
  const matched = state.points.filter((point) => Object.hasOwn(benchmark, point.date));
  const points = days ? matched.slice(-days) : matched;
  const nav = points.map((point) => point.net_liquidation * translate(point.date));
  const index = points.map((point) => benchmark[point.date] * translate(point.date));
  const daily = returns(nav), bench = returns(index);
  const active = daily.map((value, i) => value - bench[i]);
  let peak = nav[0], drawdown = 0;
  for (const value of nav) {
    peak = Math.max(peak, value);
    drawdown = Math.min(drawdown, value / peak - 1);
  }
  return {
    points: points.map((point, i) => ({ date: point.date, portfolio: 100 * nav[i] / nav[0], benchmark: 100 * index[i] / index[0] })),
    total: nav.at(-1)! / nav[0] - 1, benchmarkReturn: index.at(-1)! / index[0] - 1,
    beta: ratio(covariance(daily, bench), covariance(bench, bench)),
    volatility: deviation(daily) * Math.sqrt(252), drawdown,
    sharpe: ratio(mean(daily) * Math.sqrt(252), deviation(daily)),
    informationRatio: ratio(mean(active) * Math.sqrt(252), deviation(active)),
  };
}

export function prices(state: Replay, symbol: string) {
  const historical = market.priceHistory.closes as Record<string, number[]>;
  return [...market.priceHistory.dates, ...market.dates.slice(1, state.cursor + 1)].map((date, i) => ({
    date,
    close: i < market.priceHistory.dates.length ? historical[symbol][i]
      : (market.closes[i - market.priceHistory.dates.length + 1] as Record<string, number>)[symbol],
  }));
}

export function correlationFrom(covarianceMatrix: number[][]) {
  return covarianceMatrix.map((row, i) => row.map((value, j) =>
    ratio(value, Math.sqrt(covarianceMatrix[i][i] * covarianceMatrix[j][j]))));
}

export function activity(state: Replay) {
  const seed = market.transactions;
  const later = state.plans.flatMap((plan) => plan.levels.flatMap((level) =>
    level.fill && level.fill.date > market.dates[0]
      ? [{ date: level.fill.date, symbol: plan.symbol, shares: plan.side === "trim" ? -level.shares : level.shares, price: level.fill.price, fee: 0 }]
      : []));
  return [...seed, ...later].sort((a, b) => b.date.localeCompare(a.date));
}

export function candidates(state: Replay) {
  const marks = (market.momentum as Record<string, Record<string, number>>)[dateAt(state)];
  return Object.entries(marks).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

export function technicals(state: Replay, symbol: string) {
  const series = prices(state, symbol).map(row => row.close);
  const price = series.at(-1)!;
  const movements = series.slice(1).map((value,i) => value - series[i]);
  let upside = mean(movements.slice(0,14).map(move => Math.max(0,move)));
  let downside = mean(movements.slice(0,14).map(move => Math.max(0,-move)));
  for (const move of movements.slice(14)) {
    upside = (13 * upside + Math.max(0,move)) / 14;
    downside = (13 * downside + Math.max(0,-move)) / 14;
  }
  return {
    price, dayMove:price / series.at(-2)! - 1, sma50:mean(series.slice(-50)),
    sma200:mean(series.slice(-200)), fromHigh:price / Math.max(...series.slice(-252)) - 1,
    rsi:upside === downside ? 50 : downside === 0 ? 100 : 100 - 100 / (1 + upside / downside),
  };
}
