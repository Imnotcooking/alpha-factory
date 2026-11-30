import { market, holdings, dateAt, type Replay } from "./operations-replay";

export const usd = (cents: number) => new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(cents / 100);
export const eur = (cents: number) => new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR" }).format(cents * market.eurPerUsd / 100);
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

export function performance(state: Replay, days?: number) {
  const benchmark = market.benchmark as Record<string, number>;
  const matched = state.points.filter((point) => Object.hasOwn(benchmark, point.date));
  const points = days ? matched.slice(-days) : matched;
  const nav = points.map((point) => point.net_liquidation);
  const index = points.map((point) => benchmark[point.date]);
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

export function risk(state: Replay) {
  const symbols = holdings(state).map((row) => row.symbol);
  const daily = symbols.map((symbol) => returns(prices(state, symbol).slice(-60).map((row) => row.close)));
  const covarianceMatrix = daily.map((row) => daily.map((other) => covariance(row, other)));
  const correlation = covarianceMatrix.map((row, i) => row.map((value, j) =>
    ratio(value, Math.sqrt(covarianceMatrix[i][i] * covarianceMatrix[j][j]))));
  const annualMeans = daily.map((row) => 252 * mean(row));
  // Evaluate all fully invested long-only portfolios on a 25-point percentage grid.
  const candidates: { weights: number[]; expected: number; volatility: number }[] = [];
  function sample(weights: number[], remaining: number) {
    if (weights.length === symbols.length - 1) {
      const vector = [...weights, remaining].map((weight) => weight / 4);
      const expected = vector.reduce((sum, weight, i) => sum + weight * annualMeans[i], 0);
      const variance = vector.reduce((sum, weight, i) => sum + weight * vector.reduce(
        (inner, other, j) => inner + other * covarianceMatrix[i][j], 0), 0);
      candidates.push({ weights: vector, expected, volatility: Math.sqrt(Math.max(0, variance) * 252) });
      return;
    }
    for (let step = 0; step <= remaining; step++) sample([...weights, step], remaining - step);
  }
  // Limit the estimator to portfolios with at most six holdings so visitor additions cannot cause combinatorial growth.
  const frontierState = symbols.length <= 6;
  if (frontierState) sample([], 4);
  let best = -Infinity;
  const frontier = candidates.sort((a, b) => a.volatility - b.volatility || b.expected - a.expected)
    .filter((point) => {
      if (point.expected <= best + 1e-12) return false;
      best = point.expected;
      return true;
    });
  return { symbols, correlation, frontier, simulatedCandidates: candidates.length };
}

export function activity(state: Replay) {
  const seed = market.transactions;
  const later = state.plans.flatMap((plan) => plan.levels.flatMap((level) =>
    level.fill && level.fill.date > market.dates[0]
      ? [{ date: level.fill.date, symbol: plan.symbol, shares: level.shares, price: level.fill.price, fee: 0 }]
      : []));
  return [...seed, ...later].sort((a, b) => b.date.localeCompare(a.date));
}

export function candidates(state: Replay) {
  const marks = (market.momentum as Record<string, Record<string, number>>)[dateAt(state)];
  return Object.entries(marks).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

export function discountedValue(sales: number, shares: number, margin: number, growth: number, rate: number, terminal: number) {
  if (sales <= 0 || shares <= 0 || rate <= terminal || growth <= -1 || margin <= 0) return null;
  const flows = Array.from({ length: 5 }, (_, i) => sales * margin * (1 + growth) ** (i + 1));
  const pv = flows.reduce((sum, cash, i) => sum + cash / (1 + rate) ** (i + 1), 0);
  return (pv + flows[4] * (1 + terminal) / (rate - terminal) / (1 + rate) ** 5) / shares;
}
