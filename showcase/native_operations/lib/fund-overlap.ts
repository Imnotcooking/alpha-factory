import { holdings, market, type Replay } from "./operations-replay";

type Weights = Record<string, number>;
export const fundWeights = (fund: typeof market.funds[number]): Weights =>
  Object.fromEntries(fund.holdings.map(row => [row.symbol,row.weight]));
export function overlap(left: Weights, right: Weights) {
  return Object.entries(left).reduce((sum,[symbol,weight]) => sum + Math.min(weight,right[symbol] ?? 0),0);
}
export function equityWeights(state: Replay): Weights {
  const positions = holdings(state);
  const value = positions.reduce((sum,row) => sum + row.value,0);
  return Object.fromEntries(positions.map(row => [row.symbol,row.value / value]));
}
