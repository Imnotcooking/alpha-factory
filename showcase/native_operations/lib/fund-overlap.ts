import { holdings, market, type Replay } from "./operations-replay";

type Weights = Record<string, number>;
export const fundWeights = (fund: typeof market.funds[number]): Weights =>
  Object.fromEntries(fund.holdings.map(row => [row.symbol,row.weight]));
export function overlap(left: Weights, right: Weights) {
  return Object.entries(left).reduce((sum,[symbol,weight]) => sum + Math.min(weight,right[symbol] ?? 0),0);
}
export function portfolioLookThrough(state: Replay) {
  const positions = holdings(state);
  const nav = state.cash + positions.reduce((sum,row)=>sum+row.value,0);
  const direct: Weights = {}, indirect: Weights = {};
  const funds: {id:string;name:string;weight:number}[] = [];
  for (const row of positions) {
    const weight = row.value/nav;
    const fund = market.funds.find(item => item.id === row.symbol);
    if (!fund) {
      direct[row.symbol] = weight;
      continue;
    }
    funds.push({id:fund.id,name:fund.name,weight});
    for (const constituent of fund.holdings) {
      indirect[constituent.symbol] = (indirect[constituent.symbol]??0) + weight*constituent.weight;
    }
  }
  return {direct,indirect,funds,cash:state.cash/nav};
}
export function equityWeights(state: Replay): Weights {
  const {direct,indirect,cash} = portfolioLookThrough(state);
  const symbols = new Set([...Object.keys(direct),...Object.keys(indirect)]);
  return Object.fromEntries([...symbols].map(symbol=>[symbol,((direct[symbol]??0)+(indirect[symbol]??0))/(1-cash)]));
}
