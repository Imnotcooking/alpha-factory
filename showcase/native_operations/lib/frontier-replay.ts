import type { CorrelationData } from "./asset-correlation";
import { prices } from "./analytics";
import { dateAt, holdings, market, type Replay } from "./operations-replay";
export const fxRate = (date: string) => (market.fxEurPerUsd as Record<string, number>)[date];

export function frontierInputs(state: Replay, window: number): CorrelationData {
  const positions = holdings(state);
  const nav = state.cash + positions.reduce((sum, position) => sum + position.value, 0);
  const marked = positions.map(row => prices(state, row.symbol).slice(-(window + 1)));
  const dates = marked[0].map(row => row.date);
  if (marked.some(rows => rows.length !== dates.length || rows.some((row,i) => row.date !== dates[i]))) {
    throw new Error("Synthetic holding dates do not align.");
  }
  const observations = dates.slice(1).map((date,i) => {
    const fx = fxRate(date) / fxRate(dates[i]);
    return {start_date:dates[i], end_date:date,
      eur_returns: [...marked.map(series => series[i+1].close / series[i].close * fx - 1), fx - 1]};
  });
  const assets: CorrelationData["assets"] = [
    ...positions.map(row => ({asset_id:row.symbol,symbol:row.symbol,nav_weight:row.value/nav,
      kind:"equity" as const,source:"Seeded synthetic closing marks",can_receive:true,is_reserve:false})),
    {asset_id:"USD-CASH", symbol:"USD cash",nav_weight:state.cash/nav,kind:"cash",source:"Synthetic USD cash and FX",can_receive:false,is_reserve:true},
  ];
  const means = assets.map((_,i) => observations.reduce((sum,row) => sum+row.eur_returns[i],0)/observations.length);
  const covariance_daily = means.map((mean,i) => means.map((other,j) => observations.reduce(
    (sum,row) => sum+(row.eur_returns[i]-mean)*(row.eur_returns[j]-other),0)/(observations.length-1)));
  return {
    view:"portfolio",status:"available",window,return_currency:"EUR",assets,covariance_daily,
    diagnostic_series:observations,excluded:[],observations:observations.length,start_date:dates[0],
    end_date:dates.at(-1)!,holdings_as_of:dateAt(state),holdings_snapshot_id:`${market.account} · ${dateAt(state)}`,
    sample_policy:"common_exact_adjacent_intervals_no_fill",minimum_observations:126,annualization_factor:252,
    history_freshness:"synthetic_replay",covered_nav_weight:1,scenario_enabled:true,
  };
}
