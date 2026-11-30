import type { CorrelationData } from "./asset-correlation";
import { prices } from "./analytics";
import { dateAt, holdings, market, fxRate, type Replay } from "./operations-replay";
export { fxRate } from "./operations-replay";

export function frontierInputs(state: Replay, window: number, history = prices): CorrelationData {
  const positions = holdings(state);
  const nav = state.cash + positions.reduce((sum, position) => sum + position.value, 0);
  const dates = prices(state, market.seedPlan.symbol).slice(-(window+1)).map(row => row.date);
  const eligible = positions.map(row => ({ row, series: history(state,row.symbol).slice(-(window+1)) }));
  const included = eligible.filter(({series}) => series.length === dates.length
    && series.every((point,i) => point.date === dates[i] && Number.isFinite(point.close) && point.close > 0));
  const covered = new Set(included.map(({row})=>row.symbol));
  const excluded = positions.filter(row=>!covered.has(row.symbol)).map(row=>({
    symbol:row.symbol,nav_weight:row.value/nav,reason:"invalid_or_insufficient_history_or_fx",
  }));
  const observations = dates.slice(1).map((date,i) => {
    const fx = fxRate(date) / fxRate(dates[i]);
    return {start_date:dates[i], end_date:date,
      eur_returns: [...included.map(({series}) => series[i+1].close / series[i].close * fx - 1), fx - 1]};
  });
  const assets: CorrelationData["assets"] = [
    ...included.map(({row}) => {
      const fund = market.funds.some(item=>item.id===row.symbol);
      return {asset_id:row.symbol,symbol:row.symbol,nav_weight:row.value/nav,
        kind:fund?"fund" as const:"equity" as const,
        source:fund?"Synthetic daily-rebalanced fund closes":"Seeded synthetic closing marks",
        can_receive:!fund,is_reserve:fund};
    }),
    {asset_id:"USD-CASH", symbol:"USD cash",nav_weight:state.cash/nav,kind:"cash",source:"Synthetic USD cash and FX",can_receive:false,is_reserve:true},
  ];
  const means = assets.map((_,i) => observations.reduce((sum,row) => sum+row.eur_returns[i],0)/observations.length);
  const covariance_daily = means.map((mean,i) => means.map((other,j) => observations.reduce(
    (sum,row) => sum+(row.eur_returns[i]-mean)*(row.eur_returns[j]-other),0)/(observations.length-1)));
  const ready = included.length > 0 && observations.length >= 126;
  return {
    view:"portfolio",status:ready?"available":"unavailable",window,return_currency:"EUR",assets,covariance_daily,
    diagnostic_series:observations,excluded,observations:observations.length,start_date:dates[0],
    end_date:dates.at(-1)!,holdings_as_of:dateAt(state),holdings_snapshot_id:`${market.account} · ${dateAt(state)}`,
    sample_policy:"common_exact_adjacent_intervals_no_fill",minimum_observations:126,annualization_factor:252,
    history_freshness:"synthetic_replay",covered_nav_weight:assets.reduce((sum,asset)=>sum+asset.nav_weight,0),
    scenario_enabled:ready,
  };
}
