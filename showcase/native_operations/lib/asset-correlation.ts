export type CorrelationAsset = {
  asset_id: string; symbol: string; nav_weight: number; kind: "equity" | "fund" | "cash";
  can_receive: boolean; is_reserve: boolean; source: string;
};
export type CorrelationData = {
  view: "portfolio"; status: "available" | "unavailable"; window: number;
  return_currency: "EUR"; assets: CorrelationAsset[]; covariance_daily: number[][];
  diagnostic_series: {start_date: string; end_date: string; eur_returns: number[]}[];
  excluded: {symbol: string; nav_weight: number; reason: string; history_end?: string}[];
  observations: number; start_date: string; end_date: string; holdings_as_of: string;
  holdings_snapshot_id: string; sample_policy: string; minimum_observations: number;
  annualization_factor: number; history_freshness: "synthetic_replay" | "stale";
  covered_nav_weight: number; scenario_enabled: boolean;
};
