import type { CorrelationData } from './asset-correlation';
import { curve, estimate } from './frontier-optimizer';

export type Settings = { cap: number; turnover: number; shrinkMean: boolean; shrinkCov: boolean; locked: string[] };
export const defaults: Settings = { cap:.5, turnover:.20, shrinkMean:false, shrinkCov:true, locked:[] };

export function frontierModel(d: CorrelationData, settings: Settings) {
  if (d.view!=='portfolio' || d.status==='unavailable') throw Error('coverage');
  if (d.history_freshness==='stale') throw Error('stale');
  if (!d.scenario_enabled || d.history_freshness!=='synthetic_replay' || !d.holdings_snapshot_id || !d.holdings_as_of) throw Error('coverage');
  const assets=d.assets, rows=d.diagnostic_series, nav=d.covered_nav_weight;
  if (nav==null || !Number.isFinite(nav) || nav<=0 || assets.length<2 ||
      assets.some(a=>!Number.isFinite(a.nav_weight)||a.nav_weight<0||!a.asset_id) ||
      new Set(assets.map(a=>a.asset_id)).size!==assets.length ||
      Math.abs(assets.reduce((v,a)=>v+a.nav_weight,0)-nav)>1e-8) throw Error('coverage');
  if (d.return_currency!=='EUR' || d.sample_policy!=='common_exact_adjacent_intervals_no_fill' ||
      d.annualization_factor!==252 || ![126,252].includes(d.window) || rows.length!==d.observations ||
      rows.length<Math.max(126,d.minimum_observations??126) || rows.length>d.window ||
      rows[0].start_date!==d.start_date || rows.at(-1)?.end_date!==d.end_date ||
      rows.some((r,k)=>!/^\d{4}-\d\d-\d\d$/.test(r.start_date)||!/^\d{4}-\d\d-\d\d$/.test(r.end_date)||
        r.start_date>=r.end_date || (k>0 && rows[k-1].end_date>r.start_date) ||
        r.eur_returns.length!==assets.length || r.eur_returns.some(v=>!Number.isFinite(v)))) throw Error('history');
  if (![settings.cap,settings.turnover].every(v=>Number.isFinite(v)&&v>=0&&v<=1)) throw Error('constraint');
  const current=assets.map(a=>a.nav_weight/nav);
  const fixed=assets.map(a=>a.is_reserve || !a.can_receive || settings.locked.includes(a.asset_id));
  const limits={current,lower:current.map((w,i)=>fixed[i]?w:0),
    upper:current.map((w,i)=>fixed[i]?w:settings.cap),turnover:settings.turnover};
  const daily=assets.map((_,i)=>rows.reduce((sum,r)=>sum+r.eur_returns[i],0)/rows.length);
  const means=daily.map(x=>252*x);
  const adjustable=assets.map((a,i)=>!a.is_reserve && a.can_receive?i:-1).filter(i=>i>=0);
  const center=adjustable.reduce((sum,i)=>sum+means[i],0)/(adjustable.length||1);
  const pooled=means.map((m,i)=>adjustable.includes(i)?(m+center)/2:m);
  // Center the actual aligned EUR vectors so constant cash and singular assets are valid.
  const centered=rows.map(r=>r.eur_returns.map((v,i)=>v-daily[i]));
  const covariance=assets.map((_,i)=>assets.map((__,j)=>{
    const annual=centered.reduce((sum,r)=>sum+r[i]*r[j],0)*252/(rows.length-1);
    const service=d.covariance_daily[i]?.[j];
    if (typeof service!=='number'||!Number.isFinite(service)||Math.abs(annual-service*252)>1e-8) throw Error('history');
    return i!==j && settings.shrinkCov ? annual*.8 : annual;
  }));
  const mu=settings.shrinkMean?pooled:means;
  const result=curve(mu,covariance,limits);
  const alternate=settings.shrinkMean?means:pooled;
  return {...result,
    alternateCurrent:estimate(current,alternate,covariance).ret,
    alternateReturns:result.points.map(p=>estimate(p.weights,alternate,covariance).ret)};
}
export type Frontier = ReturnType<typeof frontierModel>;
