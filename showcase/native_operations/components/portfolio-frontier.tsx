"use client";
import { useEffect, useState } from 'react';
import { GlassPanel } from './primitives';
import type { CorrelationData } from '@/lib/asset-correlation';
import { defaults, type Settings, type Frontier } from '@/lib/portfolio-frontier';
import { turnover } from '@/lib/frontier-optimizer';
import { FrontierPlot, pct, pp } from './frontier-plot';
import styles from './portfolio-frontier.module.css';

type Props={data:CorrelationData|null; loading:boolean; failed?:boolean; windowSize:number; setWindow:(n:number)=>void; zh:boolean};
type Outcome={result?:Frontier;error?:string};
const problems:Record<string,[string,string]>={
  stale:['The aligned price history has passed the freshness limit.','对齐的价格历史已超过时效限制。'],
  request:['The synthetic risk fixture could not be loaded.','读取缓存风险数据失败。请重新加载后重试。'],
  coverage:['This replay snapshot lacks eligible holdings or aligned history.','持仓快照、已验证的覆盖范围或储备金资料不足。'],
  history:['The matched EUR return sample is insufficient or inconsistent with the covariance data.','欧元收益样本不足或与协方差数据不一致。'],
  'cap-turnover':['Reaching the position cap requires more turnover than allowed.','达到单项上限需要更高的换手率。'],
  capacity:['The variable positions cannot absorb the available weight within this cap.','在此上限下，可调整持仓无法容纳全部权重。'],
  constraint:['The candidate failed the weight or turnover checks.','候选配置未通过权重或换手率校验。'],
  target:['The target return is outside the feasible range.','目标收益率超出可行范围。'],
  convergence:['The solver could not verify a solution at the stated tolerance.','求解结果未通过容差校验。'],
};

const exclusionReasons:Record<string,[string,string]>={
  stale_holding_history:['Saved price history is stale.','已保存价格历史过时。'],
  unsupported_or_unverified_identity:['No eligible instrument history for this frontier model.','此有效前沿模型无符合条件的证券历史。'],
  option_return_history_unavailable:['Option return history is unavailable.','期权收益历史不可用。'],
  reconciliation_residual:['Unassigned difference from broker NAV.','券商净资产未分配差额。'],
  unsupported_or_negative_cash:['Cash currency or signed balance is unsupported.','不支持此现金币种或有符号余额。'],
  invalid_or_insufficient_history_or_fx:['Insufficient verified prices or currency history.','已核实价格或汇率历史不足。'],
  short_or_invalid_position:['Short or invalid position for this long-only model.','此仅做多模型不含空头或无效持仓。'],
};

export function PortfolioFrontier({data,loading,failed,windowSize,setWindow,zh}:Props) {
  const t=(en:string,cn:string)=>zh?cn:en;
  const [settings,setSettings]=useState<Settings>(defaults);
  const [chosen,setChosen]=useState(4);
  const [inspection,inspect]=useState<number|null>(null);
  const [answer,setAnswer]=useState<(Outcome & {evidence:CorrelationData;settings:Settings})|null>(null);
  const ready=data?.view==='portfolio' && data.status!=='unavailable' && data.window===windowSize && data.scenario_enabled===true && data.history_freshness==='synthetic_replay';
  useEffect(()=>{
    if(!ready || !data) return;
    const worker=new Worker(new URL('../lib/frontier.worker.ts',import.meta.url));
    worker.onmessage=({data:reply}:MessageEvent<Outcome>)=>setAnswer({...reply,evidence:data,settings});
    worker.onerror=()=>setAnswer({error:'convergence',evidence:data,settings});
    worker.postMessage({evidence:data,settings});
    return ()=>worker.terminate();
  },[ready,data,settings]);
  const outcome=answer?.evidence===data && answer?.settings===settings?answer:null;
  const model=ready?outcome?.result:undefined;
  const selected=model?Math.min(chosen,model.points.length-1):0;
  const candidate=model?.points[selected];
  const index=inspection==null?selected:inspection;
  const inspected=index<0?model?.current:model?.points[index]??candidate;
  const choose=(i:number)=>{setChosen(i);inspect(null);};
  const update=(change:Partial<Settings>)=>{setSettings(old=>({...old,...change}));inspect(null);};
  const error=failed?'request':data?.history_freshness==='stale'?'stale':(!ready && !loading)?'coverage':outcome?.error;
  const exclusions=data?.view==='portfolio'?data.excluded:[];
  const nav=data?.covered_nav_weight;
  const assets=data?.assets??[];
  const comparison=(delta:number)=>Math.abs(delta)<.00005?t('Within rounding','舍入范围内'):(100*delta).toFixed(2)+' pp';
  const name=(i:number)=>i<0?t('Current weights','当前权重'):i===0?t('Minimum variance','最小方差'):t('Candidate ','候选 ')+i;
  const means=settings.shrinkMean?t('50% pooled means','50% 均值收缩'):t('Historical means','历史均值');
  const cov=settings.shrinkCov?t('20% diagonal shrinkage','20% 对角收缩'):t('Sample covariance','样本协方差');
  const inputs=[data?.observations+' '+t('days','日'),means,cov].join(' · ');
  const pointInputs=[inputs,t('Cap ','上限 ')+pct(settings.cap),t('Turnover ≤ ','换手率 ≤ ')+pct(settings.turnover)].join(' · ');
  const cash=(weights:number[])=>weights.reduce((sum,w,i)=>sum+(assets[i].kind==='cash'?w:0),0);
  return <section id="efficient-frontier" className={styles.anchor} aria-label={t('Estimated efficient frontier','估计有效前沿')}>
    <GlassPanel className={styles.card}>
      <header><h3>{t('Estimated efficient frontier','估计有效前沿')}</h3>
        <p>{t('Simulated current-weight model · gross estimates in EUR','当前权重模型 · 欧元计价的已覆盖持仓毛收益估计')}
        {nav!=null && Number.isFinite(nav) && <> · <b>{pct(nav)} {t('of NAV','净资产占比')}</b></>}</p>
        {data?.end_date && <p>{t('Matched EUR history through','匹配欧元历史截至')} {data.end_date}</p>}
        {exclusions.some(row=>row.reason==='stale_holding_history') &&
          <p>{t('Stale holdings are outside the model. See coverage for details.','历史已过时的持仓不在覆盖范围内。请查看覆盖明细。')}</p>}
      </header>
      {model && candidate && inspected && <div className={styles.layout}>
        <div>
          <div className={styles.legend}><span>◆ {t('Current','当前')}</span><span>■ {t('Minimum variance','最小方差')}</span><span>◎ {t('Selected','已选')}</span></div>
          <FrontierPlot model={model} selected={selected} select={choose} inspect={inspect} zh={zh} assumptions={pointInputs}/>
        </div>
        <div className={styles.readout}>
          <label>{t('Inspect allocation','查看配置')}<select value={selected} onChange={e=>choose(Number(e.target.value))}>
            {model.points.map((_,i)=><option key={i} value={i}>{name(i)}</option>)}</select></label>
          <div aria-live="polite"><h4>{name(index)}</h4>
            <div className={styles.values}><span>{t('Est. return','估计收益')}<strong data-estimate="return">{pct(inspected.ret)}</strong></span>
            <span>{t('Est. volatility','估计波动率')}<strong data-estimate="volatility">{pct(inspected.vol)}</strong></span></div>
            <small>{pointInputs}</small></div>
          <p>{t('Current weights','当前权重')} · {pct(model.current.ret)} {t('return','收益')} · {pct(model.current.vol)} {t('volatility','波动率')}</p>
        </div>
      </div>}
      {model && <div className={styles.comparisons}>{model.comparable ? <>
        {model.atReturn && model.atReturn.vol<=model.current.vol+1e-12 && <span>{t('Estimated risk reduction at or above current return','达到当前收益的估计风险降幅')} <b>{comparison(model.current.vol-model.atReturn.vol)}</b></span>}
        {model.atRisk && model.atRisk.ret>=model.current.ret-1e-12 && <span>{t('Estimated return gain at or below current risk','不超过当前风险的估计收益提升')} <b>{comparison(model.atRisk.ret-model.current.ret)}</b></span>}
      </>:<strong>{t('Current weights exceed the selected cap. Comparable improvements are unavailable.','当前权重超出所选上限，无法进行同约束比较。')}</strong>}</div>}
      {!model && <p role="status">{error?t(...(problems[error]??problems.convergence)):loading?t('Reading the synthetic EUR return sample…','正在读取已保存的欧元收益样本…'):t('Calculating from synthetic EUR returns…','正在使用已保存的欧元收益计算…')}
        {error==='stale'&&data?.end_date&&<> {t('Latest matched close','最近匹配收盘日期')} {data.end_date}.</>}</p>}
      <details><summary>{t('Model inputs and constraints','模型输入与约束')}</summary>
        <div className={styles.controls}>
          <label>{t('Aligned daily returns','对齐的日收益')}<select value={windowSize} onChange={e=>{inspect(null);setWindow(Number(e.target.value));}}>
            {[126,252].map(n=><option key={n} value={n}>{n} {t('observations requested','个目标观察值')}</option>)}</select></label>
          <label>{t('Expected returns','预期收益')}<select value={Number(settings.shrinkMean)} onChange={e=>update({shrinkMean:e.target.value==='1'})}>
            <option value="0">{t('Historical means','历史均值')}</option><option value="1">{t('50% toward cross-asset mean','向资产平均值收缩 50%')}</option></select></label>
          <label>{t('Covariance','协方差')}<select value={Number(settings.shrinkCov)} onChange={e=>update({shrinkCov:e.target.value==='1'})}>
            <option value="1">{t('20% diagonal shrinkage','20% 对角收缩')}</option><option value="0">{t('Sample covariance','样本协方差')}</option></select></label>
          <label>{t('Variable position cap','可变单项上限')}<select value={settings.cap} onChange={e=>update({cap:Number(e.target.value)})}>
            {[.01,.05,.06,.1,.15,.25,.5,1].map(v=><option key={v} value={v}>{pct(v)}</option>)}</select></label>
          <label>{t('One-way turnover limit','单向换手率上限')}<select value={settings.turnover} onChange={e=>update({turnover:Number(e.target.value)})}>
            {[0,.05,.1,.2,.5,1].map(v=><option key={v} value={v}>{v===1?t('Unrestricted','不限'):pct(v)}</option>)}</select></label>
        </div>
        <p>{t('Fixed at current weights: cash in each currency, reserve positions and any holdings you lock below. Caps apply to variable positions as a share of the sleeve.','各币种现金、储备持仓及在下方锁定的持仓按当前权重固定。可变持仓的上限以已覆盖部分为基数。')}</p>
        <fieldset className={styles.locks}><legend>{t('Hold weight fixed','锁定权重')}</legend>
          {assets.filter(a=>a.can_receive&&!a.is_reserve).map(a=><label key={a.asset_id}><input type="checkbox" checked={settings.locked.includes(a.asset_id)}
           onChange={e=>update({locked:e.target.checked?[...settings.locked,a.asset_id]:settings.locked.filter(id=>id!==a.asset_id)})}/>{a.symbol}</label>)}</fieldset>
      </details>
      {model && candidate && <details><summary>{t('Current and candidate weights','当前与候选权重')} · {pct(turnover(model.current.weights,candidate.weights))} {t('turnover','换手率')}</summary>
        <p>{t('Cash · current / candidate','现金 · 当前 / 候选')} {pct(cash(model.current.weights))} / {pct(cash(candidate.weights))}. {t('Percentage-point changes use the covered sleeve.','百分点变动以已覆盖持仓为基数。')}</p>
        <div className={styles.tableWrap} tabIndex={0} role="region" aria-label={t('Allocation weights','配置权重')}><table><thead><tr>
          {[t('Holding','持仓'),t('Current','当前'),name(selected),t('Change','变动')].map((h,i)=><th key={i}>{h}</th>)}</tr></thead><tbody>
          {assets.map((a,i)=><tr key={a.asset_id}><th scope="row">{a.symbol}</th><td>{pct(model.current.weights[i])}</td>
            <td>{pct(candidate.weights[i])}</td><td>{pp(candidate.weights[i]-model.current.weights[i])}</td></tr>)}</tbody></table></div>
        <p>{t('Return sensitivity with these weights held fixed','固定此组权重下的收益敏感性')} · {settings.shrinkMean?t('historical means','历史均值'):t('50% pooled means','50% 均值收缩')}.
        {' '}{t('Current','当前')} {pct(model.alternateCurrent)} · {name(selected)} {pct(model.alternateReturns[selected])}.</p>
      </details>}
      <details><summary>{t('Coverage, exclusions and method','覆盖范围、排除项及方法')}{exclusions.length>0 && <> · {exclusions.length} {t('excluded lines','项排除')}</>}</summary>
        {data && <><p>{t('Holdings valued','持仓估值时间')} {data.holdings_as_of??'—'} · {t('Snapshot','快照')} <code>{data.holdings_snapshot_id??'—'}</code></p>
          <p>{t('Historical sample','历史样本')} {data.start_date??'—'} → {data.end_date??'—'} · N={data.observations??'—'} · {data.history_freshness??'—'}</p></>}
        <p>{t('Each covered NAV weight is divided by total covered NAV. Current and candidate weights each sum to 100% of this sleeve. Exclusions stay outside both estimates.','各持仓净资产权重除以已覆盖净资产总额，当前与候选配置分别合计为该部分的 100%。排除项均未纳入两组估计。')}</p>
        {exclusions.length>0 && <ul>{exclusions.map((a,i)=><li key={i}>{a.symbol??t('Reconciliation residual','对账余项')} · {a.nav_weight==null?'—':pct(a.nav_weight)} NAV · {exclusionReasons[a.reason]?t(...exclusionReasons[a.reason]):a.reason.replaceAll('_',' ')} {a.history_end}</li>)}</ul>}
        <p>{t('The model applies current weights to historical daily EUR returns. Actual account performance reflects holdings and flows over time. Both allocations use the same sample, currency and estimates. Annual return is the arithmetic daily mean × 252. Annual volatility uses sample covariance × 252. The shrinkage option retains variances and multiplies off-diagonal covariances by 0.8. Pooled means move non-reserve security estimates halfway toward their equal-weight mean.','模型将当前权重应用于历史欧元日收益。账户实际业绩反映各期持仓与资金流。两种配置采用相同样本、币种及估计值。年收益为日均值 × 252。波动率基于样本协方差 × 252。收缩选项将非对角协方差乘以 0.8，保留方差。均值收缩将非储备证券各自的均值向其等权平均值收缩一半。')}</p>
        <p>{t('The seeded closes and synthetic FX observations share adjacent replay dates. Equity price returns exclude dividends. Cash reflects only FX movements and earns no interest. Estimates are gross of fees, spreads, taxes and market impact.','本币收益与欧洲央行汇率使用相同相邻日期，缺口不填补。汇率参考时间与交易所收盘时间不同。股票价格收益不含现金股息。基金代理采用同份额类别发行方净值及相应分配口径。现金计入汇率变动，不含利息。估计未扣除费用、价差、税项与市场冲击。')}</p>
        {!!assets.length && <p>{t('Sources in this sample','本样本来源')} · {Array.from(new Set(assets.map(a=>a.source))).join(' · ')}</p>}
        <p>{t('Long-only and fully funded. One-way turnover is half the sum of absolute weight changes. Each plotted candidate minimizes estimated variance at a feasible return floor. Budget, bounds, turnover and return floor are checked to 10⁻⁸, with a variance optimality gap at most 10⁻⁷. The return comparison refines the plotted frontier at the current volatility ceiling and uses a validated feasible point. Historical estimates depend on the sample and assumptions.','仅做多且全额出资。单向换手率为权重变动绝对值之和的一半。各候选点在可行收益下限上最小化估计方差。预算、边界、换手及目标收益容差为 10⁻⁸，方差最优性误差上界为 10⁻⁷。收益增幅采用在当前波动率上限附近细化求解并通过验证的可行点。历史估计取决于样本与假设。')}</p>
      </details>
    </GlassPanel>
  </section>;
}
