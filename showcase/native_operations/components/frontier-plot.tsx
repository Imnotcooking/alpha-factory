import { useId } from 'react';
import type { Frontier } from '@/lib/portfolio-frontier';
import type { Point } from '@/lib/frontier-optimizer';
import styles from './portfolio-frontier.module.css';

export const pct=(v:number)=>new Intl.NumberFormat('en',{style:'percent',minimumFractionDigits:2,maximumFractionDigits:2}).format(v);
export const pp=(v:number)=>(v>0.00005?'+':'')+(Math.abs(v)<0.00005?'0.00':(v*100).toFixed(2))+' pp';
type Props={ model:Frontier; selected:number; select:(i:number)=>void; inspect:(i:number|null)=>void; zh:boolean; assumptions:string };
export function FrontierPlot({model,selected,select,inspect,zh,assumptions}:Props) {
  const id=useId();
  const points=model.points, current=model.current;
  const all=[current,...points];
  function scale(values:number[],lo:number,hi:number) {
    const min=Math.min(...values), max=Math.max(...values), pad=Math.max(.002,(max-min)*.12);
    const left=min-pad,right=max+pad;
    return {pixel:(v:number)=>lo+(hi-lo)*(v-left)/(right-left),ticks:[min,(min+max)/2,max].filter((v,i,arr)=>i===0||v-arr[i-1]>.001)};
  }
  const x=scale(all.map(p=>p.vol),84,468), y=scale(all.map(p=>p.ret),199,16);
  const label=(i:number)=>i<0?(zh?'当前权重':'Current weights'):i===0?(zh?'最小方差':'Minimum variance'):(zh?'候选 ':'Candidate ')+i;
  const mark=(p:Point,i:number)=>{
    const focus=i===selected;
    const name=label(i)+' · '+pct(p.vol)+' '+(zh?'波动率':'volatility')+' · '+pct(p.ret)+' '+(zh?'估计收益':'estimated return')+' · '+assumptions;
    return <g key={i} role="button" aria-label={name} tabIndex={0} transform={`translate(${x.pixel(p.vol)} ${y.pixel(p.ret)})`}
      onPointerEnter={()=>inspect(i)} onPointerLeave={()=>inspect(null)} onFocus={()=>inspect(i)} onBlur={()=>inspect(null)}
      onClick={()=>i<0?inspect(i):select(i)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(i>=0) select(i);else inspect(i);}}}>
      <title>{name}</title>
      <circle r="12" fill="transparent"/>
      {focus && <circle r="9" fill="none" stroke="var(--frontier-selected)" strokeWidth="2"/>}
      {i<0?<path d="M0 -7 L7 0 L0 7 L-7 0 Z" fill="var(--frontier-current)"/>:
        i===0?<rect x="-5" y="-5" width="10" height="10" fill="var(--frontier-line)"/>:
        <circle r={focus?5:3.6} fill={focus?'var(--frontier-selected)':'var(--frontier-line)'}/>}
    </g>;
  };
  return <svg className={styles.plot} viewBox="0 0 490 250" role="group" aria-labelledby={id}>
    <title id={id}>{zh?'有效前沿、当前权重与最小方差配置':'Estimated frontier, current weights and minimum variance'}</title>
    {y.ticks.map((value,i)=><g key={i}><line x1="84" x2="468" y1={y.pixel(value)} y2={y.pixel(value)} className={styles.gridline}/>
      <text x="76" y={y.pixel(value)+4} textAnchor="end">{(100*value).toFixed(1)}%</text></g>)}
    {x.ticks.map((value,i)=><g key={i}><line x1={x.pixel(value)} x2={x.pixel(value)} y1="16" y2="199" className={styles.gridline}/>
      <text x={x.pixel(value)} y="218" textAnchor="middle">{(100*value).toFixed(1)}%</text></g>)}
    <text x="276" y="241" textAnchor="middle">{zh?'年化估计波动率':'Estimated annual volatility'}</text>
    <text transform="translate(12 109) rotate(-90)" textAnchor="middle">{zh?'年化估计收益':'Estimated annual return'}</text>
    <polyline points={points.map(p=>x.pixel(p.vol)+','+y.pixel(p.ret)).join(' ')} fill="none" stroke="var(--frontier-line)" strokeWidth="2.4"/>
    {points.map(mark)}{mark(current,-1)}
  </svg>;
}
