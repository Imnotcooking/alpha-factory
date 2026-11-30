"use client";
import {useEffect,useId,useMemo,useRef,useState,type CSSProperties} from 'react';
import {safeEvidence,type IndustryChain,type IndustryEdge} from '@/lib/company-relationships';
import {isSupporting,layout,tileHeight,tileWidth,traces} from '@/lib/industry-chain-layout';
import css from './industry-chain-diagram.module.css';

const sectorColors:Record<string,string>={
  'Chip manufacturing':'#9aafff','Chip design':'#68d5eb','Electronic components':'#c89af3',
  'Computing equipment':'#eeae75','Cloud services':'#69dbbc','Artificial intelligence':'#dea6ed',
  'Applications':'#9cc2ff','Data center infrastructure':'#e7bf72',finance:'#e2c684',
  healthcare:'#72d6c6',pharmaceuticals:'#b5a3f0',freight:'#95c8ef',ecommerce:'#eab594'
};
function accent(sector:string){
  return sectorColors[sector]??['#8bbbe8','#b7a4f0','#8fcec2','#eac396'][
    Array.from(sector).reduce((v,c)=>v+c.charCodeAt(0),0)%4];
}
function sectorName(sector:string){return sector.replaceAll('-',' ');}
function wrapLabel(label:string){
  const lines:string[]=[];
  for(const word of label.split(/\s+/)){
    const last=lines.length-1;
    if(last>=0&&lines[last].length+word.length<17)lines[last]+=' '+word;
    else lines.push(word);
  }
  return lines;
}
function Evidence({chain,edges}:{chain:IndustryChain;edges:IndustryEdge[]}) {
  const names=new Map(chain.nodes.map(n=>[n.id,n.name]));
  return <ol className={css.evidence}>{edges.map(e=>{
    const source=safeEvidence(e.source);
    return <li key={e.id} data-from-stage={e.fromStage} data-to-stage={e.toStage}><div><strong>{names.get(e.from)} {e.kind==='rivalry'?'↔':'→'} {names.get(e.to)}</strong>
      <small>{chain.stages[e.fromStage].label} {e.kind==='rivalry'?'↔':'→'} {chain.stages[e.toStage].label}</small><span>{e.label}</span></div>{source&&<a href={source} target="_blank" rel="noreferrer">Source · {e.date} ↗</a>}</li>;
  })}</ol>;
}
export default function IndustryChainDiagram({chain,onCenter,organizationIds=[]}:{chain:IndustryChain;organizationIds?:string[];onCenter:(ticker:string)=>void}){
  const [view,setView]=useState<'supply'|'competition'>('supply');
  const [traceKey,setTrace]=useState('');
  const [chosen,setChosen]=useState('');
  const [picked,setPicked]=useState('');
  const scroll=useRef<HTMLDivElement>(null);
  const rid=useId().replace(/[^a-zA-Z0-9_-]/g,'');
  const org=useMemo(()=>new Map(chain.nodes.map(n=>[n.id,n])),[chain]);
  const main=useMemo(()=>chain.edges.filter(e=>e.kind!=='rivalry'&&!isSupporting(chain,e)),[chain]);
  const rivals=useMemo(()=>chain.edges.filter(e=>e.kind==='rivalry'),[chain]);
  const support=useMemo(()=>chain.edges.filter(e=>e.kind!=='rivalry'&&isSupporting(chain,e)),[chain]);
  const routes=useMemo(()=>traces(chain,main),[chain,main]);
  const competition=view==='competition'||(!main.length&&!support.length);
  const activeTrace=competition?undefined:routes.find(t=>t.key===traceKey);
  const visible=competition?rivals:activeTrace?.edges??main;
  const feature=activeTrace??routes[0];
  const scene=useMemo(()=>layout(chain,visible,competition,feature?.edges??[]),[chain,visible,competition,feature]);
  const node=scene.vertices.find(v=>v.key===chosen);
  const incident=node?visible.filter(e=>(e.from===node.id&&e.fromStage===node.stage)||(e.to===node.id&&e.toStage===node.stage)):[];
  const selected=chain.edges.find(e=>e.id===picked);
  const emphasized=new Set((picked?[picked]:node?incident.map(e=>e.id):!competition?feature?.edges.map(e=>e.id):[])??[]);
  const root=scene.vertices.find(v=>v.id===chain.focus);
  function panTo(x:number,y:number){
    const box=scroll.current;
    if(box)box.scrollTo({left:Math.max(0,x-box.clientWidth/2+tileWidth/2),top:Math.max(0,y-98),behavior:'instant'});
  }
  useEffect(()=>{
    if(activeTrace){scroll.current?.scrollTo({top:0,left:0,behavior:'instant'});return;}
    if(root)panTo(root.x,root.y);
  },[chain.focus,root?.x,root?.y,activeTrace,competition]);
  function changeView(v:'supply'|'competition'){setView(v);setTrace('');setChosen('');setPicked('');}
  function selectEdge(e:IndustryEdge){setPicked(e.id===picked?'':e.id);setChosen('');}
  const symbol=(id:string)=>org.get(id)?.ticker||org.get(id)?.name||id;
  return <div className={css.explorer} data-industry-chain>
    <div className={css.toolbar}>
      <div className={css.tabs} role="group" aria-label="Relationship map view">
        <button aria-pressed={!competition} disabled={!main.length && !support.length} onClick={()=>changeView('supply')}>Supply chain</button>
        <button aria-pressed={competition} disabled={!rivals.length} onClick={()=>changeView('competition')}>Competition</button>
      </div>
      {!competition&&routes.length>0&&<label>Trace a chain <select aria-label="Trace a chain" value={traceKey} onChange={e=>{setTrace(e.target.value);setPicked('');setChosen('');}}>
        <option value="">All connections</option>{(['Upstream of','Downstream of','Through'] as const).map(group=>{
          const options=routes.filter(t=>(t.ids[0]===chain.focus?'Downstream of':t.ids.at(-1)===chain.focus?'Upstream of':'Through')===group);
          return options.length>0&&<optgroup key={group} label={group+' '+symbol(chain.focus)}>{options.map(t=><option key={t.key} value={t.key}>{t.ids.map(symbol).join(' → ')}</option>)}</optgroup>;
        })}
      </select></label>}
    </div>
    {!competition&&feature&&!activeTrace&&<button type="button" className={css.feature} onClick={()=>{setTrace(feature.key);setPicked('');setChosen('');}}>
      <span>Trace these links</span><strong>{feature.ids.map(symbol).join(' → ')}</strong><span aria-hidden="true">↗</span>
    </button>}
    {visible.length>0&&<div className={css.track} data-chain-track="main">
      <div className={css.nav}><span>{competition?'Competing business lines':'Operating relationships'}</span>
        <div><select aria-label="Jump to stage" value="" onChange={e=>{const c=scene.clusters.find(c=>c.key===e.target.value);if(c)panTo(c.x,c.y);}}>
          <option value="" disabled>Jump to stage</option>{scene.clusters.map(c=><option key={c.key} value={c.key}>{c.definition.label}</option>)}</select>
        <button aria-label="Pan map left" onClick={()=>scroll.current?.scrollBy({left:-245})}>←</button>
        <button aria-label="Pan map right" onClick={()=>scroll.current?.scrollBy({left:245})}>→</button></div>
      </div>
      <div className={css.viewport} ref={scroll} tabIndex={0} role="region" aria-label="Scrollable relationship diagram">
        <div className={css.sheet} style={{width:scene.width,height:scene.height}}>
          {scene.clusters.map(c=><div key={c.key} className={css.cluster} style={{left:c.x,top:c.y,height:c.height,'--tone':accent(c.definition.sector)} as CSSProperties}>
            <small>{sectorName(c.definition.sector)}</small><b>{c.definition.label}</b>
          </div>)}
          <svg className={css.wires} width={scene.width} height={scene.height} viewBox={`0 0 ${scene.width} ${scene.height}`} aria-hidden="true">
            <defs>{['normal','highlight'].map((v,i)=><marker id={rid+v} key={v} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 8 4 L 0 8 Z" fill={i?'#96e1de':'#7992b1'}/></marker>)}</defs>
            {[...scene.wires].sort((a,b)=>Number(emphasized.has(a.edge.id))-Number(emphasized.has(b.edge.id))).map(({edge,path,labelX,labelY})=>{
              const high=emphasized.has(edge.id);
              const longLabel=chain.labels[edge.id]||edge.label;
              return <g key={edge.id} data-chain-edge={edge.id} data-from={edge.from} data-to={edge.to} data-from-stage={edge.fromStage} data-to-stage={edge.toStage} data-lit={high}>
                <title>{longLabel}</title><path d={path} fill="none" stroke={high?'#96e1de':'#718aa9'} opacity={high?1:.65} strokeWidth={high?2:1.15} markerEnd={competition?undefined:'url(#'+rid+(high?'highlight':'normal')+')'}/>
                <path className={css.hit} d={path} fill="none" stroke="transparent" strokeWidth={14} onClick={()=>selectEdge(edge)}/>
                {(picked===edge.id||high||visible.length<=5)&&<text x={labelX} y={labelY-6} textAnchor="middle">{wrapLabel(longLabel).map((line,i)=><tspan key={i} x={labelX} dy={i?11:0}>{line}</tspan>)}</text>}
              </g>;
            })}
          </svg>
          {scene.vertices.map(v=>{
            const n=org.get(v.id)!;
            const focus=v.id===chain.focus;
            return <button key={v.key} className={css.node} style={{left:v.x,top:v.y,width:tileWidth,height:tileHeight,'--tone':accent(chain.stages[v.stage].sector)} as CSSProperties}
              data-chain-node data-organization={v.id} data-chain-stage={v.stage} data-root={focus} aria-pressed={chosen===v.key}
              aria-label={n.name+' · '+chain.stages[v.stage].label} onClick={()=>{setChosen(chosen===v.key?'':v.key);setPicked('');}}>
                <b>{n.ticker||n.name}</b><small>{n.ticker?n.name:n.listing}</small>
            </button>;
          })}
        </div>
      </div>
      <p className={css.hint}>Select a company or connection to see what is exchanged and its source.</p>
      {node&&<div className={css.inspect}><div className={css.inspectorTitle}><strong>{org.get(node.id)?.name} · {chain.stages[node.stage].label}</strong>
        {node.id!==chain.focus&&(org.get(node.id)?.ticker||organizationIds.includes(node.id))&&<button onClick={()=>onCenter(org.get(node.id)!.ticker||'@'+node.id)}>Center on {symbol(node.id)}</button>}</div><Evidence chain={chain} edges={incident}/></div>}
    </div>}
    {!visible.length&&<p>{competition?'No named competitor has been verified for this company.':'Operating relationships have not been verified for this company.'}</p>}
    {!competition&&support.length>0&&<section data-chain-track="support" className={css.support}>
      <h5>Supporting services</h5><div className={css.deals}>{support.map(e=><button key={e.id} data-chain-edge={e.id} data-from={e.from} data-to={e.to}
        aria-pressed={picked===e.id} onClick={()=>selectEdge(e)}><span>{symbol(e.from)} → {symbol(e.to)}</span><small>{chain.stages[e.fromStage].label} · {chain.labels[e.id]||e.label}</small></button>)}</div>
    </section>}
    {selected&&<Evidence chain={chain} edges={[selected]}/>}
    {activeTrace&&<details className={css.source} open aria-label="Selected chain evidence"><summary>Sources for this chain · {activeTrace.edges.length} links</summary>
      <p>Each source documents one relationship. The evidence does not trace an individual shipment, order or payment through all the parties.</p><Evidence chain={chain} edges={activeTrace.edges}/></details>}
    <details className={css.source}><summary>{competition?'Competition':'Operating and supporting'} relationships and sources</summary><Evidence chain={chain} edges={competition?rivals:[...main,...support]}/></details>
  </div>;
}
