import type {IndustryChain,IndustryEdge,IndustryStage} from './company-relationships';

const roleKey=(id:string,stage:string)=>id+'@'+stage;
const origin=(edge:IndustryEdge)=>roleKey(edge.from,edge.fromStage);
const target=(edge:IndustryEdge)=>roleKey(edge.to,edge.toStage);
export function isSupporting(chain:IndustryChain,edge:IndustryEdge){
  if(edge.core_for_focus||(edge.kind==='finance'&&edge.from===chain.focus&&edge.fromStage==='financial-services'))return false;
  return [edge.fromStage,edge.toStage].some(s=>chain.stages[s]?.track==='support');
}

export type Trace={key:string;ids:string[];edges:IndustryEdge[]};
// A route can continue only through the same operating role at the same company.
export function traces(chain:IndustryChain,edges:IndustryEdge[]):Trace[]{
  // Traces follow the operating sequence from earlier inputs to later uses.
  // Reverse dependencies (for example a foundry buying IT) remain in the full map.
  // A particular deal, field deployment or credit program can only take part
  // in the sourced routes reviewed for it. A shared company alone is insufficient.
  const byId=new Map(edges.map(e=>[e.id,e]));
  const documented=new Map<string,Trace>();
  for(const ids of chain.documented_paths??[]){
    const path=ids.map(id=>byId.get(id));
    if(!path.every((e):e is IndustryEdge=>!!e))continue;
    function add(sequence:IndustryEdge[]){
      const organizations=[sequence[0].from,...sequence.map(e=>e.to)];
      if(!organizations.includes(chain.focus))return;
      const key=sequence.map(e=>e.id).join('/');
      documented.set(key,{key,ids:organizations,edges:sequence});
    }
    add(path);
    for(let i=1;i<path.length;i++)add(path.slice(i-1,i+1));
  }
  if(chain.curated_only)return [...documented.values()];
  const restricted=new Set(chain.restricted_edges??[]);
  const forward=edges.filter(e=>!restricted.has(e.id)&&chain.stages[e.fromStage].order<chain.stages[e.toStage].order);
  const next=new Map<string,IndustryEdge[]>();
  const prior=new Map<string,IndustryEdge[]>();
  for(const edge of forward){
    if(!next.has(origin(edge)))next.set(origin(edge),[]);
    if(!prior.has(target(edge)))prior.set(target(edge),[]);
    next.get(origin(edge))!.push(edge);
    prior.get(target(edge))!.push(edge);
  }
  const paths=new Map<string,Trace>();
  function extend(path:IndustryEdge[],seen:Set<string>){
    const head=path[0],tail=path[path.length-1];
    const before=(prior.get(origin(head))??[]).filter(e=>!seen.has(e.from));
    const after=(next.get(target(tail))??[]).filter(e=>!seen.has(e.to));
    if(path.length>=9||(!before.length&&!after.length)){
      const ids=[head.from,...path.map(e=>e.to)];
      if(path.length>=2){const key=path.map(e=>e.id).join('/');paths.set(key,{key,ids,edges:path});}
      return;
    }
    if(before.length){
      for(const e of before)extend([e,...path],new Set([...seen,e.from]));
    }else{
      for(const e of after)extend([...path,e],new Set([...seen,e.to]));
    }
  }
  for(const e of forward)if(e.from===chain.focus||e.to===chain.focus)extend([e],new Set([e.from,e.to]));
  const candidates=[...paths.values()].sort((a,b)=>b.edges.length-a.edges.length||a.key.localeCompare(b.key));
  const chosen:Trace[]=[];
  const covered=new Set<string>();
  // The sourced rack-to-cloud example is useful from any center on this path.
  // Resolve each hop against this projection and its role at the join.
  const example=['tsm','nvda','dell','crwv','openai','ms'];
  if(example.includes(chain.focus)){
    const proof:IndustryEdge[]=[];
    for(let i=1;i<example.length;i++){
      const previous=proof[proof.length-1];
      const edge=forward.find(e=>e.from===example[i-1]&&e.to===example[i]&&(!previous||previous.toStage===e.fromStage));
      if(!edge)break;
      proof.push(edge);
    }
    if(proof.length===example.length-1){
      chosen.push({key:proof.map(e=>e.id).join('/'),ids:example,edges:proof});
      proof.forEach(e=>covered.add(e.id));
    }
  }
  while(candidates.length&&chosen.length<8){
    const score=(p:Trace)=>p.edges.reduce((n,e)=>n+(covered.has(e.id)?0:1),0)+p.edges.length*.15
      +new Set(p.edges.flatMap(e=>[chain.stages[e.fromStage].sector,chain.stages[e.toStage].sector])).size*.15;
    let best=0;
    for(let i=1;i<candidates.length;i++)if(score(candidates[i])>score(candidates[best]))best=i;
    const [route]=candidates.splice(best,1);
    if(chosen.length&&route.edges.every(e=>covered.has(e.id)))break;
    chosen.push(route);route.edges.forEach(e=>covered.add(e.id));
  }
  // Keep each immediate second-hop witness available, even when a longer route
  // through this organization already won a place among the suggested chains.
  const listed=new Set(chosen.map(t=>t.key));
  for(const edge of forward){
    if(!edge.direct)continue;
    const pairs:IndustryEdge[][]=[];
    if(edge.to===chain.focus){
      for(const input of prior.get(origin(edge))??[])if(!input.direct)pairs.push([input,edge]);
    }
    if(edge.from===chain.focus){
      for(const output of next.get(target(edge))??[])if(!output.direct)pairs.push([edge,output]);
    }
    for(const pair of pairs){
      const ids=[pair[0].from,pair[0].to,pair[1].to];
      const key=pair.map(e=>e.id).join('/');
      if(new Set(ids).size===3&&!listed.has(key)){chosen.push({key,ids,edges:pair});listed.add(key);}
    }
  }
  return [...new Map([...chosen,...documented.values()].map(t=>[t.key,t])).values()];
}

export const tileWidth=156,tileHeight=44;
type Vertex={key:string;id:string;stage:string;column:number;x:number;y:number};
type Cluster={key:string;stage:string;x:number;y:number;height:number;definition:IndustryStage};
type Wire={edge:IndustryEdge;path:string;labelX:number;labelY:number};
export function layout(chain:IndustryChain,edges:IndustryEdge[],rivalry:boolean,priority:IndustryEdge[]){
  const anchors=new Map<string,{stage:string;rank:number;vertices:Map<string,string>}>();
  const focus=chain.focus;
  function endpoint(edge:IndustryEdge,from:boolean){
    const id=from?edge.from:edge.to,stage=from?edge.fromStage:edge.toStage;
    const side=id===focus?'focus':'peer';
    const groupKey=rivalry?side+':'+stage:stage;
    const rank=rivalry?(id===focus?0:1):chain.stages[stage].order;
    if(!anchors.has(groupKey))anchors.set(groupKey,{stage,rank,vertices:new Map()});
    const key=roleKey(id,groupKey);anchors.get(groupKey)!.vertices.set(key,id);
    return key;
  }
  const links=edges.map(edge=>({edge,a:endpoint(edge,true),b:endpoint(edge,false)}));
  const priorityIds=new Set(priority.flatMap(e=>[e.from,e.to]));
  const ranks=[...new Set([...anchors.values()].map(a=>a.rank))].sort((a,b)=>a-b);
  const vertices=new Map<string,Vertex>(),clusters:Cluster[]=[];
  const rankWidth=244,left=30,header=64,rowHeight=51,gap=18;
  // Leave a separate channel above the cards for connections that skip a stage.
  const skipsStage=!rivalry&&edges.some(e=>Math.abs(ranks.indexOf(chain.stages[e.fromStage].order)-ranks.indexOf(chain.stages[e.toStage].order))>1);
  const top=skipsStage?54:16;
  let height=0;
  for(const [column,rank] of ranks.entries()){
    const clusterPriority=(a:{vertices:Map<string,string>})=>[...a.vertices.values()].some(v=>v===focus)?2:[...a.vertices.values()].some(v=>priorityIds.has(v))?1:0;
    const groups=[...anchors.entries()].filter(([,a])=>a.rank===rank).sort(([ka,a],[kb,b])=>clusterPriority(b)-clusterPriority(a)||ka.localeCompare(kb));
    let y=top;
    const x=left+column*rankWidth;
    for(const [key,a] of groups){
      const sorted=[...a.vertices].sort(([,a],[,b])=>Number(b===focus)-Number(a===focus)||Number(priorityIds.has(b))-Number(priorityIds.has(a))||a.localeCompare(b));
      const size=header+sorted.length*rowHeight+4;
      clusters.push({key,stage:a.stage,x,y,height:size,definition:chain.stages[a.stage]});
      sorted.forEach(([k,id],i)=>vertices.set(k,{key:k,id,stage:a.stage,column,x:x+8,y:y+header+i*rowHeight}));
      y+=size+gap;
    }
    height=Math.max(height,y);
  }
  const wires:Wire[]=links.map(({edge,a:ak,b:bk},index)=>{
    let a=vertices.get(ak)!,b=vertices.get(bk)!;
    if(rivalry&&a.id!==focus)[a,b]=[b,a];
    const distance=b.column-a.column;
    const ay=a.y+tileHeight/2,by=b.y+tileHeight/2;
    if(Math.abs(distance)===1){
      const f=distance>0?1:-1;
      const ax=a.x+(f>0?tileWidth:0),bx=b.x+(f>0?0:tileWidth);
      const mid=(ax+bx)/2;
      return {edge,path:`M ${ax} ${ay} C ${mid} ${ay}, ${mid} ${by}, ${bx} ${by}`,labelX:mid,labelY:(ay+by)/2};
    }
    if(distance===0){
      const x=a.x+tileWidth,bow=x+22+(index%4)*5;
      return {edge,path:`M ${x} ${ay} C ${bow} ${ay}, ${bow} ${by}, ${x} ${by}`,labelX:bow,labelY:(ay+by)/2};
    }
    const direction=distance>0?1:-1;
    const ax=a.x+(direction>0?tileWidth:0),bx=b.x+(direction>0?0:tileWidth);
    const offset=16+(index%4)*4;
    const x1=ax+direction*offset,x2=bx-direction*offset,lane=10+(index%7)*5;
    const d=`M ${ax} ${ay} Q ${x1} ${ay}, ${x1} ${ay-8} V ${lane+6} Q ${x1} ${lane}, ${x1+direction*6} ${lane} H ${x2-direction*6} Q ${x2} ${lane}, ${x2} ${lane+6} V ${by-8} Q ${x2} ${by}, ${bx} ${by}`;
    return {edge,path:d,labelX:(ax+bx)/2,labelY:lane};
  });
  return {vertices:[...vertices.values()],clusters,wires,width:Math.max(450,(ranks.length-1)*rankWidth+left*2+tileWidth+26),height:Math.max(height,150)};
}
