import type {NavPoint} from '@/lib/api-types';
import {deriveNavDrawdown,type NavDrawdown,type DrawdownRow} from '@/lib/nav-drawdown';
export type HistoryRange='1D'|'1W'|'1M'|'All';
export type HistoryMode='daily'|'intraday';
export type HistoryScale='compact'|'calendar';
export type HistoryRow=DrawdownRow&{min:number|null;max:number|null;minimumDrawdown:number|null;cutoff:number|null;provisional:boolean;stale:boolean};
export type DailyObservation={day:string;cutoff:number;status:'complete'|'provisional'|'stale'|'cutoff_unavailable'|'no_records';row:HistoryRow|null;min:number|null;max:number|null;count:number};
export type HistoryGap={start:number;end:number;kind:'collector_gap'|'invalid'|'cutoff_unavailable'|'no_records'|'omitted_segments'|'gap_aggregate';count:number;kinds?:string[];observations?:number};
export type TimeScale={to:(timestamp:number)=>number;from:(fraction:number)=>number;mode:HistoryScale};
export type HistoryOptions={range?:HistoryRange;mode?:HistoryMode;scale?:HistoryScale;now?:number;budget?:number;dailyReplay?:boolean};
const DAY=86400000,MINUTE=60000;
const good=(r:DrawdownRow)=>r.nav!==null&&Number.isFinite(r.nav);
const clamp=(v:number,a:number,b:number)=>Math.max(a,Math.min(b,v));
const dayStart=(t:number)=>Math.floor(t/DAY)*DAY;
// Monday-based analytic coordinate: five normal days + two 1/8 days.
function compactCoordinate(t:number){const day=Math.floor(t/DAY),week=Math.floor((day+3)/7),d=day+3-week*7;return (week*5.25+Math.min(d,5)+Math.max(0,d-5)/8+(t-day*DAY)/DAY*(d<5?1:1/8))*DAY;}
function compactInverse(v:number){const units=v/DAY,week=Math.floor(units/5.25),rest=units-week*5.25;return ((week*7-3)+(rest<5?rest:5+(rest-5)*8))*DAY;}
export function createTimeScale(start:number,end:number,mode:HistoryScale='compact'):TimeScale{
 const forward=mode==='compact'?compactCoordinate:(t:number)=>t,inverse=mode==='compact'?compactInverse:(t:number)=>t;
 const a=forward(start),b=forward(end),span=Math.max(1,b-a);
 return {mode,to:t=>clamp((forward(t)-a)/span,0,1),from:f=>clamp(inverse(a+clamp(f,0,1)*span),start,end)};
}
export function nearestHistoryRow(rows:readonly HistoryRow[],fraction:number,scale:TimeScale):number{
 if(!rows.length)return -1;const f=clamp(fraction,0,1);let low=0,high=rows.length-1;
 while(low<high){const mid=(low+high)>>1;if(scale.to(rows[mid].timestamp)<f)low=mid+1;else high=mid;}
 return low>0&&Math.abs(scale.to(rows[low-1].timestamp)-f)<=Math.abs(scale.to(rows[low].timestamp)-f)?low-1:low;
}
function row(r:DrawdownRow):HistoryRow{return {...r,min:r.nav,max:r.nav,minimumDrawdown:r.drawdown,cutoff:null,provisional:false,stale:false};}
/** Hard bounded display only. Full source statistics are never sampled. Whole
 * segments are omitted if their endpoints cannot fit; segment IDs prevent any
 * connector across omitted/invalid intervals. Global extrema segments win. */
export function sampleHistoryRows(rows:readonly HistoryRow[],budget=220):{rows:HistoryRow[];omitted:HistoryGap[]}{
 const cap=clamp(Number.isInteger(budget)?budget:220,16,240);if(rows.length<=cap)return {rows:[...rows],omitted:[]};
 const groups=new Map<number,HistoryRow[]>();for(const r of rows){const g=groups.get(r.segment)??[];g.push(r);groups.set(r.segment,g);}
 const global=new Set<number>([rows[0].index,rows.at(-1)!.index]);
 for(const pick of [rows.reduce((a,b)=>(b.min??Infinity)<(a.min??Infinity)?b:a),rows.reduce((a,b)=>(b.max??-Infinity)>(a.max??-Infinity)?b:a),rows.reduce((a,b)=>(b.minimumDrawdown??0)<(a.minimumDrawdown??0)?b:a)])global.add(pick.index);
 const ordered=[...groups.values()].sort((a,b)=>Number(b.some(r=>global.has(r.index)))-Number(a.some(r=>global.has(r.index)))||b.length-a.length||a[0].timestamp-b[0].timestamp);
 const selected:HistoryRow[][]=[],omitted:HistoryGap[]=[];let mandatory=0;
 for(const g of ordered){const required=new Set([g[0].index,g.at(-1)!.index,...g.filter(r=>global.has(r.index)).map(r=>r.index)]);if(mandatory+required.size>cap){omitted.push({start:g[0].timestamp,end:g.at(-1)!.timestamp,kind:'omitted_segments',count:1,observations:g.length});continue;}selected.push(g);mandatory+=required.size;}
 const keep=new Map<number,HistoryRow>();for(const g of selected)for(const r of g)if(r===g[0]||r===g.at(-1)||global.has(r.index))keep.set(r.index,r);
 // Equal time buckets preserve both low and high observed NAV without an
 // unbounded local-extrema loop. Remaining slots choose deepest DD then time.
 const candidates=new Map<number,HistoryRow>(),slots=cap-keep.size,buckets=Math.max(1,Math.floor(slots/3));
 const start=rows[0].timestamp,end=rows.at(-1)!.timestamp;
 for(let i=0;i<buckets;i++){const lo=start+(end-start)*i/buckets,hi=start+(end-start)*(i+1)/buckets;const inside=selected.flat().filter(r=>r.timestamp>=lo&&(i===buckets-1?r.timestamp<=hi:r.timestamp<hi));if(!inside.length)continue;
  for(const r of [inside.reduce((a,b)=>(b.min??Infinity)<(a.min??Infinity)?b:a),inside.reduce((a,b)=>(b.max??-Infinity)>(a.max??-Infinity)?b:a),inside.reduce((a,b)=>(b.minimumDrawdown??0)<(a.minimumDrawdown??0)?b:a)])if(!keep.has(r.index))candidates.set(r.index,r);
 }
 for(const r of [...candidates.values()]){if(keep.size>=cap)break;keep.set(r.index,r);}
 if(keep.size<cap){const eligible=selected.flat().filter(r=>!keep.has(r.index)),space=cap-keep.size;for(let i=0;i<space&&eligible.length;i++)keep.set(eligible[Math.min(eligible.length-1,Math.floor(i*eligible.length/space))].index,eligible[Math.min(eligible.length-1,Math.floor(i*eligible.length/space))]);}
 return {rows:[...keep.values()].sort((a,b)=>a.timestamp-b.timestamp),omitted};
}
/** Bounded bands summarize intervals, not a claim that every instant inside
 * an aggregate was missing. Individual gap semantics survive in kinds/count. */
export function aggregateHistoryGaps(gaps:readonly HistoryGap[],limit=100):HistoryGap[]{
 const sorted=[...gaps].sort((a,b)=>a.start-b.start||a.end-b.end);if(sorted.length<=limit)return sorted;
 const size=Math.ceil(sorted.length/limit),result:HistoryGap[]=[];
 for(let i=0;i<sorted.length;i+=size){const part=sorted.slice(i,i+size);result.push({start:part[0].start,end:Math.max(...part.map(g=>g.end)),kind:'gap_aggregate',count:part.reduce((sum,g)=>sum+g.count,0),kinds:[...new Set(part.flatMap(g=>g.kinds??[g.kind]))],observations:part.reduce((sum,g)=>sum+(g.observations??0),0)});}return result;
}
export function buildNavHistory(points:readonly NavPoint[],scopeId:string|undefined,options:HistoryOptions={}){
 const now=options.now??Date.now(),range=options.range??'1M',mode=options.mode??(range==='1D'?'intraday':'daily'),scaleMode=options.scale??'compact';
 const validated=deriveNavDrawdown(points,scopeId);
 // One full-history high-water mark and statistics basis for every view.
 // Ranges filter only observations shown; they never reset historical risk.
 const available=validated.rows.length?points.filter((_,i)=>validated.rows[i].timestamp<=now):[];
 const model:NavDrawdown=validated.rows.length?deriveNavDrawdown(available,scopeId):validated;
 const start=range==='All'?(model.rows[0]?.timestamp??now-DAY):(now-({'1D':1,'1W':7,'1M':30}[range])*DAY);
 const domain:[number,number]=[Math.min(start,now),now],scale=createTimeScale(...domain,scaleMode);
 const windowRows=model.rows.filter(r=>r.timestamp>=domain[0]&&r.timestamp<=now);
 const dailyReplay=options.dailyReplay===true&&mode==='daily';
 const raw:HistoryRow[]=[],gaps:HistoryGap[]=[];let segment=0,previous:DrawdownRow|undefined;
 for(const r of windowRows){if(!good(r)){gaps.push({start:previous?.timestamp??r.timestamp,end:model.rows[r.index+1]?.timestamp??r.timestamp,kind:'invalid',count:1});segment++;previous=r;continue;}
  if(previous&&(!good(previous)||(!dailyReplay&&r.timestamp-previous.timestamp>15*MINUTE))){if(good(previous))gaps.push({start:previous.timestamp,end:r.timestamp,kind:'collector_gap',count:1});segment++;}
  raw.push({...row(r),segment});previous=r;
 }
 if(!dailyReplay&&raw.length&&raw[0].timestamp-domain[0]>15*MINUTE)gaps.push({start:domain[0],end:raw[0].timestamp,kind:'collector_gap',count:1});
 if(!dailyReplay&&raw.length&&now-raw.at(-1)!.timestamp>15*MINUTE)gaps.push({start:raw.at(-1)!.timestamp,end:now,kind:'collector_gap',count:1});
 if(mode==='intraday'&&windowRows.length===0&&model.rows.length>0)gaps.push({start:domain[0],end:domain[1],kind:'no_records',count:1});
 const daily:DailyObservation[]=[];let dailySegment=0,priorDailyRawSegment:number|undefined;const dailyRows:HistoryRow[]=[];
 // Domain is bounded by source/window; one row for every UTC day, including
 // weekends and no-record days. This is not an exchange-session calendar.
 for(let at=dayStart(domain[0]);model.rows.length>0&&at<=dayStart(now);at+=DAY){const end=at+DAY,day=new Date(at).toISOString().slice(0,10),observed=raw.filter(r=>r.timestamp>=at&&r.timestamp<end),last=observed.at(-1),today=at===dayStart(now);
  const min=observed.length?Math.min(...observed.map(r=>r.nav!)):null,max=observed.length?Math.max(...observed.map(r=>r.nav!)):null;
  const status:DailyObservation['status']=!last?'no_records':today?(now-last.timestamp<=10*MINUTE?'provisional':'stale'):(end-last.timestamp<=60*MINUTE?'complete':'cutoff_unavailable');
  const expectedWeekend=dailyReplay&&[0,6].includes(new Date(at).getUTCDay());
  let display:HistoryRow|null=null;if(last&&(status==='complete'||status==='provisional'||status==='stale')){if(priorDailyRawSegment!==undefined&&last.segment!==priorDailyRawSegment)dailySegment++;priorDailyRawSegment=last.segment;display={...last,min,max,minimumDrawdown:observed.some(r=>r.drawdown!==null)?Math.min(...observed.flatMap(r=>r.drawdown===null?[]:[r.drawdown])):null,cutoff:end,provisional:today,stale:status==='stale',segment:dailySegment};dailyRows.push(display);}else if(!expectedWeekend){dailySegment++;if(mode==='daily')gaps.push({start:Math.max(at,domain[0]),end:Math.min(end,now),kind:status==='no_records'?'no_records':'cutoff_unavailable',count:1});}
  daily.push({day,cutoff:end,status,row:display,min,max,count:observed.length});
 }
 const sampled=sampleHistoryRows(mode==='daily'?dailyRows:raw,options.budget),ddSampled=sampleHistoryRows(raw.filter(r=>r.drawdown!==null),options.budget);gaps.push(...sampled.omitted,...ddSampled.omitted);
 return {model,windowRows,selectedCount:windowRows.length,rows:sampled.rows,ddRows:ddSampled.rows,daily,gaps:aggregateHistoryGaps(gaps),domain,scale,reason:model.issue,range,mode};
}
