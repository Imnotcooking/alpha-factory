import type {TimeScale} from '@/lib/nav-history';
const DAY=86400000;
export const journalDayHref=(day:string)=>'/learn/journal?date='+encodeURIComponent(day);
const london=new Intl.DateTimeFormat('en-CA',{timeZone:'Europe/London',year:'numeric',month:'2-digit',day:'2-digit'});
export function markerDay(at:number):string{const p=london.formatToParts(at);return `${p.find(p=>p.type==='year')!.value}-${p.find(p=>p.type==='month')!.value}-${p.find(p=>p.type==='day')!.value}`;}
export function validMarkerDay(day:string){return /^\d{4}-\d{2}-\d{2}$/.test(day)&&Number.isFinite(Date.parse(day+'T00:00:00Z'))&&new Date(day+'T00:00:00Z').toISOString().slice(0,10)===day;}
/** Resolve civil midnight independently for each day: London days may be 23/25h. */
export function londonDayBounds(day:string):[number,number]{if(!validMarkerDay(day))throw Error('invalid_day');const nominal=Date.parse(day+'T00:00:00Z');const midnight=(n:number)=>{let t=n;for(let i=0;i<3;i++){const parts=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/London',hourCycle:'h23',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit'}).formatToParts(t);const get=(k:string)=>Number(parts.find(p=>p.type===k)!.value);const shown=Date.UTC(get('year'),get('month')-1,get('day'),get('hour'),get('minute'),get('second'));t+=n-shown;}return t;};return [midnight(nominal),midnight(nominal+DAY)];}
export function projectJournalMarkers(
  dates: readonly string[], domain: readonly [number, number], scale: TimeScale,
  observations: readonly number[], utcReplay = false,
) {
  const days = new Set(observations.filter(Number.isFinite).map(
    at => utcReplay ? new Date(at).toISOString().slice(0, 10) : markerDay(at),
  ));
  return [...new Set(dates.filter(validMarkerDay))].sort().flatMap(day => {
    const midnight = Date.parse(day + 'T00:00:00Z');
    const [start, end] = utcReplay ? [midnight, midnight + DAY] : londonDayBounds(day);
    if (end <= domain[0] || start > domain[1]) return [];
    const at = (Math.max(start, domain[0]) + Math.min(end, domain[1])) / 2;
    return [{day, at, fraction: scale.to(at), hasObservation: days.has(day), href: journalDayHref(day)}];
  });
}
/** Inclusive civil-day chunks; reject extreme domains rather than silently dropping old notes. */
export function markerChunks(domain:readonly[number,number]):{from:string;to:string}[]{if(!domain.every(Number.isFinite)||domain[0]>domain[1])throw Error('invalid_domain');const end=markerDay(domain[1]);let from=markerDay(domain[0]);const result:{from:string;to:string}[]=[];while(from<=end){if(result.length>=16)throw Error('journal_range_limit');const to=new Date(Math.min(Date.parse(end+'T00:00:00Z'),Date.parse(from+'T00:00:00Z')+365*DAY)).toISOString().slice(0,10);result.push({from,to});from=new Date(Date.parse(to+'T00:00:00Z')+DAY).toISOString().slice(0,10);}return result;}

/** Inline hit cells partition neighboring centers. Dense dates use narrower targets; the date list remains44px. Equal centers cannot be uniquely pointed at, so they use list-only links. */
export function markerHitCells(fractions:readonly number[],left:number,right:number,width:number){const centers=fractions.map(f=>left+f*(right-left));return centers.map((center,i)=>{const previous=centers[i-1],next=centers[i+1];if(previous===center||next===center)return {center,start:center,width:0,listOnly:true};const start=Math.max(0,center-22,previous===undefined?-Infinity:(previous+center)/2),end=Math.min(width,center+22,next===undefined?Infinity:(center+next)/2);return {center,start,width:Math.max(0,end-start),listOnly:end<=start};});}
export function journalTouchDate(dates:readonly string[],cells:readonly {center:number;listOnly:boolean}[],clientX:number,rectLeft:number,rectWidth:number,viewWidth:number):string|null{if(![clientX,rectLeft,rectWidth,viewWidth].every(Number.isFinite)||rectWidth<=0||viewWidth<=0)return null;const x=(clientX-rectLeft)/rectWidth*viewWidth;let best=-1,distance=Infinity;cells.forEach((cell,i)=>{if(!cell.listOnly&&validMarkerDay(dates[i])&&Math.abs(cell.center-x)<distance){best=i;distance=Math.abs(cell.center-x)}});return best<0?null:dates[best];}
