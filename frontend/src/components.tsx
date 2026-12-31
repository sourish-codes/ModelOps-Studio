import {cloneElement,isValidElement,useId,useState} from 'react'
import type {ReactNode,ReactElement} from 'react'
import {str,num,date,Obj,id,label} from './api'
export const Logo=()=> <svg viewBox="0 0 48 48" fill="none" aria-hidden="true"><rect width="48" height="48" rx="13" fill="#2C0107"/><circle cx="24" cy="24" r="13" stroke="#D8D6D7" strokeWidth="3" strokeDasharray="22 6"/><circle cx="24" cy="24" r="5" fill="#C42759"/><path d="M24 8v7m16 9h-7M24 40v-7M8 24h7" stroke="#D8D6D7" strokeWidth="2"/></svg>
export const Brand=()=> <div className="brand"><Logo/><span>modelops<span style={{fontWeight:400,color:'#514D4E',marginLeft:4}}>studio</span></span></div>
export function Button({children,onClick,disabled,alt=false,type='button',className=''}:{children:ReactNode;onClick?:()=>void;disabled?:boolean;alt?:boolean;type?:'button'|'submit'|'reset';className?:string}){return <button className={'btn'+(alt?' alt':'')+' '+className} onClick={onClick} disabled={disabled} type={type}>{children}</button>}
export function Panel({title,description,children,dark=false}:{title:string;description?:string;children?:ReactNode;dark?:boolean}){return <section className={'panel'+(dark?' dark':'')}><h2>{title}</h2>{description&&<p>{description}</p>}{children}</section>}
export function Field({name,children,hint}:{name:string;children:ReactNode;hint?:string}){const fieldId=useId();const child=isValidElement(children)?cloneElement(children as ReactElement<Record<string,unknown>>,{'aria-labelledby':fieldId,'aria-describedby':hint?fieldId+'-hint':undefined}):children;return <div className="field"><span id={fieldId}>{name}</span>{child}{hint&&<small id={fieldId+'-hint'} className="hint">{hint}</small>}</div>}
export const Empty=({children}:{children:ReactNode})=><div className="empty">{children}</div>
export function Pill({children}:{children:unknown}){const s=str(children);const lower=s.toLowerCase();return <span className={'pill '+(/fail|reject|error|cancel|interrupt|warn|critical|block|denied/.test(lower)?'warn':/pending|queued|unknown|prepar|supersed|archiv|insufficient/.test(lower)?'neutral':'')}>{s}</span>}
export function Stat({name,value,description}:{name:string;value:unknown;description?:string}){return <div className="stat"><span>{name}</span><b>{str(value)}</b>{description&&<small>{description}</small>}</div>}
export function Table({cols,rows,empty='No records yet.'}:{cols:string[];rows:ReactNode[][];empty?:string}){return rows.length?<div className="table-scroll"><table><thead><tr>{cols.map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{r.map((c,j)=><td key={j}>{c}</td>)}</tr>)}</tbody></table></div>:<Empty>{empty}</Empty>}
export const Json=({value,title='Inspect structured record'}:{value:unknown;title?:string})=> <details className="detail"><summary>{title}</summary><pre className="mono">{JSON.stringify(value,null,2)}</pre></details>
export function Timeline({items}:{items:Obj[]}){return items.length?<ul className="timeline">{items.slice(0,8).map((a,i)=><li key={id(a)||i}><span className="dot"/><div><strong>{str(a.event??a.action??a.type??a.name??a.status)}</strong><small>{str(a.resource??a.resource_id??a.actor??a.message,'')} · {date(a.created_at??a.timestamp??a.at)}</small></div></li>)}</ul>:<Empty>No activity recorded.</Empty>}
export const SelectRecord=({records,value,onChange,placeholder='Select a record',renderLabel,'aria-labelledby':ariaLabelledby,'aria-describedby':ariaDescribedby}:{records:Obj[];value:string;onChange:(v:string)=>void;placeholder?:string;renderLabel?:(d:Obj)=>string;'aria-labelledby'?:string;'aria-describedby'?:string})=><select aria-labelledby={ariaLabelledby} aria-describedby={ariaDescribedby} value={value} onChange={e=>onChange(e.target.value)}><option value="">{placeholder}</option>{records.map((d,i)=><option key={id(d)||i} value={id(d)}>{renderLabel?renderLabel(d):label(d)+(d.version?' · v'+str(d.version):'')}</option>)}</select>
export const Select=({opts,value,onChange,'aria-labelledby':ariaLabelledby,'aria-describedby':ariaDescribedby}:{opts:(string|[string,string])[];value:string;onChange:(v:string)=>void;'aria-labelledby'?:string;'aria-describedby'?:string})=><select aria-labelledby={ariaLabelledby} aria-describedby={ariaDescribedby} value={value} onChange={e=>onChange(e.target.value)}>{opts.map(o=>typeof o==='string'?<option key={o} value={o}>{o}</option>:<option key={o[0]} value={o[0]}>{o[1]}</option>)}</select>
export function BarChart({items,unit='',label:chartLabel}:{items:{name:string;value:unknown}[];unit?:string;label:string}){const data=items.flatMap(v=>num(v.value)!==undefined?[{name:v.name,value:num(v.value)!}]:[]);if(!data.length)return <Empty>No measured values to display yet.</Empty>;const max=Math.max(...data.map(v=>Math.abs(v.value)),0.00001);return <div className="bars" role="img" aria-label={chartLabel}>{data.map((v,i)=><div className="bar-row" key={i}><div><span>{v.name}</span><strong>{v.value.toLocaleString(undefined,{maximumFractionDigits:4})}{unit}</strong></div><div className="bar-track"><div style={{width:Math.abs(v.value)/max*100+'%',background:v.value<0?'#2C0107':undefined}}/></div></div>)}</div>}
export function MetricGrid({data,limit=10}:{data:Obj;limit?:number}){const vals=Object.entries(data).filter(([,v])=>typeof v==='number'||typeof v==='boolean'||typeof v==='string').slice(0,limit);return vals.length?<div className="traffic metric-grid">{vals.map(([k,v])=><div key={k}><span>{k.replaceAll('_',' ')}</span><strong>{typeof v==='number'?v.toLocaleString(undefined,{maximumFractionDigits:5}):str(v)}</strong></div>)}</div>:<Empty>No measurements recorded.</Empty>}


/** Build a bounded, verified series from the server's recorded one-minute request totals. */
export function requestSeries(m:Obj){
 const start=Date.parse(str(m.window_start,'')),end=Date.parse(str(m.window_end,'')),minutes=num(m.window_minutes),total=num(m.requests);
 if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start||minutes===undefined||minutes<1||minutes>10080||total===undefined||total<0||!Array.isArray(m.traffic))return null;
 // Counts represent actual recorded minutes. Group longer observation windows to keep the graph legible.
 const step=(minutes<=60?1:minutes<=1440?15:60)*60000;
 const first=Math.floor(start/step)*step,last=Math.floor(end/step)*step;
 const grouped=new Map<number,number>();let sum=0;
 for(const raw of m.traffic){
  if(!raw||typeof raw!=='object')return null;
  const t=raw as Obj,at=Date.parse(str(t.timestamp,'')),requests=num(t.requests);
  if(!Number.isFinite(at)||requests===undefined||requests<0||!Number.isInteger(requests))return null;
  const bucket=Math.floor(at/step)*step;
  if(bucket<first||bucket>last)return null;
  grouped.set(bucket,(grouped.get(bucket)??0)+requests);sum+=requests;
 }
 if(sum!==total)return null;
 const populated=[...grouped.entries()].filter(([,v])=>v>0);
 // The service retains a bounded number of events. Do not call older missing intervals zero at the cap.
 const capped=total>=10000,earliest=populated.length?Math.min(...populated.map(([at])=>at)):first;
 const points=Array.from({length:Math.round((last-first)/step)+1},(_,i)=>{
  const at=first+i*step;
  return {at,value:grouped.get(at)??(capped&&at<earliest?null:0)};
 });
 return {points,first,last,step,nonempty:populated.length,total,capped};
}
export function PredictionAreaChart({monitoring,unavailable=false}:{monitoring:Obj;unavailable?:boolean}){
 const gradientId='prediction-'+useId().replace(/[^a-zA-Z0-9_-]/g,'');
 const [choice,setChoice]=useState<'live'|'example'|null>(null);
 const series=unavailable?null:requestSeries(monitoring);
 const mode=choice??(series&&series.nonempty>=3?'live':'example');
 const example=mode==='example';
 const values=[14,23,16,38,31,55,44,70,53,77,63,89,71,84,59];
 const points=example?values.map((value,i)=>({at:i,value})):series?.points??[];
 const high=Math.max(1,...points.map(p=>p.value??0));
 const anchors=points.map((p,i)=>({...p,x:30+560*i/Math.max(1,points.length-1),y:p.value===null?null:195-175*p.value/high}));
 // Horizontal-tangent cubic segments hit each retained measurement and cannot overshoot either endpoint.
 const segments:typeof anchors[]=[];let run:typeof anchors=[];
 for(const p of anchors){if(p.y===null){if(run.length)segments.push(run);run=[]}else run.push(p)}if(run.length)segments.push(run);
 const curves=segments.map(segment=>{
  let line='M'+segment[0].x+' '+segment[0].y;
  for(let i=1;i<segment.length;i++){const a=segment[i-1],b=segment[i],dx=(b.x-a.x)/3;line+=' C'+(a.x+dx)+' '+a.y+' '+(b.x-dx)+' '+b.y+' '+b.x+' '+b.y}
  return {line,area:segment.length>1?line+' L'+segment.at(-1)!.x+' 195 L'+segment[0].x+' 195 Z':'',segment};
 });
 const tickCount=Math.min(4,points.length),tickIndices=[...new Set(Array.from({length:tickCount},(_,i)=>Math.round(i*(points.length-1)/Math.max(1,tickCount-1))))];
 const formatTime=(at:number)=>new Date(at).toLocaleTimeString(undefined,{hour:'2-digit',minute:'2-digit'});
 const label=(at:number,value:number)=>date(new Date(at).toISOString())+' | '+value+' recorded prediction request'+(value===1?'':'s');
 const status=example?'Illustrative example \u2022 not live telemetry'+(!series?' (live unavailable)':series.total===0?' (no recorded requests)':''):!series?'Live telemetry unavailable':series.total===0?'No recorded requests in this window':series.capped?'Live retained requests • older intervals may be unavailable':'Live recorded requests • '+series.step/60000+'m buckets';
 return <div className="prediction-chart" data-chart-mode={mode}>
  <div className="prediction-chart-controls"><span className="prediction-chart-status" role="status">{status}</span><div className="prediction-chart-switch" role="group" aria-label="Traffic chart mode"><button type="button" aria-pressed={!example} onClick={()=>setChoice('live')}>Live</button><button type="button" aria-pressed={example} onClick={()=>setChoice('example')}>Example</button></div></div>
  <svg className="chart prediction-area" viewBox="0 0 600 210" role="img" aria-label={example?'Illustrative example, not live telemetry':series?'Recorded prediction request counts over the selected time window':'Live telemetry unavailable'}>
   <defs><linearGradient id={gradientId} x1="0" x2="0" y1="0" y2="1"><stop stopColor="#C42759" stopOpacity=".55"/><stop offset="1" stopColor="#D8D6D7" stopOpacity=".04"/></linearGradient></defs>
   {[20,65,110,155,195].map(y=><path key={y} className="gridline" d={'M30 '+y+'H590'}/>)}
   {!example&&!series?<text x="310" y="109" textAnchor="middle" fill="var(--muted)" fontSize="12">Live telemetry unavailable.</text>:<>
    {curves.map(({line,area,segment},i)=><g key={i}>{area&&<path className="prediction-fill" d={area} fill={'url(#'+gradientId+')'}/>}<path className="prediction-line" d={line} fill="none" stroke="#C42759" strokeWidth="3"/>{segment.length===1&&<circle cx={segment[0].x} cy={segment[0].y!} r="4" fill="#C42759"/>}</g>)}
    {!example&&anchors.filter(p=>p.value!==null).map(p=><circle key={p.at} className="prediction-point" cx={p.x} cy={p.y!} r="5" fill="transparent" tabIndex={p.value!>0?0:-1} aria-label={label(p.at,p.value!)} data-request-count={p.value!} data-request-time={new Date(p.at).toISOString()}><title>{label(p.at,p.value!)}</title></circle>)}
    <g fill="var(--muted)" fontSize="10">{tickIndices.map((i,j)=><text key={i} x={anchors[i].x} y="208" textAnchor={j===0?'start':j===tickIndices.length-1?'end':'middle'}>{example?['Start','Early','Later','End'][j]:formatTime(points[i].at)}</text>)}</g>
   </>}
  </svg>
 </div>
}
