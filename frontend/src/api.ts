export type Obj = Record<string, unknown>
export type State = {
 datasets: Obj[]; jobs: Obj[]; models: Obj[]; deployments: Obj[]; drift_reports: Obj[];
 alerts: Obj[]; audit: Obj[]; retraining: Obj[]; schedules: Obj[]; monitoring: Obj; active: Obj; system: Obj; actor: Obj
}
export const obj = (x:unknown):Obj => (x && typeof x==='object' && !Array.isArray(x)) ? x as Obj : {}
export const arr = (x:unknown):Obj[] => Array.isArray(x) ? x.filter(v=>v && typeof v==='object' && !Array.isArray(v)) as Obj[] : []
export const str = (x:unknown,fallback='—') => x===undefined||x===null||x===''?fallback : typeof x==='string'?x:typeof x==='number'||typeof x==='boolean'?String(x):JSON.stringify(x)
export const num = (x:unknown):number|undefined => typeof x==='number'&&Number.isFinite(x)?x:undefined
export const id = (x:Obj)=>str(x.id??x.model_id??x.dataset_id??x.version_id,'')
export const label = (x:Obj)=>str(x.name??x.model_name??x.dataset_name??x.algorithm,id(x))
export const val = (x:Obj,...keys:string[]):unknown=>keys.map(k=>x[k]).find(v=>v!==undefined&&v!==null)
export const date = (x:unknown) => {const d=new Date(str(x,''));return !Number.isNaN(d.getTime())?d.toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'}):str(x)}
export const stateFrom=(x:unknown):State=>{const o=obj(x);return {datasets:arr(o.datasets),jobs:arr(o.jobs),models:arr(o.models),deployments:arr(o.deployments),drift_reports:arr(o.drift_reports),alerts:arr(o.alerts),audit:arr(o.audit),retraining:arr(o.retraining),schedules:arr(o.schedules),monitoring:obj(o.monitoring),active:obj(o.active),system:obj(o.system),actor:typeof o.actor==='string'?{role:o.actor}:obj(o.actor)}}
export class ApiError extends Error { constructor(public status:number,message:string){super(message)} }
export async function api<T=unknown>(path:string,token:string,options?:{method?:string;body?:unknown;signal?:AbortSignal}):Promise<T>{
 const headers:Record<string,string>={Accept:'application/json'};
 if(token) headers.Authorization='Bearer '+token;
 let body:BodyInit|undefined;
 if(options?.body instanceof FormData)body=options.body;
 else if(options?.body!==undefined){headers['Content-Type']='application/json';body=JSON.stringify(options.body)}
 const response=await fetch(path,{method:options?.method??(body?'POST':'GET'),headers,body,signal:options?.signal,cache:'no-store',credentials:'same-origin'});
 let result:unknown;try{result=await response.json()}catch{result=undefined}
 if(!response.ok){
  const r=obj(result);const msg=r.detail??r.message??r.error??response.statusText;
  throw new ApiError(response.status,typeof msg==='string'?msg:JSON.stringify(msg));
 }
 return result as T
}
