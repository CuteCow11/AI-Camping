import React,{createContext,useContext,useEffect,useState,useMemo} from 'react';
import {models,tasks,accuracy} from './metrics.js';
import {readDataset} from './api.js';
export const defaults={models,tasks,difficulty:[1,2,3,4,5],condition:'standard',controls:'All items'};
export const reported={hybrid_cv:{standard:.892,text_only:.1,count:120},gemini_31_lite:{standard:.625,text_only:.1,count:120},gemini_31_ga:{standard:.643,count:42}};
const Context=createContext(null);
export const useBench=()=>useContext(Context);
export function BenchmarkProvider({children}){
  const [origin,setOrigin]=useState(()=>localStorage.getItem('gauge-api')||''),[filters,setFilters]=useState(defaults);
  const [data,setData]=useState({items:[],predictions:[],report:null,loading:true});
  useEffect(()=>{
    localStorage.setItem('gauge-api',origin);
    const abort=new AbortController();
    setData({items:[],predictions:[],report:null,loading:true});
    Promise.all([['tasks','tasks.jsonl'],['predictions','predictions.jsonl'],['validation','validation_report.json']].map(([k,f])=>readDataset(origin,k,f,AbortSignal.any([abort.signal,AbortSignal.timeout(10000)])))).then(([i,p,r])=>{
      if(!abort.signal.aborted)setData({items:Array.isArray(i)?i:[],predictions:Array.isArray(p)?p:[],report:r,loading:false});
    });
    return ()=>abort.abort();
  },[origin]);
  const byId=useMemo(()=>new Map(data.items.map(t=>[t.id,t])),[data.items]);
  const match=t=>filters.tasks.includes(t.task_type)&&filters.difficulty.includes(t.difficulty)&&(filters.controls==='All items'||Boolean(t.factors?.occluded_tip)===(filters.controls==='Occluded only'));
  const selected=data.predictions.filter(r=>filters.models.includes(r.model)&&match(byId.get(r.id)||r));
  const rows=(model,condition=filters.condition)=>selected.filter(r=>(!model||r.model===model)&&r.condition===condition);
  const snapshot=!data.predictions.length&&filters.tasks.length===6&&filters.difficulty.length===5&&filters.controls==='All items';
  const stat=(model,condition=filters.condition)=>filters.models.includes(model)?(snapshot?reported[model]?.[condition]??null:accuracy(rows(model,condition))):null;
  return <Context.Provider value={{...data,byId,filters,setFilters,origin,setOrigin,match,rows,snapshot,stat}}>{children}</Context.Provider>;
}
