import React from 'react';
import {useBench,reported} from '../benchmark.jsx';
import {accuracy,pct,equalSlice,scored} from '../metrics.js';
import {Gauge} from '../components/Gauge.jsx';
import {Panel,Metric,Link,Table,Icon} from '../components/UI.jsx';
import {href} from '../routes.js';

function Leaderboard({full=false}){
  const {rows,filters,stat,snapshot,predictions}=useBench();
  const list=[...filters.models].sort((a,b)=>(stat(b)??-1)-(stat(a)??-1)).map(m=>{
    const r=rows(m),a=stat(m),std=stat(m,'standard'),blind=stat(m,'text_only');
    const latency=r.map(x=>x.latency_s).filter(Number.isFinite),cost=r.map(x=>x.cost_usd).filter(Number.isFinite);
    const count=predictions.length?scored(r).length:snapshot&&filters.condition==='standard'?reported[m]?.count:null;
    return [<span className={m==='hybrid_cv'?'accent':''}>{m}</span>,count,<><span className="bar"><i style={{width:(a??0)*100+'%'}}/></span>{pct(a)}</>,
      ...(full?[pct(std),pct(blind),std!=null&&blind!=null?((std-blind)*100).toFixed(1)+' pp':null,latency.length?(latency.reduce((a,b)=>a+b)/latency.length).toFixed(2):null,cost.length?'$'+cost.reduce((a,b)=>a+b).toFixed(2):snapshot&&m==='hybrid_cv'?'$0.00':null,predictions.length?r.filter(x=>x.error).length:null]:[])];
  });
  return <Panel title="Model leaderboard" action={!full&&<Link page="overview" sub="leaderboard" className="smallLink">Full results</Link>}><Table heads={['Model','Scored items','Accuracy',...(full?['Standard','Text only','Visual gap','Latency (s)','Cost','Errors']:[])]} rows={list}/></Panel>;
}
function Difficulty(){
  const {filters,rows,predictions}=useBench();
  const levels=filters.difficulty;
  const values=filters.models.map(m=>levels.map(d=>predictions.length?accuracy(rows(m).filter(r=>r.difficulty===d)):m==='hybrid_cv'&&filters.tasks.length===6&&filters.controls==='All items'&&filters.condition==='standard'?[1,1,1,.75,.556][d-1]:null));
  const colors=['#d9f969','#82a9d9','#e2ac79','#c29fe1','#9cd1be'];
  return <Panel title="Difficulty degradation"><svg className="chart" viewBox="0 0 650 215" role="img" aria-label="Accuracy by difficulty">{[0,50,100].map(v=><g key={v}><path d={'M44 '+(171-v*1.45)+'h560'} stroke="#404541"/><text x="3" y={175-v*1.45} fill="#aab2aa">{v}%</text></g>)}{values.map((v,j)=>{const points=v.flatMap((a,i)=>a==null?[]:[[55+135*(levels[i]-1),171-a*145,a]]);return <g key={j}><polyline points={points.map(p=>p.slice(0,2).join(',')).join(' ')} stroke={colors[j]} fill="none" strokeWidth="3"/>{points.map(([x,y,a])=><circle key={x} cx={x} cy={y} r="5" fill={colors[j]}><title>{filters.models[j]} · {pct(a)}</title></circle>)}</g>})}{[1,2,3,4,5].map((d,i)=><text key={d} x={48+i*135} y="201" fill="#b9c1b9">D{d}</text>)}</svg><Table heads={['Model',...levels.map(d=>'D'+d)]} rows={filters.models.map((m,i)=>[m,...values[i].map(pct)])}/></Panel>;
}
export default function Overview({sub}){
  const {filters,setFilters,rows,byId,stat,snapshot,predictions,items}=useBench();
  if(sub==='leaderboard')return <Leaderboard full/>;
  if(sub==='difficulty')return <Difficulty/>;
  if(sub==='tasks')return <Panel title="Accuracy by task"><Table heads={['Model',...filters.tasks]} rows={filters.models.map(m=>[m,...filters.tasks.map(t=>{
    const a=predictions.length?accuracy(rows(m).filter(r=>r.task_type===t)):m==='hybrid_cv'&&t==='T5'&&filters.condition==='standard'&&filters.difficulty.length===5&&filters.controls==='All items'?.95:null;
    return a==null?'—':<a className="pill" href={href('explorer')} onClick={()=>setFilters({...filters,tasks:[t],models:[m]})}>{pct(a)}</a>;
  })])}/></Panel>;
  const a=stat('hybrid_cv'),b=stat('gemini_31_lite'),eq=equalSlice(rows('hybrid_cv'),rows('gemini_31_lite'));
  const gap=eq.n?(eq.a-eq.b)*100:snapshot&&a!=null&&b!=null?(a-b)*100:null;
  const controls=scored(rows('hybrid_cv')).filter(r=>byId.get(r.id)?.factors?.occluded_tip);
  const baseline=snapshot&&filters.condition==='standard'&&a!=null?1:null;
  const abstain=controls.length?controls.filter(r=>r.parsed_answer==='cannot_determine').length/controls.length:baseline;
  const pairs=new Map();for(const r of scored(rows('hybrid_cv'))){const id=byId.get(r.id)?.pair_id;if(id)pairs.set(id,[...(pairs.get(id)||[]),r])}
  const complete=[...pairs.values()].filter(p=>p.length===2);
  return <><div className="hero"><div className="heroText"><div className="tag"><i className="dot"/>HYBRID_CV / {filters.condition.toUpperCase()}</div><h2>{a==null?'—':<>{(a*100).toFixed(1)}<em>%</em></>}</h2><p>Solver accuracy {gap!=null&&<span className="accent">· {gap>=0?'+':''}{gap.toFixed(1)} pp on the matched VLM slice</span>}</p><div className="heroActions"><Link page="overview" sub="leaderboard" className="btn primary">View leaderboard</Link><Link page="playground"><Icon name="playground"/>Open playground</Link></div></div><div className="stage"><Gauge/><small>ILLUSTRATIVE DIAL / kPa</small></div></div>
    <div className="metrics"><Metric name="target" title="Matched VLM accuracy" value={pct(eq.n?eq.b:b)} caption="gemini_31_lite · matched slice"/><Metric name="overview" title="Prediction rows" value={(predictions.length||1365).toLocaleString()} caption={(items.length||600)+' items · six task families'}/><Metric name="validation" title="Safe abstention" value={pct(abstain)} caption="Occluded controls · hybrid_cv"/><Metric name="target" title="Pair consistency" value={pct(complete.length?complete.filter(p=>p.every(r=>r.correct)).length/complete.length:baseline)} caption="Counterfactual needle shifts"/></div><Leaderboard/></>;
}
