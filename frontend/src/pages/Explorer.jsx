import React,{useState} from 'react';
import {useBench} from '../benchmark.jsx';
import {tasks,names,pct,display,errorTag} from '../metrics.js';
import {asset} from '../api.js';
import {Instrument} from '../components/Gauge.jsx';
import {Panel,Empty,Table,Link,ImageAsset,Zoom} from '../components/UI.jsx';
export const examples=tasks.map((t,i)=>({id:'EXAMPLE_'+t,example:true,task_type:t,difficulty:i%5+1,answer:[72,48,'yes','B','08425',4][i],value:[72,48,88,0,0,36][i],tolerance:[1,1,null,null,null,.2][i],factors:{occluded_tip:false},question:['What pressure does the needle indicate in kPa?','Read the outer kPa scale.','Is the needle above 80 kPa?','Which instrument has the highest pressure?','Read the five utility dials from left to right.','What is the change in kPa per second over five seconds?'][i]}));
export function Picture({item,index=0}){
  const {origin}=useBench();
  return item.example?<Instrument task={item.task_type} value={item.value} frame={index}/>:<ImageAsset src={asset(item.image_paths?.[index],origin)} alt={item.id+' gauge image '+(index+1)}/>;
}
function Inspector({item}){
  const {rows,origin}=useBench(); const preds=rows().filter(r=>r.id===item.id);
  const frames=item.example?(item.task_type==='T6'?2:1):item.image_paths?.length||0;
  return <><Link page="explorer" className="smallLink">All items</Link><Panel title={item.id}><div className="viewer">{Array.from({length:frames},(_,i)=><Zoom key={i} label={'Enlarge image '+(i+1)}><Picture item={item} index={i}/>{frames===2&&<span>t{i}</span>}</Zoom>)}</div><div className="controls">{item.mask_paths?.map((p,i)=><details key={p}><summary>Inspect needle mask {i+1}</summary><Zoom><ImageAsset src={asset(p,origin)} alt="Needle mask"/></Zoom></details>)}</div>{Object.entries(item.factors||{}).map(([k,v])=><span key={k} className="pill">{k.replaceAll('_',' ')} · {display(v)}</span>)}</Panel><Panel title="Ground truth"><p>{item.question}</p><h2>{display(item.answer)} {item.tolerance!=null&&'± '+item.tolerance}</h2></Panel><Panel title="Saved predictions">{preds.length?<Table heads={['Model','Prediction','Status','Confidence','Error tag','Reasoning']} rows={preds.map(r=>[r.model,display(r.parsed_answer),r.correct==null?'—':r.correct?'Correct':'Wrong',pct(r.confidence),errorTag(r,item),r.brief_reasoning])}/>:<Empty>{item.example?'Illustrative instrument. Connect the benchmark dataset to inspect saved model outputs.':'No predictions match these filters.'}</Empty>}</Panel></>;
}
export default function Explorer({sub,id}){
  const {items,match,rows,predictions}=useBench();
  const [query,setQuery]=useState(''),[only,setOnly]=useState('All items');
  const source=items.length?items:examples;
  if(sub==='item'){const t=source.find(t=>t.id===id);return t?<Inspector item={t}/>:<Empty>Item unavailable. <Link page="explorer">Browse items</Link></Empty>}
  const active=rows(),list=source.filter(t=>{
    const preds=active.filter(r=>r.id===t.id);
    return match(t)&&t.id.toLowerCase().includes(query.toLowerCase())&&(!predictions.length||preds.length)&&(only!=='Occluded controls'||t.factors?.occluded_tip)&&(only!=='Disagreements'||new Set(preds.map(r=>r.parsed_answer)).size>1);
  });
  return <><div className="controls"><input aria-label="Search item ID" placeholder="Search item ID" value={query} onChange={e=>setQuery(e.target.value)}/><select aria-label="Item subset" value={only} onChange={e=>setOnly(e.target.value)}>{['All items','Disagreements','Occluded controls'].map(x=><option key={x}>{x}</option>)}</select></div><p>{items.length?'Saved benchmark items':'Illustrative task examples'} · {list.length} shown</p><div className="grid">{list.map(t=><Link page="explorer" sub="item" id={t.id} key={t.id} className="tile"><div className="stage"><Picture item={t}/></div><small>{t.id} · D{t.difficulty}</small><h3>{names[tasks.indexOf(t.task_type)]}</h3></Link>)}</div>{!list.length&&<Empty>No matching items.</Empty>}</>;
}
