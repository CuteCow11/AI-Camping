import React,{useState,useEffect} from 'react';
import {useBench} from '../benchmark.jsx';
import {tasks,names,pct,display} from '../metrics.js';
import {asset,infer} from '../api.js';
import {Instrument} from '../components/Gauge.jsx';
import {Panel,Empty,Link,ImageAsset} from '../components/UI.jsx';
function Connection(){
  const {origin,setOrigin}=useBench(),[value,setValue]=useState(origin),[status,setStatus]=useState('');
  function save(e){
    e.preventDefault();
    try{
      const url=value.trim()?new URL(value):null;
      if(url&&!(url.protocol==='https:'||(url.protocol==='http:'&&['localhost','127.0.0.1','[::1]'].includes(url.hostname))))throw Error();
      setOrigin(url?.origin||'');setStatus('Connection setting saved.');
    }catch{setStatus('Enter an HTTPS origin or a local HTTP server.')}
  }
  return <Panel title="Benchmark API"><form className="form" onSubmit={save}><p>Use an HTTPS benchmark service, or leave the origin blank to use the local API. A remote service must allow requests from this site.</p><label>API origin<input type="url" placeholder="https://your-benchmark-server.example" value={value} onChange={e=>setValue(e.target.value)}/></label><button className="primary">Save connection</button><small role="status">{status||(origin?'Configured origin · '+origin:'Using same-origin endpoints')}</small></form></Panel>;
}
function preview(seed,task,occluded){
  const value=Math.abs(Math.round(seed*7919+37))%99+1;
  const values=Array.from({length:5},(_,i)=>(value*(7+i*2)+i*11)%99);
  const truth=task==='T3'?(value>80?'yes':'no'):task==='T4'?'ABCDE'[values.indexOf(Math.max(...values))]:task==='T5'?values.map(n=>n%10).join(''):value;
  return {illustration:true,value,values,ground_truth:occluded?'cannot_determine':truth};
}
function Workbench({mode}){
  const {origin}=useBench(),generateMode=mode==='generate';
  const [task,setTask]=useState('T1'),[difficulty,setDifficulty]=useState(3),[seed,setSeed]=useState(42),[occluded,setOccluded]=useState(false);
  const [files,setFiles]=useState([]),[question,setQuestion]=useState(''),[generated,setGenerated]=useState(null),[result,setResult]=useState(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  const [urls,setUrls]=useState([]);
  useEffect(()=>{const list=files.map(f=>URL.createObjectURL(f));setUrls(list);return ()=>list.forEach(u=>URL.revokeObjectURL(u))},[files]);
  function reset(){setGenerated(null);setResult(null);setError('')}
  function pick(list){
    reset();const selected=Array.from(list);
    if(selected.some(f=>!['image/png','image/jpeg'].includes(f.type))||selected.length!==(task==='T6'?2:1)){setFiles([]);setError('Select '+(task==='T6'?'two timestamp-ordered images':'one image')+' in PNG or JPG format.');return}
    setFiles(selected);
  }
  async function run(action){
    if(busy)return;
    setBusy(true);setError('');setResult(null);
    try{
      if(action==='generate'){
        setGenerated(null);const g=await infer(origin,action,{task_type:task,difficulty,seed:Number(seed),occluded_tip:occluded});
        if(!(g.image_paths?.[0]||g.image_path||g.image_url))throw Error('Generation response has no image path.');
        setGenerated(g);
      }else{
        let body;
        if(generateMode){const paths=generated.image_paths||[generated.image_path||generated.image_url];body={image_paths:paths,image_path:paths[0],question:generated.question,task_type:task}}
        else{body=new FormData();files.forEach(f=>body.append('files',f));body.append('question',question);body.append('task_type',task)}
        const r=await infer(origin,action,body);if(r.answer==null)throw Error('Missing solver answer.');setResult(r);
      }
    }catch(e){setError(e.message)}finally{setBusy(false)}
  }
  const truth=generated?.ground_truth??generated?.answer,reference=typeof truth==='object'&&truth?truth.answer:truth,tolerance=generated?.tolerance??truth?.tolerance;
  const correct=result&&reference!=null?(typeof reference==='number'&&typeof result.answer==='number'?Math.abs(reference-result.answer)<=(tolerance??0):reference===result.answer):null;
  return <><Panel title={generateMode?'Synthetic instrument':'Custom gauge image'}><form className="form" onSubmit={e=>{e.preventDefault();run(generateMode?'generate':'predict')}}><fieldset disabled={busy}><label>Task family<select value={task} onChange={e=>{setTask(e.target.value);setFiles([]);reset()}}>{tasks.slice(0,generateMode?5:6).map((t,i)=><option key={t} value={t}>{t} · {names[i]}</option>)}</select></label>
    {generateMode?<><label>Difficulty · D{difficulty}<input type="range" min="1" max="5" value={difficulty} onChange={e=>{setDifficulty(+e.target.value);reset()}}/></label><label>Seed<input type="number" required value={seed} onChange={e=>{setSeed(e.target.value);reset()}}/></label><label><span><input type="checkbox" checked={occluded} onChange={e=>{setOccluded(e.target.checked);reset()}}/> Occlude needle tip</span></label></>:<><label onDrop={e=>{e.preventDefault();pick(e.dataTransfer.files)}} onDragOver={e=>e.preventDefault()}>Drop {task==='T6'?'two timestamp-ordered images':'a gauge image'} here, or choose files<input key={task} type="file" multiple={task==='T6'} accept="image/png,image/jpeg" onChange={e=>pick(e.target.files)}/></label><div className="viewer">{urls.map((u,i)=><figure key={u}><img src={u} alt={'Input '+(i+1)}/><figcaption>{files[i]?.name}</figcaption></figure>)}</div><label>Question<textarea required value={question} onChange={e=>{setQuestion(e.target.value);setResult(null)}}/></label></>}
    <div className="controls"><button className="primary" disabled={!generateMode&&(!files.length||!question.trim())}>{generateMode?'Generate gauge':'Run hybrid_cv'}</button>{generateMode&&<button type="button" onClick={()=>{reset();setGenerated(preview(Number(seed),task,occluded))}}>Preview illustration</button>}</div></fieldset></form></Panel>
    {generated&&<Panel title={generated.illustration?'Illustration preview':'Generated gauge'}><div className="viewer">{generated.illustration?<div className="previewDial" style={{filter:'blur('+(difficulty-1)*.16+'px)',transform:'rotate('+(difficulty-1)+'deg)'}}><Instrument task={task} value={generated.value} values={generated.values}/>{occluded&&<div className="occlusion"/>}</div>:<ImageAsset src={asset(generated.image_url||generated.image_path||generated.image_paths[0],origin)} alt="Generated gauge"/>}</div><p>Ground truth <strong>{display(reference)}</strong></p>{generated.illustration?<small>Browser illustration · no solver evaluation</small>:<button disabled={busy} onClick={()=>run('predict')}>Run hybrid_cv</button>}</Panel>}
    <div aria-live="polite">{busy&&<Empty>Waiting for the benchmark server…</Empty>}{error&&<Empty>{error} <Link page="playground" sub="connection" className="smallLink">API connection</Link></Empty>}{result&&<Panel title="Live solver response"><h2 className={result.answer==='cannot_determine'?'yellow':'accent'}>{display(result.answer)}</h2><p>Confidence {pct(result.confidence)} · Inference {display(result.latency_s)} s</p>{result.reason&&<p>{result.reason}</p>}{correct!=null&&<p>{correct?'Matches':'Differs from'} ground truth · {display(reference)}</p>}</Panel>}</div></>;
}
export default function Playground({sub}){return sub==='connection'?<Connection/>:<Workbench key={sub} mode={sub}/>}
