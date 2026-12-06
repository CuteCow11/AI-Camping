import React,{useState} from 'react';
import {useBench} from '../benchmark.jsx';
import {routes} from '../routes.js';
import {asset} from '../api.js';
import {pct} from '../metrics.js';
import {Panel,Empty,Link,Metric,ImageAsset,Zoom} from '../components/UI.jsx';
function Audit({origin}){
  const [text,setText]=useState(''),[message,setMessage]=useState('');
  const url=asset('audit_sample.csv',origin);
  async function open(){try{const r=await fetch(url);const csv=await r.text();if(!r.ok||csv.trim().startsWith('<'))throw Error();setText(csv);setMessage('')}catch{setMessage('The audit CSV is unavailable from the current source.')}}
  return <Panel title="Human audit export"><p>The specification describes a 50-item human audit sample.</p><button onClick={open}>Open audit CSV</button>{message&&<Empty>{message}</Empty>}{text&&<><pre className="scroll">{text}</pre><a className="btn" href={url} download>Download CSV</a></>}</Panel>;
}
export default function Validation({sub}){
  const {report,origin}=useBench(),r=report||{total_items:600,solvability_passed:600,ocr_checked:380,ocr_passed:380,ocr_mean_recall:.9636,cv_solver:{correct:67,checked:76}};
  if(sub==='audit')return <Audit origin={origin}/>;
  if(sub==='mutations')return <Panel title="Mutation matrix">{r.mutations?Object.entries(r.mutations).map(([name,value])=><details key={name}><summary>{name} · {value===true?'PASS':value===false?'FAIL':'Details'}</summary><pre>{JSON.stringify(value,null,2)}</pre></details>):<Empty>The specification reports 12 of 12 checks passed. Load the report to inspect individual checks.</Empty>}</Panel>;
  if(sub==='rejected')return <Panel title="Rejected samples">{r.rejected_examples?.length?<div className="grid">{r.rejected_examples.map((x,i)=><Zoom key={i}><ImageAsset src={asset(typeof x==='string'?x:x.image_path||x.path,origin)} alt="Rejected gauge"/>{x.reason||'Low OCR recall'}</Zoom>)}</div>:<Empty>{report?'No rejected images available.':'The specification records 11 low-OCR rejections. Their images were not supplied.'}</Empty>}</Panel>;
  return <><div className="metrics"><Metric name="target" title="Solvability" value={(r.solvability_passed??'—')+'/'+(r.total_items??'—')} caption="Items passing validation"/><Metric name="explorer" title="OCR checks" value={(r.ocr_passed??'—')+'/'+(r.ocr_checked??'—')} caption={pct(r.ocr_mean_recall)+' mean recall'}/><Metric name="gauge" title="CV agreement" value={(r.cv_solver?.correct??'—')+'/'+(r.cv_solver?.checked??'—')} caption="Hough solver checks"/><Metric name="validation" title="Mutation tests" value={r.mutations?Object.values(r.mutations).filter(v=>v===true).length+'/'+Object.keys(r.mutations).length:report?'—':'12/12'} caption="Sanity checks passed"/></div><Panel title="Audit evidence"><div className="controls">{Object.entries(routes.validation).slice(1).map(([s,n])=><Link key={s} page="validation" sub={s}>{n}</Link>)}</div></Panel></>;
}
