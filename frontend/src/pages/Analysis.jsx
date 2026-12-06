import React,{useState} from 'react';
import {useBench} from '../benchmark.jsx';
import {conditions,pct} from '../metrics.js';
import {asset} from '../api.js';
import {Panel,ImageAsset,Table} from '../components/UI.jsx';
const plots=[['accuracy_by_task','Task accuracy','Compare the six instrument tasks.'],['accuracy_by_difficulty','Difficulty','Compare scores as distortion increases.'],['ablation_gaps','Visual necessity','Measure how withholding the image changes accuracy.'],['error_taxonomy','Error taxonomy','Inspect the distribution of reading errors.'],['calibration_reliability','Reliability','Compare confidence with observed accuracy. Reported hybrid_cv ECE is 0.050.'],['psychometric_blur','Blur','Inspect sensitivity to loss of tick detail.'],['psychometric_tick_density','Tick density','Inspect the effect of closer graduations.'],['psychometric_tilt','Tilt','Inspect sensitivity to perspective distortion.']];
export default function Analysis({sub}){
  const {filters,stat,origin}=useBench(),[index,setIndex]=useState(0);
  if(sub==='ablation')return <Panel title="Visual necessity by model"><Table heads={['Model',...conditions,'Standard − blind']} rows={filters.models.map(m=>{const vals=conditions.map(c=>stat(m,c));return [m,...vals.map(pct),vals[0]!=null&&vals[1]!=null?((vals[0]-vals[1])*100).toFixed(1)+' pp':null]})}/><p>Each column uses scored predictions for its condition.</p></Panel>;
  const [file,title,description]=plots[index];
  return <><div className="controls"><select aria-label="Benchmark figure" value={index} onChange={e=>setIndex(+e.target.value)}>{plots.map((p,i)=><option key={p[0]} value={i}>{p[1]}</option>)}</select></div><Panel title={title}><ImageAsset src={asset('figures/'+file+'.png',origin)} alt={title+' benchmark figure'}/><p>{description}</p><small>Full benchmark figure</small></Panel></>;
}
