import React,{useState} from 'react';
import {useBench} from '../benchmark.jsx';
import {display,errorTag} from '../metrics.js';
import {Panel,Empty,Table,Link} from '../components/UI.jsx';
import {Picture,examples} from './Explorer.jsx';
const tags=['off_by_one_minor','major_minor_confusion','wrong_scale_ring','dial_direction_error','hallucinated_on_unanswerable','sign_error','other','unclassified'];
const illustrations=[[0,tags[0],'Adjacent tick','Count the minor divisions between two numbered marks.'],[1,tags[2],'Scale selection','Follow the named ring to read its graduations.'],[4,tags[3],'Alternating direction','Check each dial’s direction and its neighbor before applying the carry rule.']];
export default function Failures({sub}){
  const {rows,predictions,byId,match}=useBench(),[category,setCategory]=useState('All errors');
  const failures=rows().filter(r=>r.correct===false);
  const tag=r=>errorTag(r,byId.get(r.id))||'unclassified';
  if(sub==='taxonomy')return <Panel title="Error taxonomy"><Table heads={['Error type','Recorded failures']} rows={tags.map(t=>[t,predictions.length?failures.filter(r=>tag(r)===t).length:null])}/></Panel>;
  const cards=predictions.length?failures.map(r=>({item:byId.get(r.id),id:r.id,tag:tag(r),title:r.model,detail:'Reference '+display(r.reference)+' · Predicted '+display(r.parsed_answer)})):illustrations.filter(([i])=>match(examples[i])).map(([i,tag,title,detail])=>({item:examples[i],id:examples[i].id,tag,title,detail}));
  const list=cards.filter(x=>category==='All errors'||x.tag===category);
  return <>{!predictions.length&&<Panel title="Illustrated failure modes"><p>These examples explain common reading mistakes. Connect saved predictions to inspect model failures.</p></Panel>}<div className="controls"><select aria-label="Error type" value={category} onChange={e=>setCategory(e.target.value)}>{['All errors',...tags].map(t=><option key={t}>{t}</option>)}</select></div><div className="grid">{list.map((x,i)=><Link page="explorer" sub="item" id={x.id} key={i} className="tile"><div className="stage">{x.item&&<Picture item={x.item}/>}</div><small>{x.id} · D{x.item?.difficulty??'—'}</small><h3>{x.title}</h3><p>{x.detail}</p><span className="pill">{x.tag}</span></Link>)}</div>{!list.length&&<Empty>No matching failures.</Empty>}</>;
}
