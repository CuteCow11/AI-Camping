export const models=['hybrid_cv','gemini_31_lite','gemini_31_ga','gemini_35_lite','nemotron_vl'];
export const tasks=['T1','T2','T3','T4','T5','T6'];
export const names=['Single needle','Dual ring / logarithmic','Red-zone boundary','Multi-gauge panel','Utility meter','Rate of change'];
export const conditions=['standard','text_only','zoom','probe_minor_tick','probe_bracket'];
export const scored=rows=>rows.filter(r=>typeof r.correct==='boolean');
export const accuracy=rows=>{const s=scored(rows);return s.length?s.filter(r=>r.correct).length/s.length:null};
export const pct=n=>n==null?'—':`${(n*100).toFixed(1)}%`;
export const display=v=>v==null?'—':String(v);
export function equalSlice(a,b){const bm=new Map(scored(b).map(r=>[r.id,r]));const aa=scored(a).filter(r=>bm.has(r.id));const bb=aa.map(r=>bm.get(r.id));return {n:aa.length,a:accuracy(aa),b:accuracy(bb)}}
export function errorTag(r,t){if(r.correct!==false)return null;if(r.error_tag)return r.error_tag;if(t?.factors?.occluded_tip&&r.parsed_answer!=null&&r.parsed_answer!=='cannot_determine')return 'hallucinated_on_unanswerable';return null}
