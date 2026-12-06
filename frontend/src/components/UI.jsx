import React,{useRef,useEffect,useState} from 'react';
import {icons} from '../icons.js';
import {href} from '../routes.js';
export function Icon({name}){return <svg className="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><path d={icons[name]||icons.gauge}/></svg>}
export function Link({page,sub,id,children,className='btn'}){return <a href={href(page,sub,id)} className={className}>{children}</a>}
export function Panel({title,action,children}){return <section className="panel"><div className="head"><h2>{title}</h2>{action}</div>{children}</section>}
export function Empty({children}){return <p className="empty">{children}</p>}
export function Metric({name,title,value,caption}){return <div className="metric"><div className="mlabel"><Icon name={name}/>{title}</div><strong>{value}</strong><small>{caption}</small></div>}
export function Table({heads,rows}){return <div className="scroll"><table><thead><tr>{heads.map((h,i)=><th key={i}>{h}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{r.map((v,j)=><td key={j} className={j?'num':''}>{v??'—'}</td>)}</tr>)}</tbody></table></div>}
export function Modal({title,onClose,children}){
  const ref=useRef(null);
  useEffect(()=>{const d=ref.current;d.showModal();return ()=>d.close()},[]);
  return <dialog ref={ref} onCancel={onClose}><div className="head"><h2>{title}</h2><button onClick={onClose}>Close</button></div>{children}</dialog>;
}
export function Zoom({children,label='Enlarge instrument'}){
  const [open,setOpen]=useState(false),[mag,setMag]=useState(1);
  return <><button aria-label={label} onClick={()=>{setMag(1);setOpen(true)}}>{children}</button>{open&&<Modal title={label} onClose={()=>setOpen(false)}><label>Magnification <select value={mag} onChange={e=>setMag(+e.target.value)}>{[1,2,4].map(n=><option key={n} value={n}>{n}×</option>)}</select></label><div className="zoomport"><div style={{width:mag*100+'%'}} className="zoominner">{children}</div></div></Modal>}</>;
}
export function ImageAsset({src,alt}) {
  const [failed,setFailed]=useState('');return !src||failed===src?<Empty>{alt} unavailable.</Empty>:<img loading="lazy" src={src} alt={alt} onError={()=>setFailed(src)}/>;
}
