import React,{useState,useEffect} from 'react';
import {createRoot} from 'react-dom/client';
import {BenchmarkProvider,useBench,defaults} from './benchmark.jsx';
import {sections,routes,href,readRoute} from './routes.js';
import {conditions} from './metrics.js';
import {Icon,Modal,Link} from './components/UI.jsx';
import Overview from './pages/Overview.jsx';
import Explorer from './pages/Explorer.jsx';
import Failures from './pages/Failures.jsx';
import Analysis from './pages/Analysis.jsx';
import Validation from './pages/Validation.jsx';
import Playground from './pages/Playground.jsx';
import './style.css';
const screens={overview:Overview,explorer:Explorer,failures:Failures,analysis:Analysis,validation:Validation,playground:Playground};
function Filters({close}){
  const {filters,setFilters}=useBench(),[draft,setDraft]=useState(filters);
  const update=(k,v)=>setDraft(d=>({...d,[k]:v}));
  return <Modal title="Benchmark filters" onClose={close}><form onSubmit={e=>{e.preventDefault();setFilters(draft);close()}}>{['models','tasks','difficulty'].map(k=><fieldset key={k}><legend>{{models:'Models',tasks:'Task families',difficulty:'Difficulty'}[k]}</legend>{defaults[k].map(v=><label key={v}><input type="checkbox" checked={draft[k].includes(v)} onChange={e=>update(k,defaults[k].filter(x=>x===v?e.target.checked:draft[k].includes(x)))}/>{v}</label>)}</fieldset>)}<div className="controls">{[['condition',conditions],['controls',['All items','Answerable only','Occluded only']]].map(([k,values])=><label key={k}>{k} <select value={draft[k]} onChange={e=>update(k,e.target.value)}>{values.map(v=><option key={v}>{v}</option>)}</select></label>)}</div><button className="primary">Apply filters</button> <button type="button" onClick={()=>{setFilters(defaults);close()}}>Reset</button></form></Modal>;
}
function App(){
  const [route,setRoute]=useState(()=>readRoute(location.hash)),[menu,setMenu]=useState(false),[filtering,setFiltering]=useState(false);
  useEffect(()=>{const change=()=>{setRoute(readRoute(location.hash));setMenu(false);setFiltering(false);window.scrollTo(0,0)};window.addEventListener('hashchange',change);return ()=>window.removeEventListener('hashchange',change)},[]);
  const {page,sub,id}=route,[name,title,description]=sections[page],Screen=screens[page];
  const {loading,predictions,report}=useBench();
  useEffect(()=>{document.title=title+' · GaugeBench'},[title]);
  const nav=p=><a key={p} className={page===p?'on':''} aria-current={page===p?'page':undefined} href={href(p)} onClick={()=>setMenu(false)}><Icon name={p}/>{sections[p][0]}</a>;
  const tabs=<div className="tabs">{Object.entries(routes[page]).map(([s,n])=><Link key={s} page={page} sub={s} className={sub===s?'on':''}>{n}</Link>)}</div>;
  return <div className={menu?'menu':''}><aside id="rail"><a className="brand" href={href('overview')}><span className="logo"><Icon name="gauge"/></span>GaugeBench</a><nav><div className="group">Workspace</div>{Object.keys(sections).slice(0,5).map(nav)}<div className="group tool">Tools</div>{nav('playground')}</nav><div className="railend"><i/>Benchmark console</div></aside><main><header><div className="crumb"><button className="mobile" aria-label="Toggle navigation" onClick={()=>setMenu(!menu)}><Icon name="menu"/></button><span className="muted">Workspace /</span>{name}</div>{page==='playground'?<Link page={page} sub="connection" className="btn topbtn">API connection</Link>:<button className="topbtn" onClick={()=>setFiltering(true)}><Icon name="filter"/>Filters</button>}</header><div id="view"><div className="intro"><div><div className="over">{page==='playground'?'Inference workbench':'Evaluation workspace'}</div><h1>{title}</h1><p>{description}</p></div><span className="meta">{page==='playground'?'hybrid_cv':loading?'Loading benchmark':page==='validation'&&report?'Validation report':predictions.length?'Saved evaluations':'Specification snapshot'}</span></div>{tabs}<Screen sub={sub} id={id}/></div><footer>GaugeBench <span>Analog instrument evaluation</span></footer></main>{filtering&&<Filters close={()=>setFiltering(false)}/>}</div>;
}
createRoot(document.getElementById('root')).render(<BenchmarkProvider><App/></BenchmarkProvider>);
