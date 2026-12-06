import React,{useId} from 'react';

function point(angle,radius) {
  const a=angle*Math.PI/180;
  return {x:150+Math.sin(a)*radius,y:149-Math.cos(a)*radius};
}
export function Gauge({value=72,dual=false}) {
  const uid=useId().replace(/:/g,'');
  return <svg className="dial" role="img" aria-label={'Illustrative gauge reading '+value+' kPa'} viewBox="0 0 300 300">
    <defs><linearGradient id={uid+'m'} x2=".85" y2="1">{['#e5e6d9','#878a7f','#353934','#d6d8ce','#62665f','#dddcd1'].map((color,i)=><stop key={color} offset={i/5} stopColor={color}/>)}</linearGradient>
      <radialGradient id={uid+'f'} cx=".42" cy=".35" r=".72"><stop stopColor="#f2f1df"/><stop offset=".84" stopColor="#dcdcc9"/><stop offset="1" stopColor="#95998b"/></radialGradient></defs>
    <circle cx="150" cy="150" r="143" fill="#101310" stroke="#555953" strokeWidth="3"/>
    <circle cx="150" cy="149" r="139" fill={'url(#'+uid+'m)'}/><circle cx="150" cy="149" r="130" fill="#393f37"/>
    <circle cx="150" cy="149" r="126" fill={'url(#'+uid+'f)'} stroke="#818578" strokeWidth="3"/>
    {Array.from({length:51},(_,i)=>{const angle=-130+i*5.2,major=i%5===0;
      const a=point(angle,109),b=point(angle,major?96:103),label=point(angle,82),inner=point(angle,61);
      return <g key={i} fill="#262b25"><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="currentColor" style={{color:'#282c27'}} strokeWidth={major?2.5:1.25}/>
        {major&&<text x={label.x} y={label.y+5} textAnchor="middle" fontSize="14" fontWeight="bold">{i*2}</text>}
        {dual&&i%10===0&&<text x={inner.x} y={inner.y} textAnchor="middle" fontSize="10" fill="#475d7e">{i*.4}</text>}</g>})}
    <g textAnchor="middle" fill="#282c27"><text x="150" y="97" fontSize="10" letterSpacing="1.4">GAUGEBENCH</text><text x="150" y="190" fontSize="21" fontWeight="bold">kPa</text><text x="150" y="210" fontSize="8" letterSpacing="1.4">PRECISION GAUGE</text></g>
    <path transform={'rotate('+(-130+2.6*value)+' 150 149)'} d="M146 172L149 43Q150 34 151 43L154 172Z" fill="#ca522e" stroke="#802e1e"/>
    <circle cx="150" cy="149" r="10" fill="#333932" stroke="#73786d" strokeWidth="2"/></svg>;
}
function Meter({value,reverse}) {
  const pos=(n,r)=>{const a=n*Math.PI/5*(reverse?-1:1);return [40+r*Math.sin(a),40-r*Math.cos(a)]};
  const [x,y]=pos(value,22);
  return <svg viewBox="0 0 80 80" role="img" aria-label={'Utility dial '+value}><circle cx="40" cy="40" r="38" fill="#dee0cc"/>{Array.from({length:10},(_,i)=>{const [x,y]=pos(i,28);return <text key={i} x={x} y={y+3} textAnchor="middle" fontSize="9">{i}</text>})}<path d={'M40 40L'+x+' '+y} stroke="#a43d26" strokeWidth="3"/></svg>;
}
export function Instrument({task,value=72,values,frame=0}) {
  if(task==='T4'||task==='T5'){
    const readings=values||(task==='T4'?[20,81,62,45,33]:[0,8,4,2,5]);
    return <div className="dialRow">{readings.map((v,i)=><div key={i}>{task==='T4'?<><Gauge value={v}/>{'ABCDE'[i]}</>:<Meter value={v%10} reverse={i%2}/>}</div>)}</div>;
  }
  return <Gauge value={value+(task==='T6'?frame*20:0)} dual={task==='T2'}/>;
}
