export function asset(path,origin='') {
  if (!path) return '';
  const relative=/^(https?:\/\/|\/)/.test(path)?path:'/static/'+path.replace(/^samples\//,'');
  const url=new URL(relative,origin||location.origin);
  return ['http:','https:'].includes(url.protocol)?url.href:'';
}
export async function readDataset(origin,endpoint,file,signal) {
  for(const path of ['/api/'+endpoint,'/static/'+file]) {
    try {
      const response=await fetch(origin+path,{signal});
      if(!response.ok) continue;
      const raw=await response.text();
      const data=file.endsWith('.jsonl')&&path.startsWith('/static/')?
        raw.trim().split(/\r?\n/).filter(Boolean).map(JSON.parse):JSON.parse(raw);
      return data[endpoint]??data.items??data.rows??data;
    } catch {if(signal.aborted) return null;}
  }
  return null;
}
export async function infer(origin,action,body){
  const multipart=body instanceof FormData;
  const response=await fetch(origin+'/api/'+action,{method:'POST',signal:AbortSignal.timeout(45000),
    headers:multipart?undefined:{'Content-Type':'application/json'},body:multipart?body:JSON.stringify(body)});
  const payload=await response.json().catch(()=>null);
  if (!response.ok||!payload) throw Error(payload?.error||'GaugeBench API unavailable. Check the API connection.');
  return payload;
}
