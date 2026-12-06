export const sections={overview:['Overview','Benchmark overview','Compare the pixel-based solver with four vision-language models.'],explorer:['Item explorer','Item explorer','Inspect instrument images, reference readings and saved predictions.'],failures:['Failure gallery','Failure gallery','Trace a wrong reading back to the instrument and its evaluation.'],analysis:['Calibration lab','Calibration lab','Explore visual necessity, reliability and sensitivity to image degradation.'],validation:['Validation & audit','Validation & audit','Inspect the checks behind the benchmark dataset.'],playground:['Live playground','Live playground','Generate an instrument or upload a gauge to run the pixel-based solver.']};
export const routes={overview:{summary:'Summary',leaderboard:'Leaderboard',tasks:'Task accuracy',difficulty:'Difficulty'},explorer:{items:'Items'},failures:{gallery:'Gallery',taxonomy:'Error taxonomy'},analysis:{ablation:'Ablation',figures:'Plot gallery'},validation:{report:'Report',mutations:'Mutation checks',rejected:'Rejected samples',audit:'Human audit'},playground:{generate:'Generate',upload:'Upload',connection:'API connection'}};
export function href(page,sub,id) {
  return '#/'+page+'/'+(sub||Object.keys(routes[page])[0])+(id?'/'+encodeURIComponent(id):'');
}
export function readRoute(hash) {
  const [key,tab,id]=hash.replace(/^#\//,'').split('?')[0].split('/');
  const page=Object.hasOwn(routes,key)?key:'overview';
  const sub=Object.hasOwn(routes[page],tab)||(page==='explorer'&&tab==='item')?tab:Object.keys(routes[page])[0];
  let item='';try {item=decodeURIComponent(id||'')}catch{}
  return {page,sub,id:item};
}
