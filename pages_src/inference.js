/* Local browser inference. No form data is sent across the network. */
window.STATIC_PRINT_PDF = true;

function describeCase(c){
 const pair=(k,labels)=>c[k]==null?'Unknown':labels[c[k]];
 return [c.id,'Age '+(c.age??'unknown'),pair('sex',['Female','Male']),
 'Pregnancy '+pair('pregnant',['No','Yes']),'Diabetes '+pair('diagnosed',['No','Yes'])].join(' · ');
}
async function readWeights(name){
 const response=await fetch(name+'.bin');
 if(!response.ok)throw Error('Missing model');
 return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).json();
}
window.MedAPI=(()=>{
 const sum=x=>x.reduce((a,b)=>a+b,0),mean=x=>sum(x)/x.length;
 const median=x=>{const v=[...x].sort((a,b)=>a-b);return (v[v.length/2]+v[v.length/2-1])/2};
 const std=x=>{const m=mean(x);return Math.sqrt(mean(x.map(v=>(v-m)**2)))};
 const energy=x=>mean(x.map(v=>v*v));
 const diff=x=>x.slice(1).map((v,i)=>v-x[i]);
 const sigmoid=v=>1/(1+Math.exp(-v));
 const reject=message=>({status:'unsupported',message:message+' No score.'});
 function signal(k,rows){
  const ecg=k==='ecg',limit=ecg?6:2000;
  if(!Array.isArray(rows)||rows.length!==(ecg?1:8)||rows.some(r=>r.length!==(ecg?216:1024)||
    r.some(v=>!Number.isFinite(v)||Math.abs(v)>limit)||Math.max(...r)-Math.min(...r)<(ecg?.05:1)||
    Math.max(...r)-Math.min(...r)>limit))return null;
  if(ecg){
   const r=rows[0],m=median(r),y=r.map(v=>v-m),core=y.slice(72,144),peak=Math.max(...core.map(Math.abs));
   if(peak<.35*(Math.max(...r)-Math.min(...r)))return null;
   const z=core.map(v=>v/peak),s=diff(z),late=y.slice(144,192);
   return [peak,Math.max(...z)+Math.min(...z),z.filter(v=>Math.abs(v)>.5).length/z.length,Math.max(...s.map(Math.abs)),energy(s),
    energy(z.slice(25,47)),energy(z.slice(0,25)),energy(z.slice(47)),mean(late.map(Math.abs))/peak,mean(late)/peak];
  }
  const measures=rows.map(row=>{
   const m=mean(row),y=row.map(v=>v-m),windowed=y.map((v,i)=>v*(.5-.5*Math.cos(2*Math.PI*i/1023)));
   const power=[];
   for(let f=4;f<180;f++){
    let re=0,im=0;
    for(let i=0;i<1024;i++){
     const phase=2*Math.PI*f*i/1024;
     re+=windowed[i]*Math.cos(phase);im-=windowed[i]*Math.sin(phase);
    }
    power.push(re*re+im*im);
   }
   const total=Math.max(1e-12,sum(power)),p=power.map(v=>v/total);
   return [Math.log1p(std(y)),Math.log1p(mean(diff(y).map(Math.abs))),-sum(p.map(v=>v*Math.log(v+1e-12))),
     ...[[1,4],[4,8],[8,13],[13,30],[30,45]].map(([a,b])=>sum(p.slice(4*a-4,4*b-4)))];
  });
  return measures[0].flatMap((_,i)=>{const v=measures.map(r=>r[i]);return [median(v),Math.max(...v)]});
 }
 function linear(k,x,a){
  if((k==='diabetes'&&(x.pregnant!==0||x.diagnosed!==0))||(k==='anemia'&&x.pregnant!==0)||
    (k==='maternal'&&(x.pregnant!==1||x.systolic<=x.diastolic)))return reject('Check eligibility and measurements.');
  const sig=k==='ecg'||k==='eeg';
  const v=sig?signal(k,x.samples):a.fields.map(f=>x[f]);
  if(!v)return reject('Check waveform amplitude and alignment.');
  if(!sig)for(const [i,val] of v.entries()){
   const f=a.fields[i];
   if(!Number.isFinite(val)||val<a.low[i]||val>a.high[i]||(['age','sex','diabetes','hypertension'].includes(f)&&!Number.isInteger(val)))
    return reject('Check '+f+' (training range '+a.low[i]+'–'+a.high[i]+').');
  }
  const effects=v.map((n,i)=>(n-a.center[i])*a.weights[i]),score=sigmoid(a.intercept+sum(effects)),cut=a.report.threshold;
  let unsure=score>=.35&&score<=.65;
  if(k==='anemia')unsure=Math.abs(score-cut)<=.02;
  if(['pediatric','geriatric','maternal'].includes(k))unsure=Math.abs(score-cut)<=Math.min(.05,cut/2);
  return {score,threshold:cut,unsure,baseline:a.intercept,contributions:Object.fromEntries(a.fields.map((f,i)=>[f,effects[i]]))};
 }
 // Channel-major convolution, folded batch normalization, pooling and U-Net skip connections.
 function conv(input,layer){
  const {w,b,k,stride}=layer,n=Math.sqrt(input[0].length),size=n/stride,pad=k>>1;
  return b.map((bias,j)=>{
   const out=new Float32Array(size*size).fill(bias);
   for(let c=0;c<input.length;c++){
    const src=input[c];
    for(let dy=0;dy<k;dy++)for(let dx=0;dx<k;dx++){
     const scale=w[((j*input.length+c)*k+dy)*k+dx];
     const start=dx<pad?1:0,end=dx>pad&&stride===1?size-1:size;
     for(let y=0;y<size;y++){
      const row=y*stride+dy-pad;
      if(row<0||row>=n)continue;
      let dst=y*size+start,idx=row*n+start*stride+dx-pad;
      for(let x=start;x<end;x++,idx+=stride)out[dst++]+=src[idx]*scale;
     }
    }
   }
   if(k!==1)for(let i=0;i<out.length;i++)if(out[i]<0)out[i]=0;
   return out;
  });
 }
 function pool(inputs){
  return inputs.map(input=>{
   const n=Math.sqrt(input.length),out=new Float32Array(input.length/4);
   for(let i=0;i<out.length;i++){
    const j=2*(i%(n/2))+2*n*Math.floor(i/(n/2));
    out[i]=Math.max(input[j],input[j+1],input[j+n],input[j+n+1]);
   }
   return out;
  });
 }
 function up(inputs){
  return inputs.map(src=>{
   const n=Math.sqrt(src.length),out=new Float32Array(src.length*4);
   for(let i=0;i<out.length;i++)out[i]=src[Math.floor(i/(4*n))*n+Math.floor(i%(2*n)/2)];
   return out;
  });
 }
 const networks={};
 async function image(k,x,a){
  const v=x.pixels,ch=k==='skin'?3:1,size=k==='mri'?80:64;
  if(!Array.isArray(v)||v.length!==size*size*ch||v.some(p=>!Number.isInteger(p)||p<0||p>255))return reject('Invalid pixels.');
  const gray=ch===1?v:Array.from({length:4096},(_,i)=>mean(v.slice(i*3,i*3+3)));
  if(std(gray)<(k==='mri'?3:4))return reject('Insufficient contrast.');
  if(ch===3&&mean(gray.map((_,i)=>{const pix=v.slice(i*3,i*3+3);return Math.max(...pix)-Math.min(...pix)}))<3)return reject('Color dermoscopy required.');
  networks[k]??=readWeights(k);
  const layers=await networks[k];
  let idx=0;
  const apply=t=>conv(t,layers[idx++]),block=t=>apply(apply(t));
  if(k==='mri'){
   const sorted=[...v].sort((a,b)=>a-b),denom=sorted[6335]*.99+sorted[6336]*.01;
   if(denom<8)return reject('Insufficient contrast.');
   const first=block([Float32Array.from(v,n=>Math.min(2,n/denom))]),second=block(pool(first)),third=block(pool(second));
   const decoder=block(up(third).concat(second)),last=block(up(decoder).concat(first));
   const p=Array.from(apply(last)[0],sigmoid),mask=p.map(v=>Number(v>=a.pixel_threshold));
   const score=mean(p.sort((a,b)=>b-a).slice(0,16)),area=sum(mask);
   return {score,mask,area,threshold:a.threshold,unsure:Math.abs(score-a.threshold)<.08||((score>=a.threshold)!==(area>0))};
  }
  let t=Array.from({length:ch},(_,j)=>Float32Array.from(gray,(_,i)=>v[i*ch+j]/127.5-1));
  for(let i=0;i<4;i++)t=apply(t);
  const bias=layers[idx].b[0],logits=apply(t)[0],score=sigmoid(mean(logits));
  const activation=Array.from({length:8},(_,i)=>Array.from(logits.slice(8*i,8*i+8),v=>v-bias));
  return {score,bias,activation,threshold:a.threshold,unsure:Math.abs(score-a.threshold)<=.08};
 }
 async function run(k,x){
  if(x.chest_pain===true||x.stroke_signs===true)return {status:'emergency',message:'Possible emergency. In India call 112 immediately.'};
  if(x.chest_pain!==false||x.stroke_signs!==false)return reject('Answer both emergency questions.');
  const a=await (await fetch(k+'-v1.json')).json();
  const r=['mri','skin','xray'].includes(k)?await image(k,x,a):linear(k,x,a);
  if(r.score===undefined)return r;
  r.status=r.unsure?'uncertain':'research';
  r.message=r.unsure?'Uncertain zone near cutoff — seek clinical review.':'Educational research estimate only. Cannot confirm or exclude disease.';
  const details=[],profile={};
  for(const field of ['age','sex','pregnant','diagnosed'])if(x[field]!=null)profile[field]=x[field];
  if(k==='geriatric')profile.diagnosed=x.diabetes;
  if(r.area!==undefined)details.push('Marked pixels on 80 × 80 grid: '+r.area);
  if(r.threshold!==undefined)details.push('Experimental cutoff '+r.threshold.toFixed(3));
  if(r.contributions)details.push('Largest log-odds terms: '+Object.entries(r.contributions).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,3).map(([f,v])=>f+' '+v.toFixed(3)).join(', '));
  r.summary={key:k,profile,status:r.status,when:new Date().toISOString(),details,headline:'Research score '+r.score.toFixed(3)+' / 1'};
  return r;
 }
 return async function(path,opts){
  // Unified browser endpoints for the 66-condition Symptom Checker
  if(path==='/api/symptoms'&&window.SymptomBrowserEngine)return Response.json(await window.SymptomBrowserEngine.getSymptomsPayload());
  if(path==='/api/model-info'&&window.SymptomBrowserEngine)return Response.json(await window.SymptomBrowserEngine.getModelInfo());
  if(path==='/api/extract-symptoms'&&window.SymptomBrowserEngine){
   const b=JSON.parse(opts?.body||'{}');
   return Response.json(await window.SymptomBrowserEngine.extractFromText(b.text||''));
  }
  if(path==='/api/predict'&&window.SymptomBrowserEngine){
   const b=JSON.parse(opts?.body||'{}');
   return Response.json(await window.SymptomBrowserEngine.predict(b));
  }
  const [,,key,op,index]=path.split('/');
  if(op==='model')return fetch(key+'-v1.json');
  if(op==='image')return fetch(key+'-'+index+'.png');
  if(op==='examples')return fetch(key+'-examples.json');
  if(op==='predict')return Response.json(await run(key,JSON.parse(opts.body)));
  throw Error('Unknown operation: '+path);
 };
})();
