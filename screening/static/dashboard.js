const $=id=>document.getElementById(id);
const {db,current,save}=CaseLab;
let filter='All',dirty=false;
const fields=['age','sex','pregnant','diagnosed'];
const checks=Array.from(document.querySelectorAll('[name=available]'));
function node(tag,value,cls){
 const n=document.createElement(tag); n.textContent=value;if(cls)n.className=cls;return n;
}
function reason(k,c){
 const [title,group,txt,min,max,tag]=catalogue[k];
 if(min!=null&&c.age!=null&&(c.age<min||c.age>max))return [false,'Outside ages '+min+'–'+max];
 if(k==='maternal'&&c.pregnant!==1)return [false,'Requires confirmed pregnancy'];
 if(['anemia','diabetes'].includes(k)&&c.pregnant!==0)return [false,'Requires confirmed nonpregnancy'];
 if(k==='diabetes'&&c.diagnosed!==0)return [false,'Requires no known diabetes'];
 if(k==='xray'&&(c.age==null||c.age>=18))return [false,'Pediatric films only'];
 if(k==='symptoms'&&!c.available.length)return [true,'Start with symptoms when measurements are unavailable'];
 const has=c.available.includes(tag)||(tag==='cbc'&&c.available.includes('iron'));
 if(min!=null&&c.age==null)return [false,'Ages '+min+'–'+max+' · Enter age to match'];
 if(!has)return [false,'Needs '+tags[tag]];
 return [true,(min!=null?'Age fits · ':'')+tags[tag]+' available'];
}
function tile(k,why,matched){
 const [title,group,desc]=catalogue[k],card=node('a','','tile'+(matched?'':' disabled'));
 card.href='/'+k;
 card.append(node('span',group.toUpperCase(),'label'),node('strong','↗'),node('h3',title),node('p',desc,'sub'),node('span',why,'why'));
 return card;
}
function tools(){
 const c=current(),search=$('search').value.trim().toLowerCase();
 const suggestions=$('suggestions'),list=$('cards');suggestions.replaceChildren();list.replaceChildren();
 const urgent=c.entries.some(r=>!r.example&&r.status==='emergency');
 $('emergency').hidden=!urgent;$('emergency').textContent='An emergency warning was saved for this case. In India call 112 immediately. Do not wait for additional scores.';
 for(const [k,data] of Object.entries(catalogue)){
  const [match,why]=reason(k,c);
  if(!urgent&&match)suggestions.append(tile(k,why,true));
  if((filter==='All'||data[1]===filter)&&[k,...data,tags[data[5]]].join(' ').toLowerCase().includes(search))list.append(tile(k,why,match));
 }
 const n=suggestions.childElementCount;
 $('nSuggested').textContent=n+' matched';
 if(!n)suggestions.append(node('p',urgent?'Suggestions paused for this case.':'No matching tool yet. Check the age, eligibility and available inputs.','empty'));
 if(!list.childElementCount)list.append(node('p','No matches. Change your filter or search.','empty'));
 for(const btn of $('filters').children){btn.classList.toggle('active',btn.textContent===filter);btn.setAttribute('aria-pressed',btn.textContent===filter)}
}
function reports(){
 const c=current(),box=$('entries');box.replaceChildren();
 $('count').textContent=c.entries.length;$('pdf').disabled=!c.entries.length;$('pdfStatus').textContent='';
 if(!c.entries.length)box.append(node('p','Run a tool, then choose Add case result or Add example. Saved results appear here.','empty'));
 for(const item of [...c.entries].sort((a,b)=>Number(a.example)-Number(b.example))){
  const [title,,,,,,note]=catalogue[item.key];
  const card=node('section','','entry'+(item.example?' example':''));
  const line=node('div','','heading');
  line.append(node('span',(item.example?'EXAMPLE ONLY':'CASE')+' / '+item.status.replaceAll('_',' ').toUpperCase(),'label'),node('time',new Date(item.when).toLocaleString()));
  card.append(line,node('h3',title),node('b',item.headline));
  for(const txt of item.details)card.append(node('p',txt));
  card.append(node('small',note));
  const remove=node('button','Remove result','link');
  remove.onclick=()=>{if(confirm('Remove this saved result?')){c.entries=c.entries.filter(r=>r!==item);save();reports();tools()}};
  card.append(remove);box.append(card)
 }
}
function view(){
 const report=location.hash==='#report';
 $('dashboard').hidden=report;$('report').hidden=!report;
 $('title').textContent=report?'Case report':'Case dashboard';
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash===(report?'#report':'#dashboard')));
 window.scrollTo(0,0)
}
function render(){
 const c=current();$('switch').replaceChildren(...db.cases.map(x=>new Option(x.id,x.id)));
 $('switch').value=c.id;
 for(const key of fields)$(key).value=c[key]??'';
 checks.forEach(el=>el.checked=c.available.includes(el.value));
 dirty=false;$('feedback').textContent='';tools();reports();view()
}
$('profile').oninput=()=>{dirty=true;$('feedback').textContent='Save changes to refresh matches.'};
$('profile').onsubmit=e=>{
 e.preventDefault();const c=current(),next={};
 for(const key of fields)next[key]=$(key).value===''?null:Number($(key).value);
 const changed=fields.some(key=>c[key]!==next[key]);
 if(changed&&c.entries.some(r=>!r.example)){
  if(!confirm('This profile has saved results. Create a new case for the changed profile and preserve the original?'))return;
  CaseLab.create();
 }
 Object.assign(current(),next,{available:checks.filter(e=>e.checked).map(e=>e.value)});
 save();render();$('feedback').textContent='Profile saved in this tab.';
};
$('newCase').onclick=()=>{if(dirty&&!confirm('Discard unsaved profile changes?'))return;CaseLab.create();location.hash='dashboard';render()};
$('switch').onchange=()=>{if(dirty&&!confirm('Discard unsaved profile changes?')){$('switch').value=current().id;return}db.selected=$('switch').value;save();render()};
$('delete').onclick=()=>{if(confirm('Delete '+current().id+' and all its saved results from this tab?')){CaseLab.remove();render()}};
$('search').oninput=tools;
for(const btn of $('filters').children)btn.onclick=()=>{filter=btn.textContent;tools()};
$('pdf').onclick=async()=>{
 if(dirty){$('pdfStatus').textContent='Save or discard profile edits before exporting.';return}
 const c=current(),id=c.id;
 $('pdf').disabled=true;
 try{
  const res=await fetch('/api/report.pdf',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...c,entries:[...c.entries].sort((a,b)=>Number(a.example)-Number(b.example))})});
  if(!res.ok)throw Error();
  const url=URL.createObjectURL(await res.blob()),a=document.createElement('a');
  a.href=url;a.download=id+'.pdf';a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
 }catch{$('pdfStatus').textContent='Report unavailable. Check the local server and selected results.'}
 finally{$('pdf').disabled=!current().entries.length}
};
document.addEventListener('click',e=>{if(dirty&&e.target.closest('a.tile')&&!confirm('Leave without saving profile changes?'))e.preventDefault()});
window.onhashchange=view;render();
