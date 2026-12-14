window.CaseLab=(()=>{
 const key='medpredict.workspace.v1';
 const get=id=>document.getElementById(id);
 const fresh=()=>({id:'MP-'+crypto.randomUUID().slice(0,8).toUpperCase(),age:null,sex:null,pregnant:null,diagnosed:null,available:[],entries:[]});
 let db=JSON.parse(sessionStorage.getItem(key)||'null');
 if(!db){const c=fresh();db={selected:c.id,cases:[c]}}
 const current=()=>db.cases.find(c=>c.id===db.selected);
 function save(){
  sessionStorage.setItem(key,JSON.stringify(db));
  if(get('casebar')){
   get('caseId').textContent=current().id;
   get('caseReport').textContent='Report ('+current().entries.length+')';
  }
 }
 save();
 window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
 function clear(){
  get('addCase').hidden=true;get('addCase').onclick=null;
  get('caseNote').textContent='';
 }
 const keys=['age','sex','pregnant','diagnosed'];
 function fill(form){
  for(const k of keys)if(form.elements[k]&&current()[k]!==null)form.elements[k].value=current()[k];
  if(form.elements.diabetes&&current().diagnosed!==null)form.elements.diabetes.value=current().diagnosed;
 }
 function offer(r,example){
  clear();if(!r)return;
  const btn=get('addCase'),note=get('caseNote'),c=current();
  if(!example&&r.key==='xray'&&c.age>=18){note.textContent='Pediatric images only. Check the case age.';return}
  if(!example&&keys.some(k=>r.profile[k]!=null&&c[k]!=null&&c[k]!==r.profile[k])){
   note.textContent='Profile mismatch. Check the case before saving.';return;
  }
  const index=c.entries.findIndex(x=>x.key===r.key&&x.example===example);
  btn.hidden=false;btn.disabled=false;
  btn.textContent=(index>=0?'Replace ':'Add ')+(example?'example':'case result')+(index>=0?'':' in report');
  note.textContent=example?'Example only':'';
  btn.onclick=()=>{
   if(index>=0&&!confirm('Replace the previous result for this tool?'))return;
   const item={...r,example};
   if(index>=0)c.entries[index]=item;else c.entries.push(item);
   if(!example)for(const k of keys)if(c[k]==null&&r.profile[k]!=null)c[k]=r.profile[k];
   save();btn.hidden=true;note.textContent='Saved to '+c.id;
  }
 }
 function create(){
  const c=fresh();db.cases.push(c);db.selected=c.id;save();return c;
 }
 function remove(){
  db.cases=db.cases.filter(c=>c.id!==db.selected);
  if(!db.cases.length)create();else db.selected=db.cases[0].id;
  save();
 }
 return {db,current,save,create,remove,offer,clear,fill};
})();
