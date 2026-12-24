// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Novapen
// Exercise the actual controller with a small offline DOM/Colab substitute.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const translations=JSON.parse(fs.readFileSync(0,'utf8')||'{}');
const source = path.join(__dirname, '..', 'src', 'tagger');
const html = fs.readFileSync(path.join(source, 'ui.html'), 'utf8');
class Element {
  constructor(tagName='div') {
    Object.assign(this, {tagName, disabled:false, children:[], dataset:{}, attributes:{}, value:'', selectors:{},
      classList:{toggle(){}}, textContent:''});
  }
  append(child) {this.children.push(child);}
  replaceChildren() {this.children=[];this.textContent='';}
  setAttribute(key,value) {this.attributes[key]=value;}
  getAttribute(key) {return this.attributes[key];}
  querySelector(selector) {
    if(!this.selectors[selector]){
      const element=this.selectors[selector]=new Element();
      if(selector==='input[type=checkbox]')element.checked=/<input type="checkbox"[^>]* checked/.test(this.innerHTML||'');
    }
    return this.selectors[selector];
  }
  querySelectorAll() {return Object.values(this.selectors);}
  scrollIntoView() {}
}
const elements = {};
for(const match of html.matchAll(/<([a-z]+)\b[^>]*\bid="([^"]+)"/g)) elements[match[2]]=new Element(match[1]);
const item = {file:'sample.png',width:32,height:32,reviewed:true,tags:[
  {name:'signature',marker:'meta'}, {name:'soft shading',marker:'style'},
  {name:'white background',marker:'background'}, {name:'1girl',marker:'appearance'},
  {name:'SampleTrigger',marker:'trigger'}, {name:'shirt',marker:'outfit'},
  {name:'looking at viewer',marker:'pose'}, {name:'portrait',marker:'composition'}
]};
let reviewItems=[item];
let dirty=new Set(),history=[];
const scopes=['selected','page','all'].map(value=>Object.assign(new Element('input'),{value}));
let checkedScope='selected';
for(const input of scopes)Object.defineProperty(input,'checked',{
  get(){return checkedScope===input.value;},set(value){if(value)checkedScope=input.value;}
});
const scope={get value(){return checkedScope;},set value(value){checkedScope=value;}};
let failOpen=false;
const datasetPath='/content/drive/MyDrive/loras_storage/Training/sample/dataset';
const calls=[];
const statusReplies=[];
let startReply, pageReply;
const timers=new Map();
let timerId=0;
const statusReply=patch=>()=>({data:{'application/json':{
  ok:true,running:false,providers:[],phase:'',total:3,done:1,success:1,failed:[],...patch
}}});
async function advancePoll(){
  assert.equal(timers.size,1);
  const [id,callback]=timers.entries().next().value;
  timers.delete(id);
  await callback();
}
let storedDisplay={ui_language:'en',ui_theme:'dark'};
const google={colab:{kernel:{async invokeFunction(name,args){
  const method=name.split('.').pop();calls.push({method,args});
  if(method==='status'&&statusReplies.length)return statusReplies.shift()();
  if(method==='page'&&pageReply)return pageReply();
  if(method==='start_tagger'&&startReply)return startReply(args);
  let data={ok:true};
  if(method==='load_display_settings')data.values={...storedDisplay};
  if(method==='apply_display_settings'){storedDisplay={...args[0]};data.values={...storedDisplay};}
  if(method==='open_project'||method==='create_project')data=failOpen?{ok:false,error:'Folder not found.'}:{...data,
    dataset_dir:datasetPath,options:{trigger_word:'',threshold:.35},legacy_layout:false};
  if(method==='scan_images')data={...data,count:1,existing_txt:1,failed:[]};
  if(method==='load_existing_captions')data={...data,loaded:1,skipped:[],failed:[]};
  if(method==='status')data={...data,running:false,providers:['CUDAExecutionProvider'],phase:'終了 / Finished',
    total:1,done:1,success:1,failed:[],elapsed_seconds:2,model_seconds:1,inference_seconds:1};
  if(method==='unsaved_edits')data.pending=dirty.size>0;
  if(method==='clear_tags'){
    const names=args[1]==='all'?reviewItems.map(record=>record.file):args[0];
    const changed=reviewItems.filter(record=>names.includes(record.file)&&record.tags.length&&!record.error);
    if(changed.length){
      history.push({records:changed.map(record=>JSON.parse(JSON.stringify(record))),dirty:[...dirty]});
      for(const record of changed){record.tags=[];dirty.add(record.file);}
    }
    data={...data,changed:changed.length,targets:names.length};
  }
  if(method==='undo'){
    const previous=history.pop();
    if(previous){
      for(const record of previous.records)Object.assign(reviewItems.find(item=>item.file===record.file),record);
      dirty=new Set(previous.dirty);
    }
    data={...data,changed:previous?.records.length||0};
  }
  if(method==='batch_edit')data={...data,changed:0,targets:args[3]==='all'?reviewItems.length:args[0].length};
  if(method==='page'){
    const page=Math.min(args[0]||0,Math.floor((reviewItems.length-1)/5)),start=page*5;
    data={...data,page,total:reviewItems.length,start:start+1,end:Math.min(start+5,reviewItems.length),
      items:reviewItems.slice(start,start+5),selectable_files:reviewItems.filter(record=>!record.error).map(record=>record.file),dirty_count:dirty.size,can_undo:history.length>0};
  }
  return {data:{'application/json':data}};
}}}};
const documentElement={lang:'ja',dataset:{}};
const launch=(session=null)=>vm.runInNewContext(fs.readFileSync(path.join(source,'..','ui_i18n.js'),'utf8')+'\n'+fs.readFileSync(path.join(source,'app.js'),'utf8'), {
  document:{documentElement,getElementById:id=>elements[id],createElement:tag=>new Element(tag),
    querySelectorAll:selector=>selector==='input[name=scope]'?scopes:selector.startsWith('[data-i18n')?[]:
      selector==='button,input,textarea'?Object.values(elements).filter(el=>['button','input','textarea'].includes(el.tagName)):Object.values(elements),
    querySelector:selector=>selector==='input[name=scope]:checked'?scopes.find(input=>input.checked):
      scopes.find(input=>selector===`input[name=scope][value=${input.value}]`)},
  window:{google},CONFIG:{...translations,session,prefix:'offline',language:'en'},
  setTimeout:callback=>{timers.set(++timerId,callback);return timerId;},clearTimeout:id=>timers.delete(id)
});
launch();
(async()=>{
  assert.equal(elements.uiTheme.value,'light');assert.equal(documentElement.dataset.theme,'light');
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(elements.uiTheme.value,'dark');assert.equal(documentElement.dataset.theme,'dark');
  elements.projectName.value='sample';
  await elements.openProject.onclick();
  assert.equal(elements.projectResult.hidden,false);
  assert.equal(elements.projectSuccess.textContent,'Folder recognized.');
  assert.equal(elements.projectPaths.open,false);
  assert.equal(elements.projectDataset.textContent,datasetPath);
  assert.equal(elements.projectConsole.textContent,'');
  elements.projectPaths.open=true;
  await elements.createProject.onclick();
  assert.equal(elements.projectSuccess.textContent,'Folders are ready.');
  assert.equal(elements.projectPaths.open,false);
  failOpen=true;await elements.openProject.onclick();
  assert.equal(elements.projectResult.hidden,true);
  assert.equal(elements.projectConsole.textContent,'Folder not found.');
  failOpen=false;await elements.openProject.onclick();
  const beforeScan=calls.length;
  await elements.scanImages.onclick();
  assert.ok(!calls.slice(beforeScan).some(call=>call.method==='page'));
  assert.equal(elements.cards.children.length,0);
  assert.equal(elements.reviewControls.disabled,true);
  assert.equal(elements.loadCaptions.disabled,false);
  assert.match(elements.scanConsole.textContent,/Images: 1 \/ txt files: 1 \/ Failed: 0/);
  await elements.loadCaptions.onclick();
  assert.match(elements.tagConsole.textContent,/Loaded 1 existing txt files; tagging skipped/);
  const card=elements.cards.children[0];
  const groups=card.querySelector('.tags').children;
  assert.deepEqual(groups.map(group=>group.attributes['aria-label']),
    ['T','A','O','P','C','B','S','M'].map(code=>`${code} tags`));
  const originalCard=card,raw=card.querySelector('textarea'),add=card.querySelector('.addrow input');
  raw.value='unsaved caption, 日本語のタグ';add.value='unsubmitted tag';
  const callsBeforeTheme=calls.length;
  const checkbox=card.querySelector('input[type=checkbox]');checkbox.checked=true;checkbox.onchange({target:checkbox});
  elements.batchAdd.value='pending additions';elements.batchRemove.value='pending removals';
  for(const theme of ['light','dark','light']){
    elements.uiTheme.value=theme;elements.uiTheme.onchange();
    assert.equal(documentElement.dataset.theme,theme);
    assert.equal(elements.cards.children[0],originalCard);
    assert.equal(raw.value,'unsaved caption, 日本語のタグ');assert.equal(add.value,'unsubmitted tag');
    assert.equal(checkbox.checked,true);assert.equal(scope.value,'selected');assert.equal(elements.selCount.textContent,'1 selected');
    assert.equal(elements.batchAdd.value,'pending additions');assert.equal(elements.batchRemove.value,'pending removals');
    assert.equal(calls.length,callsBeforeTheme);
  }
  const callsBeforeSwitch=calls.length;
  elements.uiLanguage.value='ja';await elements.uiLanguage.onchange();
  assert.equal(elements.cards.children[0],originalCard);
  assert.equal(raw.value,'unsaved caption, 日本語のタグ');assert.equal(add.value,'unsubmitted tag');
  assert.deepEqual(calls.slice(callsBeforeSwitch).map(call=>call.method),['set_language']);
  assert.match(elements.tagConsole.textContent,/既存txt/);assert.doesNotMatch(elements.tagConsole.textContent,/Loaded/);
  elements.uiLanguage.value='en';await elements.uiLanguage.onchange();
  assert.match(elements.tagConsole.textContent,/Loaded/);assert.doesNotMatch(elements.tagConsole.textContent,/既存txt/);
  for(const language of Object.keys(translations.languages||{ja:'',en:''})){
    elements.uiLanguage.value=language;await elements.uiLanguage.onchange();
    assert.equal(elements.cards.children[0],originalCard);
    assert.equal(raw.value,'unsaved caption, 日本語のタグ');assert.equal(add.value,'unsubmitted tag');
    assert.equal(documentElement.dataset.theme,'light');assert.equal(elements.uiTheme.value,'light');
    if(language!=='ja'&&language!=='en')assert.equal(elements.tagConsole.textContent.split('\n')[0],translations.translations['Loaded {0} existing txt files; tagging skipped.'][language].replace('{0}','1'));
  }
  elements.uiLanguage.value='en';await elements.uiLanguage.onchange();
  raw.value=item.tags.map(tag=>tag.name).join(', ');
  const styleChip=groups[6].children[0];
  assert.equal(styleChip.className,'tag s');
  assert.equal(styleChip.dataset.marker,'style');
  assert.match(styleChip.innerHTML,/soft shading/);
  assert.match(html,/data-marker="style"[^\n]*画風/);
  assert.equal(card.querySelector('textarea').value, item.tags.map(tag=>tag.name).join(', '));
  styleChip.querySelector('button').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(Array.from(calls.find(call=>call.method==='remove_tags').args),
    ['sample.png','soft shading','exact']);
  elements.deleteMode.value='related';
  assert.equal(elements.relatedKeyword,undefined);
  styleChip.querySelector('button').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(Array.from(calls.filter(call=>call.method==='remove_tags').at(-1).args),
    ['sample.png','soft shading','related']);
  elements.deleteMode.value='exact';
  assert.match(elements.editStatus.textContent,/Edits applied/);
  await elements.runTagger.onclick();
  assert.match(elements.tagConsole.textContent,/Processed: 1 \/ 1/);
  assert.match(elements.tagConsole.textContent,/Device: GPU/);
  assert.match(elements.tagConsole.textContent,/Elapsed: 2s/);
  reviewItems=Array.from({length:7},(_,index)=>({...JSON.parse(JSON.stringify(item)),file:'review-'+index+'.png'}));
  await elements.loadCaptions.onclick();
  const selectScope=value=>{scope.value=value;scopes.find(input=>input.value===value).onchange();};
  const checked=()=>elements.cards.children.map(card=>card.querySelector('input[type=checkbox]').checked);
  const firstCard=elements.cards.children[0],pending=firstCard.querySelector('.addrow input');pending.value='pending card text';
  selectScope('page');
  assert.deepEqual(checked(),[true,true,true,true,true]);
  assert.equal(elements.selCount.textContent,'5 selected');
  assert.equal(elements.cards.children[0],firstCard);assert.equal(pending.value,'pending card text');
  await elements.nextPage.onclick();
  assert.deepEqual(checked(),[true,true]);assert.equal(elements.selCount.textContent,'2 selected');
  selectScope('all');
  assert.deepEqual(checked(),[true,true]);assert.equal(elements.selCount.textContent,'7 selected');
  await elements.prevPage.onclick();assert.deepEqual(checked(),[true,true,true,true,true]);
  elements.cards.children[0].querySelector('input[type=checkbox]').onchange({target:{checked:false}});
  assert.equal(scope.value,'selected');assert.equal(elements.selCount.textContent,'6 selected');
  await elements.applyBatch.onclick();
  const manual=calls.filter(call=>call.method==='batch_edit').at(-1);
  assert.equal(manual.args[3],'selected');assert.equal(manual.args[0].length,6);
  assert.ok(!manual.args[0].includes('review-0.png'));
  elements.clearSelection.onclick();assert.equal(elements.selCount.textContent,'0 selected');
  assert.deepEqual(checked(),[false,false,false,false,false]);
  selectScope('all');elements.clearSelection.onclick();
  assert.equal(scope.value,'selected');assert.deepEqual(checked(),[false,false,false,false,false]);
  elements.cards.children[0].querySelector('input[type=checkbox]').onchange({target:{checked:true}});
  await elements.nextPage.onclick();
  elements.cards.children[1].querySelector('input[type=checkbox]').onchange({target:{checked:true}});
  elements.batchAdd.value='pending extra tag';elements.batchRemove.value='watermark';
  await elements.clearTags.onclick();
  const selected=calls.filter(call=>call.method==='clear_tags').at(-1);
  assert.equal(selected.args[1],'selected');
  assert.deepEqual(Array.from(selected.args[0]),['review-0.png','review-6.png']);
  assert.equal(elements.cards.children[1].querySelector('.tags').children.length,0);
  assert.equal(elements.dirtyCount.textContent,'Unsaved: 2');
  const dialog=elements.discardDialog;
  let answer='cancel';
  dialog.showModal=()=>{};
  dialog.addEventListener=(event,resolve)=>{assert.equal(event,'close');dialog.returnValue=answer;resolve();};
  for(const button of ['openProject','createProject','scanImages','loadCaptions','runTagger']){
    const start=calls.length;
    await elements[button].onclick();
    assert.deepEqual(calls.slice(start).map(call=>call.method),['unsaved_edits']);
    assert.equal(elements.dirtyCount.textContent,'Unsaved: 2');
  }
  answer='discard';failOpen=true;
  await elements.openProject.onclick();
  assert.equal(calls.at(-1).method,'open_project');
  assert.equal(elements.dirtyCount.textContent,'Unsaved: 2');
  failOpen=false;
  assert.equal(elements.batchAdd.value,'pending extra tag');assert.equal(elements.batchRemove.value,'watermark');
  await elements.undo.onclick();
  assert.equal(elements.dirtyCount.textContent,'Unsaved: 0');
  assert.equal(elements.cards.children[1].querySelector('.tags').children.length,8);
  selectScope('page');await elements.clearTags.onclick();
  assert.deepEqual(Array.from(calls.filter(call=>call.method==='clear_tags').at(-1).args[0]),
    ['review-5.png','review-6.png']);
  assert.equal(reviewItems[0].tags.length,8);
  await elements.undo.onclick();await elements.prevPage.onclick();
  await elements.applyBatch.onclick();
  const edited=calls.filter(call=>call.method==='batch_edit').at(-1);
  assert.equal(edited.args[3],'page');assert.equal(edited.args[0].length,5);
  assert.equal(edited.args[1],'pending extra tag');assert.equal(edited.args[2],'watermark');
  await elements.clearTags.onclick();
  assert.equal(calls.filter(call=>call.method==='clear_tags').at(-1).args[0].length,5);
  assert.equal(reviewItems[5].tags.length,8);
  await elements.undo.onclick();
  selectScope('all');await elements.clearTags.onclick();
  const all=calls.filter(call=>call.method==='clear_tags').at(-1);
  assert.equal(all.args[1],'all');assert.deepEqual(Array.from(all.args[0]),[]);
  assert.equal(elements.dirtyCount.textContent,'Unsaved: 7');
  assert.ok(reviewItems.every(record=>record.tags.length===0));
  assert.match(elements.batchStatus.textContent,/Cleared tags from 7 \/ 7 images/);
  await elements.clearTags.onclick();assert.equal(history.length,1);
  await elements.undo.onclick();
  assert.ok(reviewItems.every(record=>record.tags.length===8));
  assert.equal(elements.dirtyCount.textContent,'Unsaved: 0');
  reviewItems[4].reviewed=false;
  await elements.loadCaptions.onclick();
  selectScope('page');
  assert.equal(elements.selCount.textContent,'5 selected');
  assert.equal(elements.cards.children[4].querySelector('input[type=checkbox]').disabled,false);
  await elements.applyBatch.onclick();
  assert.deepEqual(Array.from(calls.filter(call=>call.method==='batch_edit').at(-1).args[0]),
    reviewItems.slice(0,5).map(record=>record.file));
  reviewItems[4].reviewed=true;
  await elements.openProject.onclick();
  assert.equal(scope.value,'selected');assert.equal(elements.selCount.textContent,'0 selected');
  elements.deleteMode.value='related';
  elements.batchRemove.value='long hair';await elements.applyBatch.onclick();
  assert.equal(calls.filter(call=>call.method==='batch_edit').at(-1).args[4],'related');
  assert.equal(calls.filter(call=>call.method==='batch_edit').at(-1).args.length,5);
  elements.deleteMode.value='exact';
  elements.threshold.value='.35';elements.character_threshold.value='.91';await elements.runTagger.onclick();
  assert.ok(elements.cards.children.length>0);
  assert.equal(elements.reviewControls.disabled,false);
  assert.equal(calls.filter(call=>call.method==='start_tagger').at(-1).args[2],.35);
  assert.equal(calls.filter(call=>call.method==='start_tagger').at(-1).args[4],.91);
  const starts=()=>calls.filter(call=>call.method==='start_tagger').length;
  const beforeInterruption=starts();
  const rawError="Cannot read properties of undefined (reading 'data')";
  const beforeItems=reviewItems;
  reviewItems=Array.from({length:30},(_,i)=>({...item,file:'image'+i+'.png'}));
  const finished=statusReply({total:30,done:30,success:30});
  statusReplies.push(statusReply({running:true,total:30,done:23,success:23}),()=>undefined,()=>undefined,
    ()=>{throw Error(rawError);},finished,finished);
  await elements.runTagger.onclick();
  const lastProgress=elements.tagConsole.textContent;
  await advancePoll();await advancePoll();
  assert.equal(elements.tagNotice.textContent,'');
  await advancePoll();
  assert.equal(elements.progress.value,23);
  assert.equal(elements.tagConsole.textContent,lastProgress);
  assert.equal(elements.tagNotice.textContent,'Waiting for Colab. Updates will resume automatically.');
  assert.equal(elements.tagDetails.hidden,false);assert.equal(elements.tagDetails.open,false);
  assert.ok(elements.tagLog.textContent.includes(rawError));
  assert.equal(elements.runTagger.disabled,true);
  pageReply=()=>undefined;
  await advancePoll();
  assert.equal(elements.progress.value,30);assert.equal(elements.runTagger.disabled,true);
  pageReply=undefined;
  await advancePoll();
  assert.match(elements.tagConsole.textContent,/Processed: 30 \/ 30/);
  assert.equal(elements.pageCounter.textContent,'1–5 / 30 images');
  assert.equal(elements.cards.children.length,5);assert.equal(elements.reviewControls.disabled,false);
  assert.equal(elements.tagNotice.textContent,'');assert.equal(timers.size,0);
  assert.equal(elements.tagDetails.hidden,true);assert.equal(starts(),beforeInterruption+1);
  reviewItems=beforeItems;
  statusReplies.push(()=>new Promise(()=>{}),statusReply({cancelled:true}));
  const waiting=elements.runTagger.onclick();
  await new Promise(resolve=>setImmediate(resolve));
  await advancePoll();await waiting;await advancePoll();
  assert.match(elements.tagConsole.textContent,/Tagging was interrupted/);
  statusReplies.push(()=>undefined,statusReply({done:3,success:3}));
  await elements.runTagger.onclick();await advancePoll();
  assert.equal(elements.progress.value,3);assert.equal(elements.tagNotice.textContent,'');
  statusReplies.push(statusReply({error:'model error',done:0,success:0}));
  await elements.runTagger.onclick();
  assert.match(elements.tagConsole.textContent,/Tagging failed/);
  assert.doesNotMatch(elements.tagConsole.textContent,/model error/);
  assert.equal(elements.tagLog.textContent,'model error');assert.equal(elements.tagDetails.open,false);
  const beforeLostReply=starts();
  startReply=args=>{statusReplies.push(statusReply({request_id:args[5],done:3,success:3}));};
  await elements.runTagger.onclick();
  assert.equal(elements.progress.value,3);assert.equal(elements.tagNotice.textContent,'');
  assert.equal(starts(),beforeLostReply+1);
  startReply=()=>{statusReplies.push(statusReply({request_id:'previous'}));};
  await elements.runTagger.onclick();
  assert.equal(elements.tagNotice.textContent,'Could not confirm that tagging started.');
  assert.equal(elements.runTagger.disabled,false);
  startReply=undefined;
  elements.uiLanguage.value='fr';await elements.uiLanguage.onchange();
  elements.uiTheme.value='dark';elements.uiTheme.onchange();
  await elements.applyDisplay.onclick();
  assert.equal(storedDisplay.ui_language,'fr');assert.equal(storedDisplay.ui_theme,'dark');
  assert.deepEqual(Object.keys(storedDisplay).sort(),['ui_language','ui_theme']);
  elements.uiLanguage.value='ko';await elements.uiLanguage.onchange();
  elements.uiTheme.value='light';elements.uiTheme.onchange();
  assert.equal(storedDisplay.ui_language,'fr');assert.equal(storedDisplay.ui_theme,'dark');
  launch();await new Promise(resolve=>setImmediate(resolve));
  assert.equal(documentElement.lang,'fr');assert.equal(elements.uiLanguage.value,'fr');
  assert.equal(documentElement.dataset.theme,'dark');assert.equal(elements.uiTheme.value,'dark');
  launch({project:'active',dataset:'/sample/dataset',options:{trigger_word:'nova',threshold:.4,character_threshold:.9},
    page:1,existing_txt:1,review:true,legacy_layout:false});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(elements.projectName.value,'active');
  assert.equal(elements.trigger.value,'nova');
  assert.equal(elements.reviewControls.disabled,false);
  assert.equal(calls.filter(call=>call.method==='page').at(-1).args[0],1);
  console.log('PASS: applied display choices restore after relaunch; preview changes do not save; existing editing workflow preserved.');
})().catch(error=>{console.error(error);process.exitCode=1;});
