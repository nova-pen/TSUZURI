// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Novapen
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const translations=JSON.parse(fs.readFileSync(0,'utf8')||'{}');
const root=path.join(__dirname,'..','src','trainer');
const html=fs.readFileSync(path.join(root,'dark_ui.html'),'utf8');
class Element {
  constructor(id,type,value='') {Object.assign(this,{id,type,value,checked:false,children:[],textContent:'',events:{},attributes:{}});}
  setAttribute(key,value){this.attributes[key]=value;}
  getAttribute(key){return this.attributes[key];}
  addEventListener(event,fn){this.events[event]=fn;}
  replaceChildren(){this.children=[];}
  append(child){this.children.push(child);}
}
const elements={};
for(const match of html.matchAll(/<([a-z]+)\b[^>]*\bid="([^"]+)"[^>]*>/g)){
  const [tag,name,id]=match;
  elements[id]=new Element(id,/type="([^"]+)"/.exec(tag)?.[1]||name,/value="([^"]*)"/.exec(tag)?.[1]||'');
  elements[id].checked=/\bchecked\b/.test(tag);
}
const labels=[];
for(const match of html.matchAll(/<[a-z]+\b[^>]*data-i18n-ja="[^"]*"[^>]*>/g)){
  const label=new Element('','span');
  for(const attr of match[0].matchAll(/([\w-]+)="([^"]*)"/g))
    label.setAttribute(attr[1],attr[2].replace(/&amp;/g,'&').replace(/&lt;/g,'<').replace(/&gt;/g,'>'));
  labels.push(label);
}
assert.equal(elements.gradient_checkpointing.checked,true);
const fields=Object.values(elements).filter(el=>['select','number','checkbox','input'].includes(el.type));
const stored={project_name:'sample',Checkpoint:'/content/models/custom.safetensors',qwen3_path:'',vae_path:'',
  loras_storage_path:'/content/drive/MyDrive/loras_storage',trigger_word:'SampleTrigger',
  lr_scheduler:'cosine_with_restarts',lr_warmup_percent:7.5,lr_scheduler_num_cycles:4,lr_scheduler_power:2.5,
  precision:'fp16',optimizer:'AdamW',ui_language:'en',ui_theme:'dark',
  repeats:3,epochs:10,batch_size:1,image_count:34,resolution:1024,shuffle_tags:false,gradient_checkpointing:false};
const calls=[];
const modelFields={dit:'Checkpoint',qwen3:'qwen3_path',vae:'vae_path'};
const singleMatches={dit:['/content/models/other.safetensors'],qwen3:['/content/models/qwen.safetensors'],vae:['/content/models/vae.safetensors']};
let searchResult={complete:true,warnings:[],candidates:singleMatches};
const officialPaths={dit:'/content/storage/Checkpoint/official.safetensors',qwen3:'/content/storage/CLIP/official.safetensors',vae:'/content/storage/VAE/official.safetensors'};
const temporaryPaths=Object.fromEntries(Object.entries(officialPaths).map(([kind,path])=>[kind,path.replace('/content/storage','/content/anima_temporary_models')]));
let failedDownload='';
const google={colab:{kernel:{async invokeFunction(name,args){
  const method=name.split('.').pop();calls.push({method,args});let data={ok:true};
  if(method==='download_model'||method==='download_temporary_model'){
    if(args[0]===failedDownload)throw new Error('Download failed');
    data.path=(method==='download_temporary_model'?temporaryPaths:officialPaths)[args[0]];
  }
  if(method==='load_settings')data.values=stored;
  if(method==='search_models')data={...data,...searchResult};
  if(method==='apply'){data.message='Applied';data._ui_text={message:{ja:'反映済み',en:'Applied'}};}
  if(method==='check_paths')data={ok:false,error:'Not a folder',_ui_text:{error:{ja:'フォルダーではありません',en:'Not a folder'}}};
  return {data:{'application/json':data}};
}}}};
const documentElement={lang:'ja',dataset:{}};
const i18n=vm.runInNewContext(fs.readFileSync(path.join(root,'..','ui_i18n.js'),'utf8')+'\n'+fs.readFileSync(path.join(root,'dark_ui.js'),'utf8')+'\nI18N;',{
  document:{documentElement,getElementById:id=>elements[id],querySelectorAll:selector=>selector==='[data-i18n-ja]'?labels:selector.startsWith('[data-i18n')?[]:fields,createElement:tag=>new Element('',tag)},
  window:{google},google,CONFIG:{...translations,prefix:'offline',language:'en'},setTimeout,clearTimeout
});
const flush=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  assert.equal(elements.uiTheme.value,'light');assert.equal(documentElement.dataset.theme,'light');
  await flush();
  assert.equal(elements.uiTheme.value,'dark');assert.equal(documentElement.dataset.theme,'dark');
  assert.match(elements.saved.textContent,/Previous settings restored/);
  assert.match(elements.status.textContent,/Apply settings/);
  assert.match(elements.estimate.textContent,/1,020 steps/);
  assert.equal(elements.gradient_checkpointing.checked,false);
  assert.equal(elements.lr_warmup_percent_field.hidden,false);
  assert.equal(elements.lr_scheduler_num_cycles_field.hidden,false);
  assert.equal(elements.lr_scheduler_power_field.hidden,true);
  assert.equal(elements.precision.value,'fp16');assert.equal(elements.optimizer.value,'AdamW');
  assert.equal(elements.optimizer_momentum_field.hidden,true);
  await elements.autoModels.onclick();
  assert.equal(elements.Checkpoint.value,stored.Checkpoint);
  assert.equal(elements.qwen3_path.value,'/content/models/qwen.safetensors');
  assert.equal(elements.vae_path.value,'/content/models/vae.safetensors');
  assert.match(elements.modelSearchStatus.textContent,/Model paths filled/);
  for(const id of Object.values(modelFields))assert.equal(elements[id+'_choice'].hidden,true);
  const saved=calls.filter(call=>call.method==='save_settings').at(-1).args[0];
  assert.ok(!('uiTheme' in saved));
  assert.ok(!('ui_theme' in saved));assert.ok(!('ui_language' in saved));
  assert.equal(saved.trigger_word,'SampleTrigger');
  assert.equal(saved.repeats,3);assert.equal(saved.epochs,10);
  assert.equal(saved.Checkpoint,stored.Checkpoint);
  assert.equal(saved.gradient_checkpointing,false);
  assert.equal(saved.lr_warmup_percent,7.5);assert.equal(saved.lr_scheduler_num_cycles,4);
  assert.equal(saved.lr_scheduler_power,2.5);assert.equal(saved.precision,'fp16');assert.equal(saved.optimizer,'AdamW');
  await elements.apply.onclick();assert.match(elements.status.textContent,/Applied/);
  assert.equal(calls.filter(call=>call.method==='apply').at(-1).args[0].ui_language,'en');
  assert.equal(calls.filter(call=>call.method==='apply').at(-1).args[0].ui_theme,'dark');
  const beforeTheme={calls:calls.length,status:elements.status.textContent,saved:elements.saved.textContent,estimate:elements.estimate.textContent};
  const draft=elements.project_name.value;elements.project_name.value='unfinished draft';
  assert.equal(elements.uiTheme.events.input,undefined);
  for(const theme of ['light','dark','light']){
    elements.uiTheme.value=theme;elements.uiTheme.onchange();
    assert.equal(documentElement.dataset.theme,theme);assert.equal(elements.project_name.value,'unfinished draft');
    assert.equal(elements.Checkpoint.value,stored.Checkpoint);assert.equal(elements.optimizer.value,'AdamW');
    assert.equal(elements.gradient_checkpointing.checked,false);assert.equal(elements.lr_scheduler_num_cycles.value,4);
    assert.equal(elements.status.textContent,beforeTheme.status);assert.equal(elements.saved.textContent,beforeTheme.saved);
    assert.equal(elements.estimate.textContent,beforeTheme.estimate);assert.equal(calls.length,beforeTheme.calls);
  }
  elements.project_name.value=draft;
  assert.ok(!('uiTheme' in calls.filter(call=>call.method==='apply').at(-1).args[0]));
  assert.equal(calls.filter(call=>call.method==='apply').at(-1).args[0].gradient_checkpointing,false);
  elements.gradient_checkpointing.checked=true;elements.gradient_checkpointing.events.input();
  await elements.apply.onclick();
  assert.equal(calls.filter(call=>call.method==='apply').at(-1).args[0].gradient_checkpointing,true);
  assert.equal(calls.filter(call=>call.method==='save_settings').at(-1).args[0].gradient_checkpointing,true);
  await elements.checkPaths.onclick();assert.match(elements.paths.textContent,/Not a folder/);
  const beforeSearch=calls.length;
  searchResult.candidates=Object.fromEntries(Object.entries(modelFields).map(([kind,id])=>
    [kind,[elements[id].value,'/content/models/alternate-'+kind+'.safetensors']]));
  await elements.autoModels.onclick();
  assert.deepEqual(calls.slice(beforeSearch).map(call=>call.method),['search_models']);
  assert.equal(calls.at(-1).args[0],stored.loras_storage_path);
  assert.equal(elements.status.textContent,'Applied');
  assert.match(elements.modelSearchStatus.textContent,/▼/);
  for(const [kind,id] of Object.entries(modelFields)){
    const select=elements[id+'_choice'];
    assert.equal(select.hidden,false);
    assert.equal(select.disabled,false);
    assert.deepEqual(select.children.slice(1).map(option=>option.value),searchResult.candidates[kind]);
    assert.equal(elements[id].value,saved[id]);
  }
  const countBeforeSwitch=calls.length;
  elements.uiLanguage.value='ja';await elements.uiLanguage.onchange();
  assert.match(elements.paths.textContent,/フォルダーではありません/);
  assert.doesNotMatch(elements.paths.textContent,/Not a folder/);
  assert.equal(elements.Checkpoint.value,stored.Checkpoint);assert.equal(elements.trigger_word.value,'SampleTrigger');
  assert.equal(elements.gradient_checkpointing.checked,true);
  assert.deepEqual(calls.slice(countBeforeSwitch).map(call=>call.method),['set_language']);
  assert.ok(!('uiLanguage' in saved));
  elements.uiLanguage.value='en';await elements.uiLanguage.onchange();
  assert.match(elements.paths.textContent,/Not a folder/);
  for(const [kind,id] of Object.entries(modelFields)){
    const select=elements[id+'_choice'],alternate=searchResult.candidates[kind][1];
    select.value=alternate;await select.onchange();
    assert.equal(elements[id].value,alternate);
    assert.equal(calls.at(-1).method,'save_settings');
    assert.equal(calls.at(-1).args[0][id],alternate);
    assert.ok(!Object.hasOwn(calls.at(-1).args[0],id+'_choice'));
  }
  const chosen=calls.at(-1).args[0];
  searchResult.candidates={dit:[],qwen3:[...singleMatches.qwen3,officialPaths.qwen3],vae:singleMatches.vae};
  await elements.autoModels.onclick();
  assert.equal(elements.Checkpoint_choice.hidden,true);
  assert.equal(elements.vae_path_choice.hidden,true);
  assert.equal(elements.qwen3_path_choice.hidden,false);
  assert.deepEqual(elements.qwen3_path_choice.children.slice(1).map(option=>option.value),searchResult.candidates.qwen3);
  searchResult.candidates=singleMatches;
  await elements.autoModels.onclick();
  assert.match(elements.modelSearchStatus.textContent,/No paths changed/);
  for(const id of Object.values(modelFields)){
    assert.equal(elements[id+'_choice'].hidden,true);
    assert.equal(elements[id].value,chosen[id]);
  }
  for(const scheduler of ['constant','constant_with_warmup','cosine','linear','cosine_with_restarts','polynomial']){
    elements.lr_scheduler.value=scheduler;elements.lr_scheduler.events.input();
    const active={lr_warmup_percent:scheduler!=='constant',lr_scheduler_num_cycles:scheduler==='cosine_with_restarts',lr_scheduler_power:scheduler==='polynomial'};
    for(const [id,visible] of Object.entries(active)){
      assert.equal(elements[id+'_field'].hidden,!visible,`${scheduler}: ${id} visibility`);
      assert.equal(elements[id].disabled,!visible,`${scheduler}: ${id} disabled`);
    }
    await elements.apply.onclick();
    const applied=calls.filter(call=>call.method==='apply').at(-1).args[0];
    const draft=calls.filter(call=>call.method==='save_settings').at(-1).args[0];
    for(const [id,visible] of Object.entries(active)){
      assert.equal(Object.hasOwn(applied,id),visible,`${scheduler}: only relevant options applied`);
      assert.equal(Object.hasOwn(draft,id),true,'inactive draft preserved');
    }
    assert.equal(draft.lr_scheduler_num_cycles,4);assert.equal(draft.lr_scheduler_power,2.5);
    assert.equal(elements.optimizer.value,'AdamW');assert.equal(elements.precision.value,'fp16');
  }
  elements.optimizer_momentum.value='0.85';
  for(const optimizer of ['AdamW8bit','AdamW','PagedAdamW8bit','PagedAdamW32bit','Lion','Lion8bit','SGDNesterov','SGDNesterov8bit','Adafactor']){
    elements.optimizer.value=optimizer;elements.optimizer.events.input();
    const sgd=optimizer.startsWith('SGD');
    assert.equal(elements.optimizer_momentum_field.hidden,!sgd);
    assert.equal(elements.optimizer_momentum.disabled,!sgd);
    await elements.apply.onclick();
    const applied=calls.filter(call=>call.method==='apply').at(-1).args[0];
    const saved=calls.filter(call=>call.method==='save_settings').at(-1).args[0];
    assert.equal(applied.optimizer,optimizer);
    assert.equal(Object.hasOwn(applied,'optimizer_momentum'),sgd);
    assert.equal(saved.optimizer_momentum,.85);
  }
  for(const precision of ['fp16','bf16','fp32','full_fp16','full_bf16']){
    elements.precision.value=precision;elements.precision.events.input();
    if(precision.startsWith('full_'))assert.match(elements.precisionHint.textContent,/Experimental/);
    if(precision==='fp32')assert.match(elements.precisionHint.textContent,/32-bit/);
    await elements.apply.onclick();
    assert.equal(calls.filter(call=>call.method==='apply').at(-1).args[0].precision,precision);
  }
  elements.uiLanguage.value='ja';await elements.uiLanguage.onchange();
  assert.match(elements.precisionHint.textContent,/実験的/);
  assert.match(elements.optimizerHint.textContent,/学習率/);
  const projectLabel=labels.find(node=>node.getAttribute('data-i18n-en')==='project_name');
  const originalValues={name:elements.project_name.value,trigger:elements.trigger_word.value,path:elements.Checkpoint.value};
  for(const language of Object.keys(translations.languages||{ja:'',en:''})){
    elements.uiLanguage.value=language;await elements.uiLanguage.onchange();
    assert.equal(projectLabel.textContent,language==='ja'?'LoRA名（project_name）':language==='en'?'project_name':translations.translations.project_name[language]);
    assert.equal(documentElement.dataset.theme,'light');assert.equal(elements.uiTheme.value,'light');
    assert.equal(elements.project_name.value,originalValues.name);
    assert.equal(elements.trigger_word.value,originalValues.trigger);
    assert.equal(elements.Checkpoint.value,originalValues.path);
    assert.equal(elements.optimizer_momentum_field.hidden,true);
    assert.equal(elements.lr_scheduler_power_field.hidden,false);
    assert.ok(i18n.tr('データセット：{0}','Dataset: {0}','Style, Other, {0}').endsWith('Style, Other, {0}'));
    const pair=i18n.pair('削除：{0}','Remove {0}','日本語 <img>');
    assert.ok(pair[language].includes('日本語 <img>'));
  }
  assert.equal(elements.uiLanguage.children.length,Object.keys(translations.languages||{ja:'',en:''}).length);
  elements.uiLanguage.value='en';await elements.uiLanguage.onchange();
  const searches=calls.filter(call=>call.method==='search_models').length;
  await elements.downloadModels.onclick();
  for(const [kind,id] of Object.entries(modelFields)){
    assert.equal(elements[id].value,officialPaths[kind]);
    assert.equal(calls.filter(call=>call.method==='save_settings').at(-1).args[0][id],officialPaths[kind]);
  }
  assert.equal(calls.filter(call=>call.method==='download_model').length,3);
  assert.ok(calls.filter(call=>call.method==='download_model').every(call=>call.args.length===2));
  assert.equal(calls.filter(call=>call.method==='search_models').length,searches);
  assert.match(elements.downloadStatus.textContent,/paths filled/);
  assert.match(elements.status.textContent,/not been applied/);
  elements.Checkpoint.value='/content/user/checkpoint.safetensors';
  elements.qwen3_path.value='/content/user/clip.safetensors';
  elements.vae_path.value='/content/user/vae.safetensors';
  failedDownload='qwen3';
  await elements.downloadModels.onclick();
  assert.equal(elements.Checkpoint.value,officialPaths.dit);
  assert.equal(elements.qwen3_path.value,'/content/user/clip.safetensors');
  assert.equal(elements.vae_path.value,'/content/user/vae.safetensors');
  assert.match(elements.downloadStatus.textContent,/Download incomplete/);
  assert.equal(elements.downloadProgress.hidden,true);
  assert.equal(elements.downloadModels.disabled,false);
  failedDownload='';
  const driveDownloads=calls.filter(call=>call.method==='download_model').length;
  const temporaryDownload=elements.downloadTemporaryModels.onclick();
  assert.equal(elements.downloadTemporaryModels.disabled,true);
  assert.equal(elements.downloadModels.disabled,true);
  await temporaryDownload;
  for(const [kind,id] of Object.entries(modelFields)){
    assert.equal(elements[id].value,temporaryPaths[kind]);
    assert.equal(calls.filter(call=>call.method==='save_settings').at(-1).args[0][id],temporaryPaths[kind]);
  }
  const temporaryCalls=calls.filter(call=>call.method==='download_temporary_model');
  assert.equal(temporaryCalls.length,3);
  assert.ok(temporaryCalls.every(call=>call.args.length===1));
  assert.equal(calls.filter(call=>call.method==='download_model').length,driveDownloads);
  assert.match(elements.status.textContent,/not been applied/);
  assert.equal(elements.downloadTemporaryModels.disabled,false);
  await elements.downloadTemporaryModels.onclick();
  assert.equal(calls.filter(call=>call.method==='download_temporary_model').length,6);
  elements.Checkpoint.value='/content/user/checkpoint.safetensors';
  elements.qwen3_path.value='/content/user/clip.safetensors';
  elements.vae_path.value='/content/user/vae.safetensors';
  failedDownload='qwen3';
  await elements.downloadTemporaryModels.onclick();
  assert.equal(elements.Checkpoint.value,temporaryPaths.dit);
  assert.equal(elements.qwen3_path.value,'/content/user/clip.safetensors');
  assert.equal(elements.vae_path.value,'/content/user/vae.safetensors');
  assert.match(elements.downloadStatus.textContent,/Download incomplete/);
  assert.equal(elements.downloadTemporaryModels.disabled,false);
  console.log('PASS: theme/language, settings, Drive/temporary downloads and partial failure.');
})().catch(error=>{console.error(error);process.exitCode=1;});
