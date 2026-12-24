/* SPDX-License-Identifier: GPL-3.0-only; Copyright (C) 2026 Novapen. See LICENSE. */
(()=>{
const $=id=>document.getElementById(id),tr=I18N.tr,remote=I18N.remote;
const say=(id,render)=>I18N.text($(id),render);
const themeSelect=$('uiTheme');
themeSelect.value=document.documentElement.dataset.theme==='dark'?'dark':'light';
themeSelect.onchange=()=>{document.documentElement.dataset.theme=themeSelect.value==='light'?'light':'dark';};
themeSelect.onchange();
const fields=[...document.querySelectorAll('input,select')].filter(el=>!el.id.endsWith('_choice')&&!['uiLanguage','uiTheme'].includes(el.id));
let busy=false, applied=false, loaded=false, queue=Promise.resolve(), saveTimer, revision=0;
function call(method,values=[]){const task=queue.then(async()=>{if(!window.google?.colab?.kernel)throw Error(tr("①のセルを実行してください。","Run cell ①."));const r=await google.colab.kernel.invokeFunction(CONFIG.prefix+'.'+method,values,{});let data=r.data?.['application/json'];if(typeof data==='string')data=JSON.parse(data);I18N.accept(data);if(!data?.ok)throw Error(remote(data?.error||tr("結果を取得できませんでした。","No result received.")));return data;});queue=task.catch(()=>{});return task;}
function conditionalFields(){const scheduler=$('lr_scheduler').value;return {lr_warmup_percent:scheduler!=='constant',lr_scheduler_num_cycles:scheduler==='cosine_with_restarts',lr_scheduler_power:scheduler==='polynomial',optimizer_momentum:['SGDNesterov','SGDNesterov8bit'].includes($('optimizer').value)};}
function showConditionalFields(){
  for(const [id,active] of Object.entries(conditionalFields())){$(id+'_field').hidden=!active;$(id).disabled=busy||!active;}
  say('precisionHint',()=>{
    const precision=$('precision').value;
    if(precision.startsWith('full_'))return tr('LoRAの重み・勾配も低精度で扱う実験的設定です。数値が不安定になる場合があります。bf16系は対応GPUが必要です。','Experimental: LoRA weights and gradients also use low precision. Numerical instability is possible. bf16 variants require a compatible GPU.');
    if(precision==='fp32')return tr('32bitで学習します。VRAM使用量が増えます。LoRAはfp16で保存します。','Trains in 32-bit precision. Uses more VRAM. LoRA files are saved in fp16.');
    return tr('bf16には対応GPUが必要です。','bf16 requires a compatible GPU.');
  });
  say('optimizerHint',()=>{
    const optimizer=$('optimizer').value;
    if(optimizer==='Adafactor')return tr('学習率はDiT学習率（unet_lr）の欄で指定します。適切な値はモデルやデータセットによって異なります。','Set the learning rate in the DiT learning rate (unet_lr) field. Suitable values depend on the model and dataset.');
    if(optimizer.startsWith('SGD'))return tr('momentumを指定できます。AdamWとは適切な学習率が異なります。','Momentum is configurable. Suitable learning rates differ from AdamW.');
    if(optimizer.startsWith('Lion'))return tr('AdamWより小さい学習率が適する場合があります。8bit版はbitsandbytesを使います。','A lower learning rate than AdamW may be appropriate. The 8-bit variant uses bitsandbytes.');
    if(optimizer.startsWith('Paged'))return tr('bitsandbytesのページングでメモリのピークを抑えます。速度は環境に依存します。','Uses bitsandbytes paging to reduce memory spikes. Speed depends on the environment.');
    return tr('AdamW8bitは省メモリ。AdamWはVRAM使用量が増えます。','AdamW8bit saves memory. AdamW uses more VRAM.');
  });
}
function values(draft=false){const active=conditionalFields();const result=Object.fromEntries(fields.filter(el=>draft||(el.id!=='image_count'&&active[el.id]!==false)).map(el=>[el.id,el.type==='checkbox'?el.checked:el.type==='number'||el.id==='resolution'?(draft&&el.value===''?'':Number(el.value)):draft?el.value:el.value.trim()]));if(!draft)Object.assign(result,{ui_language:$('uiLanguage').value,ui_theme:themeSelect.value});return result;}
function estimate(){const n=Number($('image_count').value),r=Number($('repeats').value),e=Number($('epochs').value),b=Number($('batch_size').value);say('estimate',()=> [n,r,e,b].every(x=>Number.isSafeInteger(x)&&x>0)?tr("総stepsの試算：約 {0} steps（実際は画像の縦横比によるグループ分けで変わります）","Estimated total: {0} steps (actual steps depend on aspect-ratio buckets)",(Math.ceil(n*r/b)*e).toLocaleString()):tr("画像枚数と学習回数を正の整数で入力してください。","Enter positive integers for image count and training length."));}
function disable(value){fields.forEach(el=>el.disabled=value);showConditionalFields();for(const id of ['apply','checkPaths','createProject','scanImages','autoModels','downloadModels','downloadTemporaryModels'])$(id).disabled=value;for(const id of Object.values(modelFields))$(id+'_choice').disabled=value;}
async function save(){clearTimeout(saveTimer);if(!loaded)return;const current=revision;say('saved',()=>tr("Driveに保存中…","Saving to Drive…"));try{await call('save_settings',[values(true)]);if(current===revision)say('saved',()=>tr("Driveに保存済み（次回の画面起動時に復元）","Saved to Drive; restored next time."));}catch(e){say('saved',()=>tr("未保存","Not saved: ")+remote(e.message));throw e;}}
fields.forEach(el=>el.addEventListener('input',()=>{if(el.id==='loras_storage_path')clearModelChoices();showConditionalFields();estimate();revision++;if(loaded){say('saved',()=>tr("変更を保存待ち…","Waiting to save changes…"));clearTimeout(saveTimer);saveTimer=setTimeout(()=>save().catch(()=>{}),600);}if(el.id==='image_count')return;say('status',()=>tr("設定が変更されています。「設定を反映」を押してください。","Settings changed. Click Apply settings."));if(applied){applied=false;call('invalidate').catch(e=>say('status',()=>remote(e.message)));}}));
$('apply').onclick=async()=>{if(busy)return;const appliedValues=values();busy=true;applied=false;say('status',()=>tr("設定を反映中…","Applying settings…"));disable(true);try{await save();const r=await call('apply',[appliedValues]);say('status',()=>remote(r.message));applied=true;}catch(e){say('status',()=>remote(e.message));}finally{busy=false;disable(false);}};
for(const [id,method] of [['checkPaths','check_paths'],['createProject','create_project'],['scanImages','scan_images']])$(id).onclick=async()=>{
  if(busy)return;busy=true;disable(true);
  const scanning=method==='scan_images',target=scanning?'imageStatus':'paths';
  say(target,()=>scanning?tr("画像を確認しています…","Checking images…"):method==='create_project'?tr("保存フォルダーを作成しています…","Creating folders…"):tr("保存先を確認しています…","Checking folders…"));
  $('scanProgress').hidden=!scanning;
  try{
    const r=await call(method,[values()]);say(target,()=>remote(r.message));
    if(method==='create_project'){applied=false;say('status',()=>tr("設定は未反映です。","Settings have not been applied."));}
    if(scanning){$('image_count').value=r.count;estimate();revision++;await save();}
  }catch(e){say(target,()=>remote(e.message));}finally{$('scanProgress').hidden=true;busy=false;disable(false);}
};
const modelFields={dit:'Checkpoint',qwen3:'qwen3_path',vae:'vae_path'};
const modelLabels={dit:'Checkpoint',qwen3:'CLIP',vae:'VAE'};
async function fillModels(choices,replace=false){
  const pending=Object.entries(choices).filter(([kind,path])=>path&&path!==$(modelFields[kind]).value.trim()&&(replace||!$(modelFields[kind]).value.trim()));
  if(!pending.length)return [];
  await call('invalidate');applied=false;
  for(const [kind,path] of pending)$(modelFields[kind]).value=path;
  revision++;say('status',()=>tr("モデルのパスを入力しました。「設定を反映」を押してください。","Model paths filled. Click Apply settings."));
  await save();return pending.map(([kind])=>modelLabels[kind]);
}
function clearModelChoices(){
  for(const id of Object.values(modelFields)){$(id+'_choice').replaceChildren();$(id+'_choice').hidden=true;}
}
function showModels(result,root){
  for(const [kind,paths] of Object.entries(result.candidates)){
    const select=$(modelFields[kind]+'_choice');select.replaceChildren();select.hidden=paths.length<2;
    if(select.hidden)continue;
    const empty=document.createElement('option');empty.value='';empty.textContent='';empty.disabled=true;select.append(empty);
    for(const path of paths){const option=document.createElement('option');option.value=path;option.textContent=path;select.append(option);}
    select.value='';
    select.onchange=async()=>{
      if(busy)return;
      if(root!==$('loras_storage_path').value.trim()){clearModelChoices();say('modelSearchStatus',()=>tr("保存先が変わったため、もう一度検索してください。","Storage folder changed. Search again."));return;}
      const path=select.value;select.value='';if(!paths.includes(path))return;
      busy=true;disable(true);
      try{await fillModels({[kind]:path},true);say('modelSearchStatus',()=>tr("候補を入力しました。","Selected model path filled."));}
      catch(e){say('modelSearchStatus',()=>remote(e.message));}finally{busy=false;disable(false);}
    };
  }
}
$('autoModels').onclick=async()=>{
  if(busy)return;
  busy=true;disable(true);say('modelSearchStatus',()=>tr("モデルを検索しています…","Searching for models…"));
  const root=$('loras_storage_path').value.trim();
  clearModelChoices();say('downloadStatus',()=>'');
  try{
    const result=await call('search_models',[root]);
    showModels(result,root);
    let added=[];
    if(result.complete){
      const choices=Object.fromEntries(Object.entries(result.candidates).filter(([,paths])=>paths.length===1).map(([kind,paths])=>[kind,paths[0]]));
      added=await fillModels(choices);
    }
    const matches=Object.values(result.candidates);
    let message;
    if(!result.complete)message=tr("検索が完了していないため、自動入力しません。","Search incomplete. No paths filled automatically.");
    else if(matches.some(paths=>paths.length>1))message=tr("複数の候補はパス欄の▼から選んでください。","Choose among multiple matches using ▼ in the path field.");
    else if(added.length)message=tr("モデルのパスを入力しました。","Model paths filled.");
    else if(matches.some(paths=>paths.length))message=tr("検索が完了しました。パスに変更はありません。","Search complete. No paths changed.");
    else message=tr("候補が見つかりません。「不足モデルを公式から取得」を利用できます。","No models found. Use Download missing models.");
    say('modelSearchStatus',()=>[remote(message),...result.warnings.map(remote)].join('\n'));
  }catch(e){say('modelSearchStatus',()=>remote(e.message));}finally{busy=false;disable(false);}
};
async function restore(){busy=true;disable(true);say('saved',()=>tr("Driveの前回設定を確認中…","Checking saved settings on Drive…"));try{const r=await call('load_settings');themeSelect.value=r.values.ui_theme||'light';themeSelect.onchange();$('uiLanguage').value=r.values.ui_language||'ja';await $('uiLanguage').onchange();for(const el of fields){if(Object.hasOwn(r.values,el.id)){if(el.type==='checkbox')el.checked=r.values[el.id];else el.value=r.values[el.id];}}loaded=true;const restored=Object.keys(r.values).length>0;say('saved',()=>restored?tr("前回の設定を復元しました。変更はDriveへ自動保存されます。","Previous settings restored. Changes are saved automatically to Drive."):tr("入力内容はDriveへ自動保存されます。","Inputs are saved automatically to Drive."));say('status',()=>restored?tr("前回の設定を確認し、「設定を反映」を押してください。","Review the restored settings and click Apply settings."):tr("設定は未反映です。","Settings have not been applied."));estimate();}catch(e){say('saved',()=>tr("復元・自動保存は無効","Restore and auto-save disabled: ")+remote(e.message));}finally{busy=false;disable(false);}}
async function downloadModels(temporary=false){
  if(busy)return;
  const kinds=Object.keys(modelFields),root=$('loras_storage_path').value.trim();
  busy=true;disable(true);$('downloadProgress').hidden=false;
  clearModelChoices();say('modelSearchStatus',()=>'');
  try{
    await save();
    await call('invalidate');applied=false;say('status',()=>tr("公式モデルを準備しています。完了後に「設定を反映」を押してください。","Preparing official models. Click Apply settings afterward."));
    for(const [index,kind] of kinds.entries()){
      say('downloadStatus',()=>tr("公式モデルを取得中… {0} / {1}","Downloading official models… {0} / {1}",index+1,kinds.length));
      const result=await call(temporary?'download_temporary_model':'download_model',temporary?[kind]:[kind,root]);
      await fillModels({[kind]:result.path},true);
    }
    say('downloadStatus',()=>tr("モデルを準備し、パスを入力しました。","Models prepared and paths filled."));
    say('status',()=>tr("設定は未反映です。","Settings have not been applied."));
  }catch(e){say('downloadStatus',()=>tr("取得は完了していません","Download incomplete: ")+remote(e.message));}
  finally{busy=false;disable(false);$('downloadProgress').hidden=true;}
}
$('downloadModels').onclick=()=>downloadModels();
$('downloadTemporaryModels').onclick=()=>downloadModels(true);
I18N.connect(language=>call('set_language',[language]));
restore();
})();
