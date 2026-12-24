/* SPDX-License-Identifier: GPL-3.0-only; Copyright (C) 2026 Novapen. See LICENSE. */
(() => {
  const $ = id => document.getElementById(id), tr = I18N.tr, remote = I18N.remote;
  const state = {page:0,total:0,items:[],selectable:[],selected:new Set(),busy:false,running:false,reviewReady:false,existingTxt:0};
  const themeSelect=$('uiTheme');
  themeSelect.value=document.documentElement.dataset.theme==='dark'?'dark':'light';
  themeSelect.onchange=()=>{document.documentElement.dataset.theme=themeSelect.value==='light'?'light':'dark';I18N.text($('displayStatus'),'');};
  themeSelect.onchange();
  const esc = s => String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
  const codes = {trigger:'T',appearance:'A',outfit:'O',pose:'P',composition:'C',background:'B',style:'S',meta:'M'};
  const say = (id,render) => I18N.text($(id),render);
  $('character_threshold').value=$('character_threshold').value||'.85';
  $('deleteMode').value='exact';
  const showSelection = () => say('selCount',()=>tr('{0}枚選択中','{0} selected',state.selected.size));
  const scopeInput = value => document.querySelector(`input[name=scope][value=${value}]`);
  function showImageChecks(){
    [...$('cards').children].forEach((card,index)=>{
      const item=state.items[index];if(!item)return;
      const checked=state.selected.has(item.file);
      card.querySelector('input[type=checkbox]').checked=checked;card.classList.toggle('selected',checked);
    });
    showSelection();
  }
  function syncScopeSelection(){
    const scope=document.querySelector('input[name=scope]:checked').value;
    if(scope==='page')state.selected=new Set(state.items.filter(item=>!item.error).map(item=>item.file));
    if(scope==='all')state.selected=new Set(state.selectable);
  }
  const label = (ja,en) => `<span data-i18n-ja="${esc(ja)}" data-i18n-en="${esc(en)}">${esc(tr(ja,en))}</span>`;
  const attr = (kind,ja,en,...values) => {
    const pair=I18N.pair(ja,en,...values),key=kind==='aria-label'?'aria':kind;
    return `${kind}="${esc(pair[I18N.language])}" `+Object.entries(pair).map(([code,text])=>`data-i18n-${key}-${code}="${esc(text)}"`).join(' ');
  };
  const formatTagLine = value => value.replace(/\s+/g,' ').split(',').map(tag=>tag.trim()).filter(Boolean).join(', ');
  for(const id of ['batchAdd','batchRemove']){
    const input=$(id);input.onchange=()=>{input.value=formatTagLine(input.value);};
    input.onpaste=e=>{
      const text=e.clipboardData?.getData('text/plain');if(!text||!/[\r\n]/.test(text))return;
      e.preventDefault();input.setRangeText(text.replace(/\s+/g,' '),input.selectionStart,input.selectionEnd,'end');
      input.value=formatTagLine(input.value);
    };
  }
  class ColabReplyError extends Error {
    constructor(method, detail) {
      super(tr('Pythonから結果を取得できませんでした。','No result received from Python.'));
      this.detail=method+': '+detail;
    }
  }
  async function call(name,args=[],timeoutMs=0) {
    const kernel=window.google?.colab?.kernel;
    if(!kernel){
      if(timeoutMs)throw new ColabReplyError(name,'Colab connection unavailable.');
      throw Error(tr('Colabの接続がありません。起動セルを実行してください。','No Colab connection. Run the launch cell.'));
    }
    let response,deadline;
    try{
      const reply=kernel.invokeFunction(`${CONFIG.prefix}.${name}`,args,{});
      response=timeoutMs?await Promise.race([reply,new Promise((_,reject)=>{
        deadline=setTimeout(()=>reject(new ColabReplyError(name,'Colab response timed out.')),timeoutMs);
      })]):await reply;
    }catch(error){
      if(error instanceof ColabReplyError)throw error;
      const detail=error?.message==="Cannot read properties of undefined (reading 'data')" ? error.message : 'Colab callback failed.';
      throw new ColabReplyError(name,detail);
    }finally{
      if(deadline!==undefined)clearTimeout(deadline);
    }
    let data=response?.data?.['application/json'];
    if(typeof data==='string'){
      try{data=JSON.parse(data);}catch{throw new ColabReplyError(name,'Invalid JSON response.');}
    }
    if(typeof data?.ok!=='boolean')throw new ColabReplyError(name,'Missing JSON response.');
    I18N.accept(data);
    if(!data?.ok)throw Error(remote(data?.error||tr('Pythonから結果を取得できませんでした。','No result received from Python.')));
    return data;
  }
  function lock() {
    $('activity').hidden=!state.busy;$('reviewControls').disabled=!state.reviewReady||state.busy||state.running;
    document.querySelectorAll('button,input,textarea').forEach(el=>{if(el.form?.method!=='dialog')el.disabled=state.busy||state.running||el.dataset.invalid==='true';});
    $('loadCaptions').disabled=state.busy||state.running||state.existingTxt===0;
    $('applyDisplay').disabled=state.busy||state.running||state.languageChanging;
    if(!state.busy&&!state.running){$('prevPage').disabled=state.page===0;$('nextPage').disabled=(state.page+1)*5>=state.total;$('undo').disabled=!state.canUndo;}
  }
  async function canResetReview(){
    const edits=await call('unsaved_edits');
    if(!edits.pending)return true;
    const dialog=$('discardDialog');
    dialog.returnValue='cancel';
    dialog.showModal();
    return new Promise(resolve=>{
      dialog.addEventListener('close',()=>resolve(dialog.returnValue==='discard'),{once:true});
    });
  }
  function clearTagNotice(){
    say('tagNotice','');say('tagLog','');
    $('tagDetails').hidden=true;$('tagDetails').open=false;
  }
  function clearReview(){
    clearTagNotice();
    state.reviewReady=false;state.page=0;state.total=0;state.items=[];state.selectable=[];state.canUndo=false;state.selected.clear();scopeInput('selected').checked=true;
    say('pageCounter',()=>tr('0枚','0 images'));say('dirtyCount',()=>tr('未保存 0件','Unsaved: 0'));
    $('dirtyCount').classList.toggle('has-dirty',false);
    for(const id of ['editStatus','batchStatus','saveStatus'])say(id,'');render();lock();
  }
  async function action(status,fn){
    if(state.busy||state.running)return;
    say('activityText',()=>status==='scanConsole'?tr('画像と同名txtを確認しています…','Checking images and matching txt…'):status==='saveStatus'?tr('txtを保存しています…','Saving txt…'):status==='tagConsole'?tr('タグ付け・txt読み込みを準備しています…','Preparing tagging or txt loading…'):tr('読み込み・処理中…','Loading and processing…'));
    state.busy=true;lock();
    try{await fn();}catch(e){say(status,()=>remote(e.message));}finally{state.busy=false;lock();}
  }
  for(const [id,method] of [['createProject','create_project'],['openProject','open_project']])$(id).onclick=()=>action('projectConsole',async()=>{
    if(!await canResetReview())return;
    $('projectResult').hidden=true;$('projectPaths').open=false;
    const r=await call(method,[$('projectName').value]);state.existingTxt=0;clearReview();
    for(const [id,key] of [['trigger','trigger_word'],['threshold','threshold'],['character_threshold','character_threshold']])$(id).value=r.options[key]??(key==='character_threshold'?.85:'');
    say('projectConsole','');$('projectResult').hidden=false;
    say('projectSuccess',()=>method==='open_project'?tr('フォルダーを認識しました。','Folder recognized.'):tr('フォルダーを準備しました。','Folders are ready.'));
    $('projectDataset').textContent=r.dataset_dir;$('projectLegacy').hidden=!r.legacy_layout;
    say('scanConsole','');say('saveStatus','');say('tagConsole',()=>tr('タグ付け実行、または既存txtの読み込みを選べます。','Run tagging or load existing txt.'));
  });
  const errors = entries => entries.map(x=>`${x.file}: ${remote(x.error||x.reason)}`).join('\n');
  $('scanImages').onclick=()=>action('scanConsole',async()=>{
    if(!await canResetReview())return;
    const r=await call('scan_images');
    state.existingTxt=r.existing_txt||0;clearReview();
    say('scanConsole',()=>[tr('画像を確認：','Image check:'),tr("合計{0}枚、txtの数：{1}件、読込失敗：{2}枚","Images: {0} / txt files: {1} / Failed: {2}",r.total??r.count,r.existing_txt||0,r.failed.length),errors(r.failed),r.count>0?tr('「タグ付け実行」、または「既存txtの読み込み」へ進んでください。','Continue with Run tagging or Load existing txt.'):''].filter(Boolean).join('\n'));
  });
  let pollTimer, pendingStart=null, runNumber=0;
  function retryPoll(error,failures){
    if(failures>=2){
      say('tagNotice',()=>tr('Colabの応答を待っています。接続が戻ると自動で更新します。','Waiting for Colab. Updates will resume automatically.'));
      say('tagLog',error.detail||error.message);$('tagDetails').hidden=false;
    }
    const delay=Math.min(failures+1,5)*1000;
    pollTimer=setTimeout(()=>poll(failures+1),delay);
  }
  async function poll(failures=0){
    let r;
    try{
      r=await call('status',[],15000);
      if(typeof r.running!=='boolean'||!Array.isArray(r.providers)||!Array.isArray(r.failed)){
        throw new ColabReplyError('status','Invalid tagging status.');
      }
    }catch(error){
      retryPoll(error,failures);
      return;
    }
    if(pendingStart!==null){
      const started=r.request_id===pendingStart;
      pendingStart=null;
      if(!started){
        state.running=false;
        say('tagNotice',()=>tr('タグ付けの開始を確認できませんでした。','Could not confirm that tagging started.'));
        lock();return;
      }
      clearReview();
    }
    say('tagNotice','');
    $('progress').max=Math.max(1,r.total);$('progress').value=r.done;
      say('tagConsole',()=>{
        const device=r.providers.includes('CUDAExecutionProvider')?'GPU':r.providers.length?tr('CPU（GPUランタイムを確認してください）','CPU (check the GPU runtime)'):tr('準備中','Preparing');
        const phase=r.cancelled?tr('タグ付けを中断しました。','Tagging was interrupted.'):r.error?tr('タグ付けに失敗しました。','Tagging failed.'):remote(r.phase||'');
        return [phase,tr("処理済み {0} / {1}枚（成功 {2} / 失敗 {3}）","Processed: {0} / {1} (Succeeded: {2} / Failed: {3})",r.done,r.total,r.success,r.failed.length),tr("実行：{0} / 経過 {1}秒","Device: {0} / Elapsed: {1}s",device,r.elapsed_seconds||0),tr("モデル準備 {0}秒 / 推論・画像読込 {1}秒","Model setup: {0}s / Inference & image loading: {1}s",r.model_seconds||0,r.inference_seconds||0)].filter(Boolean).join('\n');
      });
    if(r.error||r.failed.length){
      say('tagLog',()=>[remote(r.error||''),errors(r.failed)].filter(Boolean).join('\n'));
      $('tagDetails').hidden=false;
    }else{
      $('tagDetails').hidden=true;$('tagDetails').open=false;say('tagLog','');
    }
    if(r.running){pollTimer=setTimeout(poll,700);return;}
    state.page=0;state.reviewReady=r.success>0;
    try{await loadPage(60000);}catch(error){
      if(error instanceof ColabReplyError){retryPoll(error,failures);return;}
      say('editStatus',error.message);
    }
    state.running=false;lock();
  }
  $('runTagger').onclick=()=>action('tagConsole',async()=>{
    if(!await canResetReview())return;
    const requestId=CONFIG.prefix+'_'+(++runNumber);
    clearTagNotice();
    try{
      await call('start_tagger',[$('trigger').value,'',Number($('threshold').value),false,Number($('character_threshold').value),requestId]);
      clearReview();say('tagConsole','');$('progress').value=0;
    }catch(error){
      if(!(error instanceof ColabReplyError))throw error;
      pendingStart=requestId;
      say('tagLog',error.detail);$('tagDetails').hidden=false;
    }
    state.running=true;lock();clearTimeout(pollTimer);await poll();
  });
  $('loadCaptions').onclick=()=>action('tagConsole',async()=>{
    if(!await canResetReview())return;
    say('activityText',()=>tr('既存txtを読み込んでいます…','Loading existing txt…'));const r=await call('load_existing_captions',[$('trigger').value]);
    if(r.inferred_trigger&&!$('trigger').value.trim())$('trigger').value=r.trigger_word;
    clearReview();state.reviewReady=r.loaded>0;
    say('tagConsole',()=>[tr("既存txtを{0}件読み込みました。タグ付けはスキップしました。","Loaded {0} existing txt files; tagging skipped.",r.loaded),tr("スキップ {0} / 失敗 {1}","Skipped: {0} / Failed: {1}",r.skipped.length,r.failed.length),errors(r.skipped),errors(r.failed),r.inferred_trigger?tr("共通の先頭タグからトリガー候補を設定しました：{0}","Trigger candidate inferred from a shared first tag: {0}",r.trigger_word):''].filter(Boolean).join('\n'));
    await loadPage();$('reviewSection').scrollIntoView({behavior:'smooth',block:'start'});
  });
  async function loadPage(timeoutMs=0){
    if(!state.reviewReady){render();lock();return;}const r=await call('page',[state.page],timeoutMs);state.page=r.page;state.total=r.total;state.items=r.items;state.selectable=r.selectable_files;state.canUndo=r.can_undo;syncScopeSelection();
    say('pageCounter',()=>r.total?tr("{0}〜{1} / {2}枚","{0}–{1} / {2} images",r.start,r.end,r.total):tr('0枚','0 images'));say('dirtyCount',()=>tr("未保存 {0}件","Unsaved: {0}",r.dirty_count));$('dirtyCount').classList.toggle('has-dirty',r.dirty_count>0);render();lock();
  }
  function render(){
    showSelection();
    I18N.unbind($('cards'));$('cards').replaceChildren();
    if(!state.reviewReady){say('cards','');return;}
    if(!state.items.length){say('cards',()=>tr('表示できる結果がありません。','No results to display.'));return;}
    for(const item of state.items){
      const card=document.createElement('div');card.className=`card ${state.selected.has(item.file)?'selected':''} ${item.dirty?'is-dirty':''}`;
      card.innerHTML=`<div class="check"><input type="checkbox" ${attr('aria-label','画像を選択：{0}','Select {0}',item.file)} ${state.selected.has(item.file)?'checked':''}></div>${item.thumbnail?`<img class="thumb" src="${esc(item.thumbnail)}" alt="${esc(item.file)}">`:`<div class="thumb placeholder">${label('画像なし','No image')}</div>`}<div><div class="fileline"><span class="filename">${esc(item.file)}<br>${item.width}×${item.height}</span><span class="dirty">${label('未保存','Unsaved')}</span></div>${item.error?'<p class="err"></p>':''}<div class="tags"></div><div class="addrow open"><input type="text" ${attr('aria-label','追加するタグ：{0}','Tags to add to {0}',item.file)} ${attr('placeholder','タグを追加','Add tags')}><button class="btn">${label('追加','Add')}</button></div><details><summary>${label('テキストで編集','Edit as text')}</summary><textarea ${attr('aria-label','タグ全文：{0}','Full caption for {0}',item.file)}></textarea><button class="btn raw-save">${label('編集を反映','Apply edits')}</button></details></div>`;
      if(item.error)I18N.text(card.querySelector('.err'),()=>remote(item.error));
      const checkbox=card.querySelector('input[type=checkbox]');
      checkbox.onchange=e=>{scopeInput('selected').checked=true;e.target.checked?state.selected.add(item.file):state.selected.delete(item.file);card.classList.toggle('selected',e.target.checked);showSelection();};
      const tags=card.querySelector('.tags');
      for(const groupCode of ['T','A','O','P','C','B','S','M']){
        const group=document.createElement('div');group.className='tag-group';group.setAttribute('role','group');I18N.bind(group,()=>tr('{0}のタグ','{0} tags',groupCode),'aria-label');
        for(const tag of item.tags.filter(t=>(codes[t.marker]||'M')===groupCode)){
          const code=codes[tag.marker]||'M',el=document.createElement('span');el.className='tag '+code.toLowerCase();el.dataset.marker=codes[tag.marker]?tag.marker:'meta';
          el.title=tag.score==null?tag.source:`${tag.source} / score ${Number(tag.score).toFixed(3)}`;
          el.innerHTML=`<span class="k">${code}</span><span class="sep">：</span><span class="tag-name">${esc(tag.name)}</span><button type="button" class="x" ${attr('aria-label','削除：{0}','Remove {0}',tag.name)}>×</button>`;
          el.querySelector('button').onclick=()=>remove(item.file,tag.name);group.append(el);
        }
        if(group.children.length)tags.append(group);
      }
      const input=card.querySelector('.addrow input');input.onchange=()=>{input.value=formatTagLine(input.value);};
      const submit=()=>{if(input.value.trim())edit('add_tags',item.file,input.value);};card.querySelector('.addrow button').onclick=submit;input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();submit();}};
      const raw=card.querySelector('textarea');raw.value=item.tags.map(t=>t.name).join(', ');raw.onchange=()=>{raw.value=formatTagLine(raw.value);};card.querySelector('.raw-save').onclick=()=>edit('replace_tags',item.file,raw.value.split(','));
      if(item.error)card.querySelectorAll('button,input,textarea').forEach(el=>{el.dataset.invalid='true';el.disabled=true;});$('cards').append(card);
    }
    I18N.refresh();
  }
  function edit(method,file,value){return action('editStatus',async()=>{await call(method,[file,value]);await loadPage();say('editStatus',()=>tr('編集を反映しました。最後にtxtへ保存してください。','Edits applied. Save to txt when finished.'));});}
  function remove(file,tag){return action('editStatus',async()=>{await call('remove_tags',[file,tag,$('deleteMode').value]);await loadPage();say('editStatus',()=>tr('編集を反映しました。最後にtxtへ保存してください。','Edits applied. Save to txt when finished.'));});}
  $('prevPage').onclick=()=>action('editStatus',async()=>{state.page=Math.max(0,state.page-1);await loadPage();});$('nextPage').onclick=()=>action('editStatus',async()=>{state.page++;await loadPage();});
  for(const input of document.querySelectorAll('input[name=scope]'))input.onchange=()=>{if(!state.reviewReady)return;syncScopeSelection();showImageChecks();};
  $('clearSelection').onclick=()=>{scopeInput('selected').checked=true;state.selected.clear();showImageChecks();};
  $('undo').onclick=()=>action('editStatus',async()=>{const r=await call('undo');await loadPage();say('editStatus',()=>tr("{0}枚の編集を戻しました。","Undid edits on {0} images.",r.changed));});
  function batchTarget(){
    const scope=document.querySelector('input[name=scope]:checked').value;
    return {scope,files:scope==='all'?[]:[...state.selected]};
  }
  $('applyBatch').onclick=()=>action('batchStatus',async()=>{
    const {scope,files}=batchTarget();const r=await call('batch_edit',[files,$('batchAdd').value,$('batchRemove').value,scope,$('deleteMode').value]);
    $('batchAdd').value=r.add_text??formatTagLine($('batchAdd').value);$('batchRemove').value=r.remove_text??formatTagLine($('batchRemove').value);say('batchStatus','');await loadPage();
  });
  $('clearTags').onclick=()=>action('batchStatus',async()=>{
    const {scope,files}=batchTarget();
    if(scope!=='all'&&!files.length){say('batchStatus',()=>tr('編集可能な画像を選んでください。','Select an editable image.'));return;}
    const r=await call('clear_tags',[files,scope]);
    say('batchStatus',()=>tr('タグを削除しました：{0} / {1}枚。最後にtxtへ保存してください。','Cleared tags from {0} / {1} images. Save to txt when finished.',r.changed,r.targets));await loadPage();
  });
  for(const [id,method] of [['createCaptions','create_missing_captions'],['saveCaptions','write_captions']])$(id).onclick=()=>action('saveStatus',async()=>{
    const r=await call(method,method==='write_captions'?[true]:[]);say('saveStatus',()=>tr("{0}件を保存 / スキップ {1} / 失敗 {2}","Saved: {0} / Skipped: {1} / Failed: {2}",r.written,r.skipped.length,r.failed.length)+'\n'+errors(r.skipped)+'\n'+errors(r.failed));await loadPage();
  });
  $('applyDisplay').onclick=()=>action('displayStatus',async()=>{
    themeSelect.disabled=true;$('uiLanguage').disabled=true;
    try{
      await call('apply_display_settings',[{ui_language:I18N.language,ui_theme:themeSelect.value}]);
      say('displayStatus',()=>tr('反映済み','Applied'));
    }finally{themeSelect.disabled=false;$('uiLanguage').disabled=false;}
  });
  async function restoreDisplay(){
    state.busy=true;lock();themeSelect.disabled=true;
    const languageSelect=$('uiLanguage');languageSelect.disabled=true;
    try{
      const r=await call('load_display_settings');
      themeSelect.value=r.values.ui_theme;themeSelect.onchange();
      languageSelect.value=r.values.ui_language;await languageSelect.onchange();
    }catch(e){say('displayStatus',()=>remote(e.message));}
    finally{themeSelect.disabled=false;languageSelect.disabled=false;state.busy=false;lock();}
  }
  async function restoreSession(){
    const session=CONFIG.session;
    if(!session)return;
    $('projectName').value=session.project;
    $('trigger').value=session.options.trigger_word;
    $('threshold').value=session.options.threshold;
    $('character_threshold').value=session.options.character_threshold??0.85;
    $('projectResult').hidden=false;
    say('projectSuccess',()=>tr('フォルダーを認識しました。','Folder recognized.'));
    $('projectDataset').textContent=session.dataset;
    $('projectLegacy').hidden=!session.legacy_layout;
    state.existingTxt=session.existing_txt;
    state.reviewReady=session.review;
    state.page=session.page;
    await action('editStatus',loadPage);
  }
  I18N.connect(async language=>{
    state.languageChanging=true;lock();say('displayStatus','');
    try{return await call('set_language',[language]);}
    finally{state.languageChanging=false;lock();}
  });lock();render();restoreDisplay().then(restoreSession);
})();
