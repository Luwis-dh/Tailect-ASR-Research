'use strict';
// The only data embedded in the served shell is a fresh session token.
// A standalone report embeds validated results instead, and has no API access.
const init=/*INIT*/;
const offline=!!init.offline, $=id=>document.getElementById(id);
const text=(id,v)=>$(id).textContent=v;
const show=(id,on)=>$(id).hidden=!on;
const node=(tag,v,cls)=>{
  const el=document.createElement(tag);
  if(v!=null)el.textContent=v;
  if(cls)el.className=cls;
  return el;
};

const button=(v,fn,cls)=>{const b=node('button',v,cls);b.onclick=fn;return b};
const chip=(v,variant='')=>node('span',v,'chip '+variant);
const reportId=/^\d{8}_\d{6}_[0-9a-f]{12}$/;
const validWord=w=>/^[一-鿿A-Za-z0-9]{1,8}$/.test(w);
const fmt=(t,tenth=false)=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0')+(tenth?'.'+String(Math.floor(t*10+1e-6)%10):'');
const secs=n=>Number.isFinite(n)?n.toFixed(2)+' 秒':'—';
const when=v=>v.replace('T',' ');
const error=msg=>{
  text('alert',msg);show('alert',!!msg);
  if(msg)$('alert').scrollIntoView({block:'center'});
};
const save=(name,blob)=>{
  const url=URL.createObjectURL(blob),a=node('a');
  a.download=name;a.href=url;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
};
const exportJSON=(name,obj)=>save(name,new Blob([JSON.stringify(obj,null,2)],{type:'application/json;charset=utf-8'}));
async function api(path,body=null,blob=false){
  if(offline)throw Error('离线回听不连接服务。');
  const headers={'X-Session':init.token};
  const options={headers,cache:'no-store',mode:'same-origin'};
  if(body!==null){
    options.method='POST';headers['Content-Type']='application/json';options.body=JSON.stringify(body);
  }
  const res=await fetch(path,options);
  if(!res.ok)throw Error((await res.json()).error||'请求失败。请刷新后重试。');
  return blob?res.blob():res.json();
}
const media=path=>api(path,null,true);
const modes={mixed:'出厂词与我的词',factory:'仅出厂',personal:'仅我的词'};
const audio=$('audio'),player=$('localPlayer'),previewRef=$('previewRef'),listenRef=$('listenRef');
const players=[audio,player,previewRef,listenRef,$('trainingClip')];
for(const p of players)p.addEventListener('play',()=>{for(const other of players)if(p!==other)other.pause()});
const stopAll=()=>{for(const p of players)p.pause()};
function clearMedia(p){
  p.pause();
  if(p.src?.startsWith('blob:'))URL.revokeObjectURL(p.src);
  p.removeAttribute('src');p.load();
}
let route='home',library=null,historyRows=[],allDemos=[],entry=null,chosen=null,reference=null;
let origin='',checkedId='',queryTicket=0,refTicket=0,voiceTicket=0,indexTicket=0,reportTicket=0;
let editing=false,capturing=false,sending=false,status={busy:false,queued:[],recent:[]};
let draft=false,notes=[],reviewRev=0,storing=false;
// A retest link only preselects a local report for later comparison. Neither
// report identifiers nor lexical hints are sent as part of an ASR request.
let stagedRetest=null,selectedRetest=null;
const linkedRuns=new Map();
const navigation=['home','words','history','detail'];
function leave(){
  if(storing){error('听记正在保存，请稍后再试。');return false}
  return !draft||confirm('听记还没保存或导出，确认离开这一页？');
}
function navigate(where){
  if(offline||capturing||editing||!navigation.includes(where))return false;
  if(route==='detail'&&!leave())return false;
  if(route==='detail'&&where!=='detail')releaseReport();
  ++reportTicket;++voiceTicket;
  stopAll();error('');show('wordNotice',false);show('sampleBox',false);
  route=where;
  for(const id of navigation)show(id,id===where);
  for(const b of $('nav').children){
    if(b.dataset.nav===where)b.setAttribute('aria-current','page');
    else b.removeAttribute('aria-current');
  }
  if(where!=='detail'){
    history.replaceState(null,'',location.pathname+(where==='home'?'':'#'+where));
    refreshIndex().catch(e=>error(e.message));
  }
  window.scrollTo(0,0);
  return true;
}
for(const b of $('nav').children)b.onclick=()=>navigate(b.dataset.nav);
$('manage').onclick=()=>navigate('words');
$('more').onclick=()=>navigate('history');
$('goHome').onclick=()=>navigate('home');
$('back').onclick=()=>{
  if(!$('back').dataset.fromLedger)return navigate('home');
  if(navigate('words'))$('ledger').scrollIntoView({block:'start'});
};
$('reload').onclick=$('bookRefresh').onclick=()=>refreshIndex().catch(e=>error(e.message));
$('help').onclick=()=>$('guide').showModal();
$('close').onclick=()=>$('guide').close();
window.addEventListener('beforeunload',e=>{if(draft||sending){e.preventDefault();e.returnValue=''}});
$('blindHistory').onchange=()=>$('first').checked=$('blindHistory').checked;
$('first').onchange=()=>$('blindHistory').checked=$('first').checked;

// Local upload and pre-listening. Every path below ends with the same File API.
function select(file,id='',retest=null){
  if(sending)return;
  ++queryTicket;error('');clearMedia(player);
  show('previewStatus',false);
  if(file&&(!file.size||file.size>268435456)){
    file=null;error('录音为空或超过 256 MiB。');
  }
  chosen=file;checkedId=file?id:'';selectedRetest=file?retest:null;
  if(!retest&&file)stagedRetest=null;
  show('clear',!!chosen);show('localPlayer',!!chosen);
  $('drop').classList.toggle('chosen',!!chosen);
  for(const b of $('sampleList').children)b.classList.toggle('chosen',!!checkedId&&checkedId===b.dataset.id);
  text('filename',file?file.name:'把录音拖到这里');
  text('formats',file?(file.size/1048576).toFixed(2)+' MiB · 尚未上传':'WAV、MP3、M4A、FLAC 等 · 30 分钟内 · 最多 256 MiB');
  text('choose',file?'更换录音':'选择本机录音');
  if(file){
    player.onloadedmetadata=()=>{
      if(chosen===file&&Number.isFinite(player.duration)){
        text('formats',fmt(player.duration,true)+' · '+(file.size/1048576).toFixed(2)+' MiB · 尚未上传');
      }
    };
    player.onerror=()=>{
      if(chosen===file){show('previewStatus',true);text('previewStatus','浏览器无法预听这个格式。提交后会先在本机尝试转换。')}
    };
    player.src=URL.createObjectURL(file);
  }
  setControls();
}
function chooseRef(file,id='',clip=''){
  if(sending||capturing)return;
  ++refTicket;error('');show('wordNotice',false);clearMedia(previewRef);
  if(file&&(!file.size||file.size>16*1024*1024)){file=null;error('示范为空或超过 16 MiB。')}
  reference=file;origin=file?clip:'';
  $('demoRef').value=id;
  show('clipWarn',!!origin);
  for(const k of ['dropRef','previewRef'])show(k,!!file);
  text('refLabel',file?'已选 '+file.name:'');
  if(file){
    previewRef.onloadedmetadata=()=>{
      if(reference!==file||!Number.isFinite(previewRef.duration))return;
      const n=previewRef.duration;
      text('refLabel',file.name+' · '+secs(n)+(n<.2||n>10?' · 请检查时长':''));
    };
    previewRef.onerror=()=>{if(reference===file)text('refLabel','浏览器无法预听。提交后会先在本机尝试转换。')};
    previewRef.src=URL.createObjectURL(file);
  }
  setControls();
}
$('drop').onclick=()=>{if(!sending)$('file').click()};
$('drop').onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();$('drop').click()}};
$('clear').onclick=()=>select(null);
$('pickRef').onclick=()=>$('refFile').click();
$('dropRef').onclick=()=>chooseRef(null);
document.addEventListener('dragover',e=>e.preventDefault());
document.addEventListener('drop',e=>e.preventDefault());
for(const [zone,field,callback] of [['drop','file',select],['refArea','refFile',chooseRef]]){
  $(field).onchange=()=>{const f=$(field).files[0];$(field).value='';if(f)callback(f)};
  $(zone).ondragover=()=>$(zone).classList.add('over');
  $(zone).ondragleave=()=>$(zone).classList.remove('over');
  $(zone).ondrop=e=>{
    e.preventDefault();$(zone).classList.remove('over');
    if(e.dataTransfer.files.length!==1)return error('每次请选择一份录音。');
    if(!sending&&!capturing)callback(e.dataTransfer.files[0]);
  };
}
$('demoRef').onchange=async()=>{
  const option=$('demoRef').selectedOptions[0];
  if(!option?.value)return chooseRef(null);
  const token=++refTicket;
  try{
    const blob=await media('/demo/'+option.value);
    if(token===refTicket)chooseRef(new File([blob],option.dataset.name,{type:'audio/wav'}),option.value);
  }catch(e){error(e.message)}
};

// Audio recording is opt-in. Microphone tracks are stopped even on interruption.
let micStream=null,recorder=null,micTimer=0;
$('mic').onclick=async()=>{
  if(capturing){
    if(recorder?.state==='recording'){recorder.stop();$('mic').disabled=true}
    return;
  }
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)return error('浏览器不支持录音，请选择文件。');
  stopAll();error('');show('wordNotice',false);capturing=true;setControls();text('mic','等待授权…');
  function release(){
    clearTimeout(micTimer);
    for(const t of micStream?.getTracks()||[])t.stop();
    micStream=null;recorder=null;capturing=false;setControls();
    text('mic','● 用麦克风录一遍');$('mic').classList.remove('on');
  }
  try{
    micStream=await navigator.mediaDevices.getUserMedia({audio:true});
    const chunks=[],rec=recorder=new MediaRecorder(micStream);
    rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    rec.onstop=()=>{
      if(rec!==recorder)return;
      const type=rec.mimeType||'audio/webm';
      release();
      chooseRef(new File(chunks,'我的录音.'+(type.includes('mp4')?'m4a':'webm'),{type}));
    };
    rec.onerror=()=>{release();error('录音中断，请重新录制。')};
    rec.start();text('mic','● 录音中，点击停止');$('mic').classList.add('on');setControls();
    micTimer=setTimeout(()=>{if(rec.state==='recording')rec.stop()},9000);
  }catch(e){release();error('麦克风不可用。请检查浏览器权限，或选择文件。')}
};
window.addEventListener('pagehide',()=>{for(const t of micStream?.getTracks()||[])t.stop()});

// Word library. Local comments and selected excerpts never enter the bank payload.
function configSummary(lib){
  const own=lib.mode==='factory'?[]:lib.records.filter(e=>lib.enabled.includes(e.id)).map(e=>e.word);
  const base=lib.mode==='personal'?[]:lib.factory.filter(w=>lib.mode==='factory'||!lib.disabled.includes(w)&&!own.includes(w));
  return {own,base,count:own.length+base.length,summary:modes[lib.mode]+'　·　出厂 '+base.length+'　个人 '+own.length};
}
function setControls(){
  if(offline)return;
  const busy=status.busy||editing||sending||capturing||!library;
  const full=status.queued.length>=init.maxWaiting||!!status.word||!!status.receiving;
  const noWords=!library||!configSummary(library).count;
  const blocked=full||editing||sending||capturing||noWords;
  $('start').disabled=blocked||!chosen;
  text('start',full?'请等待当前任务':status.busy?'加入本机队列，三版识别':'开始三版识别');
  $('clear').disabled=$('file').disabled=sending;
  for(const b of $('oneClick').querySelectorAll('button'))b.disabled=blocked;
  for(const b of $('sampleList').querySelectorAll('button'))b.disabled=sending;
  for(const el of $('words').querySelectorAll('input,button,select'))el.disabled=busy;
  for(const b of $('factoryWords').children)b.disabled=busy||library?.mode!=='mixed';
  $('goHome').disabled=editing||sending||capturing;
  $('bookRefresh').disabled=$('findWord').disabled=editing||sending||capturing;
  $('saveLedger').disabled=busy||ledgerPending||!ledger?.rows.length;
  $('teach').disabled=busy||!reference||!validWord($('spelling').value.trim());
  if(capturing)$('mic').disabled=!recorder;
  $('reuse').disabled=editing||sending||capturing||!library;
  $('changeAndTry').disabled=$('reuse').disabled;
  $('retestNow').disabled=busy||!stagedRetest||noWords;
  show('retestBar',!!stagedRetest);
  if(stagedRetest&&library){
    text('retestName','待复测　'+stagedRetest.name);
    text('retestSettings','上次　'+describeBank(stagedRetest.bank)+'　→　这次　'+configSummary(library).summary);
  }
  for(const b of $('nav').children)b.disabled=editing||capturing||sending;
  $('manage').disabled=$('more').disabled=sending||capturing;
  $('selectPanel').setAttribute('aria-busy',String(sending));
}
function spellingInfo(){
  const word=$('spelling').value.trim();
  let tip='';
  if(word&&library){
    if(!validWord(word))tip='只能填写 1 至 8 个汉字、字母或数字。请移除空格和标点。';
    else if(library.records.some(r=>r.word===word))tip='已教过这个词。重新登记后启用新录音，保留旧版，可随时切回。';
    else if(library.factory.includes(word))tip='出厂词表中已有这个词。启用个人版本后，会优先用你的声音。';
  }
  text('replaceNote',tip);show('replaceNote',!!tip);setControls();
}
$('spelling').oninput=spellingInfo;
async function updateLibrary(change){
  if(status.busy||sending||editing||capturing||!library)return;
  editing=true;stopAll();setControls();error('');show('wordNotice',false);
  try{
    const updated=await api('/library',{rev:library.rev,...change});
    renderLibrary(updated);
  }catch(e){error(e.message)}
  finally{editing=false;setControls()}
}
async function listen(id,word){
  const ticket=++voiceTicket;
  try{
    const blob=await media('/voice/'+id);
    if(ticket!==voiceTicket||route!=='words')return;
    stopAll();clearMedia(listenRef);
    text('playing','已教原声　'+word);show('sampleBox',true);
    listenRef.src=URL.createObjectURL(blob);
    $('sampleBox').scrollIntoView({block:'nearest'});
    await listenRef.play();
  }catch(e){error(e.message)}
}
function versionNumbers(rows){
  const versions={};
  const grouped=new Map();
  for(const item of [...rows].reverse()){
    const v=(grouped.get(item.word)||0)+1;versions[item.id]=v;grouped.set(item.word,v);
  }
  return versions;
}
function renderEntries(){
  if(!library)return;
  const q=$('findWord').value.trim().toLowerCase();
  $('entries').replaceChildren();
  const rows=library.records,versions=versionNumbers(rows);
  for(const item of rows){
    if(q&&!(item.word+' '+item.note).toLowerCase().includes(q))continue;
    const row=node('div',null,'spread own'),info=node('div',null,'grow'),tools=node('div',null,'group');
    const selected=library.enabled.includes(item.id),paused=selected&&library.mode==='factory';
    const header=node('div',null,'group');
    header.append(node('b',item.word),chip('第 '+versions[item.id]+' 版'),
      chip(selected?(paused?'模式暂停':'生效中'):'已停用',selected&&!paused?'ok':''));
    info.append(header,node('small',when(item.created)+'　·　'+secs(item.duration)+(item.parent_pcm?'　·　截自已有录音':'')));
    if(item.note)info.append(node('p',item.note,'note'));
    tools.append(button('▶ 试听',()=>listen(item.id,item.word+' · '+when(item.created)),'tiny listen'),
      button('看核对',()=>focusLedger(item),'tiny checkWord'),
      button('重教',()=>{
        chooseRef(null);$('spelling').value=item.word;$('noteRef').value=item.note;
        spellingInfo();$('teaching').scrollIntoView({block:'start'});$('pickRef').focus({preventScroll:true});
      },'tiny reteach'),
      button(selected?'停用':'启用此版',()=>updateLibrary({op:'select',id:item.id,on:!selected}),'tiny select'));
    row.append(info,tools);$('entries').append(row);
  }
  if(!$('entries').children.length)$('entries').append(node('p',rows.length?'未找到匹配的词。':'还没有教过个人词。登记后可以在此试听、停用、重教和恢复旧版。','noData'));
  setControls();
}
$('findWord').oninput=renderEntries;
function renderLibrary(data){
  if(library&&library.rev>data.rev)return;
  const changed=library?.rev!==data.rev;
  library=data;
  const {own,base,count,summary}=configSummary(library),mixed=library.mode==='mixed';
  text('bankTitle','自动找词　·　'+count+' 词');
  text('bankSummary',count?summary:'当前没有启用的词，请先去词库中启用。');
  text('modeInfo',count?'当前生效　'+summary:'当前没有生效的词。可登记一个词，或选用出厂词库。');
  text('myCount',library.enabled.length+' / '+library.max_entries+' 个选中　·　共 '+library.records.length+' 个版本');
  for(const b of $('modeRow').children)b.setAttribute('aria-pressed',String(b.dataset.mode===library.mode));
  $('factoryWords').replaceChildren();
  for(const word of library.factory){
    const on=!library.disabled.includes(word),live=base.includes(word),mine=own.includes(word);
    const b=button((live?'✓ ':mine?'替 ':'− ')+word,()=>updateLibrary({op:'factory',word,on:!on}));
    b.setAttribute('aria-pressed',String(live));
    b.title=(mine?'当前使用个人版。':'')+(on?'停用':'启用')+'出厂词 '+word;
    if(mine&&mixed)b.textContent+=' · '+(on?'开':'关');
    $('factoryWords').append(b);
  }
  text('factoryHint',mixed?'点词切换出厂状态。✓ 生效，− 停用，替表示由个人版替代。停用个人版后，同名出厂词按这里的开关恢复。':'切到“出厂词与我的词”后可逐个停用。仅出厂模式使用完整的 64 词。');
  renderEntries();spellingInfo();
  if(changed&&$('ledger').open&&ledger)renderLedger();
}
for(const b of $('modeRow').children)b.onclick=()=>updateLibrary({op:'mode',value:b.dataset.mode});
$('factoryReset').onclick=()=>updateLibrary({op:'reset'});

// The ledger is derived in this browser from saved, verified sidecars only.
// Nothing here enters a recognition request or edits an archived report.
let ledger=null,ledgerTicket=0,ledgerTarget='',ledgerReturn='',ledgerPending=false;
const ledgerOpen=new Map();
const labelsByGroup=[
  ['来源与标注',{same:'示范同源',replayed:'自报复放',missing:'有项未标',unclear:'不确定'}],
  ['自报场景',{again:'登记人重说',changed:'换人',fresh:'新句',natural:'自然对话'}],
  ['自报词义',{correct:'说了且听对',errors:'漏听或听错',foil:'近音异义',confused:'近音错义'}]
];
const labelsForLedger=Object.assign({joint:'同句自报 · 换人自然对话，R08 听对目标词'},...labelsByGroup.map(([,names])=>names));
function byRecording(items){
  return new Set(items.map(x=>x.pcm_sha256)).size;
}
function ledgerFacts(items){
  // Exclude all copies, including unlabeled retests of self-reported replays.
  // A conjunction must hold on a single note. Repeated notes may disagree.
  const sameSources=new Set(items.filter(x=>x.same).map(x=>x.pcm_sha256));
  const training=new Set([...sameSources,...items.filter(x=>x.person==='原声复放').map(x=>x.pcm_sha256)]);
  const tags={all:items};
  for(const key in labelsForLedger)tags[key]=[];
  for(const row of items){
    const {person,scene,heard,meaning}=row;
    if(row.same)tags.same.push(row);
    if(person==='原声复放')tags.replayed.push(row);
    if(!person||!scene||!heard||!meaning)tags.missing.push(row);
    if(person==='身份不明'||scene==='来源不明'||heard==='听不清'||meaning==='无法判断')tags.unclear.push(row);
    if(training.has(row.pcm_sha256))continue;
    if(person==='同人重说')tags.again.push(row);
    if(person==='换人')tags.changed.push(row);
    if(scene==='新句')tags.fresh.push(row);
    if(scene==='自然对话')tags.natural.push(row);
    if(heard==='说了这个词'&&meaning==='意思正确'){
      tags.correct.push(row);
      if(person==='换人'&&scene==='自然对话')tags.joint.push(row);
    }
    if(['漏掉','误添','意思有误'].includes(meaning))tags.errors.push(row);
    if(heard==='近音异义'){
      tags.foil.push(row);
      if(meaning==='误添'||meaning==='意思有误')tags.confused.push(row);
    }
  }
  const counts=Object.fromEntries(Object.entries(tags).map(([k,v])=>[k,byRecording(v)]));
  return {counts,tags,training,sameSources};
}
function ledgerLabel(group){
  if(group.kind==='combined')return '同词合看';
  if(group.kind==='factory')return '出厂词';
  if(group.kind==='off')return '当时未启用';
  return group.current?'个人第 '+group.version+' 版':'个人版 · '+group.id.slice(-12);
}
function combinedLedger(word,blocks){
  const items=blocks.flatMap(g=>g.items).sort((a,b)=>b.run.localeCompare(a.run)||a.index-b.index);
  const names=new Map(blocks.map(g=>[g.id||g.kind,ledgerLabel(g)]));
  return {word,kind:'combined',key:word+'|combined',items,names,...ledgerFacts(items)};
}
function ledgerGroups(data){
  // Use the immutable snapshot's identifier, never today's selected version.
  const groups=new Map(),copies=new Map(),versions=versionNumbers(library?.records||[]);
  function find(word,kind,id){
    if(!groups.has(word))groups.set(word,new Map());
    const existing=groups.get(word),key=id||kind;
    if(!existing.has(key))existing.set(key,{word,kind,id,key:word+'|'+key,items:[]});
    return existing.get(key);
  }
  for(const r of library?.records||[]){
    const group=find(r.word,'personal',r.id);
    group.current=r;group.version=versions[r.id];
  }
  for(const row of data.rows){
    const kind=row.personal_id?'personal':row.factory?'factory':'off';
    find(row.word,kind,row.personal_id||'').items.push(row);
    copies.set(row.pcm_sha256,(copies.get(row.pcm_sha256)||0)+1);
  }
  const words=[];
  for(const [word,entries] of groups){
    const blocks=Array.from(entries.values());
    const items=blocks.flatMap(g=>g.items);
    for(const g of blocks)Object.assign(g,ledgerFacts(g.items));
    words.push({word,blocks,latest:items.reduce((a,x)=>a>x.run?a:x.run,''),audio:byRecording(items)});
  }
  words.sort((a,b)=>b.latest.localeCompare(a.latest));
  return {words,copies};
}
async function loadLedger(){
  if(offline)return;
  const ticket=++ledgerTicket;
  ledgerPending=true;setControls();
  if(!ledger)text('ledgerCounts','正在核对本机听记…');
  try{
    const data=await api('/ledger');
    if(ticket!==ledgerTicket)return;
    ledger=data;renderLedger();
  }catch(e){
    if(ticket!==ledgerTicket)return;
    ledger=null;$('ledgerRows').replaceChildren();text('ledgerCounts','暂时无法读取。请刷新后重试。');error(e.message);
  }finally{
    if(ticket===ledgerTicket){ledgerPending=false;setControls()}
  }
}
function focusLedger(item){
  $('ledgerSearch').value=item.word;$('ledgerKind').value='';
  $('ledgerMerge').checked=false;
  ledgerTarget=item.id;ledgerReturn='';
  $('ledgerRows').scrollTop=0;
  if($('ledger').open)loadLedger();else $('ledger').open=true;
  $('ledger').scrollIntoView({block:'start'});
}
function ledgerDetail(row,group,copies){
  const item=node('div',null,'spread ledgerRow'),info=node('div',null,'grow'),labels=node('div',null,'group');
  item.dataset.note=row.run+'-'+row.index;
  if(group.names)labels.append(chip(group.names.get(row.personal_id||(row.factory?'factory':'off')),'blue'));
  if(row.same)labels.append(chip('示范同源','caution'));
  else if(group.sameSources.has(row.pcm_sha256))labels.append(chip('另版与示范同源','caution'));
  else if(group.training.has(row.pcm_sha256)&&row.person!=='原声复放')labels.append(chip('同一录音有自报复放','caution'));
  for(const [key,title] of [['person','人物'],['scene','场景'],['heard','原声'],['meaning','词义']]){
    const value=row[key];
    labels.append(chip(value||title+'未标注',['误添','漏掉','意思有误'].includes(value)?'critical':''));
  }
  if(copies.get(row.pcm_sha256)>1)labels.append(chip('同份录音 · '+row.pcm_sha256.slice(0,8),'blue'));
  info.append(labels,node('p',row.name+'　·　第 '+(row.index+1)+' 段　'+fmt(row.start,true)+' – '+fmt(row.end,true),'note'));
  if(row.dialect)info.append(node('small',row.dialect));
  info.append(node('small',when(row.created)+'　·　'+(row.release||'发布版本未记录')+'　·　'+(row.policy_sha256?'策略 '+row.policy_sha256.slice(0,10):'策略未记录')));
  const hear=button('▶ 复听这句',()=>{
    ledgerReturn=item.dataset.note;
    load(row.run,row.index);
  },'tiny hearReview');
  hear.setAttribute('aria-label','复听这句 '+row.name+' 第 '+(row.index+1)+' 段');
  item.append(info,hear);return item;
}
function ledgerVersion(group,copies){
  const {kind,id,key,items,counts,tags,current}=group;
  const panel=node('div',null,'ledgerVersion'),head=node('div',null,'spread'),name=node('div',null,'group'),tools=node('div',null,'group');
  panel.dataset.version=id||kind;
  const title=ledgerLabel(group);
  name.append(node('b',title));
  if(current){
    if(library.enabled.includes(id)&&library.mode!=='factory')name.append(chip('当前生效','ok'));
    tools.append(button('听示范',()=>listen(id,group.word+' · '+title),'tiny'));
  }
  name.append(node('small',items.length?counts.all+' 份录音 · '+items.length+' 条听记':'未标注 · 暂无目标词听记'));
  head.append(name,tools);panel.append(head);
  if(!items.length)return panel;
  const details=node('div',null,'ledgerDetails'),metrics=node('div',null,'ledgerMetrics');
  const all=button('全部听记',()=>toggle('all'),'tiny showAllNotes');
  tools.append(all);
  const buttons={all};
  // A correction can legitimately remove this note from its old filter.
  const returning=ledgerReturn&&items.find(r=>r.run+'-'+r.index===ledgerReturn);
  if(returning&&!tags[ledgerOpen.get(key)]?.includes(returning))ledgerOpen.set(key,'all');
  function toggle(which){
    if(ledgerOpen.get(key)===which)ledgerOpen.delete(key);else ledgerOpen.set(key,which);
    update();
    if(!details.hidden&&!onScreen(details.firstElementChild))details.firstElementChild.scrollIntoView({block:'nearest'});
  }
  function update(){
    const which=ledgerOpen.get(key),rows=tags[which]||[];
    for(const [k,b] of Object.entries(buttons))b.setAttribute('aria-pressed',String(k===which&&!!rows.length));
    all.textContent=which==='all'&&rows.length?'收起听记':'全部听记';
    details.replaceChildren();details.hidden=!rows.length;
    if(!rows.length)return;
    const top=node('div',null,'spread');
    top.append(node('b',title+'　·　'+(labelsForLedger[which]||'全部听记')+'　'+counts[which]+' 份录音 · '+rows.length+' 条听记'),
      button('收起',()=>toggle(which),'tiny plain'));
    details.append(top);
    for(const row of rows)details.append(ledgerDetail(row,group,copies));
  }
  for(const [heading,names] of labelsByGroup){
    const line=node('div',null,'ledgerMetricRow');
    line.append(node('span',heading));
    for(const [k,label] of Object.entries(names)){
      const metric=counts[k]?button('',()=>toggle(k),'ledgerMetric'):node('span',null,'ledgerMetric empty');
      metric.dataset.metric=k;
      metric.append(node('span',label),node('b',counts[k]));
      if(counts[k])buttons[k]=metric;
      line.append(metric);
    }
    metrics.append(line);
  }
  const joint=counts.joint?button('',()=>toggle('joint'),'ledgerJoint'):node('small',null,'ledgerJoint');
  joint.append(node('span',labelsForLedger.joint),node('b',counts.joint+' 份'+(counts.joint?'　→':'')));
  if(counts.joint)buttons.joint=joint;
  panel.append(metrics,joint);
  const modelIds=new Set(items.map(x=>JSON.stringify([x.release,x.policy_sha256])));
  const unknown=items.some(x=>!x.release||!x.policy_sha256);
  if(modelIds.size>1||unknown)panel.append(node('small',unknown?'部分发布信息未记录，请分别查看原报告。':'涉及多种发布版本或策略，请分别核对原报告。','ledgerWarning'));
  panel.append(details);update();return panel;
}
function renderLedger(){
  if(!ledger)return;
  const q=$('ledgerSearch').value.trim().toLowerCase(),kind=$('ledgerKind').value,merged=$('ledgerMerge').checked;
  const {words,copies}=ledgerGroups(ledger),container=$('ledgerRows');
  const seen=new Set(),fragment=document.createDocumentFragment();
  let nWords=0,nNotes=0,target=null;
  for(const {word,blocks} of words){
    if(!word.toLowerCase().includes(q))continue;
    const filtered=blocks.filter(g=>!kind||g.kind===kind);
    if(!filtered.length)continue;
    const items=filtered.flatMap(g=>g.items);
    for(const item of items)seen.add(item.pcm_sha256);
    nWords++;nNotes+=items.length;
    const group=node('section',null,'ledgerWord'),top=node('div',null,'spread');
    group.dataset.word=word;
    top.append(node('h3',word),node('small',byRecording(items)+' 份录音 · '+filtered.length+' 种词条设置'));
    group.append(top);
    for(const g of merged&&filtered.length>1?[combinedLedger(word,filtered)]:filtered){
      const panel=ledgerVersion(g,copies);
      if(ledgerTarget&&g.id===ledgerTarget)target=panel;
      group.append(panel);
    }
    fragment.append(group);
  }
  if(!nWords)fragment.append(node('p',q||kind?'没有符合筛选条件的记录。':'在报告里填入目标词并保存听记。教过但尚未核对的个人词也会在这里列出。','noData'));
  container.replaceChildren(fragment);
  text('ledgerCounts',nWords+' 个词　·　'+seen.size+' 份不同录音　·　'+nNotes+' 条听记'+(ledger.missing?'　另有 '+ledger.missing+' 份档案无法核对。':''));
  show('ledgerLegend',!!nNotes);show('ledgerScope',!!nNotes&&merged);setControls();
  if(route==='words'&&$('ledger').open){
    if(ledgerReturn)target=Array.from(container.querySelectorAll('.ledgerRow')).find(x=>x.dataset.note===ledgerReturn)||target;
    if(target){
      target.classList.add('ledgerSelected');
      target.scrollIntoView({block:'nearest'});
    }
    if(target||!ledgerTarget)ledgerReturn=ledgerTarget='';
  }
}
function filterLedger(){
  ledgerReturn=ledgerTarget='';$('ledgerRows').scrollTop=0;renderLedger();
}
$('ledger').ontoggle=()=>{if($('ledger').open)loadLedger()};
$('ledgerSearch').oninput=$('ledgerKind').onchange=$('ledgerMerge').onchange=filterLedger;
$('ledgerReset').onclick=()=>{$('ledgerSearch').value=$('ledgerKind').value='';$('ledgerMerge').checked=false;filterLedger()};
$('saveLedger').onclick=()=>{
  if(!ledger||ledgerPending)return;
  const {words}=ledgerGroups(ledger);
  const summary=words.filter(w=>w.audio).map(w=>({
    word:w.word,recordings:w.audio,combined:combinedLedger(w.word,w.blocks).counts,versions:w.blocks.filter(g=>g.items.length).map(g=>({
      kind:g.kind,personal_id:g.id||null,notes:g.items.length,recordings:g.counts
    }))
  }));
  exportJSON('天台话-本机词义核对.json',{...ledger,summary,labels:{all:'全部录音',...labelsForLedger},
    scope:'用户填写。按词、当时词条及采样指纹去重，各项可重叠。示范同源和自报复放不列入场景与词义统计。未独立复核。'});
};

// The scene label and source filename are only used in this browser.
let sampleKind='listen';
function renderDemos(){
  const previous=$('demoRef').value;
  $('demoRef').replaceChildren(new Option('也可选择本机示范录音',''));
  $('sampleList').replaceChildren();$('oneClick').replaceChildren();
  let n=0;
  for(const demo of allDemos){
    if(demo.support){
      const opt=new Option(demo.support+' · '+demo.name,demo.id);opt.dataset.name=demo.name;
      $('demoRef').append(opt);continue;
    }
    async function useExample(instant){
      if(sending||capturing||editing)return;
      const ticket=++queryTicket;
      try{
        const blob=await media('/demo/'+demo.id);
        if(ticket!==queryTicket||route!=='home'||sending)return;
        select(new File([blob],demo.name,{type:'audio/wav'}),demo.id);
        if(instant)send(false);
        else{
          if(!onScreen($('localPlayer')))$('localPlayer').scrollIntoView({block:'center'});
          try{await player.play()}catch(e){if(e.name!=='AbortError')text('previewStatus','请点击播放器试听。')}
        }
      }catch(e){error(e.message)}
    }
    const b=button('',()=>useExample(false));
    b.dataset.id=demo.id;b.classList.toggle('chosen',checkedId===demo.id);
    const index=String(++n).padStart(2,'0');
    b.append(node('span','▶','miniPlay'),node('span','录音 '+index,'grow'),node('span',secs(demo.duration),'seconds'));
    $('sampleList').append(b);
    if(demo.scene){
      const action=button('',()=>useExample(true)),label=node('span',demo.scene,'grow');
      label.append(node('small',demo.name+'　·　'+secs(demo.duration)));
      action.append(label,node('span','立即识别 →','submitLabel'));
      $('oneClick').append(action);
    }
  }
  $('demoRef').value=previous;
  show('demoRef',$('demoRef').options.length>1);
  for(const id of ['sampleList','oneClick'])if(!$(id).children.length){
    $(id).append(node('p','未找到本机样例。请上传获准处理的录音。','noData'));
  }
  setControls();
}
const onScreen=el=>{const b=el.getBoundingClientRect();return b.top>=0&&b.bottom<=innerHeight};
for(const b of $('sampleMode').children)b.onclick=()=>{
  sampleKind=b.dataset.kind;
  for(const other of $('sampleMode').children)other.setAttribute('aria-pressed',String(b===other));
  const preview=sampleKind==='listen';
  show('sampleList',preview);show('oneClick',!preview);
  text('previewHelp',preview?'点击先在本机预听。旧例只供回听。':'点击场景会直接提交样例与生效词库到 AutoDL。');
};
function renderHistory(){
  const q=$('findHistory').value.trim().toLowerCase(),copies=new Map();
  for(const h of historyRows)copies.set(h.pcm_sha256,1+(copies.get(h.pcm_sha256)||0));
  function make(h){
    const row=button('',()=>load(h.run),'record');
    const left=node('div',null,'grow'),top=node('div',null,'group');
    top.append(node('strong',h.name));
    if(!h.complete)top.append(chip('部分未完成','caution'));
    if(h.reviewed)top.append(chip('有听记','ok'));
    const count=copies.get(h.pcm_sha256);
    if(count>1)top.append(chip('同音频 '+count+' 次','blue'));
    left.append(top,node('small',when(h.created)+'　·　'+fmt(h.duration,true)+'　·　出厂 '+h.factory_count+'　个人 '+h.private_count+(h.release?'　·　'+h.release:'')));
    row.append(left,node('span','回听 →','action'));return row;
  }
  $('recentList').replaceChildren(...historyRows.slice(0,3).map(make));
  show('recent',!!historyRows.length);
  const matching=historyRows.filter(h=>(h.name+' '+when(h.created)+' '+(h.release||'')+' '+(h.policy_sha256||'')).toLowerCase().includes(q));
  $('historyList').replaceChildren(...matching.map(make));
  if(!matching.length)$('historyList').append(node('p',historyRows.length?'没有匹配记录。':'没有历史记录。完成第一次识别后，可以在这里打开报告。','noData'));
  text('historyCount','显示 '+matching.length+' / '+historyRows.length+' 份报告');
  if(entry)configureReplay();
}
$('findHistory').oninput=renderHistory;
async function refreshIndex(){
  if(offline)return;
  const ticket=++indexTicket;
  const data=await api('/index');
  if(ticket!==indexTicket)return;
  historyRows=data.history;allDemos=data.demos;
  renderLibrary(data.library);renderDemos();renderHistory();
  if(entry&&$('matches').open===false)showMatches();
  if($('ledger').open&&route==='words')await loadLedger();
}

// A visible FIFO separates local requests from the existing GPU queue.
const phases={receive:'接收文件',queue:'等待本机任务',convert:'转换录音',identity:'核对项目实例',
  transfer:'向 AutoDL 传输',gpu:'已上传，正在排队或识别',verify:'校验结果',save:'保存本机档案'};
let runStart=0,pollTimer=0,pollSerial=0,trackedId='',lastNotice='',initial=true;
const watched=new Set(),doneIds=new Set();
function addNotice(job){
  const line=node('div',null,'spread'+(job.phase==='error'?' failed':''));
  const msg=job.phase==='error'?job.message:job.phase==='cancelled'?'已取消，未上传。':'已完成'+(job.warning?' · '+job.warning:'');
  const tools=node('div',null,'group');
  if(job.phase==='done'&&!job.word)tools.append(button('打开回听',()=>{line.remove();load(job.id)},'tiny'));
  tools.append(button('收起',()=>{line.remove();show('finished',!!$('finished').children.length)},'plain'));
  line.append(node('span',job.name+'　'+msg),tools);
  $('finished').prepend(line);show('finished',true);
}
function queueView(){
  setControls();
  if(sending)return;
  show('progress',status.busy);
  if(!status.busy)return;
  runStart=status.start*1000;
  text('task',phases[status.phase]||'处理录音');
  $('meter').removeAttribute('value');
  text('stage',(status.name||'')+'　·　请保留启动窗口。'+(status.word?'登记完成后会更新词库。':'本机另有 '+status.queued.length+' 份排队。完成后自动存档。'));
  $('pending').replaceChildren();
  for(const [i,item] of status.queued.entries()){
    const row=node('div',null,'spread');
    row.append(node('span','等待 '+(i+1)+'　'+item.name),button('取消排队',async()=>{
      try{await api('/cancel',{id:item.id});poll()}catch(e){error(e.message)}
    },'tiny'));
    $('pending').append(row);
  }
}
async function poll(){
  clearTimeout(pollTimer);
  const tick=++pollSerial;
  try{
    const state=await api('/status');
    if(tick!==pollSerial)return;
    status=state;
    if(initial){
      for(const job of state.recent)if(!watched.has(job.id))doneIds.add(job.id);
      if(state.busy&&state.id&&route!=='detail')trackedId=state.id;
      initial=false;
    }
    if(state.busy&&state.id)watched.add(state.id);
    for(const item of state.queued)watched.add(item.id);
    queueView();
    const fresh=state.recent.filter(j=>!doneIds.has(j.id)&&watched.has(j.id));
    if(fresh.length){
      await refreshIndex();
      if(tick!==pollSerial)return;
      for(const item of fresh.reverse()){
        doneIds.add(item.id);
        watched.delete(item.id);
        const mine=trackedId===item.id;
        if(mine)trackedId='';
        if(item.phase==='error'&&mine){error(item.message);continue}
        if(item.phase==='done'&&item.word&&mine&&route!=='detail'){
          if(route!=='words')navigate('words');
          chooseRef(null);$('spelling').value='';$('noteRef').value='';$('findWord').value='';
          renderEntries();spellingInfo();
          show('wordNotice',true);
          text('wordNotice','已登记“'+item.word+'”。可在下方试听，或换一份自然对话检验。'+(item.warning||''));
          $('wordNotice').scrollIntoView({block:'nearest'});
          continue;
        }
        if(item.phase==='done'&&!item.word&&mine&&route==='home'&&!chosen&&!sending&&!state.busy){
          await load(item.id);continue;
        }
        addNotice(item);
      }
    }
    if(lastNotice&&$('alert').textContent===lastNotice)error('');
    lastNotice='';
  }catch(e){
    lastNotice=e.message.includes('仅限本机')?e.message:'暂时无法联系本机服务。请检查启动窗口。已提交的任务可能仍在运行。';
    if($('alert').textContent!==lastNotice)error(lastNotice);
  }
  if(tick===pollSerial)pollTimer=setTimeout(poll,status.busy||watched.size?800:6000);
}
setInterval(()=>{if(sending||status.busy)text('taskClock','已用 '+fmt(Math.max(0,(Date.now()-runStart)/1000)))},500);
function send(teaching){
  const file=teaching?reference:chosen,word=$('spelling').value.trim();
  if(!file||!library||sending||editing||capturing||teaching&&(!validWord(word)||status.busy))return;
  stopAll();sending=true;error('');show('wordNotice',false);setControls();
  show('progress',true);runStart=Date.now();text('taskClock','已用 00:00');
  text('task','本机接收录音');text('stage',file.name);$('meter').value=0;
  if(!onScreen($('progress')))$('progress').scrollIntoView({block:'center'});
  const xhr=new XMLHttpRequest();
  xhr.open('POST',teaching?'/teach':'/run');xhr.responseType='json';
  xhr.setRequestHeader('X-Session',init.token);
  xhr.setRequestHeader('X-Library',String(library.rev));
  xhr.setRequestHeader('X-Name',encodeURIComponent(file.name.toWellFormed()));
  if(teaching){
    xhr.setRequestHeader('X-Word',encodeURIComponent(word));
    xhr.setRequestHeader('X-Local-Note',encodeURIComponent($('noteRef').value.trim().toWellFormed()));
    if(origin)xhr.setRequestHeader('X-Clip',origin);
  }
  xhr.upload.onprogress=e=>{
    if(e.lengthComputable){
      $('meter').value=e.loaded*100/e.total;
      text('task','本机接收录音 · '+Math.floor($('meter').value)+'%');
    }
  };
  xhr.onload=()=>{
    sending=false;
    if(xhr.status!==202){queueView();error(xhr.response?.error||'本机无法接收文件。');return}
    trackedId=xhr.response.id;watched.add(trackedId);doneIds.delete(trackedId);
    if(!teaching){
      if(selectedRetest)linkedRuns.set(trackedId,selectedRetest.run);
      stagedRetest=null;select(null);
    }
    status={...status,busy:true,phase:'receive',start:runStart/1000,name:file.name,word:teaching?word:''};
    queueView();poll();
  };
  xhr.onerror=()=>{sending=false;queueView();error('无法连接本机服务，请检查启动窗口。')};
  xhr.send(file);
}
$('start').onclick=()=>send(false);
$('teach').onclick=()=>send(true);

// All report audio comes from the same converted 16 kHz mono PCM used in inference.
const canvas=$('wave'),ctx=canvas.getContext('2d');
let reportBlob=null,peaks=[],low=null,high=null,repeating=false,stopAt=Infinity;
let active=-1,selected=-1,dragging=false,frame=0;
let views=[],hitEngine='R08',hitBank='all',hitBasis='all',hitSegment=-1,view='all',search='',prior=null;
const total=()=>Number.isFinite(audio.duration)&&audio.duration>0?audio.duration:entry?.meta.duration||1;
function paint(){
  if(!entry||$('detail').hidden)return;
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(2,devicePixelRatio||1);
  if(!w||!h)return;
  if(canvas.width!==Math.round(dpr*w)||canvas.height!==Math.round(dpr*h)){
    canvas.width=Math.round(dpr*w);canvas.height=Math.round(dpr*h);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const ratio=audio.currentTime/total(),n=Math.floor(w/4),middle=h/2;
  if(low!=null){
    ctx.fillStyle='#e4cf8335';ctx.fillRect(w*low/total(),0,Math.max(2,w*((high??low)-low)/total()),h);
  }
  for(let i=0;i<n;i++){
    const amp=1.45+Math.pow(peaks[Math.floor(i*peaks.length/n)]||0,.7)*(middle-6);
    ctx.fillStyle=i/n<=ratio?'#d4f5cf':'#80b2a1';ctx.fillRect(i*4,middle-amp,2.55,2*amp);
  }
  ctx.fillStyle='#f9d498';ctx.fillRect(Math.max(0,ratio*w-1),0,2.25,h);
  canvas.setAttribute('aria-valuenow',String(Math.round(ratio*100)));
  canvas.setAttribute('aria-valuetext',fmt(audio.currentTime,true));
}
function sync(){
  if(!entry)return;
  if(!audio.paused&&audio.currentTime>=stopAt){
    if(repeating&&audio.currentTime>=high){audio.currentTime=low}
    else{audio.pause();stopAt=Infinity}
  }
  let now=active;
  if(!views[now]||audio.currentTime<views[now].s.start||audio.currentTime>=views[now].s.end)
    now=views.findIndex(v=>audio.currentTime>=v.s.start&&audio.currentTime<v.s.end);
  if(now!==active){
    views[active]?.el.classList.remove('active');views[now]?.el.classList.add('active');active=now;
  }
  text('position',fmt(audio.currentTime)+' / '+fmt(total()));paint();
}
function pulse(){if(!audio.paused){sync();frame=requestAnimationFrame(pulse)}}
function setTime(seconds){if(Number.isFinite(seconds)){audio.currentTime=Math.max(0,Math.min(seconds,total()));sync()}}
function play(a=null,b=Infinity){
  stopAt=b;if(a!=null)setTime(a);
  audio.playbackRate=Number($('speed').value);
  audio.play().catch(e=>{if(e.name!=='AbortError')error('无法播放，请检查报告目录中的 audio.wav。')});
}
function toggle(){
  if(!audio.paused)return audio.pause();
  if(audio.ended||audio.currentTime>=stopAt-.025)stopAt=Infinity;
  play(null,stopAt);
}
function markStatus(){
  const valid=low!=null&&high!=null&&high-low>.05;
  if(!valid)repeating=false;
  const range=low==null?'在波形上定位起止点':fmt(low,true)+' – '+(valid?fmt(high,true):'请设终点');
  text('limits',range+(valid?'　'+secs(high-low):''));
  $('repeat').disabled=!valid;$('repeat').setAttribute('aria-pressed',String(repeating));
  text('repeat',repeating?'停止循环':'循环播放');
  $('clip').disabled=!valid||high-low<.19999||high-low>10.00001||!reportBlob;
  paint();
}
function mark(a=null,b=null){low=a;high=b;repeating=false;stopAt=Infinity;markStatus()}
function hear(i,a,b,extra=0){
  selected=i;mark(a,b);play(Math.max(0,a-extra),Math.min(total(),b+extra));
}
function hearRow(i,extra=0){const s=views[i].s;hear(i,s.start,s.end,extra)}
audio.onplay=()=>{text('play','Ⅱ');cancelAnimationFrame(frame);frame=requestAnimationFrame(pulse)};
audio.onpause=()=>{text('play','▶');cancelAnimationFrame(frame);sync()};
audio.onended=()=>{if(repeating)play(low,high);else{stopAt=Infinity;sync()}};
audio.ontimeupdate=audio.onloadedmetadata=sync;
audio.onerror=()=>{if(entry&&audio.getAttribute('src'))error('原声无法读取。离线回听需要同目录下的 audio.wav。')};
window.addEventListener('resize',paint);
const jump=e=>{
  repeating=false;stopAt=Infinity;markStatus();
  setTime((e.clientX-canvas.getBoundingClientRect().left)*total()/canvas.clientWidth);
};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);dragging=true;jump(e)};
canvas.onpointermove=e=>{if(dragging)jump(e)};
canvas.onpointerup=canvas.onpointercancel=()=>dragging=false;
$('play').onclick=toggle;
$('speed').onchange=()=>audio.playbackRate=Number($('speed').value);
$('locate').onclick=()=>goTo(active>=0?active:Math.max(0,views.length-1));
$('loopShow').onclick=()=>{
  const open=$('loopbar').hidden;
  show('loopbar',open);$('loopShow').setAttribute('aria-expanded',String(open));
  if(!open){repeating=false;stopAt=Infinity}
  markStatus();
};
$('markA').onclick=()=>mark(audio.currentTime,high>audio.currentTime+.05?high:null);
$('markB').onclick=()=>mark(low??0,audio.currentTime);
$('repeat').onclick=()=>{
  repeating=!repeating;markStatus();
  if(repeating)play(low,high);else stopAt=Infinity;
};
$('clearRange').onclick=()=>mark();
document.addEventListener('keydown',e=>{
  if(!entry||$('detail').hidden||$('guide').open||e.metaKey||e.ctrlKey||e.altKey||
     e.target.closest('input,textarea,select,button,summary,a,audio,dialog'))return;
  if(e.code==='Space'){e.preventDefault();toggle()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();repeating=false;stopAt=Infinity;markStatus();setTime(audio.currentTime+(e.key==='ArrowLeft'?-3:3));
  }
});
async function cutWav(blob,first,last){
  // No browser resampling. Skip RIFF metadata and copy exact PCM frames.
  const buf=await blob.slice(0,65536).arrayBuffer(),src=new DataView(buf);
  let pos=12;
  while(pos+8<=buf.byteLength&&src.getUint32(pos)!==0x64617461){
    const n=src.getUint32(pos+4,true);pos+=8+n+(n&1);
  }
  if(pos+8>buf.byteLength||first<0||last*2>src.getUint32(pos+4,true))throw Error('无法定位所选片段。');
  const header=new DataView(new ArrayBuffer(44)),bytes=(last-first)*2;
  header.setUint32(0,0x52494646);header.setUint32(4,36+bytes,true);
  header.setUint32(8,0x57415645);header.setUint32(12,0x666d7420);
  header.setUint32(16,16,true);header.setUint16(20,1,true);header.setUint16(22,1,true);
  header.setUint32(24,16000,true);header.setUint32(28,32000,true);
  header.setUint16(32,2,true);header.setUint16(34,16,true);header.setUint32(36,0x64617461);header.setUint32(40,bytes,true);
  return new File([header,blob.slice(pos+8+first*2,pos+8+last*2)],'选段.wav',{type:'audio/wav'});
}
$('clip').onclick=async()=>{
  if(!reportBlob||low==null||high==null)return;
  const first=Math.round(low*16000),last=Math.round(high*16000),report=entry;
  if(last-first<3200||last-first>160000)return error('请选取 0.2 至 10 秒的一声词音。');
  try{
    const wordAudio=await cutWav(reportBlob,first,last);
    if(entry!==report||!navigate('words'))return;
    stagedRetest=report.meta;
    $('spelling').value='';$('noteRef').value='';
    chooseRef(wordAudio,'',report.meta.run+'/'+first+'/'+last);
    spellingInfo();$('spelling').focus();
  }catch(e){error(e.message)}
};
$('reuse').onclick=()=>{
  const report=entry,blob=reportBlob;
  if(!report||!blob||!navigate('home'))return;
  stagedRetest=report.meta;
  select(new File([blob],report.meta.name.replace(/\.[^.]*$/,'')+'.wav',{type:'audio/wav'}),'',report.meta);
};
$('changeAndTry').onclick=()=>{
  const target=entry?.meta;
  if(!target||!navigate('words'))return;
  stagedRetest=target;setControls();
};
$('skipRetest').onclick=()=>{
  if(selectedRetest===stagedRetest)selectedRetest=null;
  stagedRetest=null;setControls();
};
$('retestNow').onclick=async()=>{
  const target=stagedRetest;
  if(!target||$('retestNow').disabled||!reportId.test(target.run))return;
  const rev=library.rev;
  editing=true;setControls();error('');
  try{
    const blob=await media('/audio/'+target.run);
    if(target!==stagedRetest||route!=='words'||rev!==library.rev||status.busy){
      error('任务或词库已变化，请检查当前设置后重试。');return;
    }
    editing=false;
    if(!navigate('home'))return;
    select(new File([blob],target.name.replace(/\.[^.]*$/,'')+'.wav',{type:'audio/wav'}),'',target);
    send(false);
  }catch(e){error(e.message)}
  finally{editing=false;setControls()}
};
function releaseReport(){
  entry=null;views=[];notes=[];draft=false;active=selected=-1;reportBlob=null;prior=null;
  clearMedia($('trainingClip'));show('matchVoice',false);
  clearMedia(audio);$('cards').replaceChildren();$('matchList').replaceChildren();
}
async function load(id,jumpTo=null){
  if(!reportId.test(id)||offline)return;
  const ticket=++reportTicket;
  try{
    stopAll();error('');
    const [result,blob]=await Promise.all([api('/result/'+id),media('/audio/'+id)]);
    if(ticket!==reportTicket||!navigate('detail'))return;
    openReport(result,blob);
    history.replaceState(null,'','#report='+id);
    if(jumpTo!=null&&views[jumpTo]){
      $('back').dataset.fromLedger='yes';text('back','返回核对记录');
      goTo(jumpTo);hearRow(jumpTo);
    }
  }catch(e){error(e.message)}
}
function describeBank(bank){
  return modes[bank.mode]+'　·　出厂 '+bank.factory_words.length+'　个人 '+bank.entries.length;
}
function openReport(result,blob){
  stopAll();clearMedia(audio);
  delete $('back').dataset.fromLedger;text('back','返回');
  clearMedia($('trainingClip'));show('matchVoice',false);
  entry=result;reportBlob=blob;route='detail';show('home',false);show('detail',true);
  draft=false;active=selected=-1;view='all';search='';hitEngine='R08';hitBank='all';hitBasis='all';hitSegment=-1;
  stagedRetest=null;
  $('listenFirstHits').checked=$('first').checked;
  const m=result.meta;
  clearRepeat();$('repeatChoice').replaceChildren();$('repeatChanged').checked=false;
  reviewRev=result.review?.rev||0;
  notes=result.review?.notes.map(n=>({...n}))||result.rows.map(s=>blank(s));
  for(const k of ['q','hitSearch'])$(k).value='';
  for(const k of ['matches','transcript','repeatCompare'])$(k).open=false;
  show('stats',false);$('showStats').setAttribute('aria-expanded','false');text('showStats','本次运行详情 ▾');
  show('loopbar',false);$('loopShow').setAttribute('aria-expanded','false');
  text('title',m.name);text('date',when(m.created)+'　/　'+result.version+(result.release?'　/　'+result.release:''));
  text('reportSummary',fmt(m.duration,true)+' 录音　·　'+entry.rows.length+' 个句段　·　'+describeBank(m.bank));
  text('reviewNote',reviewRev?'已载入这次保存的本机听记。':offline?'离线修改只在此页，请在关闭前导出。':'听记可另存本机。原稿保持不变，听记不会发送给模型。');
  showRunInfo();
  const maxPeak=Math.max(1,...m.peaks);
  peaks=m.peaks.map(x=>x/maxPeak);
  views=[];$('cards').replaceChildren();
  views=entry.rows.map(makeCard);
  applyFilter();blindLabel();fullText();
  audio.src=blob?URL.createObjectURL(blob):'audio.wav';audio.load();mark();sync();
  showMatches();configureReplay();
  if(!$('first').checked)$('matches').open=true;
  window.scrollTo(0,0);
}
function showRunInfo(){
  const m=entry.meta,lines=['R08 发布版本　'+(entry.release||'未记录'),'策略 SHA-256　'+(entry.policy_sha256||'未记录')];
  for(const [label,prefix] of [['V5.1 保护版','old'],['R07','r07'],['R08','new']]){
    const time=entry[prefix+'_sec'],calls=entry[prefix+'_calls'],decodes=entry[prefix+'_decodes'],values=[];
    if(Number.isFinite(time))values.push(secs(time));
    if(Number.isFinite(calls))values.push('编码 '+calls+' 次');
    if(Number.isFinite(decodes))values.push('解码 '+decodes+' 次');
    if(values.length)lines.push(label+'　'+values.join('　/　'));
  }
  const timing=['本机接收与排队 '+secs(m.queue_sec),'开始处理至结果返回 '+secs(m.wall)];
  if(Number.isFinite(entry.elapsed))timing.push('实例三版合计 '+secs(entry.elapsed));
  if(Number.isFinite(entry.peak_mib))timing.push('对比进程峰值 '+(entry.peak_mib/1024).toFixed(2)+' GiB');
  lines.push(timing.join('　·　'),'单次体验含排队、加载和传输。显存为整个进程的峰值。','音频指纹　'+m.audio_sha256);
  text('stats',lines.join('\n'));
  const warnings=[entry.complete?'':'有句段未完整识别，请核对原声。',m.warning,entry.review_error,entry.gloss_warning,
    m.channel?'双声道合并时声音几乎抵消，三版已改用第 '+m.channel+' 声道。':''];
  if(m.bank.entries.some(e=>[e.pcm_sha256,e.parent_pcm].includes(m.pcm_sha256)))
    warnings.push('这份原声与当时的个人示范同源。复测可以核对登记，不能据此判断换人或换语境的效果。');
  const warning=warnings.filter(Boolean).join(' ');
  text('warning',warning);show('warning',!!warning);
}
$('showStats').onclick=()=>{
  const open=$('stats').hidden;show('stats',open);
  $('showStats').setAttribute('aria-expanded',String(open));text('showStats','本次运行详情 '+(open?'▴':'▾'));
};

// Word evidence is separate from the literal transcript; hits can overlap.
// A private definition belongs to one historical enrollment version. Never
// backfill an old report from the active word library or put it in a transcript.
function closeGlosses(scope){
  for(const b of scope.querySelectorAll('.glossToggle[aria-expanded=true]'))b.closeGloss();
}
function offerGloss(buttons,content,record,segment=false){
  if(!record||!entry.gloss_ids?.includes(record.id)||!reportId.test(record.id))return;
  const current=entry,box=node('div',null,'glossBox'),word=record.word;
  const label=segment?'「'+word+'」登记释义':'查看登记释义';
  const open=button(label,toggle,'tiny glossToggle '+(segment?'segmentGloss':'hitGloss'));
  let tick=0;
  box.hidden=true;box.setAttribute('aria-live','polite');
  open.setAttribute('aria-expanded','false');
  open.closeGloss=()=>{
    ++tick;box.hidden=true;box.replaceChildren();
    open.textContent=label;open.setAttribute('aria-expanded','false');
  };
  async function toggle(){
    if(open.getAttribute('aria-expanded')==='true')return open.closeGloss();
    const turn=++tick;
    open.setAttribute('aria-expanded','true');open.textContent='收起释义';
    try{
      const value=offline?init.glossary?.[record.id]:(await api('/gloss/'+current.meta.run+'/'+record.id)).note;
      if(turn!==tick||entry!==current||!open.isConnected)return;
      if(open.closest('[hidden]')||!segment&&!$('matches').open)return open.closeGloss();
      if(typeof value!=='string'||!value||value.length>100)throw Error('本次登记释义未通过核对。');
      box.replaceChildren(node('b','「'+word+'」登记释义 · 你的原话'),node('p',value,'glossText'),
        node('small','仅供对照。备注未参与远端识别，不能据此判定模型理解了词义。'));
      box.hidden=false;box.scrollIntoView({block:'nearest'});
    }catch(e){
      if(turn===tick&&entry===current&&open.isConnected){open.closeGloss();error(e.message)}
    }
  }
  buttons.append(open);content.append(box);
}
$('matches').ontoggle=()=>{if(!$('matches').open)closeGlosses($('matches'))};
function conflict(hit){return !!hit.alternative||/近音分歧|近音冲突/.test(hit.reason||'')}
const pairs=()=>[['R08',entry.hits],['R07',entry.r07_hits]];
const literal=(s,w)=>s.toLowerCase().includes(w.toLowerCase());
function supportLabel(hit){
  // Scores originate in different heads. Only the model's own explicit
  // acoustic observations are paraphrased, never thresholds on the score.
  const why=hit.reason||'';
  if(hit.source==='登记音复现')return ['登记原音复现','blue'];
  if(hit.source==='只按登记音')return ['仅有相似音段','blue'];
  if(/示范音不支持|登记音不支持/.test(why))return ['登记音不支持','caution'];
  if(/登记音弱|登记音在此处支持弱|登记音支持弱/.test(why))return ['登记音支持弱','caution'];
  if(/声音有限|登记音支持有限/.test(why))return ['登记音支持有限','caution'];
  if(/声音强|登记音支持强/.test(why))return ['登记音支持强','ok'];
  if(/登记音与位置相近/.test(why))return ['登记音与位置相近',''];
  return null;
}
function resetHits(){
  hitBank='all';hitBasis='all';hitSegment=-1;$('hitSearch').value='';
  showMatches();
}
function showMatches(){
  const bank=entry.meta.bank,personal=bank.entries.map(r=>r.word);
  const hits=hitEngine==='R08'?entry.hits:entry.r07_hits;
  const blind=$('listenFirstHits').checked,latest=personal[0];
  if(blind)for(const box of $('matches').querySelectorAll('.snap'))box.open=false;
  const key=hitEngine==='R08'?'hyp':'r07_hyp';
  const isWritten=h=>hitEngine==='R08'?h.state==='写入':h.used;
  const criteria={all:h=>true,audio:h=>h.source==='只按登记音',conflict,written:isWritten};
  const own={all:h=>true,personal:h=>personal.includes(h.word),recent:h=>h.word===latest};
  const q=$('hitSearch').value.trim().toLowerCase(),segment=views[hitSegment]?.s;
  const base=hits.filter(h=>(!segment||(h.start<segment.end&&h.end>segment.start))
       &&(!q||literal(h.word+' '+h.alternative,q)));
  const byBank=base.filter(own[hitBank]),byBasis=base.filter(criteria[hitBasis]);
  const visible=byBank.filter(criteria[hitBasis]);
  const rows=$('matchList');
  rows.replaceChildren();
  show('matchVoice',false);++voiceTicket;clearMedia($('trainingClip'));
  text('matchTitle','自动找词记录　·　R08 '+entry.hits.length+' 条　R07 '+entry.r07_hits.length+' 条');
  $('matchTitle').classList.toggle('caution',!blind&&visible.some(h=>conflict(h)&&h.used));
  text('term',hitEngine+'　·　'+(segment?'第 '+(hitSegment+1)+' 段　·　':'')+'显示 '+visible.length+' / '+hits.length+' 条　·　'+describeBank(bank));
  const explain=[];
  if(hitBank==='recent'&&latest){
    const written=entry.rows.filter(r=>literal(r[key],latest)).length;
    explain.push(blind?'按本次启用的最新个人示范筛选。':'本次最近登记的个人词为「'+latest+'」。本版稿中有 '+written+' 个句段出现同样字样。');
  }
  if(blind)explain.push('可以先听时间窗，再逐条揭晓。关闭“先听候选片段”可显示全部词面。');
  if(hitBasis==='audio')explain.push(hitEngine==='R08'?'只靠登记音找出的相似片段，整句依据不足，保留原话。':'R07 没有单列纯声音提醒。');
  if(hitBasis==='conflict')explain.push('另有说法或近音分歧，不能由此判定哪版正确。');
  if(hitBasis==='written'&&hitEngine==='R07')explain.push('R07 的介入记录可能未在最终稿里写出。');
  text('hitExplain',explain.join(' '));show('hitExplain',!!explain.length);
  show('resetHits',!!(q||hitBank!=='all'||hitBasis!=='all'||segment));
  text('snapshot','出厂词　'+(bank.factory_words.join('、')||'无')+'　/　个人词　'+(personal.join('、')||'无'));
  for(const b of $('hitVersion').children)b.setAttribute('aria-pressed',String(b.dataset.engine===hitEngine));
  for(const b of $('hitBank').children){
    const id=b.dataset.bank;
    b.disabled=id!=='all'&&!personal.length;
    b.title=b.disabled?'这份报告没有启用个人词。':'';
    b.setAttribute('aria-pressed',String(id===hitBank));
    b.textContent=({all:'全部词',recent:'刚教的词',personal:'全部个人词'})[id]+' '+byBasis.filter(own[id]).length;
  }
  for(const b of $('hitBasis').children){
    const id=b.dataset.basis;
    b.setAttribute('aria-pressed',String(id===hitBasis));
    b.textContent=({all:'全部依据',audio:'纯声音提醒',conflict:'有分歧',written:hitEngine==='R08'?'已写入':'参与判断'})[id]+' '+byBank.filter(criteria[id]).length;
  }
  for(const [j,hit] of visible.entries()){
    const row=node('div',null,'hit'+(conflict(hit)?' conflict':'')),left=node('div',null,'grow evidence');
    const line=node('div',null,'group'),tools=node('div',null,'group');
    const a=hit.start,b=hit.end;
    const mid=(a+b)/2,i=views.findIndex(v=>v.s.start<=mid&&v.s.end>mid);
    const present=views.some(v=>v.s.start<b&&v.s.end>a&&literal(v.s[key],hit.word));
    const tag=chip(hit.state||(hit.used?'参与判断':'仅供回听'),hit.used?'ok':'');
    tag.classList.add(hit.used?'advised':'uncertain');
    line.append(node('strong',hit.word),tag,chip(personal.includes(hit.word)?'我的':'出厂'));
    const support=supportLabel(hit);
    if(support)line.append(chip(...support));
    left.append(line);
    const basis=[hit.source,present?'句中有字样':'句中无字样','排序分 '+hit.score.toFixed(4)].filter(Boolean);
    left.append(node('p',basis.join('　·　'),'note'));
    const reason=[hit.reason,hit.alternative?'另一说法「'+hit.alternative+'」':''].filter(Boolean).join('　·　');
    if(reason||conflict(hit))left.append(node('p',reason,conflict(hit)?'conflictText':'note'));
    const cover=node('div','片段 '+String(j+1).padStart(2,'0'),'grow cover');
    const reveal=button('揭晓这个词',()=>{
      left.hidden=!left.hidden;cover.hidden=!left.hidden;
      reveal.textContent=left.hidden?'揭晓这个词':'隐藏这个词';
      reveal.setAttribute('aria-expanded',String(!left.hidden));
      if(left.hidden){closeGlosses(left);++voiceTicket;clearMedia($('trainingClip'));show('matchVoice',false)}
    },'tiny revealHit');
    left.hidden=blind;cover.hidden=!blind;reveal.hidden=!blind;
    reveal.setAttribute('aria-expanded','false');
    function playHit(extra){
      hear(i,a,b,extra);
      for(const elem of rows.children)elem.classList.toggle('active',elem===row);
    }
    tools.append(button('▶ '+fmt(a,true)+' – '+fmt(b,true),()=>playHit(0),'tiny segtime hitPlay'),
      button('听前后文',()=>playHit(1.5),'tiny'),
      button('定位所在句',()=>{playHit(0);goTo(i)},'tiny locateHit'),reveal);
    const enrolled=bank.entries.find(r=>r.word===hit.word);
    offerGloss(line,left,enrolled);
    if(!offline&&enrolled&&library?.records.some(r=>r.id===enrolled.id&&r.entry_sha256===enrolled.entry_sha256)){
      line.append(button('听个人示范',async()=>{
        const current=entry,ticket=++voiceTicket;
        try{
          const sound=await media('/voice/'+enrolled.id);
          if(ticket!==voiceTicket||entry!==current)return;
          stopAll();const player=$('trainingClip');clearMedia(player);player.src=URL.createObjectURL(sound);
          text('matchVoiceTitle',hit.word+'　·　本次使用的个人示范');
          show('matchVoice',true);$('matchVoice').scrollIntoView({block:'nearest'});await player.play();
        }catch(e){error(e.message)}
      },'tiny hitRef'));
    }
    row.append(cover,left,tools);rows.append(row);
  }
  show('hitsEmpty',!rows.children.length);
  text('hitsEmpty',hits.length?'筛选条件下没有候选，仍可能有漏听。':'这一版没有可定位的候选。录音里仍可能有漏听的词。');
  rows.scrollTop=0;
}
for(const b of $('hitVersion').children)b.onclick=()=>{
  hitEngine=b.dataset.engine;showMatches();
};
for(const b of $('hitBank').children)b.onclick=()=>{hitBank=b.dataset.bank;showMatches()};
for(const b of $('hitBasis').children)b.onclick=()=>{hitBasis=hitBasis===b.dataset.basis?'all':b.dataset.basis;showMatches()};
$('resetHits').onclick=resetHits;
$('listenFirstHits').onchange=showMatches;
$('hitSearch').oninput=showMatches;

// Retests must match both the audio samples and the time base.
function configureReplay(){
  if(!entry||offline)return;
  const m=entry.meta;
  const siblings=historyRows.filter(x=>x.run!==m.run&&x.pcm_sha256===m.pcm_sha256);
  show('repeatCompare',!!siblings.length);
  const from=linkedRuns.get(m.run);
  const preferred=siblings.find(h=>h.run===from)||siblings.find(h=>h.created<m.created)||siblings[0];
  $('previousRun').dataset.run=preferred?.run||'';
  text('previousRun',preferred&&preferred.run===from?'与复测前比较':preferred&&preferred.created<m.created?'与上次比较':'与另一份比较');
  const old=$('repeatChoice').value;
  $('repeatChoice').replaceChildren(new Option('选择同一录音的另一份报告…',''));
  for(const other of siblings){
    $('repeatChoice').append(new Option(when(other.created)+' · '+modes[other.mode]+' · 出厂 '+other.factory_count+' 个人 '+other.private_count+' · '+other.run.slice(-4)+(other.release?' · '+other.release:''),other.run));
  }
  if(old&&siblings.some(s=>s.run===old))$('repeatChoice').value=old;
  else clearRepeat();
}
function clearRepeat(){
  prior=null;$('repeatRows').replaceChildren();text('bankDiff','');
  for(const k of ['repeatControls','repeatSummary','releaseDiff'])show(k,false);
}
function pickPrevious(){
  const id=$('previousRun').dataset.run;
  if(!id)return;
  $('repeatChoice').value=id;
  $('repeatChoice').onchange();
}
$('previousRun').onclick=pickPrevious;
$('repeatCompare').ontoggle=()=>{
  if(!entry||!$('repeatCompare').open||$('repeatChoice').value)return;
  if(linkedRuns.has(entry.meta.run))pickPrevious();
};
const bankMap=b=>new Map([...b.factory_words.map(w=>[w,'factory']),...b.entries.map(e=>[e.word,e.entry_sha256])]);
$('repeatChoice').onchange=async()=>{
  const id=$('repeatChoice').value,current=entry;
  clearRepeat();
  if(!id)return;
  try{
    const other=await api('/result/'+id);
    if(current!==entry||id!==$('repeatChoice').value)return;
    if(other.meta.pcm_sha256!==entry.meta.pcm_sha256||other.rows.length!==entry.rows.length||
       other.rows.some((r,i)=>r.start!==entry.rows[i].start||r.end!==entry.rows[i].end)){
      text('bankDiff','两次录音或时间段不一致，请分开查看。');return;
    }
    prior=other;
    const before=bankMap(other.meta.bank),after=bankMap(entry.meta.bank),changes=[];
    for(const [word,v] of after)if(!before.has(word))changes.push('启用 '+word);else if(before.get(word)!==v)changes.push('换版 '+word);
    for(const word of before.keys())if(!after.has(word))changes.push('停用 '+word);
    const context=other.meta.created<current.meta.created?'较早一份':'另一份';
    const n=entry.rows.filter((row,i)=>row.hyp!==other.rows[i].hyp).length;
    const describe=x=>(x.release||'版本未记录')+' / '+(x.policy_sha256?.slice(0,12)||'策略未记录');
    const known=['release','policy_sha256'].every(k=>current[k]&&other[k]);
    const mismatch=['release','policy_sha256'].some(k=>current[k]&&other[k]&&current[k]!==other[k]);
    const warning=mismatch?'版本或策略不同，文字变化不能只归因于教词。':
      known?'两份报告的发布标识和策略指纹一致。':'发布信息缺失，无法确认是否使用同一模型和策略。';
    text('releaseDiff',describe(other)+'　→　'+describe(current)+'　·　'+warning);
    $('releaseDiff').className=known&&!mismatch?'note':'accentNote';show('releaseDiff',true);
    const info=changes.length>6?'词库变化 '+changes.length+' 项':changes.join('、')||'词库内容相同';
    text('bankDiff','从'+context+'到当前报告　·　'+info+'　·　'+n+'/'+entry.rows.length+' 段文字改变。');
    if(changes.length>6){
      const details=node('details');details.append(node('summary','查看全部词库变化'),node('span',changes.join('、')));
      $('bankDiff').append(details);
    }
    const personal=[...new Set([...current.meta.bank.entries,...other.meta.bank.entries].map(x=>x.word))];
    const changed=personal.filter(w=>before.get(w)!==after.get(w));
    const words=new Set([...changed,...personal,...after.keys(),...before.keys()]);
    $('repeatWord').replaceChildren(new Option('查看所有词',''));
    for(const w of words)$('repeatWord').append(new Option(w+(before.get(w)!==after.get(w)?' · 设置变化':''),w));
    $('repeatWord').value=changed[0]||'';
    $('repeatChanged').checked=false;
    show('repeatControls',true);show('repeatSummary',true);
    showRepeat();
  }catch(e){error(e.message)}
};
function showRepeat(){
  if(!entry||!prior)return;
  const target=$('repeatWord').value,only=$('repeatChanged').checked,rows=$('repeatRows');
  const before=prior.meta.created<entry.meta.created?'较早一份':'另一份';
  const summary=data=>{
    const bank=bankMap(data.meta.bank),kind=bank.get(target);
    const count=data.rows.filter(x=>literal(x.hyp,target)).length;
    const hits=data.hits.filter(h=>h.word===target);
    const source=!kind?'未启用':kind==='factory'?'出厂词':'个人词';
    return source+'，'+count+' 段有字样，'+hits.length+' 条候选';
  };
  const labels=target?'「'+target+'」'+summary(prior)+'　→　'+summary(entry)+'。字样不保证词义正确。':'';
  const inRow=(x,r)=>x.hits.filter(h=>h.start<r.end&&h.end>r.start&&(!target||h.word===target));
  const brief=hits=>hits.map(h=>[h.word,h.state||(h.used?'参与判断':'回听'),h.source,h.alternative].join('/'));
  let shown=0;
  rows.replaceChildren();
  entry.rows.forEach((r,i)=>{
    const old=prior.rows[i],changed=old.hyp!==r.hyp,h1=inRow(prior,old),h2=inRow(entry,r);
    const cues=JSON.stringify(brief(h1))!==JSON.stringify(brief(h2));
    const relevant=!target||h1.length||h2.length||literal(old.hyp,target)||literal(r.hyp,target);
    const item=node('div',null,'repeatItem'),header=node('div',null,'group');
    item.hidden=!relevant||(only&&!changed&&!cues);
    if(!item.hidden)shown++;
    header.append(button('▶ '+fmt(r.start,true)+' – '+fmt(r.end,true),()=>hearRow(i),'tiny'),
      chip(changed?'文字改变':cues?'原文相同，候选变化':'文字相同',changed?'ok':cues?'blue':''));
    item.append(header);
    for(const [label,hits,seg,cls] of [[before,h1,old,'before'],['当前报告',h2,r,'after']]){
      const line=node('p',null,cls);
      line.append(chip(label),document.createTextNode(seg.hyp||'未输出文字'));
      const brief=hits.slice(0,target?hits.length:3).map(h=>[h.word,h.state||(h.used?'参与判断':'回听'),target?(supportLabel(h)?.[0]||h.source):''].filter(Boolean).join(' · '));
      if(!target&&hits.length>3)brief.push('另 '+(hits.length-3)+' 条');
      if(brief.length||target)line.append(node('small',brief.join('　/　')||'本段没有该词的候选记录。'));
      item.append(line);
    }
    rows.append(item);
  });
  text('repeatSummary',labels+' 显示 '+shown+' / '+entry.rows.length+' 段。'+
      (only?'变化包括文字、候选词、状态、来源及另一说法。':'')+
      (!shown&&target?'没有对应的可见记录，仍可能有漏听。':''));
}
$('repeatWord').onchange=$('repeatChanged').onchange=showRepeat;

// Per-segment views. All user-controlled content is inserted as plain text.
const tags={same:'文字相同',change:'文字有差异',critical:'数字或否定有变化',format:'标点或提示不同'};
const diff=s=>['change','critical'].includes(s.kind);
const noteKeys=[...Object.keys(init.choices),...Object.keys(init.limits)];
function blank(s){
  const row={start:s.start,end:s.end};for(const k of noteKeys)row[k]='';return row;
}
const hasNote=i=>noteKeys.some(k=>!!notes[i][k]?.trim());
function optionsFor(key,label){
  const select=node('select');select.setAttribute('aria-label',label);
  for(const s of init.choices[key])select.append(new Option(s||label,s));
  return select;
}
function field(label,el,cls=''){
  const item=node('label',label,'field '+cls);item.append(el);return item;
}
function marked(data,key,side,element){
  const contents=data[key];
  if(!contents){element.append(node('small','未输出文字'));return}
  // V5.1 and R07 are each aligned against R08. R08 marks their union.
  const flags=Array.from(contents,()=>false);
  const refs=side==='old'?[data.v5]:side==='seven'?[data.v7]:[data.v5,data.v7];
  for(const ref of refs){
    let offset=0;
    for(const part of ref.pieces){
      const len=Array.from(part[side==='new'?1:0]).length;
      if(part[2])flags.fill(true,offset,offset+len);
      offset+=len;
    }
  }
  const chars=Array.from(contents);
  for(let i=0;i<chars.length;){
    let j=i+1;while(j<chars.length&&flags[i]===flags[j])j++;
    const span=chars.slice(i,j).join('');
    element.append(flags[i]?node('mark',span):document.createTextNode(span));
    i=j;
  }
}
function makeCard(s,i){
  const el=node('article',null,'panel'),v={el,s,i,shown:!$('first').checked};
  const head=node('div',null,'spread'),line=node('div',null,'group');
  line.append(node('span',String(i+1).padStart(2,'0'),'number'),
    button('▶ '+fmt(s.start,true)+' – '+fmt(s.end,true),()=>hearRow(i),'segtime'),
    button('听前后文',()=>hearRow(i,1.5),'tiny plain'));
  const tag=chip(tags[s.kind],s.kind);head.append(line,tag);
  const near=[],relevant=[];
  for(const [engine,hits] of pairs()){
    for(const h of hits.filter(h=>h.start<s.end&&h.end>s.start)){
      relevant.push(h);
      if(conflict(h))near.push({engine,h});
    }
  }
  v.relevant=relevant;
  const definitions=node('div',null,'segmentGlosses'),definitionButtons=node('div',null,'group');
  definitions.append(definitionButtons);
  if(entry.gloss_ids?.length){
    for(const word of new Set(relevant.map(h=>h.word))){
      const enrolled=entry.meta.bank.entries.find(r=>r.word===word);
      offerGloss(definitionButtons,definitions,enrolled,true);
    }
    if(definitionButtons.childElementCount)definitionButtons.prepend(node('small','本句个人候选'));
  }
  const caution=node('div',null,'conflictText spokenWarn spread');
  if(near.length){
    const active=near.filter(x=>x.h.used);
    const badges=active.slice(0,2).map(({engine,h})=>engine+'「'+h.word+'」'+
      (h.alternative?'与「'+h.alternative+'」有分歧':h.reason));
    const rest=near.length-badges.length;
    if(rest)badges.push((badges.length?'另有 ':'本段有 ')+rest+' 条相近候选可回听');
    caution.append(node('span',badges.join('　／　')),button('听本段分歧',()=>{
      hitSegment=i;hitEngine=(active[0]||near[0]).engine;hitBank='all';hitBasis='conflict';$('hitSearch').value='';
      showMatches();$('matches').open=true;$('matches').scrollIntoView({block:'start'});
    },'tiny'));
  }
  const pair=node('div',null,'pair');
  for(const [label,side,prefix] of [['V5.1','old','old_'],['R07','seven','r07_'],['R08','new','']]){
    const col=node('div',null,side),head=node('div',null,'group'),words=node('div',null,'words');
    head.append(node('b',label));
    const status=s[prefix+'status'];
    if(status&&status!=='ok')head.append(chip(status==='silent'?'静音':'此段未完整识别','caution'));
    marked(s,prefix+'hyp',side,words);col.append(head,words);pair.append(col);
  }
  const listen=node('div','先听原声。可以写下你听见的人物、动作、数量，再揭晓。','listenFirst');
  const foot=node('div',null,'spread'),actions=node('div',null,'group'),note=node('div',null,'annotate');
  const reveal=button('',()=>{v.shown=!v.shown;v.refresh();blindLabel()},'tiny');
  const expand=button('',()=>{note.hidden=!note.hidden;v.refresh();if(!note.hidden)controls.edit.focus()},'tiny plain');
  const controls={vote:optionsFor('vote','哪一版意思更准')};
  for(const [key,limit] of Object.entries(init.limits)){
    const f=controls[key]=node(key==='edit'?'textarea':'input');f.maxLength=limit;f.autocomplete='off';
  }
  controls.edit.placeholder='记录先听到的意思、完整订正句或仍拿不准的地方。';
  controls.word.placeholder='例如姐姐';
  controls.dialect.placeholder='可记录方言说法、读音或会混淆的另一种意思';
  const grid=node('div',null,'notegrid');
  grid.append(field('目标词',controls.word),field('原词与近音',controls.dialect,'wide'));
  for(const [key,label] of [['person','与示范的关系'],['scene','这段话来自'],['heard','原声里听见'],['meaning','R08 的意思']]){
    const sel=controls[key]=optionsFor(key,'暂未判断');grid.append(field(label,sel));
  }
  for(const [key,fieldEl] of Object.entries(controls)){
    fieldEl.value=notes[i][key];
    fieldEl.oninput=()=>{
      notes[i][key]=fieldEl.value;draft=true;
      text('reviewNote',offline?'已修改，关闭前请导出。':'已修改。请保存听记或导出。');
      v.refresh();
    };
  }
  note.append(field('整句听记',controls.edit),grid,
    node('p','以上均为你的判断。每段可记一个目标词，其他词可写入整句听记。保存后只留在本机。','note'));
  const saveHere=button(offline?'导出全部听记':'保存全部听记',()=>offline?saveNotes():storeNotes(),'tiny gap noteSave');
  note.append(saveHere);note.hidden=true;
  v.note=note;v.controls=controls;
  v.refresh=()=>{
    tag.hidden=pair.hidden=controls.vote.hidden=!v.shown;
    definitions.hidden=!v.shown||!definitionButtons.childElementCount;
    if(!v.shown)closeGlosses(definitions);
    listen.hidden=v.shown;caution.hidden=!v.shown||!near.length;
    reveal.textContent=v.shown?'隐藏这一句':'揭晓三版';
    reveal.classList.toggle('primary',!v.shown);
    expand.textContent=!note.hidden?'收起听记':hasNote(i)?'查看听记':'写听记';
  };
  actions.append(reveal,expand);foot.append(actions,controls.vote);
  el.append(head,caution,pair,definitions,listen,foot,note);$('cards').append(el);v.refresh();return v;
}
function blindLabel(){
  const hidden=views.some(v=>!v.shown);
  text('hide',hidden?'揭晓全部':'全部隐藏');
  if(hidden)for(const id of ['transcript','matches','repeatCompare'])$(id).open=false;
}
$('hide').onclick=()=>{
  const reveal=views.some(v=>!v.shown);
  for(const v of views){v.shown=reveal;v.refresh()}
  $('listenFirstHits').checked=!reveal;showMatches();
  blindLabel();
};
function applyFilter(){
  let count=0,changed=0,critical=0;
  for(const v of views){
    if(diff(v.s))changed++;if(v.s.kind==='critical')critical++;
    const keep=view==='all'||view==='diff'&&diff(v.s)||view==='important'&&v.s.kind==='critical'||
      view==='hits'&&v.relevant.length||view==='notes'&&hasNote(v.i);
    const matches=!search||[v.s.old_hyp,v.s.r07_hyp,v.s.hyp].some(s=>s.toLowerCase().includes(search));
    v.el.hidden=!(keep&&matches);if(!v.el.hidden)count++;else closeGlosses(v.el);
  }
  for(const b of $('filter').children)b.setAttribute('aria-pressed',String(b.dataset.filter===view));
  text('counts','显示 '+count+' / '+views.length+' 段　·　文字分歧 '+changed+' 段，含数字或否定变化 '+critical+' 段');
  show('empty',!count);$('next').disabled=!changed;
}
for(const b of $('filter').children)b.onclick=()=>{view=b.dataset.filter;applyFilter()};
$('q').oninput=()=>{search=$('q').value.trim().toLowerCase();applyFilter()};
function goTo(i){
  if(!views[i])return;
  if(views[i].el.hidden){view='all';search='';$('q').value='';applyFilter()}
  views[i].el.scrollIntoView({block:'start'});
}
$('next').onclick=()=>{
  for(let j=1;j<=views.length;j++){
    const i=(selected+j)%views.length;
    if(diff(views[i].s)){goTo(i);hearRow(i);break}
  }
};

// Editable hearing notes are separate files, bound to the exact report.
function transcript(){return entry.rows.map(r=>r[$('which').value]).join('\n')}
function fullText(){text('fullText',transcript())}
$('which').onchange=fullText;
function saveText(contents,ext){
  const version={hyp:'R08',old_hyp:'V51',r07_hyp:'R07'}[$('which').value];
  const base=(entry.meta.name.replace(/[.][^.]*$/,'')||'录音')+'-'+version;
  save(base+'.'+ext,new Blob(['\ufeff'+contents],{type:'text/plain;charset=utf-8'}));
}
$('txt').onclick=()=>saveText(transcript(),'txt');
const timestamp=t=>new Date(Math.round(1000*t)).toISOString().slice(11,23).replace('.',',');
$('srt').onclick=()=>saveText(entry.rows.map((r,i)=>(i+1)+'\n'+timestamp(r.start)+' --> '+timestamp(r.end)+'\n'+r[$('which').value]+'\n').join('\n'),'srt');
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText(transcript());text('copy','已复制');setTimeout(()=>text('copy','复制全文'),2400)}
  catch(e){error('浏览器未授予剪贴板权限，可以下载 TXT。')}
};
$('raw').onclick=()=>{
  const {review,gloss_ids,gloss_warning,...base}=entry;
  exportJSON('三版对照-'+entry.meta.run+'.json',base);
};
function packedNotes(){
  const m=entry.meta;
  return {version:entry.version,release:entry.release,policy_sha256:entry.policy_sha256,
    run:m.run,audio_sha256:m.audio_sha256,result_sha256:m.result_sha256,rev:reviewRev,notes};
}
function saveNotes(){
  exportJSON('听记-'+entry.meta.run+'.json',packedNotes());
  draft=false;text('reviewNote','已请求下载听记，请检查下载是否成功。');
}
async function storeNotes(){
  if(storing||offline)return;
  if(entry.review_error)return error(entry.review_error);
  for(const [i,note] of notes.entries())if(note.word&&!validWord(note.word)){
    views[i].note.hidden=false;views[i].refresh();goTo(i);views[i].controls.word.focus();
    text('reviewNote','目标词限 1 至 8 个汉字、字母或数字。');
    views[i].controls.word.setCustomValidity('请移除空格或标点，或将补充说明写入整句听记。');
    views[i].controls.word.reportValidity();views[i].controls.word.setCustomValidity('');return;
  }
  storing=true;
  const local=JSON.stringify(notes);
  const buttons=[...document.querySelectorAll('.noteSave,#storeReview')];
  for(const b of buttons)b.disabled=true;
  try{
    const result=await api('/review',packedNotes());
    reviewRev=result.rev;draft=local!==JSON.stringify(notes);
    text('reviewNote',draft?'保存时有新改动，请再次保存。':'已保存本机听记 · 第 '+reviewRev+' 版。原稿和模型均未改动。');
    for(const b of document.querySelectorAll('.noteSave')){
      b.textContent='已保存';setTimeout(()=>b.textContent='保存全部听记',1500);
    }
    error('');
  }catch(e){error(e.message)}
  finally{storing=false;for(const b of buttons)b.disabled=false}
}
$('storeReview').onclick=storeNotes;
$('export').onclick=saveNotes;
$('loadNotes').onclick=()=>$('notesIn').click();
$('notesIn').onchange=async()=>{
  const file=$('notesIn').files[0],report=entry;$('notesIn').value='';
  if(!file||!report)return;
  try{
    if(file.size>8*1024*1024)throw Error();
    const obj=JSON.parse(await file.text()),m=report.meta;
    if(entry!==report)return;
    if(obj.audio_sha256!==m.audio_sha256||obj.result_sha256!==m.result_sha256||obj.run!==m.run||
       !Array.isArray(obj.notes)||obj.notes.length!==views.length)throw Error();
    const imported=obj.notes.map((n,i)=>{
      if(n.start!==views[i].s.start||n.end!==views[i].s.end)throw Error();
      const out=blank(views[i].s);
      for(const k of noteKeys){
        if(typeof n[k]!=='string'||(init.choices[k]&&!init.choices[k].includes(n[k]))||
           (init.limits[k]&&n[k].length>init.limits[k])||(k==='word'&&n[k]&&!validWord(n[k])))throw Error();
        out[k]=n[k];
      }
      return out;
    });
    if(draft&&!confirm('导入会覆盖当前未保存的听记，确认继续？'))return;
    notes=imported;
    for(const v of views){
      for(const k of noteKeys)v.controls[k].value=notes[v.i][k];
      v.note.hidden=!hasNote(v.i);v.refresh();
    }
    draft=false;applyFilter();error('');
    text('reviewNote','已导入本次听记。'+(offline?'如有修改，请重新导出。':'需要保留到本机时，请点击保存。'));
  }catch(e){error('听记无效或不属于本次报告。请核对音频、结果指纹和句段。')}
};

// Two families of contour lines frame the drop area without carrying data.
function scenery(){
  const svg=$('terrain');
  for(const mirrored of [false,true])for(let i=0;i<21;i++){
    const p=document.createElementNS('http://www.w3.org/2000/svg','path');
    const altitude=mirrored?124:95,skew=mirrored?45:14;
    p.setAttribute('d','M -12 '+(altitude+i*8)+' C 80 '+(altitude-12+i*8)+' '+(135+skew)+' '+(190+i*5)+' 198 '+(227+i*5)+' S 335 '+(300+i*5)+' 480 '+(307+i*6));
    if(mirrored)p.setAttribute('transform','translate(760,0) scale(-1,1)');
    p.setAttribute('fill','none');p.setAttribute('stroke',mirrored?'#d4d99e':'#a3daca');
    p.setAttribute('stroke-opacity',String(.12+i*.007));p.setAttribute('stroke-width','1');
    svg.append(p);
  }
}
function routeHash(){
  const linked=/^#report=(\d{8}_\d{6}_[a-f0-9]{12})$/.exec(location.hash);
  if(linked)return load(linked[1]);
  if(location.hash==='#words')return navigate('words');
  if(location.hash==='#history')return navigate('history');
  return navigate('home');
}
if(offline){
  document.body.classList.add('offline');text('local','离线回听');text('privacy','离线回听 · 不上传声音与听记');
  openReport(init.offline,null);
}else{
  scenery();setControls();
  if(location.hash.startsWith('#report='))refreshIndex().catch(e=>error(e.message));
  routeHash();poll();
  window.addEventListener('hashchange',routeHash);
}
