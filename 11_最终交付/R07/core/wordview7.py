"""The word browser embeds only the pre-approved 51 pairs in the same private Windows directory."""
from pathlib import Path
import csv,os,html,hashlib,json
from playwright.sync_api import sync_playwright
D=Path(__file__).resolve().parents[1]
P=Path(os.environ['LOCALAPPDATA'])/'Tailect/R07/盲辨'
def table(n):
 return list(csv.DictReader((D/'实测'/n).open(encoding='utf-8-sig')))
def esc(x):return html.escape(str(x),quote=True)
def build():
 org=P/'review7.html';target=P/'按词回听.html'
 assert hashlib.sha256(org.read_bytes()).hexdigest()=='1cf2c68099ad34e89eff7785133870068156aab6aaea46d665a5b4642fe5a26e'
 source=org.read_text(encoding='utf-8')
 trace={}
 for n in ('fresh','foil'):trace.update(json.loads((D/f'panel/trace7.{n}.json').read_bytes()))
 assert len(trace)==51
 design="""
 #desk h1{font-size:clamp(27px,4vw,34px)} #desk p{font-size:15px}#desk input{font:inherit;min-width:0;flex:1;padding:10px 15px;border-radius:10px;border:1px solid #94b5aa}
 #desk .line{display:flex;flex-wrap:wrap;gap:9px;margin:16px 0}#desk .line>*{flex:auto}#desk button{padding:5px 13px;min-height:38px}
 #desk article{margin:10px 0;padding:0;overflow:hidden}#desk details[open]{background:white}
 #desk summary{display:grid;align-items:center;grid-template-columns:minmax(85px,1fr) 1.45fr auto;gap:7px;cursor:pointer;padding:13px 17px}
 #desk summary:hover,#desk details[open] summary{background:#e3eee6}#desk summary b{font-size:20px}#desk summary small{display:block;font-size:12px}
 #desk summary span{font-variant-numeric:tabular-nums;font-size:17px}#desk .detail{padding:6px 17px 16px}#desk summary .lift{color:#14715e}#desk summary .caution{color:#a9481b}#desk .detail button{margin:5px 6px 0 0}
 #desk .detail em{color:#35605d;font-style:normal}#desk .detail p{padding:4px 0;border-bottom:1px solid #eee}
 #desk aside{padding:17px 19px;background:#163e3b;color:white;border-radius:16px;margin:16px 0}#desk aside b{color:#ffe1a9} #desk a{color:#12685d}
 #desk summary::-webkit-details-marker{display:none}#desk summary i{font-size:13px;font-style:normal;text-align:right}
 @media(max-width:540px){#desk summary{grid-template-columns:1fr 1.55fr;padding:12px 14px}#desk summary i{grid-column:span 2;text-align:left}#desk summary span{font-size:15px}#desk .line input{width:100%}}
 """
 head="""<main id="desk"><header><b>天台话　/　R07</b><a href="http://127.0.0.1:6027/#words">去教词</a></header>
 <h1>教过的词，换一句还能听对吗？</h1>
 <aside>64 个出厂词，10 个新增词，4 个旧题词。<p>新句组按 62 个有正例的词统计，<b>22 个净增，40 个持平</b>。点开词名看孤音、新句与风险。分数按出现的句子计，允许部分近义表达，不能保证整句都对。</p></aside>
 <div class="line"><button class="strong" data-listen="F04">听 F04　暑假工</button><button data-listen="C17">听 C17　时间</button><button data-listen="N07">听 N07　近音</button><button id="exportTop">导出听记</button></div>
 <p>从词名进入会事先知道要核对哪个词。希望完全盲听时请打开<a href="review7.html">原 51 组页面</a>。试听录音在本机，数字来自批量实测。新增 10 词与旧题 4 词按字面计。</p>
 <div class="line"><input type="search" aria-label="搜索词、候选或编号" placeholder="查词、同义写法或示例编号" id="query"><select id="filter" aria-label="筛选词条">
 <option value="">全部词</option><option value="good">新句净增</option><option value="risk">新增风险或丢失</option><option value="snippet">有可听片段</option><option value="newword">新增十词</option><option value="old">旧题诊断</option><option value="equal">新句持平</option></select></div>
 <div class="row"><b id="count" aria-live="polite"></b><small>单遍 V5.1　→　R07 自动</small></div><div id="collection">"""
 blocks=[]
 def item(r):
  w=r['登记写法'];f='原声编号' in r;classes=[]
  ex=sorted(n for n,x in trace.items() if x['word']==w)
  if ex:classes.append('snippet')
  if f:
   a,b=r['新句_V51'],r['新句_R07']
   gain,loss,risk1,risk2=map(int,[r['新句_新增命中'],r['新句_丢失'],r['新句_新增额外词'],r['干扰_新增额外词']])
   label='新句' if a else '旧题专项'
   if not a:a,b=r['旧两词专项_V51'],r['旧两词专项_R07'];classes.append('old')
   elif gain>loss:classes.append('good')
   else:classes.append('equal')
   if risk1+risk2+loss:classes.append('risk')
   h='新增 '+str(gain)+'　丢失 '+str(loss)+'　额外风险 '+str(risk1+risk2) if label=='新句' else '新句无正例'
   detail=['语保编号 '+r['原声编号']+'　孤词回放　'+r['单遍原声']+' → '+r['R07原声']]
   if r['同义候选']:detail+=['同义表达线索　'+r['同义候选'].replace('|','、')]
   if label=='新句':detail+=['同一批新句　R06 常规 '+r['新句_R06']+'　R06 全词 '+r['新句_tutor']+'　R07 错配词音 '+r['新句_wrong']]
   else:detail+=['旧题先给正确词　R06 '+r['旧两词专项_paired']+'　R07 自动 '+b+'。这些旧题用于开发。']
   detail+=['指定缺席词误写　'+r['干扰定向_V51']+' → '+r['干扰定向_R07']+'　越少越好',
    '题稿不支持的新词面　新句 '+str(risk1)+' 次，干扰 '+str(risk2)+' 次。近义改写也可能计入。']
  else:
   a,b=r['V51_字面'],r['R07_字面'];cold=r['分组']=='cold';label='新增词' if cold else '旧题回看';classes.append('newword' if cold else 'old')
   h='74 词同时启用' if cold else '68 词同时启用'
   detail=['原声在合并的 78 词库回放　'+r['单遍原声']+' → '+r['复合词库原声'],
    '只开出厂词 '+r['only64_字面']+'　错配示范 '+r['wrong_字面']+'　正确示范 '+b,
    '其他语句中额外出现　'+r['V51_其他句多写']+' → '+r['R07_其他句多写']+'。一条例子不能说明会一直听对。']
  warn='caution' if 'risk' in classes else 'lift' if 'good' in classes else ''
  content=''.join('<p>'+esc(x)+'</p>' for x in detail)
  if ex:content+='<small>按编号核听对应示例，可能包含干扰词。示范音未必是该句触发改写的词。</small><br>'+''.join('<button data-listen="'+x+'">▶ '+x+'</button>' for x in ex)
  return '<article class="wordrow '+' '.join(classes)+'"><details><summary><b>'+esc(w)+'</b><span><small>'+label+'</small>'+esc(a)+'　→　'+esc(b)+'</span><i class="'+warn+'">'+h+'　⌄</i></summary><div class="detail">'+content+'</div></details></article>'
 for r in table('出厂64词.csv')+table('冷启动与旧题14词.csv'):blocks.append(item(r))
 assert len(blocks)==78
 head+=''.join(blocks)+'</div><footer>授权环境自用。只在本机保存听记，离开前请导出。请勿分发本页或其中录音。</footer></main>'
 code="""
 let scrollPos=0;
 function findRows(){
  let shown=0,term=$('query').value.trim().toLowerCase(),f=$('filter').value;
  document.querySelectorAll('.wordrow').forEach(e=>{e.hidden=!!((f&&!e.classList.contains(f))||!e.textContent.toLowerCase().includes(term));if(!e.hidden)shown++});
  txt('count',shown+' 个词');
 }
 $('query').oninput=findRows;$('filter').onchange=findRows;findRows();
 function listenClip(n){let i=data.findIndex(t=>t.number===n);if(i<0)return;scrollPos=window.scrollY;$('desk').hidden=true;$('listen').hidden=false;load(i);window.scrollTo(0,0)}
 $('desk').onclick=e=>{let n=e.target.dataset.listen;if(n)listenClip(n)};
 $('exportTop').onclick=()=>$('export').click();
 $('ret').onclick=()=>{sound.forEach(k=>$(k).pause());$('listen').hidden=true;$('desk').hidden=false;window.scrollTo(0,scrollPos)};
 if(location.hash)listenClip(location.hash.slice(1));
 """
 src=source.replace('</style><main>',design+'</style>'+head+'<main id="listen" hidden><button id="ret">‹ 返回 78 词</button>').replace('load(0);\n</script>','load(0);\n'+code+'</script>').replace('<title>天台话 · V5.1 与 R07 原声盲比</title>','<title>天台话 · 78 词实测与回听</title>')
 assert src.count('id="desk"')==1 and 'function findRows' in src
 target.write_text(src,encoding='utf-8')
 return target
def test(f):
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='msedge',headless=True)
  page=browser.new_page(viewport={'width':390,'height':844});errors=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(f.as_uri())
  assert page.locator('.wordrow:visible').count()==78
  for name,n in [('good',22),('equal',40),('newword',10),('old',6),('',78)]:
   page.select_option('#filter',name);assert page.locator('.wordrow:visible').count()==n
  page.fill('#query','水果');page.locator('summary:visible').first.click()
  page.locator('.detail [data-listen="F04"]').click()
  assert page.locator('#where').input_value()=='F04'
  page.locator('#utterance').evaluate('e=>e.play()')
  page.wait_for_timeout(400);assert page.locator('#utterance').evaluate('e=>e.currentTime>.02')
  page.fill('#memo','核验');page.locator('#show').click();page.locator('#show').click();assert page.locator('#answer').is_visible()
  page.locator('#ret').click();page.fill('#query','')
  page.evaluate("document.querySelectorAll('details').forEach(n=>n.open=true)")
  assert page.evaluate('document.documentElement.scrollWidth<=390')
  assert len(set(page.locator('.detail [data-listen]').evaluate_all('es=>es.map(e=>e.dataset.listen)')))==51
  with page.expect_download() as evt:page.locator('#exportTop').click()
  assert '核验' in evt.value.path().read_text('utf8')
  page.locator('[data-listen="C17"]').first.click()
  assert page.locator('#where').input_value()=='C17' and not errors
  browser.close()
 print('verified',f.name,hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':test(build())
