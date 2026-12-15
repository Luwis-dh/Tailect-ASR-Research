"""Build the supplementary blind deck from approved nongovernment, non-call snippets."""
from pathlib import Path
import base64,hashlib,io,json,wave,os
from render import D,F
CASES=[
 ('C07','题稿为没零钱，近“苏古钞票”。','中间听到几个音节？'),
 ('M074','题稿为挣钱，首音近 tsa。','这指一个动作，还是指一种钱？'),
 ('C22','题稿为备零钱、带药物，这里近“灵日”。','听到的读法和孤词有几处不同？'),
 ('C26','这是微信账户中的零钱余额，近“灵日”。','这里的钱能直接从衣袋里掏出来吗？'),
 ('C14','题稿为备零钱、带药物，近 se-tsao-piao。与第 3 组同稿、不同人、不同读法。','首音和孤词相比，差别大吗？'),
 ('C06','题稿为没零钱，与第 1 组同稿同说话人标签，几次停顿后近“灵……钞票”。此句进过训练。','开头和最后一次尝试的发音是否一致？'),
 ('C17','题稿为用钱还要找钱，后半近“找钞票”。','前面几字是否能帮你区分用钱和找钱？'),
 ('C09','题稿为翻包找零钱，近“找灵日”。','这是在付钱、收银找零，还是翻包寻找？'),
 ('C21','题稿为收银员要找零，末尾近“找细钞票”。尾部很短，中音弱，暂列疑似。','若只写“零钱”，是否漏掉了收银员的动作？'),
 ('M038','题稿为赚钱，首音近 ze。','孤词和句中开头，你能区分吗？')]
def build():
 source=F/'cash.wav.b64';dest=F/'零钱对照2.wav'
 recovered=F/'零钱边界2.json'
 if source.exists():
  assert hashlib.sha256(source.read_bytes()).hexdigest()=='1a3b0d2824bbe172063d4a84e52e950be1b16d16cfbeff9366b8568c7d3143a9'
  raw=source.read_text().splitlines()
  main=json.loads((F/'bounds.json').read_text())
  assert hashlib.sha256((F/'audition.wav').read_bytes()).hexdigest()==main['hash']
  parts=[];windows={}
  for key in ['q04']+[z[0] for z in CASES]:
   if key.startswith('C'):
    with wave.open(io.BytesIO(base64.b64decode(raw[int(key[1:])-1]))) as w:
     assert w.getnchannels()==1 and w.getframerate()==16000
     x=w.readframes(w.getnframes())
   else:
    a,b=main['windows'][key]
    with wave.open(str(F/'audition.wav')) as w:w.setpos(round(a*16000));x=w.readframes(round((b-a)*16000))
   i=sum(map(len,parts))
   windows[key]=[i/32000,(i+len(x))/32000]
   parts.extend([x,bytes(12800)])
  # Append short comparison clips, keeping the remainder of the full utterance out of the offline pack.
  extra=F/'cash2.wav.b64'
  if extra.exists():full=base64.b64decode(extra.read_text().splitlines()[2])
  else:raise RuntimeError('需要原录音 C21 的完整副本才能重建定位短片')
  for key,a,b in [('C21_h',11.64,12.24),('C21_s',96/13,105/13),('C21_p',76/13,79/13),('C21_t',76/13,88/13)]:
   with wave.open(io.BytesIO(full)) as w:
    w.setpos(round(a*16000))
    x=w.readframes(round((b-a)*16000))
   i=sum(map(len,parts))
   windows[key]=[i/32000,(i+len(x))/32000]
   parts.extend([x,bytes(12800)])
  left=windows['C14'][0]
  for key,a,b in [('C14_h',1.91,2.70),('C14_s',25/13,34/13),('C14_t',2.30,3.09),('C14_p',24/13,39/13)]:
   windows[key]=[left+a,left+b]
  with wave.open(str(dest),'wb') as w:
   w.setparams((1,2,16000,0,'NONE',''));w.writeframes(b''.join(parts))
  recovered.write_text(json.dumps(dict(hash=hashlib.sha256(dest.read_bytes()).hexdigest(),windows=windows)),encoding='utf8')
 assert hashlib.sha256((D/'cashscores.jsonl').read_bytes()).hexdigest()=='01c936195a8d83f1f15df1f162108f07cc8ac4ee488a9ff2871d1df27b8e25c7'
 assert hashlib.sha256(recovered.read_bytes()).hexdigest()=='66806a5b8183c5d39aefee817117532c1e2c1138f1b4ad5b2f70562fc3f247f2'
 data=json.loads(recovered.read_text())
 assert hashlib.sha256(dest.read_bytes()).hexdigest()==data['hash']
 scores={t.get('sample',t['id']):t for t in map(json.loads,(D/'cashscores.jsonl').read_text().splitlines())}
 data['cases']=[]
 for key,note,hint in CASES:
  v=scores.get(key)
  lines=['整句检索分数（不同查询方式的数值不能直接比较）']
  if v:
   for name,label,skip,th in [('s','语保例音','',.1362571716308594),('from14','第 5 组备零钱','C14',3.670998096466065),('from21','第 9 组找零','C21',3.670998096466065),('tail14','第 5 组仅末尾票音','C14',3.670998096466065)]:
    if key==skip:
     lines.append(f'{label}　同段，不计')
     continue
    f,e=v['loc' if name=='s' else name+'_loc']
    result='报出' if v[name]>=th else '未报'
    lines.append(f'{label}　{v[name]:.3f}（门限 {th:.3f}）{result}，定位 {f/13:.2f}–{(e+1)/13:.2f} 秒')
   if 'hyp' in v:
    lines+=['','ASR 完整原句输出，可能比本段长','原分支　'+v['old_hyp'],'F1 分支　'+v['f1_hyp'],'R04-B　'+v['hyp']]
   lines+=['','时间以完整原句为准。声音报出只表示相似，未替换原译文。']
  else:lines=['该例只做近音对照。']
  report='\n'.join(lines)
  if key=='C21':report+='\n第 5 组查询过了门限，却切在句首附近的“钞票”。请与末尾听记对比。'
  if key=='C14':report+='\n语保例音命中这一段。再比较错切的尾音，确认“细”是否还在。'
  data['cases'].append(dict(a='q04',b=key,title='零钱',note=note,hint=hint,report=key+'　'+report,clips={c:key+'_'+c for c in 'hspt'} if key in ('C14','C21') else {}))
 template=(D/'blind.html.in').read_text().replace('audition.wav','零钱对照2.wav').replace('十组声音辨听','零钱专题辨听').replace('原声对照','零钱专题').replace('R05原声听记','R05零钱听记').replace('id="hit"','hidden id="hit"')
 template=template.replace('<p id="score">','<div id="deck"></div><p id="score">').replace(" $('word').textContent=", """ $('deck').replaceChildren();
 if(r.revealed && t.clips.h)for(const k of ['h','s','p','t']){
  let b=document.createElement('button');b.type='button';b.style.margin='3px';
  b.textContent='▶ '+({h:'听记位置',s:'语保定位',p:i===4?'找零例定位':'备零钱例定位',t:i===4?'只剩票的错切':'错切尾音定位'})[k];
  t[k]=t.clips[k];b.onclick=()=>play(k);$('deck').appendChild(b)
 }
 $('word').textContent=""")
 template=template.replace('</style>','#score{white-space:pre-wrap;overflow-wrap:anywhere;border-top:1px solid #a5b9ae;padding-top:10px;font-size:15px}</style>')
 page=F/'零钱专题.html'
 page.write_text(template.replace('@@PAYLOAD@@',json.dumps(data,ensure_ascii=False)),encoding='utf8')
 print(page,data['hash'])
 return page
if __name__=='__main__':build()
