"""Conservative transcription and explicit alternatives. Keep decision and localization inspectable."""
from vote8 import evidence,risk,substitute,preserving,clean_boundary
from choice8 import sigmoid,clamp,boundsec
from word8 import flat,stripped
import math
# Continuity with prior alternate phrases from R07/auto/parser7.py.
# Never use a word-specific boost. Existing ordinary renderings take precedence.
EQUIV={'小孩':['孩子','儿童'],'姐姐':['姐'],'哥哥':['哥'],'爸爸':['爸'],'去年':['上年'],
       '明天':['明日'],'今天':['今日'],'父母':['爸妈'],'忘记':['忘'],'太阳':['阳光'],
       '认识':['认得'],'难过':['难受','伤心'],'厨师':['厨子'],'女儿':['闺女']}
def allowed(z,row,words):
 if not clean_boundary(z) or row['status']!='ok' or not row['aligned'] or row.get('caution'):return False
 if z['old'] in EQUIV.get(z['word'],[]):return False
 if (z['old'] in z['word'] and z['word']!=z['old'] and
     all(c in '的了么啊呀着过和也再这那里吧' for c in z['word'].replace(z['old'],'',1))):return False
 u=preserving(row['original'],row['raw'],z)
 if u is None:return False
 a=flat(row['raw'])[0];b=flat(stripped(u))[0]
 if any(t.lower() in a and b.count(t.lower())<a.count(t.lower()) for t in words):return False
 if b.count(z['word'].lower())>1:return False
 return True
def hints(z):
 # Conflicts are exposed even when the automatic update was blocked.
 # A competing spelling is a hypothesis, not a native phonetic transcription.
 ll=z.get('ll',-100.);txt=z.get('txt',-100.)
 acoustic=z['here']>=3.95 or z['ascore']>=4.10 and abs(z['gt']-z['loc'])<=5
 joint=z['g1']>=.3 and (z['b1']>=1.12 or z['c1']>-2.6)
 plausible=ll>=-3.3 and (z['prox']>=.55 or joint or acoustic)
 lexical=z['anchor']>=.51 and ll>=-5.25 and txt>=.05 and z.get('tRight',0)>=.35
 return bool(acoustic or joint and ll>=-6. or plausible or lexical)
def detail(z):
 txt='声音强' if z['here']>=3.95 else '声音有限' if z['g1']>-1.3 else '示范音不支持'
 a='整句差 %.1f'%z.get('ll',-99.)
 b='只看文字差 %.1f'%z.get('txt',-99.)
 return '，'.join([txt,a,b])
def make(word,t0,t1,state,strength,source,reason,other=''):
 return dict(word=word,start=float(t0),end=float(t1),state=state,score=round(sigmoid(strength),4),
             used=state=='写入',reason=reason,source=source,alternative=other)
def choose(row,words,duration,offset=0.,threshold=1.45,variant='all',gap=.35):
 out=row['original'];hits=[];seen=set()
 def span(z):return boundsec(z['left'],z['right'],duration,offset)
 # A full re-encoding identical to the saved demonstration is reported separately.
 if row.get('replay') and not row.get('caution') and row['status']=='ok':
  w=row['replay']
  p=flat(stripped(out))[0]
  old=w.lower()==p
  hits.append(make(w,round(offset,3),round(offset+duration,3),'原稿已有' if old else '写入',6.,'登记音复现','整段声音特征与登记记录一致，单列记忆能力',out if not old else ''))
  return out if old else w,hits
 scored=[(evidence(z,variant),z) for z in row['offers'] if 'll' in z]
 scored.sort(key=lambda x:-x[0])
 accept=[(v,z) for v,z in scored if v>=threshold and allowed(z,row,words)]
 if accept:
  u,z=accept[0]
  if not any(x['word']!=z['word'] and val>u-gap for val,x in accept[1:]):
   changed=preserving(out,row['raw'],z)
   if changed is not None:
    out=changed;w=z['word'];seen.add(w)
    hits.append(make(w,*span(z),'写入',.55+.50*(u-threshold),'局部替换','与原稿比较后写入。'+detail(z),z['old']))
 for z in row['kept']:
  w=z['word']
  if w in seen or w.lower() not in flat(stripped(out))[0]:continue
  # Distinct repeated mentions are retained, not counted as separate test detections.
  g=z['g_here'];c=z['confidence'];weak=g<-.8 or not z['near']
  why='原稿已有字样，定位按原稿对齐。'+('登记音在此处支持弱，请听上下文' if weak else '登记音与位置相近')
  hits.append(make(w,*span(z),'原稿已有',.25+.17*clamp(c,-4.,5.),'原文对齐',why))
 seen.update(x['word'] for x in hits)
 count=0
 for strength,z in scored:
  w=z['word']
  if w in seen or not hints(z):continue
  state='保持原稿' if not allowed(z,row,words) else '待听'
  why='近音分歧，暂不改动。'+detail(z)
  if z.get('unsafe') or risk(z['old'])!=risk(w):why='涉及否定或数量，保留原话。'+detail(z)
  elif z['old'] in EQUIV.get(w,[]):why='已有相近说法，保留原话。'+detail(z)
  if z['g1']< -1.3 and z['anchor']>.51:why='仅作文字候选，登记音弱。'+detail(z)
  hits.append(make(w,*span(z),state,clamp(.28*(strength-threshold),-2.5,.55),'整句竞争',why,z['old']))
  seen.add(w);count+=1
  if count>=3:break
 # Preserve independent acoustic alerts even if the word was not plausible to the text model.
 for z in sorted(row.get('alerts',[]),key=lambda a:-a['value']):
  if z['word'] in seen or count>=4:continue
  a,b=boundsec(z['t']-5,z['t']+6,duration,offset)
  hits.append(make(z['word'],a,b,'待听',.3*clamp(z['value']-4.1,-1.,3.),'只按登记音','有相似的连续声音，整句没有足够依据，保留原话'))
  count+=1;seen.add(z['word'])
 return out,sorted(hits,key=lambda x:x['start'])
