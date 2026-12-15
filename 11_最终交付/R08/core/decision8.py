"""A review path is distinct from permission to update text."""
import numpy as np,math
from judgment8 import allowed,hints,make,detail,EQUIV,choose
from vote8 import risk,evidence
from repair8 import rewrite
from word8 import flat,stripped,boundsec
from choice8 import clamp
def permitted(z,row,words):
 if z['old']:return allowed(z,row,words)
 if not row['aligned'] or row.get('caution') or row['status']!='ok':return False
 if len(z['word'])<2 or z.get('unsafe') or risk(z['word']):return False
 if risk(row['raw'][max(0,z['u']-1):z['u']+1]):return False
 s=rewrite(row['original'],row['raw'],z)
 if not s or z['g1']<.85 or z['here']<2.3 or min(z['ll'],z['body'])<-6.5:return False
 u=flat(s)[0];v=flat(row['raw'])[0]
 return all(u.count(w.lower())==v.count(w.lower())+(w==z['word']) for w in words)
def values(z,style):
 if style=='chosen':return z['decision']
 hand=evidence(z,'all')-1.45
 if style=='manual':return hand if z['old'] else hand-1.2
 if style=='learned':return z['rule']
 if style=='tied':return min(z['rule'],z['term'],hand)
 if style=='union':return max(z['rule']-.45,min(z['term']+.5,hand))
 if style=='mixed':return .70*z['rule']+.30*clamp(hand,-5.,5.)
 if style=='text':return evidence(z,'script')-1.45
 raise ValueError(style)
def decide(row,words,duration,offset=0.,style='manual',threshold=0.,alert=4.1,show=-1.2,ignore_alerts=False):
 if row.get('replay') and not row.get('caution') and row['status']=='ok':
  return choose(row,words,duration,offset)
 raw=row['raw'];out=row['original'];hits=[];found=set()
 picks=[(values(z,style),z) for z in row['offers'] if 'll' in z]
 picks.sort(key=lambda x:-x[0])
 def interval(z):return boundsec(z['left'],z['right'],duration,offset)
 accept=[(v,z) for v,z in picks if v>=threshold and permitted(z,row,words)]
 if accept:
  v,z=accept[0]
  if not any(t['word']!=z['word'] and s>v-.40 for s,t in accept[1:]):
   s=rewrite(out,raw,z)
   if s:
    out=s;found.add(z['word'])
    kind='局部替换' if z['old'] else '补入原稿空隙'
    cause='整句与相邻声音支持。' if z['here']>=2.3 else '文字预测和整句合看，登记音支持有限。'
    hits.append(make(z['word'],*interval(z),'写入',.5+.5*(v-threshold),kind,cause+detail(z),z['old']))
 for z in row['kept']:
  w=z['word']
  if w in found or w.lower() not in flat(stripped(out))[0]:continue
  weak=z['g_here']<-.8 or not z['near']
  why='原稿已有字样，定位按原稿对齐。'+('登记音在此处支持弱，请听上下文' if weak else '登记音与位置相近')
  hits.append(make(w,*interval(z),'原稿已有',.25+.17*clamp(z['confidence'],-4.,5.),'原文对齐',why))
 found.update(z['word'] for z in hits)
 cues=[]
 for v,z in picks:
  if z['word'] in found:continue
  if 'term' in z:
   amount=z['term']
   qualified=amount>=show or (hints(z) and z['anchor']>=.51 and z['ll']>=-4.2 and z['txt']>=.1 and z.get('tRight',0)>=.45)
   if not qualified:continue
  else:
   if not hints(z):continue
   amount=clamp(v,-5.,4.)
  cues.append((amount,v,z))
 count=0
 for strength,v,z in sorted(cues,key=lambda k:(-k[0],-k[1])):
  w=z['word']
  if w in found:continue
  state='待听' if permitted(z,row,words) else '保持原稿'
  why='相近候选，保留原话。'+detail(z)
  if z.get('unsafe') or risk(z['old'])!=risk(w):why='涉及否定或数量，保留原话。'+detail(z)
  elif z['old'] in EQUIV.get(w,[]):why='已有相近说法，保留原话。'+detail(z)
  elif z['g1']< -1.3 and z['anchor']>=.51:why='仅作文字候选，登记音弱。'+detail(z)
  hits.append(make(w,*interval(z),state,clamp(.28*(v-threshold),-2.5,.55),'整句竞争',why,z['old']))
  count+=1;found.add(w)
  if count>=3:break
 if not ignore_alerts:
  for z in sorted(row.get('alerts',[]),key=lambda a:-a['value']):
   if z['value']<alert or z['word'] in found or count>=4:continue
   l,r=boundsec(z['t']-5,z['t']+6,duration,offset)
   hits.append(make(z['word'],l,r,'待听',.3*clamp(z['value']-alert,-1.,3.),'只按登记音','有相似的连续声音，整句没有足够依据，保留原话'))
   count+=1;found.add(z['word'])
 return out,sorted(hits,key=lambda x:x['start'])

