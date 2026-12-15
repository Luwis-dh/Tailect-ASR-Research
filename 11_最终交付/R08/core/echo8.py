"""Independent review budget for competing spellings.
Do not crowd out any of the primary alternatives or change their batch shape.
Review candidates are never allowed to authorize an edit. Applies to the full set equally.
"""
import numpy as np,torch
from choice8 import critical,clamp
from word8 import Text,boundsec
from vote8 import risk
from judgment8 import make
from rescore8 import compute
def alternatives(row,words,alphabet,idx,d,limit=8):
 s=Text(row['raw'],d['logits'],idx)
 if not s.aligned or not s.flat:return []
 occupied={(v['word'],v['u'],v['v']) for v in row['offers']}
 candidates=[]
 for w in words:
  z=w.lower()
  if z in s.flat or len(z)>6 or not z.isalnum():continue
  for p,u,v in alphabet.neighbors(s,z):
   l,r=s.raw_span(u,v);old=s.raw[l:r]
   if not old.isalnum() or (w,l,r) in occupied:continue
   if old==z or s.raw[:l].endswith(w) or s.raw[r:].startswith(w):continue
   if p<.51 or old[0].lower()==z[0] or not old[0].isalpha():continue
   if old[0].isascii() or z[0].isascii() or risk(w)!=risk(old):continue
   a,b=s.span(u,v)
   # Length-contraction is allowed. Keep a diverse set of word and start positions.
   sim=alphabet.similar(old[0].lower(),z[0])
   priority=.55*p+.45*sim+.05*(len(old)==len(z))+.08*int(len(z)>1)
   candidates.append(dict(word=w,old=old,u=l,v=r,loc=s.center(u,v),left=a,right=b,anchor=p,sim=sim,priority=priority))
 ranked=sorted(candidates,key=lambda a:(-a['priority'],a['u'],a['word']))
 kept=[];seen=set()
 for obj in ranked:
  if len(kept)>=limit:break
  key=obj['word'],obj['u']
  if key not in seen:kept.append(obj);seen.add(key)
 return kept
@torch.inference_mode()
def rescore(model,raw,extra,audio):
 if not extra:return
 try:compute(model,[dict(raw=raw,offers=extra)],[audio])
 except ValueError as err:
  if str(err) not in ('length','special token'):raise
def eligible(z,rule):
 if 'll' not in z:return False
 a,b,c=z['ll'],z['txt'],z['tRight']
 if rule=='narrow':return a>=-4.2 and b>=.10 and c>=.45
 if rule=='medium':return a>=-5.5 and b>=.05 and (c>=.35 or b>1.5)
 if rule=='wide':return a>=-6.5 and b>=-.5 and (c>=.15 or b>.4)
 raise ValueError(rule)
def review(row,hits,seconds,offset,rule):
 seen={v['word'] for v in hits}
 valid=[v for v in row.get('echo',[]) if v['word'] not in seen and eligible(v,rule)]
 if not valid:return []
 x=max(valid,key=lambda x:x['ll']+.3*clamp(x['txt'],-2.,3.)+.1*clamp(x['tRight'],-2.,3.))
 a,b=boundsec(x['left'],x['right'],seconds,offset)
 cause='原稿里有相似读法，换词后文意可通。整句差 %.1f，只看文字差 %.1f。未凭登记音确认，请听上下文'%(x['ll'],x['txt'])
 return [make(x['word'],a,b,'待听',clamp(.2*x['ll'],-1.8,.0),'近音和文意',cause,x['old'])]
