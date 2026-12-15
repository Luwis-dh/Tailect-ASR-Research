"""Experimental chronological whole-utterance routing for short requests.
Uses all samples. Never selects a new wording over a conflicting critical expression."""
import re,unicodedata
from collections import Counter
import numpy as np
import r3_stream as s
r=s.review
SR=16000
ROUTES=('original','pre230','medoid','same3')
def facts(t):
 v=r.plain(t)
 return tuple(re.findall('不对|不是|不要|不能|别|不|没有|没|从未|未|无|勿|莫|甭|并非|改口|改为|改成|大概|约|左右|大约|差不多|将近|不到|[0-9零一二三四五六七八九十百千万亿两幺半]+(?:点|秒|分|岁|元|月|年|天|号|辆|米|斤|块|公里|个)?',v))
def distance(a,b):
 p=list(range(len(b)+1))
 for i,v in enumerate(a):
  q=[i+1]
  for j,w in enumerate(b):q.append(min(q[-1]+1,p[j+1]+1,p[j]+int(v!=w)))
  p=q
 return p[-1]
def usable(x):
 return x.get('status')=='ok' and r.plain(x['hyp']) and not any(x.get(k)for k in ('first_stop','check_incomplete','review_conflict','critical_conflict','restored_from_empty','used_parts'))
def pick(rows):
 original=rows[0].copy()
 q=dict(choice=0,status=[z['status']for z in rows],tokens=[z['tokens']for z in rows],reviews=[z.get('pause_check',0)for z in rows],
        repeated=[bool(z.get('first_stop'))for z in rows],tied=False,veto=False,disagreement=False,fallback=False)
 if len(rows)==1:return original,q
 assert len(rows)==3
 if not all(map(usable,rows)):
  q['fallback']=True
  return original,q
 t=[r.plain(z['hyp'])for z in rows]
 q['disagreement']=len(set(t))!=1
 cost=[sum(distance(x,y)for x in t)for y in t]
 choice=min(range(3),key=cost.__getitem__)
 q['tied']=len({t[i] for i,x in enumerate(cost)if x==min(cost)})>1
 if choice:
  z=rows[choice]
  if facts(original['hyp'])!=facts(z['hyp']) or len(t[0])-len(t[choice])>=4:
   q['veto']=True
   original['alternate_review']=z['hyp'];original['hyp']=r.mark(original['hyp'])
   return original,q
  new=z.copy();new['whole_hyp']=original['hyp'];q['choice']=choice
  if '[' in original['hyp']:new['hyp']=r.mark(new['hyp'])
  return new,q
 return original,q
def eligible(x):return 0<len(x)<=9*SR and not s.silence_or_noise(x) and len(list(r.old.bounds(x,pauses=True)))==1
def request(model,x,mode):
 assert mode in ROUTES and 0<len(x)<=30*SR
 use=eligible(x)
 def add(pre):
  l=pre*16
  y=np.pad(x,(l,(340-pre)*16))
  assert np.array_equal(y[l:l+len(x)],x)
  return y
 if not use or mode=='original':xs=[x]
 elif mode=='pre230':xs=[add(230)]
 elif mode=='same3':xs=[x,x,x]
 else:xs=[x,add(110),add(230)]
 a=model.recognize(xs)
 z,k=pick(a)
 k.update(eligible=use,attempts=len(a))
 return z,k
def test():
 def out(t,status='ok'):return dict(status=status,tokens=len(t),hyp=t)
 x=out('大概三点')
 y=out('大概四点')
 z,k=pick([x,y,y]);assert k['veto'] and '三' in z['hyp'] and '四' in z['alternate_review']
 a=out('我不去');b=out('我去')
 assert pick([a,b,b])[1]['veto']
 assert pick([x,y,out('','empty')])[1]['fallback']
 assert pick([x,x,x])[1]['choice']==0
 assert pick([out('个头'),out('石头'),out('石头')])[1]['choice']==1
 assert pick([out('还要负责商品筛选'),out('还要'),out('还要')])[1]['veto']
 assert pick([out('红'),out('蓝'),out('绿')])[1]['tied']
 assert distance('绿豆','红绿豆')==1
 print('[ROUTE PASS]')
if __name__=='__main__':test()
