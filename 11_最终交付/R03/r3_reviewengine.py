"""Pause verification extension. Keep the first prediction in the structured trace.
Never silently downgrade a contradictory negation or change a reported number.
The original engine.py remains the common decoder and service implementation."""
import collections,re,unicodedata,time
import engine as old
def strip(t):return t.replace('[听不清]','').replace('[不确定]','').strip()
def plain(t):return ''.join(c for c in unicodedata.normalize('NFKC',strip(t)).lower() if c.isalnum())
def mark(s):return s if s.startswith('[不确定]') else '[不确定]'+s
def evidence(text):
 s=plain(text)
 return tuple(re.findall(r'还没|不要|不能|没|不|甭|别|勿|莫|无|未|非|大概|左右|差不多|约|改为|改成|[0-9零一二三四五六七八九十两幺百千万亿半]+',s))
def review(r,pieces,spans):
 r['pause_check']=len(pieces)
 r['check_tokens']=sum(o['tokens'] for o in pieces)
 r['check_status']=[o['status'] for o in pieces]
 r['time_spans']=[[round(i/old.SR,4),round(j/old.SR,4)]for i,j,_ in spans]
 whole=r['hyp'];x=plain(whole)
 audible=[o for o in pieces if o['status']!='silent']
 usable=[o['status']=='ok' and bool(plain(o['hyp']))for o in audible]
 failed=not all(usable) or not audible
 combined='\n'.join(o['hyp'] if ok else '[听不清]' for o,ok in zip(audible,usable))
 y=plain(combined)
 def take(text):
  r.update(whole_hyp=whole,hyp=mark(text),used_parts=True,empty=not bool(plain(text)))
 if failed:r['check_incomplete']=True
 if not x:
  if y:
   take(combined)
   if failed:r['status']='partial'
   else:r['restored_from_empty']=True
  else:r.update(hyp='[听不清]',status='empty',empty=True)
  return
 if failed:
  r['hyp']=mark(whole)
  if y:r['alternate_review']=combined
  return
 if x==y:return
 # Distinguish substantial omission from ordinary alternative wording.
 # A first pass carrying a conflicting critical item must remain available.
 left=evidence(whole);right=evidence(combined)
 if left!=right:
  r['critical_conflict']=True
  r['hyp']=mark(whole)
  r['alternate_review']=combined
 if len(y)-len(x)>=4 and len(x)<.8*len(y):
  it=iter(right)
  if all(v in it for v in left):
   take(combined)
   r.pop('alternate_review',None)
  else:r['review_conflict']=True
class Engine(old.Engine):
 def recognize(self,xs,diagnostic=False):
  def simple(waves):
   result=[dict(hyp='[听不清]',tokens=0,status='silent',empty=True) for w in waves]
   active=[(i,w)for i,w in enumerate(waves) if not old.silence_or_noise(w)]
   for k in range(0,len(active),32):
    ix,ys=zip(*active[k:k+32])
    for j,o in zip(ix,self.batch(ys,diagnostic=diagnostic),strict=True):result[j]=o
   return result
  whole=simple(xs)
  pending=[];waves=[]
  for i,(x,r)in enumerate(zip(xs,whole,strict=True)):
   if r['status']!='ok':continue
   cuts=list(old.bounds(x,pauses=True))if self.cfg['pauses'] else []
   if len(cuts)>1:
    pending.append((i,len(waves),cuts))
    waves.extend(x[a:b]for a,b,h in cuts)
   elif not plain(r['hyp']):r.update(hyp='[听不清]',status='empty',empty=True)
  if pending:
   parts=simple(waves)
   for i,k,cuts in pending:review(whole[i],parts[k:k+len(cuts)],cuts)
  return whole
def tests():
 def run(t,seq):
  z=dict(hyp=t,tokens=len(t),empty=not plain(t),status='ok')
  cuts=[(i*16000,(i+1)*16000,False) for i in range(len(seq))]
  review(z,[dict(status=s,tokens=len(x),hyp=x)for s,x in seq],cuts)
  return z
 u=run('[听不清]',[('silent','[听不清]'),('ok','后来又出发了')])
 assert u['used_parts'] and u['status']=='ok' and plain(u['hyp'])=='后来又出发了'
 v=run('明天能去',[('ok','明天'),('ok','不能去')])
 assert v['hyp'].startswith('[不确定]') and v['critical_conflict'] and '不' in v['alternate_review']
 w=run('明天不去了',[('ok','明天去了'),('ok','到了以后再跟你说')])
 assert w['review_conflict'] and plain(w['hyp'])=='明天不去了'
 w=run('[听不清]',[('cap','截断'),('ok','我再问问')])
 assert w['status']=='partial' and plain(w['hyp'])=='我再问问' and '[听不清]' in w['hyp']
 w=run('三点',[('ok','三点'),('ok','不对四点左右')])
 assert w['used_parts'] and plain(w['hyp'])=='三点不对四点左右'
 w=run('明早出发',[('ok','明早'),('ok','出发')])
 assert w['hyp']=='明早出发'
 print('[REVIEW PASS]')
if __name__=='__main__':tests()
