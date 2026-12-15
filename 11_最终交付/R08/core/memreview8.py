"""Summaries of already-opened short teaching and invented-name exercises.
Text confusions are counted even when ASR characters are similar. No phone data.
"""
from trymem8 import fmt,retag,rename
from trial8 import source,wordlist,normalize,rows,MASK,counts,R
from aliasjudge8 import assignment
from intake8 import sha_file
from rapidfuzz.distance import Levenshtein as L
import numpy as np,json,time
def boolmap(strings,words):
 return np.array([[k in v for k in words] for v in strings],bool)
def trial(name,label):
 ids,truth=source(label);w=wordlist(label);nm=rename(w)
 info=dict(name=name,bank=len(w),n=len(truth),runs={})
 strings=[z['ref'] for z in truth]
 norm=boolmap(strings,w)
 temp=[assignment(s,nm) for s in strings]
 need=np.array([[v in a[1] for v in w] for a in temp])
 tags=list(map(nm.get,w))
 tt=boolmap([v[0] for v in temp],tags)
 info.update(original=int(norm.sum()),names=int(need.sum()),drop=int(norm.sum()-need.sum()),
             accidental_truth=int((tt&~need).sum()),accidental_original=int(boolmap(strings,tags).sum()))
 cache={}
 for mode in ['normal','wrong','free','script','alias','aliaswrong']:
  p=fmt(name,label,mode)
  if not p.exists():
   assert name=='mentorReal' and mode=='aliaswrong';continue
  d=rows(p)
  assert [v['id'] for v in d]==[r['id'] for r in ids]
  text=[normalize(v['text']) for v in d];art=mode.startswith('alias')
  cand=np.array([[k in h['candidate'] for k in (tags if art else w)] for h in d])
  ref,emit=(need,boolmap(text,tags)) if art else (norm,boolmap(text,w))
  out=counts(tags if art else w,([retag(z,nm) for z in truth] if art else truth),text)
  def pack(mask):
   t=ref&mask;hit=t&emit;fp=(~ref)&emit&mask;active=t.any(0)
   return dict(events=int(t.sum()),hit=int(hit.sum()),false=int(fp.sum()),false_rows=int(fp.any(1).sum()),
     hallucinated=int((fp.any(1)&~t.any(1)).sum()),macro=float(np.mean(hit[:,active].sum(0)/t[:,active].sum(0))) if active.any() else None,
     proposed=int((cand&t).sum()),hit_and_proposed=int((hit&cand).sum()),false_and_proposed=int((fp&cand).sum()))
  new=np.broadcast_to(np.array([s not in MASK for s in w]),ref.shape)
  two=np.broadcast_to(np.array([len(s)==2 for s in w]),ref.shape)
  out.update(source=sha_file(p),all=pack(np.ones_like(ref)),new=pack(new),doubles=pack(new&two))
  assert (not art or info['accidental_truth']) or out['all']['hit']==out['hit']
  info['runs'][mode]=out;cache[mode]=emit
  print('[STUDY]',name,label,mode,out['all']['hit'],out['all']['events'],out['all']['false'],out['new']['hit'],out['doubles']['hit'],out['doubles']['events'],out['doubles']['false'],out['cer'])
 for a,b in [('normal','wrong'),('normal','script'),('normal','free'),('alias','aliaswrong')]:
  if b not in cache:continue
  t=need if a=='alias' else norm
  first=cache[a]&~cache[b];second=cache[b]&~cache[a]
  info['vs_'+b]=dict(positive_gain=int((first&t).sum()),positive_loss=int((second&t).sum()),
   false_gain=int((first&~t).sum()),false_loss=int((second&~t).sum()))
 return info
if __name__=='__main__':
 d=[trial(k,v) for k in ['mentorB','mentorReal','mentorQuiet'] for v in ['cold','proxy']]
 with open(R/'logs/remember8.json','x') as f:json.dump(d,f,allow_nan=False,indent=1)

