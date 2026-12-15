"""Post-lock. Can a bank of naturally occurring competitors warn of high-scoring false additions?
Fit solely on the permitted 15195. No evaluation recordings in the prototypes.
"""
from pathlib import Path
import numpy as np,torch,sys,json
from collections import Counter
from torch.nn import functional as F
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'auto'));C=Path('/dev/shm/r07')
from nets import Duet
def read(p):return list(map(json.loads,open(p)))
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
def duet():
 m=Duet();m.load_state_dict(load(D/'duet2000.pt')['net']);return m.eval()
@torch.no_grad()
def train():
 occ=load(C/'align.pt')['occ']
 corpus=read(D.parent/'R06/learn.jsonl')
 sel=[v for v in corpus if v['id'] not in (93063,98279,82597)]
 h=np.load(C/'learn_ctc.npz');off=h['offsets'];t=torch.from_numpy(h['h'])
 assert [str(i['id']) for i in sel]==h['ids'].tolist()
 q=duet();items=[];terms=[];count=[]
 for w,events in occ.items():
  if not 2<=len(w)<=4:continue
  subset=[];u=set()
  for i,a,b in events:
   if i in u:continue
   u.add(i);subset.append([max(off[i],off[i]+a-1),min(off[i+1]-1,off[i]+b+1)])
   if len(subset)>=12:break
  if len(subset)<2:continue
  terms.append(w);count.append(len(subset));items.extend(subset)
 out=[]
 for block in torch.tensor(items).split(4096):
  a,b=block.T;j=a[:,None]+((b-a)[:,None]*torch.linspace(0,1,7)).round().long()
  out.append(q(t[j].float()))
 x=torch.cat(out)
 word=torch.repeat_interleave(torch.arange(len(terms)),torch.tensor(count))
 means=F.normalize(torch.zeros(len(terms),x.size(1)).index_add_(0,word,x),dim=1)
 torch.save(dict(terms=terms,keys=means,n=count),D/'rivalscan.pt')
 print('competitors',len(terms),len(x))
@torch.no_grad()
def cache(parts):
 import engine,parser7,lexicon7
 e=engine.Engine(D/'auto/model');ctc=parser7.net(parser7.Bridge,'ctc7.pt')
 for p in parts:
  pred=read(D/(p+'.R07.jsonl'));inputs=read(D/'panel'/(p+'.inputs.jsonl'))
  assert [x['id'] for x in pred]==[x['id'] for x in inputs]
  idx=[i for i,v in enumerate(pred) if any(t['used'] for t in v['hits'])]
  a={}
  for j in range(0,len(idx),16):
   sel=idx[j:j+16];audio=[engine.read_audio(inputs[i]['audio']) for i in sel]
   enc=lexicon7.nets.encode(e.w,audio);lens=list(map(len,enc))
   with torch.autocast('cuda',dtype=torch.bfloat16):v=ctc.hidden(torch.cat(enc).cuda())
   a.update(dict(zip(sel,v.half().cpu().split(lens))))
  torch.save(a,C/(p+'.rivals'))
  print('cache',p,len(a))
@torch.no_grad()
def audit(p):
 from lexicon7 import decode7
 from rapidfuzz.distance import Levenshtein as L
 import re
 def norm(s):return ''.join(c for c in re.sub(r'\[.*?\]','',s) if c.isalnum())
 def sub(t):
  return {t[i:i+n] for n in range(2,5) for i in range(len(t)-n+1)}
 d=load(D/'rivalscan.pt');terms=d['terms'];ids={w:i for i,w in enumerate(terms)};keys=d['keys'];q=duet()
 lex=json.loads((D/'factory7.json').read_text());support={e['word']:q(decode7(e)[None,1:])[0] for e in lex}
 a=load(C/(p+'.rivals'));pred=read(D/(p+'.R07.jsonl'));v51=read(D/(p+'.V51.jsonl'))
 results=[]
 for i,h in a.items():
  xs=q.scan(h.float()[None])[0];allscore=xs@keys.T
  for hit in pred[i]['hits']:
   if not hit['used']:continue
   w=hit['word'];loc=round(hit['end']*13)-8
   if hit['start']>0:loc=round(hit['start']*13)+6
   start=max(0,loc-3);end=min(len(xs),loc+4)
   if start>=end:continue
   m=allscore[start:end].amax(0)
   k=float((xs[start:end]@support[w]).max())
   old,new=norm(v51[i]['text']),norm(pred[i]['text'])
   # Two streams only for analysis. A potential warning can be computed using the old/new pair in the UI.
   rival=sorted([(round(float(m[ids[t]]),3),t) for t in sub(old)-sub(new) if t in ids],reverse=True)
   y=m.topk(5)
   alt=[(round(float(s),3),terms[j]) for s,j in zip(y.values,y.indices)]
   results.append(dict(idx=i,word=w,phrase=round(k,3),best=alt,old_rivals=rival,score=hit['score'],gap=hit['gap']))
 (D/(p+'.comp.json')).write_text(json.dumps(results,ensure_ascii=False))
 for x in results:
  if x['old_rivals'] and x['old_rivals'][0][0]>=max(.52,x['phrase']-.04) or x['idx'] in [1025,1772]:print(x['idx'],x['word'],x['phrase'],x['old_rivals'][:2],x['best'][:2])
if __name__=='__main__':
 torch.set_num_threads(2)
 if sys.argv[1]=='train':train()
 elif sys.argv[1]=='cache':cache(sys.argv[2:])
 else:audit(sys.argv[1])
