"""Fixed unlabeled pseudo relevance feedback. No answer file read until all scores have been written."""
from detector import *
import runtime5 as rt
def savearray(split,key,s):
 np.save(D/(split+'.'+key+'.npy'),s)
def first(f,split):
 xs=data(split+'.inputs')
 p=D/(split+'.pre.npz')
 if not p.exists():
  outputs=[]
  for i in range(0,len(xs),192):
   a=xs[i:i+192];ys=rt.prep(f.md,a,pad=True)
   o=rt.score(f.md,f.main,a,ys,f.params,pad=True)
   val,loc=post(f.md[0],ys[0],f.words,f.md[1])
   mu,sd=f.main['stats'][2]
   u=(val-mu)/sd
   x=torch.stack([u.clamp(-3,7),(val+9).clamp(-8,9)/2],-1)
   o['text']=rt.combine.apply(x.cpu().numpy(),f.params['text'])
   outputs.append(o)
   if i%960==0:print(split,i)
  np.savez(p,**{k:np.vstack([o[k] for o in outputs]) for k in outputs[0]})
 return dict(np.load(p))
@torch.inference_mode()
def expand():
 torch.set_num_threads(2)
 f=rt.Finder(wrapper=True)
 v=first(f,'vault');fresh=first(f,'fresh')
 m,chars,net,_=f.md
 bg=data('bg')
 tg=prep(m,bg+data('fresh.inputs'))
 z=netproject(net,torch.cat(tg)).split(list(map(len,tg)))
 n=len(bg)
 for key in ['speech','text','both']:
  order=np.argsort(-v[key],axis=0)[:5]
  idx=order.flatten()
  loc=v['speech_loc' if key=='speech' else 'label_loc'][idx,np.tile(np.arange(len(f.words)),5)]
  pool=data('vault.inputs')
  xx=[pool[int(i)] for i in idx]
  ranges=[]
  for (l,r),x in zip(loc,xx):
   if key!='speech':l-=2;r+=2
   ranges.append((max(0,int(l)),min(len(x),int(r+1))))
  q=querybank(net,prep(m,xx),ranges)
  a,_,_=spansearch(q[None],z,net)
  norm=(a[n:]-a[:n].mean(0))/a[:n].std(0).clamp_min(.02)
  scores=norm.cpu().numpy().reshape(len(fresh[key]),5,-1)
  old=fresh[key]
  # fixed half/half within-query standardization, for ranking only
  def unit(x):return (x-x.mean(0))/np.maximum(x.std(0),.001)
  feedback=scores.mean(1)
  savearray('fresh',key,old)
  savearray('fresh',key+'Echo',feedback)
  savearray('fresh',key+'Plus',unit(old)+unit(feedback))
 print('[PREDICTED]')
def score():
 import scorefreq
 words=[z['word'] for z in loadrows(P/'lock.queries.jsonl')]
 gold=lambda split:np.array([[w in z['words'] for w in words] for z in loadrows(P/(split+'.answers.jsonl'))])
 y=gold('fresh');vault=gold('vault')
 out={}
 for k in ['speech','text','both']:
  order=np.argsort(-np.load(D/'vault.pre.npz')[k],axis=0)[:5]
  hits=np.take_along_axis(vault,order,axis=0)
  print('POOL',k,int(hits[0].sum()),int(hits.sum()),int(hits.any(0).sum()))
  for name in (k,k+'Echo',k+'Plus'):
   s=np.load(D/('fresh.'+name+'.npy'))
   r=scorefreq.ranks(y,s);out[name]=r
   r['coverage5']=int(hits.any(0).sum());r['pool_hits5']=int(hits.sum())
   r['top3']=int(np.take_along_axis(y,np.argsort(-s,axis=0)[:3],axis=0).sum())
   print(name,r['mAP'],r['microAP'],r['top3'])
  a,b=[np.array(out[t]['per_word_AP'],float) for t in [k+'Plus',k]]
  d=(a-b)[np.isfinite(a)]
  out[k+'Plus']['ci']=np.quantile(np.random.default_rng(71).choice(d,(10000,len(d))).mean(1),[.025,.975]).tolist()
 (D/'expanded.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 if 'score' not in sys.argv:expand()
 score()
