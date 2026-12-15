"""Use the already opened V5.1 development panel for numerical calibration, never for promotion."""
from trial8 import *
from sklearn.metrics import average_precision_score
from evidence8 import permutation
def report(y,x,hours,levels):
 # One vote per (word, utterance), not a restricted target list.
 pos=y.sum()
 top=(y&(x==x.max(1,keepdims=True))&((x==x.max(1,keepdims=True)).sum(1,keepdims=True)==1)).sum()
 ordered=np.argsort(-x.flatten(),kind='stable');v=y.flatten()[ordered].cumsum()
 at=np.arange(1,len(v)+1)
 z=x.flatten()[ordered]
 last=np.r_[z[:-1]!=z[1:],True]
 alpha=np.flatnonzero(((v/at)>=.8)&last)
 best=len(alpha) and alpha[-1]
 f1=2*v/(at+y.sum())
 k=np.where(last,f1,-1).argmax()
 res=dict(ap=round(float(average_precision_score(y.flatten(),x.flatten())),5),top=int(top),positive=int(pos),
           bestf=round(float(f1[k]),4),bestth=round(float(x.flatten()[ordered[k]]),5),p80=round(float(x.flatten()[ordered[best]]),5) if len(alpha) else None)
 out=[]
 for threshold in levels:
  pick=x>=threshold;p=(y&pick).sum();fp=(~y&pick).sum()
  out.append((threshold,int(p),int(fp),round(float(p/max(1,p+fp)),3),round(float(p/pos),3),round(float(fp/hours),1)))
 res['curve']=out
 return res
def app(dir,label):
 data,g=source(label);words=wordlist(label)
 gold=np.array([[w in r['ref'] for w in words] for r in g],bool)
 sec=np.load(dir/label/'scores0.npz')['durations']
 hours=sum(np.load(f)['durations'].sum() for f in (dir/label).glob('scores*.npz'))/3600.
 table={}
 for mode in ['r07','duet','patch','gridA','gridB','mix','sound','salt']:
  obs=np.load(dir/label/(('sound' if mode=='salt' else mode)+'.npz'))
  assert obs['qid'].tolist()==[str(r['id']) for r in g]
  orig=obs['rid'].tolist();idx=[orig.index(w) for w in words];assert len(idx)==len(orig)
  if mode=='salt':idx=[idx[i] for i in permutation(words,mode)]
  levels=([.08,.12,.15,.18,.2,.22,.24,.26,.28,.30] if mode in ('r07','duet') else [1.1,1.16,1.2,1.25,1.31,1.35,1.4] if mode=='patch' else [3.4,3.8,4.1,4.3,4.6,5.,5.4,6.])
  for kind in (['raw','score'] if mode in ('r07','duet','patch') else ['score']):
   sub=report(gold,obs[kind][:,idx],hours,levels if kind=='score' else [])
   print('[CURVE]',label,mode,kind,sub)
   table[mode+'.'+kind]=sub
 return table
if __name__=='__main__':
 folder=Path(sys.argv[1]);a={p:app(folder,p) for p in sys.argv[2:]}
 with open(folder/'calibration.json','x') as f:json.dump(a,f,indent=1)

