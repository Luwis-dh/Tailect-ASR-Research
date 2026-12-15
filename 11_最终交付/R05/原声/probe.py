import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np,torch,json,hashlib
D=Path(__file__).resolve().parent
def rows(f):return [json.loads(x) for x in (D/f).read_text().splitlines()]
def read(key):return torch.load('/dev/shm/r05/'+key+'.pt',map_location='cpu',weights_only=True,mmap=True)
def unit(x):return x/np.maximum(1.e-6,np.linalg.norm(x,axis=-1,keepdims=True))
def sample(x,a,b):
 pos=np.linspace(a,b,6,axis=-1).clip(0,len(x)-1)
 u=pos.astype(int);w=(pos-u).astype('float32')[...,None]
 return unit(((1-w)*x[u]+w*x[(u+1).clip(max=len(x)-1)]).reshape(-1,6*x.shape[-1]))
def windows(x):
 ab=np.array([(i,i+n-1) for n in [4,6,8,10,12] for i in range(len(x)-n+1)] or [(0,len(x)-1)])
 v=sample(x,*ab.T)
 for i in [0,len(ab)//2,len(ab)-1]:np.testing.assert_allclose(v[i],sample(x,*ab[i])[0],atol=1.e-6)
 return v,ab
def nearest(x,t):
 v,ab=windows(x)
 single=v@t.T
 s=np.sort(single,axis=1)[:,-3:].mean(axis=1)
 i=s.argmax()
 return float(s[i]),ab[i].tolist(),v[i]
def main():
 a=rows('alias.jsonl')
 ids=list(map(int,(D.parent/'train.ids').read_text().splitlines()))
 raw=[]
 for z,ln in zip(a,(D/'alias_pre.txt').read_text().splitlines()):
  i,lab,l,h,_=ln.split()
  assert z['id']=='A%02d'%int(i)
  z.update(l=round((z['start']+float(l))*13),h=round((z['start']+float(h))*13)-1,y=lab)
  j=ids.index(z['i']);raw.append(read('train'+str(j//1024*1024))[j%1024][:,1].float().numpy())
 mu=np.vstack(raw).mean(0);sd=np.vstack(raw).std(0)
 def standard(x):return unit((x-mu)/np.maximum(1.e-5,sd))
 xs=list(map(standard,raw));q=standard(read('mine.queries')[0][:,2].float().numpy())
 t=sample(q,round(1.59*13),round(2.27*13)-1)
 hits=[]
 for x,z in zip(xs,a):
  s,ab,v=nearest(x,t)
  if z['k'] in ('老婆','媳妇'):hits.append((s,z['id'],v,z['y'],z['l']<=(sum(ab)/2)<=z['h']))
 hits.sort(reverse=True)
 strong=[];ctrl=[];neg=[]
 for x,z in zip(xs,a):
  v=sample(x,z['l'],z['h'])
  if z['y']=='y':
   strong.append(v)
   h=z['h']-z['l'];l=(len(x)-1-h if z['l']+z['h']<len(x) else 0)
   ctrl.append(sample(x,l,l+h))
  elif z['y']=='n' and z['k'] in ('老婆','媳妇'):neg.append(v)
 assert len(strong)==24 and len(hits)==38
 bank=dict(seed=t,manual24=np.vstack(strong),auto12=np.vstack([z[2] for z in hits[:12]]),auto38=np.vstack([z[2] for z in hits]),shift24=np.vstack(ctrl),negative=np.vstack(neg))
 rec={'freeze':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'training_rank':[(s,i,y,k) for s,i,v,y,k in hits],'stats':{}}
 features=[standard(x[:,2].float().numpy()) for x in read('mine.inputs')]
 predictions={k:[nearest(x,T)[:2] for x in features] for k,T in bank.items()}
 gold={z['id']:z for z in rows('gold.jsonl') if z['q']=='q01'}
 labels=[gold[z['id']] for z in rows('inputs.jsonl')]
 for title,f in [('primary',lambda z:True),('strict',lambda z:z['id'] not in ('M007','M015')),('unseen',lambda z:z['seen_sp']==False),('unknown',lambda z:z['seen_sp']==None)]:
  group={}
  for k,p in predictions.items():
   order=sorted([i for i,z in enumerate(labels) if f(z) and z['id'] not in ('M055','M086') and not z['ambiguous']],key=lambda i:-p[i][0])
   ix=[i for i in order if labels[i]['form']]
   ok=[labels[i]['span'][0]<=(sum(p[i][1])+1)/26<=labels[i]['span'][1] for i in ix]
   r=np.array([1+order.index(i) for i in ix])
   group[k]=dict(n=len(order),pos=len(ix),ap=round(np.mean(np.arange(1,len(ix)+1)/r),4),h3=int(sum(r<=3)),h10=int(sum(r<=10)),center=sum(ok),centerTop10=int(sum((r<=10)&np.array(ok))),ranks=r.tolist(),top=[labels[i]['id'] for i in order[:10]])
  rec['stats'][title]=group
 rec['predictions']=predictions
 (D/'probe.out.json').write_text(json.dumps(rec,indent=1))
if __name__=='__main__':main()
