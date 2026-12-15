"""Make development-only pronunciation proxies from early encoder activations.
Targets are not scored. The 30 groups supplying character means never enter the training stress test.
"""
from pcbase8 import *
@torch.inference_mode()
def make():
 start=time.monotonic()
 g,tr=train();x=tensor('augment',g);foo=align()
 print('[START]',len(g),len(tr),sum(r['group'] in tr for r in g))
 t=Counter();groups=defaultdict(set);paths=[]
 for j,z in enumerate(g):
  p=foo(z['ref'],x[j])
  paths.append(p or [])
  if not p or z['group'] not in tr:continue
  for i,c in enumerate(z['ref']):
   if '一'<=c<='鿿' and 1<=p[i]<len(x[j])-1:
    t[c]+=1;groups[c].add(z['group'])
  if j%4096==0:print('[ALIGN]',j,round(time.monotonic()-start,1))
 lens=np.array([len(p) for p in paths],np.int16)
 pos=np.zeros((len(g),int(max(lens))),np.int16)
 for j,p in enumerate(paths):pos[j,:len(p)]=p
 markwrite('private_pos.npz',dict(n=lens,p=pos))
 cs=sorted(c for c,k in t.items() if k>=12 and len(groups[c])>=5)
 ci={c:i for i,c in enumerate(cs)};gi={s:j for j,s in enumerate(sorted(tr))}
 print('[PROTO]',len(cs),sum(t[c] for c in cs))
 tot=np.zeros((len(cs)*len(gi),2,1024),np.float32)
 count=np.zeros(len(tot),np.int64)
 for j in range(0,len(g),512):
  a=g[j:j+512]
  q=load(C/f'native.augment.{j}.pt')
  assert q['ids']==[r['id'] for r in a] and q['source']=='Qwen3-ASR-1.7B'
  seg=q['x'].split(q['lengths'])
  for k,r in enumerate(a):
   if r['group'] not in tr or not paths[j+k]:continue
   z=seg[k]
   assert len(z)==len(x[j+k])
   ids=[];times=[]
   for c,i in zip(r['ref'],paths[j+k],strict=True):
    if c not in ci or not 1<=i<len(z)-1:continue
    ids.append(len(gi)*ci[c]+gi[r['group']]);times.append(i)
   if not ids:continue
   v=np.array(times)[:,None]+np.array([-1,0,1])
   # Equal temporal smoothing at the anchor, layers 8 and 12 kept separate.
   f=z[v,:2048].float().mean(1).numpy().reshape(len(v),2,1024)
   np.add.at(tot,ids,f);np.add.at(count,ids,1)
  if j%8192==0:print('[TAP]',j,round(time.monotonic()-start,1))
 cnt=count.reshape(len(cs),len(gi))
 assert [int(c) for c in cnt.sum(1)]==[t[c] for c in cs]
 a=tot/np.maximum(count[:,None,None],1).astype('f')
 z=a.reshape(len(cs),len(gi),2,1024).sum(1)/np.sum(cnt>0,1)[:,None,None]
 z=z-z.mean(0)
 z/=np.linalg.norm(z,axis=-1,keepdims=True)
 p=z.transpose(1,0,2)
 rel=np.matmul(p,p.transpose(0,2,1))
 assert np.isfinite(rel).all()
 markwrite('private_proto.npz',dict(cs=np.array(cs),rel=rel.astype('f')))
 py=jsondata('models/outline8.json');codes=np.array([py.get(c,c) for c in cs])
 ix,iy=np.triu_indices(len(cs),1)
 same=codes[ix]==codes[iy]
 before={}
 for im,m in enumerate(rel):
  comp=m[ix,iy];near=np.partition(m,-11,axis=1)[:,-11]
  hit=np.maximum(m[ix,iy]-near[ix],m[ix,iy]-near[iy])>=0
  before[str(im)]=dict(all=stats(comp),same=stats(comp[same]),other=stats(comp[~same]),
    top10=int(hit.sum()),both=int((same&hit).sum()))
 print('[GROUPS]',before)
 f=dict(software={j:digest(D/j) for j in ['pcbase8.py','pcproto8.py']},
   seed=SEED,sha=CHECK['panel/augment.jsonl'],train_groups=len(tr),train_source=sum(r['group'] in tr for r in g),
   total=len(g),aligned=int((lens>0).sum()),allowed_chars=len(cs),hits=sum(t[c] for c in cs),
   pairs=len(ix),same_mandarin=int(same.sum()),similarity=before,
   private={j:digest(D/j) for j in ['private_pos.npz','private_proto.npz']})
 commit('prototype8.json',f)
 print('[DONE]',round(time.monotonic()-start,1))
if __name__=='__main__':make()

