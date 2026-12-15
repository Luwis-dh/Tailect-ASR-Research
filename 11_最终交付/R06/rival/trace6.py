"""Unlabelled CPU-only audit of raw model tensors."""
from pathlib import Path
from collections import defaultdict
from safetensors import safe_open
import torch, json,time,math
D=Path(__file__).resolve().parent
APP=D.parents[2]/'Tiantai_ASR_R03'
V=APP/'guard51/model'
F=APP/'model'
B=D.parents[2]/'Qwen3-ASR-1.7B'
def tensors(p):
 fs=[safe_open(str(f),framework='pt',device='cpu') for f in sorted(p.glob('*.safetensors'))]
 return {k:f for f in fs for k in f.keys()}
def trace():
 torch.set_num_threads(3)
 t=time.time()
 b,v,f=map(tensors,[B,V,F])
 assert set(b)==set(f) and set(b)-set(v)=={'thinker.lm_head.weight'}
 for src in [b,f]:
  x='thinker.lm_head.weight';y='thinker.model.embed_tokens.weight'
  print('head tied',torch.equal(src[x].get_tensor(x),src[y].get_tensor(y)))
 stats={}
 for i,k in enumerate(sorted(v)):
  if i%100==0:print('compared',i,round(time.time()-t,1))
  tensors0=[m[k].get_tensor(k) for m in (b,v,f)]
  a,u,w=tensors0
  assert a.shape==u.shape==w.shape
  if torch.equal(a,u) and torch.equal(a,w):continue
  ag=[]
  for c,j,h in zip(*(z.flatten().split(2**20) for z in tensors0)):
   x,y=j.float()-c.float(),h.float()-c.float()
   ag.append([c.float().square().sum().item(),x.square().sum().item(),y.square().sum().item(),x.dot(y).item(),(x*y<0).sum().item(),((x!=0)&(y!=0)).sum().item(),(x!=0).sum().item(),(y!=0).sum().item()])
  stats[k]=[sum(g) for g in zip(*ag)]
 out={}
 groups=defaultdict(list)
 for k,z in stats.items():
  a=k.split('.')
  groups['.'.join([a[1],a[-2]])].append(z)
 for k,vv in sorted(groups.items()):
  ww,uu,ff,dot,cross,both,uc,fc=[sum(g) for g in zip(*vv)]
  out[k]=dict(n=len(vv),v=math.sqrt(uu/ww),f=math.sqrt(ff/ww),cos=dot/math.sqrt(max(uu*ff,1e-20)),opposite=cross/max(both,1),changed_v=uc,changed_f=fc)
  print(k,len(vv),*[round(x,4) for x in list(out[k].values())[1:5]])
 (D/'trace6.json').write_text(json.dumps(dict(metrics=out,by_layer=stats),indent=2))
 print('[DONE]',len(stats),round(time.time()-t,2))
if __name__=='__main__':trace()
