"""Matched development: keep spelling, audio, alignment and control evidence separate."""
from metatrain8 import *
from gauges8 import summary,oldset
from proxy8 import targets
def material(base,label):
 if label=='proxy':
  b,v,w,y=targets();rt=[cut(x,z) for x,z in zip(geth(base,'mine'),b)]
  xs=geth(base,'practice')
 else:
  b=bank8(base,label=='cold')
  w=sorted(b);rt=[b[t] for t in w]
  parts={'dev':['dev','lock'],'fresh':['fresh'],'old':['fresh','foil'],'cold':['cold'],'neg':['foil'],'reserve':['reserve']}[label]
  v,y=oldset(parts,w);xs=[]
  for p in parts:xs+=geth(base,p)
 return w,rt,xs,v,y
def background(base,n=1024):
 g=getpart('learn');a=geth(base,'learn')
 ids=[i for i,r in enumerate(g) if r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK]
 random.Random(845).shuffle(ids)
 return [a[i] for i in ids[:n]]
@torch.no_grad()
def project(net,refs,words):
 keys,bias=net.key(torch.stack([resample(x,16) for x in refs]).float().cuda())
 text=net.text(net.charids(words,'cuda'))
 return keys,bias,text
@torch.no_grad()
def calc(net,params,xs):
 k,bi,tx=params;a=[];ti=[];sc=[];taus=[]
 for j in range(0,len(xs),48):
  v=xs[j:j+48];h=nn.utils.rnn.pad_sequence(v,batch_first=True).float().cuda()
  m=spanmask(torch.tensor(list(map(len,v)),device=h.device),h.size(1))
  q=net.search(h,m)
  s=net.match(q,k,bi)
  t=q@tx.T
  u=torch.stack([s,t,.50*s+.50*t,.50*s.roll(1,-1)+.50*t],0)
  c,d=u.flatten(2,3).masked_fill(~m.repeat_interleave(q.size(2),dim=-1)[None,:,:,None],-1.).max(2)
  a.append(c);ti.append(d//q.size(2));sc.append(d%q.size(2))
  taus.append(torch.stack([s,t],dim=0).flatten(2,3).gather(2,d[2][None,:,None,:].expand(2,-1,-1,-1)).squeeze(2))
 return [torch.cat(z,1).cpu().numpy() for z in (a,ti,sc,taus)]
@torch.inference_mode()
def evaluate(name,labels):
 torch.set_num_threads(2);base,net=loadmeta(name);bg=background(base);stats={}
 for label in labels:
  w,rt,xs,v,y=material(base,label);params=project(net,rt,w)
  raw,t,rate,at=calc(net,params,xs)
  b,*_=calc(net,params,bg)
  prefix=C/f'meta8.{name}.{label}.npz'
  np.savez(prefix,raw=raw,t=t,at=at,y=y,bg=b,rate=rate,words=w,ids=[r['id'] for r in v])
  stats[label]={}
  for n,(mode,a,d) in enumerate(zip(['sound','script','both','wrong'],raw,b)):
   z=a-np.quantile(d,.985,axis=0)*.60
   r=summary(a,y);s=summary(z,y)
   stats[label][mode]=dict(raw=r,adj=s)
   print('[METRIC]',name,label,mode,r['event'],r['hit1'],r['hit5'],r['ap'],r['p75'],r['bestF1'],'adjusted',s['hit1'],s['ap'],s['p75'],s['bestF1'])
   if label=='cold':
    keep=np.array([len(a)==2 and a not in MASK for a in w])[None,:]&y
    rank=(-a).argsort(1).argsort(1)+1
    print('[EXTRA]',name,mode,int(keep.sum()),int((rank[keep]==1).sum()),'pomelo',rank[y[:,w.index('柚子')],w.index('柚子')].tolist())
 path=R/'logs'/f'metadevelopment.{name}.json'
 if not path.exists():path.write_text(json.dumps(stats,indent=1))
if __name__=='__main__':
 for n in sys.argv[1:]:evaluate(n,['proxy','dev','cold','old'])

