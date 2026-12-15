"""Measure sound-only one-shot on previously opened validation utterances. No decoder or new panels."""
from gauges8 import *
def targets():
 b=getpart('mine');v=getpart('practice');w=[r['word'] for r in b];y=np.array([[t in z['ref'] for t in w] for z in v],bool)
 return b,v,w,y
@torch.inference_mode()
def earlier():
 torch.set_num_threads(2)
 from parser7 import net
 e=engine.Engine(A/'model')
 bridge=net(Bridge,'ctc7.pt')
 metric=net(nets.Relate,'relate900.pt');duet=net(nets.Duet,'duet2000.pt')
 b,v,w,y=targets()
 def extract(rows):
  res=[]
  for t in range(0,len(rows),20):
   raw=[engine.read_audio(z['audio']) for z in rows[t:t+20]]
   h=nets.encode(e.w,raw)
   with torch.autocast('cuda',dtype=torch.bfloat16):u=bridge.hidden(torch.cat(h).cuda())
   res.extend(u.float().split(list(map(len,h))))
  return res
 h=extract(b);k0=[cut(x,z) for x,z in zip(h,b)]
 k=metric(torch.stack([x.mean(0) for x in k0]))
 c=duet(torch.stack([resample(x,7) for x in k0]))
 xs=extract(v)
 save(dict(b=[x.cpu().half() for x in k0],x=[x.cpu().half() for x in xs],w=w),C/'earlier.pt')
 raw=[];times=[]
 for i in range(0,len(xs),48):
  xx=xs[i:i+48];h=nn.utils.rnn.pad_sequence(xx,batch_first=True)
  mask=spanmask(torch.tensor(list(map(len,xx)),device='cuda'),h.size(1))
  u=metric(F.avg_pool1d(h.transpose(1,2),7,1,3,count_include_pad=False).transpose(1,2))@k.T
  p=duet.scan(h)@c.T
  sim=torch.stack([u,p,(2.8*u+3*p)/5.8]).masked_fill(~mask[None,:,:,None],-1.)
  a,t=sim.max(2);raw.append(a);times.append(t)
 bg=load(A/'calib7.pt','cuda')
 z=bg['y'].float()@k.T;zz=bg['z'].float()@c.T
 cuts=torch.stack([z,zz,(2.8*z+3*zz)/5.8]).quantile(.9993,dim=1)
 raw=torch.cat(raw,axis=1).cpu().numpy();times=torch.cat(times,axis=1).cpu().numpy()
 for i,n in enumerate(['orig6','duet','old']):
  a=raw[i];adj=a-cuts[i].cpu().numpy()
  np.savez(C/f'proxy.{n}.npz',raw=a,adj=adj,y=y,t=times[i],words=w)
  print('[METRIC]',n,'raw',summary(a,y),'bg',summary(adj,y))
@torch.inference_mode()
def custom(name):
 torch.set_num_threads(2);base,net=tracker(name);b,v,w,y=targets()
 supports=geth(base,'mine');xs=geth(base,'practice')
 key=net.key(torch.stack([resample(cut(x,z)) for x,z in zip(supports,b)]).float().cuda())
 g=getpart('learn');a=geth(base,'learn')
 ids=[i for i,r in enumerate(g) if r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK];random.Random(845).shuffle(ids)
 bg=[a[i] for i in ids[:810]]
 def calc(x):
  vv=[];tt=[]
  for j in range(0,len(x),48):
   hh=x[j:j+48];h=nn.utils.rnn.pad_sequence(hh,batch_first=True).float().cuda()
   mask=spanmask(torch.tensor(list(map(len,hh)),device='cuda'),h.size(1))
   sim=net.search(h)@key.T
   val,t=sim.masked_fill(~mask[:,:,None],-1.).max(1)
   vv.append(val);tt.append(t)
  return torch.cat(vv).cpu().numpy(),torch.cat(tt).cpu().numpy()
 z,_=calc(bg);raw,t=calc(xs)
 adj=raw-.72*np.quantile(z,.98,axis=0)
 np.savez(C/f'proxy.{name}.npz',raw=raw,adj=adj,y=y,t=t,words=w,bg=z)
 print('[METRIC]',name,'raw',summary(raw,y),'adj',summary(adj,y))
if __name__=='__main__':
 for name in sys.argv[1:]:
  if name=='old':earlier()
  else:custom(name)

