"""Opened episodes, paired projection controls. No R08 gold in this script."""
from unittrain8 import *
from inspectmeta8 import material,summary
from tapes8 import geth
from listener8 import spanmask
def unitload(name):
 f=D/(name+'.pt')
 if name=='gridB':f=G/(name+'.pt')
 z=load(f);mode=z['spec'].get('mode','ctc')
 if mode!='ctc':assert digest(PCA)==z['spec']['pca']
 v=Grid(dim=width(mode));v.load_state_dict(z['net'])
 return v.cuda().eval().requires_grad_(False),mode
def read8(group,p):
 out=[]
 for j,b,f in qchunks(group):
  z=load(f,mmap=True);assert z['ids']==[r['id'] for r in b]
  out.extend(p(z['x'].cuda()).cpu().split(z['lengths']))
 return out
def assemble(label,p):
 w,t,x,g,y=material('hearB',label)
 if label=='proxy':s=[(a['word'],a,b) for a,b in zip(getpart('mine'),read8('mine',p))]
 else:
  s=[(a['ref'],a,b) for a,b in zip(getpart('learn'),read8('learn',p)) if a['kind']=='word' and a['ref'] in w]
  if label=='cold':s+=[(a['word'],a,b) for a,b in zip(getpart('coldref'),read8('coldref',p))]
 clips={k:trim(b,engine.read_audio(a['audio'])) for k,a,b in s}
 assert set(clips)==set(w)
 rs=torch.stack([clips[k] for k in w])
 cs=torch.stack([resample(u,16) for u in t])
 u=[]
 for group in {'proxy':['practice'],'cold':['cold'],'dev':['dev','lock'],'old':['fresh','foil']}[label]:
  u+=read8(group,p)
 assert list(map(len,u))==list(map(len,x))
 return w,rs,cs,u,x,y
def combo(mode,a,b):
 if mode=='ctc':return b.float()
 if mode=='joined':return inputs(torch.cat([a.float(),b.float()],-1),mode)
 return inputs(a.float(),mode)
@torch.inference_mode()
def score(mod,mode,a,b,xx,yy):
 k=mod.key(combo(mode,a.cuda(),b.cuda()))
 out=[];time=[]
 for j in range(0,len(xx),16):
  u=xx[j:j+16];v=yy[j:j+16]
  a=nn.utils.rnn.pad_sequence(u,batch_first=True).cuda()
  b=nn.utils.rnn.pad_sequence(v,batch_first=True).cuda()
  h=combo(mode,a,b)
  m=spanmask(torch.tensor(list(map(len,u)),device='cuda'),h.size(1))
  q=mod.search(h,m)
  d=[]
  for i in range(0,len(k[0]),20):
   d.append(mod.score(q,[z[i:i+20] for z in k],m))
  s,t=torch.cat(d,1).max(2);out.append(s.cpu());time.append(t.cpu())
 return torch.cat(out).numpy(),torch.cat(time).numpy()
@torch.inference_mode()
def run(models,labels):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.4)
 p=Project()
 objs={s:unitload(s) for s in models}
 for lab in labels:
  w,r,c,x,z,y=assemble(lab,p)
  hist={}
  for name,(mod,mode) in objs.items():
   path=R/'training'/f'unit.{name}.{lab}.npz'
   if path.exists():
    f=np.load(path)
    assert f['w'].tolist()==w and np.array_equal(y,f['y'])
    a=f['a']
   else:
    a,t=score(mod,mode,r,c,x,z)
    assert np.isfinite(a).all()
    with open(path,'xb') as f:np.savez(f,a=a,t=t,w=w,y=y)
   hist[name]=a
   print('[METRIC]',lab,name,summary(a,y))
  for name,v in hist.items():
   if name=='gridB' or 'gridB' not in hist:continue
   print('[MEAN]',lab,name,summary(.50*v+.50*hist['gridB'],y))
if __name__=='__main__':run(sys.argv[1].split(','),sys.argv[2:])

