"""Optional independent or joint HuBERT detector without any access to speech transcripts."""
from syllable8 import *
from sound8 import Acoustic,full,readbank,decode,run,group,write_or_check,B,queries
from auxrefs8 import paths
from evidence8 import Encoder,G
from gridnet8 import Grid
import sys,time
def cache(label):
 return B/('ssl.'+group(label)+'.pt')
def bank(p):
 z=full(p)
 if 'blind' in z:return z['record_ids'],z['blind']
 a,b,c=readbank(z['config'],__import__('ear8').version())
 return a,b
def readssl(label):
 result={}
 for part in ([group(label),'factory'] if label!='factory' and full(label).get('config',{}).get('factory',False) else [group(label)]):
  z=torch.load(cache(part),map_location='cpu',weights_only=True)
  assert z['white']==sha(PROJ) and z['source']==sha(B/(part+'.json'))
  result.update(z['values'])
 return result
@torch.inference_mode()
def teach(labels):
 net=Syllable()
 for p in labels:
  if cache(p).is_file():readssl(p);continue
  z=full(p)
  if p=='factory':items={w:r for w,r in zip(*bank(p))}
  else:
   entries=z['blind'] if 'blind' in z else z['config']['entries']
   items=dict(zip(z['record_ids'],entries,strict=True))
  v={}
  for j,path in paths(p):
   x=engine.read_audio(path)
   v[items[j]['digest8']]=net.reference(x).cpu()
  assert len(v)==len(items)
  f=cache(p);tmp=f.with_suffix('.partial')
  torch.save(dict(values=v,white=net.digest,source=sha(B/(p+'.json'))),tmp)
  tmp.replace(f)
  print('[STOCK]',p,len(v),sha(f))
class Matching:
 def __init__(self,name):
  z=torch.load(D/(name+'.pt'),map_location='cpu',weights_only=True)
  spec=z['spec']
  assert spec['pca']==sha(PROJ) and spec['external']==REV and spec['base']==sha(D/'hearB.pt')
  self.dual=spec['mode']=='dual'
  self.net=Grid(dim=spec['layer'])
  self.net.load_state_dict(z['net'])
  self.net.eval().cuda().requires_grad_(False)
 def combine(self,a,h):
  return torch.cat([a.float()/23.,h.float()],-1) if self.dual else a.float()/23.
 def install(self,s,h):self.key=self.net.key(self.combine(s,h))
 @torch.inference_mode()
 def match(self,s,h):
  x=self.combine(s,h)
  m=torch.ones(1,len(x),device=x.device,dtype=torch.bool)
  q=self.net.search(x[None],m)
  b=max(1,32000//len(x))
  scores=torch.cat([self.net.score(q,[k[i:i+b] for k in self.key],m) for i in range(0,len(self.key[0]),b)],1)[0].T
  return scores
class SSL(Acoustic):
 def __init__(self,methods):
  self.methods=methods
  self.enc=Encoder();self.ssl=Syllable()
  self.nets={k:Matching(k) for k in methods}
 @torch.inference_mode()
 def configure(self,p):
  self.ids,entries=bank(p)
  db=readssl(p)
  h=torch.stack([decode(e,self.enc.fmt) for e in entries]).cuda()
  z=torch.stack([db[e['digest8']] for e in entries]).cuda()
  for k in self.nets.values():k.install(z,h)
 @torch.inference_mode()
 def one(self,x):
  h=self.enc.frame(x)
  z=self.ssl.embed([x],[len(h)])[0]
  out=[]
  for k in self.nets.values():
   v,t=k.match(z,h).max(0)
   out.append(torch.stack([v,v,t.float()]))
  return torch.stack(out)
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.40)
 if sys.argv[1]=='teach':teach(sys.argv[2:])
 else:
  tag=sys.argv[1];assert tag.isalnum()
  models=sys.argv[2:]
  e=SSL(models)
  for p in ['cold','proxy']:run(e,p,R/'training'/tag)
  from sonar8 import devcurves,shuffled
  for p in ['cold','proxy']:
   f=R/'training'/tag/p
   for n in models:
    for op in ['salt','swap']:shuffled(f/(n+'.npz'),f/(n+'_'+op+'.npz'),op)
  devcurves(models,R/'training'/tag,['cold','proxy'])

