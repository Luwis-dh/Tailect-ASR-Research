"""High temporal resolution inference. All segment scores retain the selected acoustic time."""
from sslecho8 import Acoustic,B,full,group,Encoder,run,bank,paths,torch,sha,PROJ,sys,engine,decode,Syllable,REV,D,R
from micro8 import Small,continuous,N,HZ
from fine8 import match,crop
from sonar8 import shuffled,devcurves
import os,numpy as np
def cache(label):return B/('fine.'+group(label)+'.pt')
def records(label):
 a={}
 for part in ([group(label),'factory'] if label!='factory' and full(label).get('config',{}).get('factory',False) else [group(label)]):
  z=torch.load(cache(part),map_location='cpu',weights_only=True)
  assert z['white']==sha(PROJ) and z['source']==sha(B/(part+'.json')) and z['fine']==sha(R/'core/fine8.py')
  a.update(z['values'])
 return a
@torch.inference_mode()
def teach(labels):
 net=Syllable()
 for p in labels:
  if cache(p).is_file():records(p);continue
  z=full(p)
  if p=='factory':items=dict(zip(*bank(p),strict=True))
  else:
   entries=z['blind'] if 'blind' in z else z['config']['entries']
   items=dict(zip(z['record_ids'],entries,strict=True))
  v={}
  for j,path in paths(p):
   x=engine.read_audio(path);v[items[j]['digest8']]=crop(match(net,x),x).cpu()
  assert len(v)==len(items)
  f=cache(p);tmp=f.with_suffix('.partial')
  torch.save(dict(values=v,white=net.digest,source=sha(B/(p+'.json')),fine=sha(R/'core/fine8.py')),tmp)
  tmp.replace(f)
  print('[STOCK]',p,len(v),sha(f))
class Channel:
 def __init__(self,name):
  z=torch.load(D/(name+'.pt'),map_location='cpu',weights_only=True)
  spec=z['spec'];self.bound=spec['mode']=='bound'
  assert spec['pca']==sha(PROJ) and spec['external']==REV and spec['base']==sha(D/'hearB.pt')
  assert spec['code']==sha(R/'core/micro8.py') and spec['tape']['fine']==sha(R/'core/fine8.py')
  net=Small(spec['mode']);net.load_state_dict(z['net'])
  self.net=net.to('cuda').eval().requires_grad_(False)
 def install(self,s,h):
  x=s.float()/23.
  if self.bound:
   idx=(torch.arange(N,device='cuda').float()*15/(N-1)).round().long()
   x=torch.cat([x,h[:,idx].float()],-1)
  self.keys=self.net.key(x)
 def scores(self,s,h):
  x=continuous(s,h) if self.bound else s.float()/23.
  return self.net.evidence(x,self.keys)
class FineScan(Acoustic):
 def __init__(self,names):
  self.methods=names;self.enc=Encoder();self.ssl=Syllable()
  self.nets=[Channel(k) for k in names]
 @torch.inference_mode()
 def configure(self,p):
  self.ids,entries=bank(p);a=records(p)
  h=torch.stack([decode(e,self.enc.fmt) for e in entries]).cuda()
  v=torch.stack([a[e['digest8']] for e in entries]).cuda()
  for k in self.nets:k.install(v,h)
 @torch.inference_mode()
 def one(self,x):
  h=self.enc.frame(x)
  v=match(self.ssl,x)
  out=[]
  for k in self.nets:
   score,t=k.scores(v,h).max(0)
   out.append(torch.stack([score,score,t.float()*(13./HZ)]))
  return torch.stack(out)
def main(args):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 if args[0]=='teach':teach(args[1:]);return
 names=args[1:];folder=R/'training'/args[0];assert all(a.isalnum() for a in args)
 e=FineScan(names)
 for p in ['cold','proxy']:
  run(e,p,folder)
  for k in names:
   for mode in ['swap','salt']:shuffled(folder/p/(k+'.npz'),folder/p/(k+'_'+mode+'.npz'),mode)
 devcurves(names,folder,['cold','proxy'])
if __name__=='__main__':
 os.umask(0o077);main(sys.argv[1:])

