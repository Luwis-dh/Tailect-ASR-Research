"""Confirm a possible moment from detailed and compressed views of the SAME single sound.
No query cohort, transcription, vocabulary spelling, target length or source metadata.
The optional background correction uses the same fixed 640 training recordings as the standard matcher.
"""
from audgrid8 import Project,unitload,inputs,torch,D,sha
from sonar8 import Sonar,Index,Acoustic,R,readbank,full,decode,readaux,shuffled,devcurves,run
from listener8 import spanmask
from pathlib import Path
import os,sys,numpy as np,json,time
def create(h,u,mode):
 return inputs(torch.cat([u.float(),h.float()],-1) if mode=='joined' else u.float(),mode)
def load_norm():
 q=torch.load(D/'null8_640.pt',map_location='cpu',weights_only=True)
 u=torch.load(D/'null8_unit.pt',map_location='cpu',weights_only=True)
 assert u['source']==sha(D/'null8_640.pt') and u['pca']==sha(D/'acoustics8.pt')
 assert len(q['z'])==len(u['z']) and len(q['lengths'])==640
 return sorted(zip(q['z'].split(q['lengths']),u['z'].split(q['lengths']),strict=True),key=lambda p:len(p[0]))
class Local:
 def __init__(self,name):
  self.name=name;self.net,self.mode=unitload(name)
 def install(self,h,u):
  self.keys=self.net.key(create(h,u,self.mode))
 def batch(self,h,u,m):
  q=self.net.search(create(h,u,self.mode),m)
  cap=max(1,48000//(h.shape[0]*h.shape[1]))
  return torch.cat([self.net.score(q,[v[j:j+cap] for v in self.keys],m) for j in range(0,len(self.keys[0]),cap)],dim=1).transpose(1,2)
class Court:
 choices=['Joined','Early','Pair','Trio','Voice','Trim','Calm','Meet','Trace']
 def __init__(self,index,names):
  self.index=index
  assert set(names)<=set(self.choices)
  self.methods=names;self.project=Project()
  self.branch=[Local(k) for k in ('unitjoined','unitearly')]
  self.cal=bool(set(names)&{'Trim','Calm'})
  self.null=load_norm() if self.cal else None
  self.ear=Sonar(index,['soundTrace']) if set(names)&{'Meet','Trace'} else None
 @torch.inference_mode()
 def install(self,x,unit,install=True):
  if install:self.index.install(x,None)
  assert len(unit)==len(x) and unit.shape[-1]==640
  unit=unit.cuda()
  for n in self.branch:n.install(x,unit)
  if self.ear:self.ear.install(x,install=False)
  if not self.cal:return
  background=[];nn=torch.nn
  for k in range(0,640,24):
   b=self.null[k:k+24]
   v=nn.utils.rnn.pad_sequence([h for h,u in b],batch_first=True).cuda().float()
   u=nn.utils.rnn.pad_sequence([u for h,u in b],batch_first=True).cuda()
   lens=torch.tensor([len(h) for h,_ in b],device='cuda')
   mask=spanmask(lens,v.size(1))
   a,e=[z.batch(v,u,mask) for z in self.branch]
   j=self.index.grids['gridB'](v,mask)
   background.append((.56*a+.22*e+.22*j).amax(1))
  z=torch.cat(background)
  self.mid,self.pos=torch.quantile(z,torch.tensor([.55,.975],device='cuda'),dim=0)
  self.adj=(self.pos-1.2).clamp(-2.7,2.7)
 @torch.inference_mode()
 def listen(self,h,unit,d=None):
  if d is None:d=self.index.listen(h)
  m=torch.ones(1,len(h),device=h.device,dtype=torch.bool)
  a,b=[n.batch(h[None],unit[None],m)[0] for n in self.branch]
  y=.56*a+.22*b+.22*d['gridB']
  values={'Joined':a,'Early':b,'Pair':.7*a+.30*b,'Trio':y,'Voice':y+1.2*(d['an']-1.)}
  if self.cal:
   values['Trim']=y-.44*self.adj
   values['Calm']=y-.46*self.adj+1.15*(d['an']-1.)
  tab={}
  for name,v in values.items():
   s,t=v.max(0)
   area=v if name not in ('Trim','Calm') else y
   tab[name]=(area.gather(0,t[None])[0],s,t)
  if self.ear:
   _,raw,loc,res=self.ear.listen(h,d=d)
   rank=torch.as_tensor(res['soundTrace'],device=y.device)
   pos=torch.as_tensor(loc,device=y.device)
   dist=(torch.arange(len(h),device=y.device)[:,None]-pos[None]).abs()
   second=rank/.9+3.55
   # Scores can reinforce one another only at nearby locations. Ignore distant evidence.
   plus=.45*(second[None]-y).clamp(-1.8,1.8)*(dist<=3)
   joined=y+plus-.55*(dist>3)
   val,t=joined.max(0)
   tab['Meet']=y.gather(0,t[None])[0],val,t
   tab['Trace']=torch.as_tensor(raw,device=y.device),rank,pos
  return torch.stack([torch.stack([v.float() for v in tab[name]]) for name in self.methods])
class Compare(Acoustic):
 def __init__(self,names):
  self.index=Index(grids=['gridA','gridB'])
  self.court=Court(self.index,names);self.methods=names
 @torch.inference_mode()
 def configure(self,p):
  b=full(p)
  if 'blind' in b:
   self.ids=b['record_ids'];entries=b['blind']
  else:self.ids,entries,_=readbank(b['config'],self.index.encoder.fmt)
  x=torch.stack([decode(e,self.index.encoder.fmt) for e in entries]).cuda()
  unit=readaux(p,self.court.project,entries)
  self.court.install(x,unit)
  assert self.index.table is None and self.index.text is None
  if self.court.cal:print('[NORM]',len(x),[round(q,3) for q in torch.quantile(self.court.pos,torch.tensor([.1,.5,.9],device=x.device)).tolist()])
 def one(self,x):return self.court.listen(*self.court.project.frames(self.index.encoder,x))
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.40)
 os.umask(0o077)
 assert sys.argv[1].isalnum();folder=R/'training'/sys.argv[1]
 e=Compare(sys.argv[2:] or Court.choices)
 for p in ['cold','proxy']:
  run(e,p,folder)
  for k in e.methods:
   for mode in ['swap','salt']:shuffled(folder/p/(k+'.npz'),folder/p/(k+'_'+mode+'.npz'),mode)
 devcurves(e.methods,folder,['cold','proxy'])

