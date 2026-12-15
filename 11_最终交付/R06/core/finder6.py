"""Optional audio query. Read the same R06 tower tape. No transcript or spelling is needed."""
import json,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME/'release'))
from runtime6 import Engine, read_audio
from engine import silence_or_noise
from fusion import Bridge
class Relate(nn.Module):
 def __init__(self,n=384):
  super().__init__()
  self.net=nn.Sequential(nn.Linear(n,n),nn.LayerNorm(n),nn.GELU(),nn.Dropout(.11),nn.Linear(n,192))
  self.adapter=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,192,bias=False))
  self.rate=nn.Parameter(torch.tensor(0.))
 def forward(self,x):return F.normalize(self.net(x)+self.adapter(x),dim=-1)
def wordrange(y):
 a=np.sqrt(np.mean(np.pad(y,(0,-len(y)%320)).reshape(-1,320)**2,1))
 i=np.flatnonzero(a>max(a.max()*.07,.0005))
 return (max(0,i[0]*320-640),min(len(y),i[-1]*320+960)) if len(i) else (0,len(y))
class Finder:
 @torch.inference_mode()
 def __init__(self,e):
  self.e=e
  self.t=Bridge();self.net=Relate()
  for m,p in [(self.t,'ctc7.pt'),(self.net,'relate900.pt')]:
   m.load_state_dict(torch.load(HOME/p,map_location='cpu',weights_only=True)['net'])
   m.eval().requires_grad_(False).cuda()
  self.tapes=[]
 @torch.inference_mode()
 def support(self,x):
  if len(x)<3200 or len(x)>160000 or silence_or_noise(x):raise ValueError('请提供0.2至10秒内的清晰单词')
  w=self.e.w; t=w.model.thinker;head=t.get_audio_features
  p=w.processor.feature_extractor([x],sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt')
  self.start()
  try:head(p.input_features.cuda().bfloat16(),p.attention_mask.cuda())
  finally:self.end()
  assert len(self.tapes)==1
  return self.make(self.tapes.pop(),x)
 def make(self,v,x):
  a,b=wordrange(x);self.span=(b-a)/16000
  a=int(13*a/16000);b=max(a+1,round(13*b/16000));u=v[a:b]
  if not len(u):u=v
  return self.net(u.mean(0,keepdim=True))
 def start(self):
  self.tapes=[]
  def collect(module,args):
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    z=self.t.hidden(args[0])
    self.tapes.append(z.float())
  self.hook=self.e.branch.net.register_forward_pre_hook(collect)
 def end(self):self.hook.remove()
 def keys(self,v):
  pooled=F.avg_pool1d(v.T[None],7,1,3,count_include_pad=False)[0].T
  return self.net(pooled)
 @torch.inference_mode()
 def locate(self,key,spans):
  ranks=[];j=0
  for z in spans:
   if z['status']=='silent':continue
   a,b=z['start'],z['end'];v=self.tapes[j];j+=1
   sim=(self.keys(v)@key.T).flatten().tolist()
   for i,s in enumerate(sim):ranks.append((s,a+(i+.5)*(b-a)/len(v)))
  assert j==len(self.tapes)
  if not ranks:return []
  size=spans[-1]['end'];width=min(2.4,max(.9,self.span+.40),size)
  limit=min(5,max(1,int(np.ceil(size/7))))
  selected=[]
  for score,t in sorted(ranks,reverse=True):
   a=max(0,min(size-width,t-width*.5))
   if any(abs(a-z['start'])<width*.92 for z in selected):continue
   selected.append(dict(start=round(a,4),end=round(min(a+width,size),4),score=round(float(np.clip(score,0,1)),5),rank=len(selected)+1))
   if len(selected)==limit:break
  return selected
if __name__=='__main__':
 torch.set_num_threads(2);e=Engine();f=Finder(e)
 k=f.support(read_audio(sys.argv[2]))
 f.start()
 try:z=e.transcribe(sys.argv[1])
 finally:f.end()
 z['query']=f.locate(k,z['segments'])
 print(json.dumps(z,ensure_ascii=False))
