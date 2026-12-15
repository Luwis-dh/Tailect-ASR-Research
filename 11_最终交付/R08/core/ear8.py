"""R08 one-shot vocabulary: old-compatible entry + independent clean temporal reference."""
from pathlib import Path
import json,sys,hashlib,base64,numpy as np,torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parent.parent
S=R.parent/'R07'
A=S/'auto';D=R/'models'
Q=R.parents[1]/'Qwen3-ASR-1.7B'
sys.path.insert(0,str(A))
import engine,nets
from lexicon7 import entry7,valid,decode7
from fusion import Bridge
from parser7 import net
from listener8 import Speech,quantize,spanmask
from terms8 import resample
from patch8 import Pattern
VOICE='hearB'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readmodel(name):
 return torch.load(D/(name+'.pt'),weights_only=True,map_location='cpu')
def version():return 'R08-Q-'+sha(D/(VOICE+'.pt'))[:20]+'-L16'
def tag(fmt,w,data):return hashlib.sha256((fmt+'|'+w+'|'+data).encode()).hexdigest()
def decode(e,fmt):
 w=e.get('word');s=e.get('sound8','')
 if not valid(w) or e.get('fmt8')!=fmt or len(s)!=16384 or e.get('digest8')!=tag(fmt,w,s):raise ValueError('R08 词条版本或摘要不符')
 x=np.frombuffer(base64.b64decode(s,validate=True),dtype='<f2')
 if x.size!=6144 or not np.isfinite(x).all() or np.max(np.abs(x))>100:raise ValueError('无效词音特征')
 return torch.from_numpy(x.copy().reshape(16,384)).float()
def acoustic_model():
 e=engine.Engine(Q)
 # ASR language path never queried for acoustic detection.
 t=e.w.model.thinker;t.model=None;t.lm_head=None
 torch.cuda.empty_cache()
 return e.w
@torch.inference_mode()
def encode8(w,xs):
 z=w.processor.feature_extractor(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
 mask=z.attention_mask.cuda();n=mask.sum(1).long();lens=((n%100+7)//8+n//100*13).tolist()
 t=w.model.thinker;a=[]
 hooks=[t.audio_tower.layers[i-1].register_forward_hook(lambda _,args,out:a.append(out[0])) for i in [8,12,16,22]]
 try:y=t.get_audio_features(z.input_features.cuda().bfloat16(),mask)
 finally:
  for h in hooks:h.remove()
 u=torch.cat(a+[y],dim=-1)
 assert u.size(1)==6144 and u.size(0)==sum(lens)
 return quantize(u).split(lens)
class Encoder:
 def __init__(self,wrapper=True):
  self.fmt=version();self.w=acoustic_model() if wrapper else None
  z=readmodel(VOICE)
  self.hear=Speech(**z['cfg']);self.hear.load_state_dict(z['net'])
  self.hear.eval().cuda()
  self.chars=z['chars'];self.alphabet={c:i for i,c in enumerate(self.chars)}
  self.head=[z['head'][i].cuda() for i in ['weight','bias']]
 @torch.inference_mode()
 def frame(self,x):
  z=encode8(self.w,[x])[0];xx=z[None,:,:].bfloat16()/16.
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=self.hear(xx,torch.ones(xx.shape[:2],device='cuda',dtype=torch.bool))[0]
  return h.half().float()
 @torch.inference_mode()
 def reference(self,x):
  if not 3200<=len(x)<=160000 or not np.isfinite(x).all() or engine.silence_or_noise(x):raise ValueError('需要 0.2 到 10 秒清晰单词录音')
  a,b=nets.wordrange(x)
  if b-a<1280 or np.max(np.abs(x))<.001:raise ValueError('有效发音过短或太轻')
  h=self.frame(x)
  l=min(len(h)-1,int(a*13/16000));r=max(l+1,round(b*13/16000))
  return resample(h[l:r],16)
 def extend(self,e,x):
  w=e['word'];decode7(e)
  u=self.reference(x)
  data=base64.b64encode(u.cpu().numpy().astype('<f2').tobytes()).decode()
  item=dict(**e,sound8=data,fmt8=self.fmt,digest8=tag(self.fmt,w,data))
  decode(item,self.fmt);return item
class Teacher:
 def __init__(self,old=None,encoder=None):
  self.encoder=encoder or Encoder()
  self.old=old or engine.Engine(A/'model');self.ctc=net(Bridge,'ctc7.pt')
 @torch.inference_mode()
 def teach(self,w,x):
  if isinstance(x,(str,Path)):x=engine.read_audio(x)
  e=entry7(self.old,self.ctc,w,x)
  return self.encoder.extend(e,x)
def readbank(config,fmt):
 if not isinstance(config,dict):raise ValueError('词库格式有误')
 use=config.get('factory',True);blocked=config.get('disabled',[]);entries=config.get('entries',[])
 if type(use)!=bool or not isinstance(entries,list) or len(entries)>128 or not isinstance(blocked,list) or not all(map(valid,blocked)):raise ValueError('词库设置有误')
 factory=json.loads((D/'factory8.json').read_text()) if use else []
 d={e['word']:e for e in factory if e['word'] not in blocked}
 for e in entries:
  if not isinstance(e,dict) or not valid(e.get('word')):raise ValueError('词条格式有误')
  d[e['word']]=e
 keys=sorted(d)
 return keys,[d[w] for w in keys],torch.stack([decode(d[w],fmt) for w in keys]).cuda() if keys else None
class Spotter:
 def __init__(self,name='patchA',encoder=None):
  self.encoder=encoder or Encoder()
  self.name=name
  z=readmodel(name);self.spec=z['spec']
  assert self.spec['base']==VOICE and self.spec['checksum']==sha(D/(VOICE+'.pt'))
  m=Pattern(self.encoder.chars,scales=self.spec['scales'])
  m.load_state_dict(z['net']);self.net=m.eval().cuda().requires_grad_(False)
  self.words=[]
 @torch.inference_mode()
 def configure(self,config,swap=False):
  self.words,self.entries,x=readbank(config,self.encoder.fmt)
  if not self.words:return
  if swap:x=x.roll(1,0)
  self.keys,self.bias=self.net.key(x)
  self.text=self.net.text(self.net.charids(self.words,'cuda'))
  self.oov=torch.tensor([sum(c not in self.encoder.alphabet for c in w) for w in self.words],device='cuda')
 @torch.inference_mode()
 def evidence(self,h):
  m=torch.ones(1,len(h),device=h.device,dtype=torch.bool)
  q=self.net.search(h[None].float(),m)[0]
  a=self.net.match(q,self.keys,self.bias)
  t=q@self.text.T
  return a,t

