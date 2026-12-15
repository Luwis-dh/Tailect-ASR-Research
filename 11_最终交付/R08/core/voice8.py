"""ASR engines and reproducible whole-hypothesis comparisons. No targets or bank labels here."""
from pathlib import Path
import sys,json,torch,math,time,numpy as np
from torch.nn import functional as F
from ear8 import R,S,A,D,Q,engine,sha
# Local Qwen3 ASR prompt under language='Tiantai'. Verify IDs with the local tokenizer.
PRE=[151644,8948,198,151645,198,151644,872,198,151669]
POST=[151670,151645,198,151644,77091,198,11528,350,5372,2143,151704]
PAD=151643;EOS=151645;SPEECH=151676
def checkpoint(step):
 if step=='best':step=json.load(open(R/'voice/best_proxy.json'))['step']
 d=R/'voice/checkpoints'/f'step-{int(step):08d}'
 p=d/'adapter.safetensors'
 assert p.is_file() and sha(p)==json.load(open(d/'checksums.json'))['adapter.safetensors']
 return p
@torch.no_grad()
def model(v):
 if v in ('v51','V51'):return engine.Engine(A/'model')
 if v=='orig':return engine.Engine(Q)
 if v=='mid':return engine.Engine(R.parent/'R06/release/model')
 if not v.startswith('step'):raise ValueError('unknown model')
 p=checkpoint(v[4:]);sys.path.insert(0,str(R.parent))
 import adapt
 e=engine.Engine(Q)
 adapt.load_adapter(e.w,p)
 count=0
 for mod in list(e.w.model.modules()):
  for key,layer in list(mod.named_children()):
   if not isinstance(layer,adapt.LowRank):continue
   z=layer.base
   z.weight.copy_(z.weight.float()+layer.B@layer.A*2.)
   setattr(mod,key,z);count+=1
 assert count==110
 print('[IN-MEMORY]',v,sha(p),count)
 return e
def prefix(e,context=''):
 w=e.w;t=w.processor.tokenizer
 s=w._build_text_prompt(context,'Tiantai');ids=t.encode(s,add_special_tokens=False)
 assert ids.count(SPEECH)==1
 i=ids.index(SPEECH)
 if not context:assert ids[:i]==PRE and ids[i+1:]==POST
 return ids[:i],ids[i+1:]
def context_batch(e,xs,cues=None,diag=True):
 if cues is None:return e.batch(xs,diagnostic=diag)
 assert len(cues)==len(xs)
 w=e.w;orig=w._build_text_prompt
 words=iter(cues)
 def call(c,s):return orig(next(words),s)
 w._build_text_prompt=call
 try:return e.batch(xs,diagnostic=diag)
 finally:w._build_text_prompt=orig
class Recorder:
 def __init__(self,e):
  self.e=e;self.m=e.w.model.thinker;self.ob=[]
 def __enter__(self):
  self.fn=self.m.get_audio_features
  def capture(*a,**kw):
   y=self.fn(*a,**kw)
   self.ob.append(y.detach())
   return y
  self.m.get_audio_features=capture;return self
 def __exit__(self,*a):self.m.get_audio_features=self.fn
@torch.no_grad()
def features(e,xs):
 z=e.w.processor.feature_extractor(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
 mask=z.attention_mask.cuda();n=mask.sum(1).long();lens=((n%100+7)//8+n//100*13).tolist()
 t=e.w.model.thinker
 return t.get_audio_features(z.input_features.cuda().bfloat16(),mask).split(lens)
def encode_targets(e,targets,tail=True):
 tok=e.w.processor.tokenizer
 y=tok(list(targets),add_special_tokens=False).input_ids
 for r in y:
  if any(i>=151643 for i in r):raise ValueError('special token')
 return [z+[EOS] if tail else z for z in y]
def prompts(audios,tails,pres=None):
 heads=[PRE+[SPEECH]*len(x)+POST for x in audios] if pres is None else [u+[SPEECH]*len(x)+v for x,(u,v) in zip(audios,pres)]
 seq=[h+z[:-1] for h,z in zip(heads,tails)];width=max(map(len,seq))
 if width>2048:raise ValueError('length')
 ids=torch.tensor([[PAD]*(width-len(s))+s for s in seq],device='cuda')
 mask=(ids!=PAD).long()
 labs=torch.tensor([[-100]*(width-len(z))+z for z in tails],device='cuda')
 return ids,mask,labs
def hidden(m,audios,tails,pres=None):
 ids,mask,labs=prompts(audios,tails,pres)
 em=m.get_input_embeddings()(ids)
 if any(len(x) for x in audios):
  em=em.masked_scatter((ids==SPEECH).unsqueeze(-1),torch.cat(audios).to(dtype=em.dtype,device='cuda'))
 pos,_=m.get_rope_index(mask)
 h=m.model(inputs_embeds=em,attention_mask=mask,position_ids=pos,use_cache=False)[0]
 sel=labs!=-100
 return h[sel],labs[sel]
@torch.inference_mode()
def rank(e,audios,tails,pres=None):
 # Full right context included. Zero-frame fallback is diagnostic text-only evidence.
 m=e.w.model.thinker
 h,tgt=hidden(m,audios,tails,pres)
 prob=[]
 for i in range(0,len(h),180):
  z=m.lm_head(h[i:i+180]).float()
  score=z.gather(1,tgt[i:i+180,None]).squeeze(-1)
  prob.append(torch.stack([score-z.logsumexp(-1),score-z.amax(-1)],1))
 return torch.cat(prob).split(list(map(len,tails)))
@torch.inference_mode()
def check(v,path):
 torch.set_num_threads(2)
 x=engine.read_audio(path)
 e=model(v);prefix(e)
 with Recorder(e) as r:raw=e.batch([x],True)[0]
 ids=raw['token_ids']+[EOS]
 a,b=rank(e,[r.ob[0],r.ob[0][:0]],[ids,ids])
 assert len(a)==len(b)==len(ids)
 diff=torch.abs(a[:-1,0].exp().cpu()-torch.tensor(raw['prob'])).float()
 print('[CHECK]',v,raw['status'],len(x),r.ob[0].shape,len(ids),float(diff.mean()),float(diff.max()),float(a[:,0].sum()),float(b[:,0].sum()),'MiB',torch.cuda.max_memory_allocated()//1048576)
 assert torch.isfinite(a).all() and torch.isfinite(b).all() and (diff.mean()<.07)
if __name__=='__main__':check(sys.argv[1],json.loads((R/'sets/practice.jsonl').read_text().splitlines()[45])['audio'])
