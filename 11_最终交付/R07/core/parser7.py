"""Audio-conditioned sparse lexical competition inside one greedy ASR generation."""
import torch,numpy as np,types
from torch import nn
from torch.nn import functional as F
from fusion import Bridge
from lexicon7 import BASE,lexicon,entry7
import nets
def net(cls,name):
 m=cls();m.load_state_dict(torch.load(BASE/name,map_location='cpu',weights_only=True)['net'])
 return m.eval().cuda().requires_grad_(False)
def ctc_evidence(h,mask,table,enc):
 # Local two-character CTC evidence. Sum all separations 1..10, repeated symbols require a blank.
 weight,bias=enc
 b,t,_=h.shape
 p=F.linear(h,weight,bias).softmax(-1)*mask[...,None]
 l,r=p.index_select(2,table[0]),p.index_select(2,table[1])
 prev=F.pad(l,(0,0,10,0)).unfold(1,11,1)[...,:10].flip(-1)
 blank=F.pad(p[:,:,0],(10,0)).unfold(1,11,1)[:,:,:10].flip(-1)
 coef=F.pad(blank[:,:,:9].cumprod(-1),(1,0),value=1)
 dual=r*((prev*coef[:,:,None,:]).sum(-1)-prev[...,0]*table[2])
 single=l*(1-prev[...,0])
 prob=torch.where(table[3],single,dual).clamp_min(0)
 score=prob.sum(1).clamp_min(1e-10).log()
 return torch.where(table[4],score,-7.),prob,single
class Router:
 def __init__(self,e,mode='c'):
  self.t=e.w.model.thinker;self.tok=e.w.processor.tokenizer
  self.fn=self.t.get_audio_features
  self.ctc=net(Bridge,'ctc7.pt');self.metric=net(nets.Relate,'relate900.pt')
  self.duet=net(nets.Duet,'duet2000.pt');self.ptr=net(nets.Pointer,'ptr2000.pt')
  v=torch.load(BASE/'ctc7.pt',map_location='cpu',weights_only=True)
  self.char={c:i for i,c in enumerate(v['chars'])}
  self.enc=[v['head'][k].cuda() for k in ('weight','bias')]
  self.loc=net(nets.Locator,'loc1500.pt')
  self.cal=torch.load(BASE/'calib7.pt',map_location='cuda',weights_only=True)
  self.calls=0;self.mode=mode;self.words=[];self.handles=[];self.last=[]
 @torch.no_grad()
 def setup(self,config):
  self.words,values=lexicon(config);self.last=[]
  if not self.words:return
  if self.mode=='swap':values=values.roll(1,0)
  self.keys=self.metric(values[:,0,:]);self.refs=self.duet(values[:,1:,:])
  bg=2.8*(self.cal['y'].float()@self.keys.T)+3*(self.cal['z'].float()@self.refs.T)
  self.bg=bg.quantile(.9993,dim=0)
  tok=[self.tok.encode(w,add_special_tokens=False) for w in self.words]
  self.first=torch.tensor([t[0] for t in tok],device='cuda')
  self.widths=torch.tensor([len(t) for t in tok],device='cuda')
  self.ids=torch.tensor([t+[0]*(max(map(len,tok))-len(t)) for t in tok],device='cuda')[None,:,:]
  # Preserve familiar alternatives where forcing a more literal surface gains little.
  keep={'小孩':['孩子','儿童'],'姐姐':['姐'],'哥哥':['哥'],'爸爸':['爸'],'去年':['上年'],'明天':['明日'],'今天':['今日'],'父母':['爸妈'],'忘记':['忘'],'太阳':['阳光'],'认识':['认得'],'难过':['难受','伤心'],'厨师':['厨子'],'女儿':['闺女']}
  def alternatives(w):
   x=[self.tok.encode(v,add_special_tokens=False) for v in keep.get(w,[])]
   return ([v[0] for v in x if len(v)==1]+[-1,-1])[:2]
  self.keep=torch.tensor([alternatives(w) for w in self.words],device='cuda')
  self.multi=torch.tensor([len(t)>1 for t in tok],device='cuda')
  c=self.char
  self.table=[torch.tensor(row,device='cuda') for row in zip(*[(c.get(w[0],0),c.get(w[min(1,len(w)-1)],0),float(w[0]==w[min(1,len(w)-1)]),len(w)==1,all(t in c for t in w[:2])) for w in self.words])]
  self.short=torch.tensor([len(w)==1 for w in self.words],device='cuda')
 def listen(self,x,sizes):
  with torch.autocast('cuda',dtype=torch.bfloat16):h=self.ctc.hidden(x)
  h=nn.utils.rnn.pad_sequence(h.float().split(sizes),batch_first=True)
  mask=torch.arange(h.size(1),device=h.device)[None,:]<torch.tensor(sizes,device=h.device)[:,None]
  raw=self.metric(F.avg_pool1d(h.transpose(1,2),7,1,3,count_include_pad=False).transpose(1,2))@self.keys.T
  pair=self.duet.scan(h)@self.refs.T
  valid=mask[...,None]
  ct,cp,single=ctc_evidence(h,mask,self.table,self.enc)
  # Locality couples both audio views. A good onset alone cannot select a word.
  match=(2.8*raw+3*pair).masked_fill(~valid,-100)
  at=match.argmax(1);audio=match.amax(1)-2.91
  self.loc_key=self.loc.acoustic(h).transpose(1,2)
  self.mask=mask
  self.local=F.max_pool1d(F.pad(match.transpose(1,2),(2,4),value=-100),7,1).transpose(1,2)
  rep=single*self.table[2]*.10*torch.sigmoid(20*(F.max_pool1d(raw.transpose(1,2),7,1,3).transpose(1,2)-.50))
  ct=torch.where(self.table[4],torch.maximum(cp,rep).sum(1).clamp_min(1e-12).log(),-7.)
  self.at=at;self.sizes=sizes;self.last=[]
  self.ct=ct;self.audio=audio
  self.state=[None]*len(nets.LAY);self.lastword=None
  self.progress=torch.zeros((len(sizes),len(self.words)),device='cuda',dtype=torch.long)
  self.cache=torch.zeros_like(self.progress,dtype=torch.float)
 def decide(self,m,args,out):
  if not self.words:return out
  logits=out[:,-1,:]
  top,best=logits.max(-1,keepdim=True)
  target=self.ids.expand(len(self.sizes),-1,-1).gather(2,self.progress.unsqueeze(-1)).squeeze(-1)
  val=logits.gather(1,target);win=target==best
  gap=top.float()-val.float()
  ptr=self.ptr(self.state)@self.refs.T
  likelihood=(self.loc.language(self.state)[:,None,:]@self.loc_key).squeeze(1)*18
  prob=likelihood.masked_fill(~self.mask,-100).softmax(1)
  u=(prob[:,None,:]@self.local).squeeze(1)-2.91
  z=self.audio+2.91-self.bg
  score=.68*u+.32*self.audio+.70*(2.56-self.bg)+5.2*(ptr-.36)+.07*(self.ct.clamp(-8,0)+6)+.90
  score=score+.95*F.relu(u+1.6*ptr-1.03)
  votes=(ptr>.41).float()+(z>.56).float()+(self.ct>-4.5).float()
  score=score+torch.where(votes>=2,.22,-.27)
  s=score.masked_fill((ptr<.285)|(u<-.80)|(z<.015),-4.)
  s=s-.80*self.multi-.92*self.short
  # Multi-token spellings compete again at each step. No forced continuation.
  prefix=self.progress>0
  s=torch.where(prefix,torch.maximum(s,self.cache*.81),s)
  if self.mode=='tight':s=s-.46
  if self.mode=='flat':s=torch.full_like(s,.75)
  if self.mode=='mute':s=torch.full_like(s,-4.)
  alternate=(self.keep[None,:,:]==best[:,:,None]).any(-1)
  # A single known token cannot veto a more specific multi-token continuation.
  eligible=((~win.any(-1,keepdim=True))|prefix)&(best<151643)&~alternate&~win
  if self.lastword is not None:eligible=eligible&((target!=self.lastword)|prefix)
  # Require the word to win on joint evidence. Never commit its suffix or replace the transcript.
  margin=(s.clamp_max(3.15)-gap).masked_fill(~eligible,-99.)
  excess,chosen=margin.max(-1,keepdim=True)
  take=(excess>.05)
  if len(self.words)>1:
   comp=margin.topk(2,dim=-1).values
   take=take&((comp[:,0]-comp[:,1])[:,None]>.2)
  force=target.gather(1,chosen)
  prior=val.gather(1,chosen)
  after=(top.float()+excess.clamp(.25,1.25)).to(out.dtype)
  logits.scatter_(1,force,torch.where(take,after,prior))
  self.lastword=torch.where(take,force,best)
  advance=target==self.lastword
  self.cache=torch.where(advance,s.clamp(0,3),0.)
  self.progress=torch.where(advance & (self.progress+1<self.widths),self.progress+1,0)
  self.last.append((s,win,gap,take,chosen,ptr,prob.argmax(-1),alternate))
  return out
 def install(self):
  def attached(t,input_features,feature_attention_mask=None,audio_feature_lengths=None):
   self.calls+=1;self.last=[];parts=[]
   handles=[t.audio_tower.layers[i].register_forward_hook(lambda m,a,o:parts.append(o[0])) for i in (15,21)] if self.words else []
   try:y=self.fn(input_features,feature_attention_mask=feature_attention_mask,audio_feature_lengths=audio_feature_lengths)
   finally:
    for hh in handles:hh.remove()
   if self.words:
    n=feature_attention_mask.sum(-1).long()
    sizes=((n%100+7)//8+n//100*13).tolist()
    self.listen(torch.cat(parts+[y],dim=1),sizes)
   return y
  def getlayer(i):
   def layer(m,a,o):
    if self.words:self.state[i]=o[:,-1,:]
   return layer
  self.t.get_audio_features=types.MethodType(attached,self.t)
  self.handles=[self.t.model.layers[k].register_forward_hook(getlayer(i)) for i,k in enumerate(nets.LAY)]
  self.handles.append(self.t.lm_head.register_forward_hook(self.decide))
  return self
 def remove(self):
  for h in self.handles:h.remove()
  self.handles=[];self.t.get_audio_features=self.fn
 def events(self,batch,detail=False):
  ans=[[] for _ in batch]
  if not self.last:return ans
  s,win,gap,take,chosen,ptr,timing,alternate=[torch.stack(u,dim=1).cpu().numpy() for u in zip(*self.last)]
  ct,at,a=[v.cpu().numpy() for v in [self.ct,self.at,self.audio]]
  for i,row in enumerate(batch):
   n=row['tokens'];seen=set()
   for j in range(n):
    used=bool(take[i,j,0]);k=chosen[i,j,0] if used else int(np.argmax(s[i,j]-gap[i,j]))
    matched=win[i,j,k] and self.words[k] in row['hyp']
    if not used and (alternate[i,j,k] or k in seen or (not matched and (s[i,j,k]-gap[i,j,k]<-.36 or s[i,j,k]<.85)) or matched and s[i,j,k]<.25):continue
    if used and k in seen:
     ans[i]=[x for x in ans[i] if x['word']!=self.words[k] or x['used']]
    seen.add(k)
    loc=int(timing[i,j])+1;dur=row.get('seconds',self.sizes[i]/13)
    event=dict(word=self.words[k],start=round(min(dur,max(0,(loc-6)/13)),3),end=round(min(dur,(loc+8)/13),3),score=round(float(1/(1+np.exp(-s[i,j,k]))),4),used=used,reason='参与选字' if used else ('原解码已听到' if matched else '近音待听'))
    if detail:event.update(step=j,a=float(a[i,k]),ct=float(ct[i,k]),p=float(ptr[i,j,k]),gap=float(gap[i,j,k]))
    ans[i].append(event)
  return ans
