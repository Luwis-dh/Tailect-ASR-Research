"""Follow-up. Can a single decoder read out acoustic matches learned on OTHER words?
Two paths: shared correction, learned modulation by the target's original ASR text embedding.
No transcript, target ID or oracle at test time. All 64 keys are active at once.
"""
from relate6 import *
from bench import evaluate
from torch.nn.utils.rnn import pad_sequence
class Tutor(nn.Module):
 def __init__(self):
  super().__init__()
  self.a=nn.Sequential(nn.Linear(2048,256),nn.LayerNorm(256),nn.SiLU())
  self.v=nn.Sequential(nn.Linear(2048,256),nn.LayerNorm(256),nn.SiLU())
  self.res=nn.Sequential(nn.Linear(512,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,2048,bias=False))
  nn.init.zeros_(self.res[-1].weight)
  self.c=nn.Parameter(torch.tensor(0.))
 def forward(self,x):
  # cached 4096 audio, 2048 semantics, 1 activation
  y=x[:,2048:4096].float();v=x[:,4096:6144].float();p=x[:,-1:].float()
  a=self.a(F.layer_norm(y,(2048,)))
  h=self.v(F.layer_norm(v,(2048,)))
  z=self.res(torch.cat([a,h],1))*.006+v*self.c
  return z*p,p
@torch.no_grad()
def embed(t,tok,words):
 return torch.stack([t.get_input_embeddings()(torch.tensor(tok.encode(w,add_special_tokens=False),device='cuda')).float().mean(0) for w in words])
def project(model,v):
 return model(v) if model is not None else F.normalize(v,dim=-1)
@torch.no_grad()
def calibrate(keys,h,g,metric):
 rng=random.Random(6510)
 a=[h[i] for i in rng.sample([i for i,r in enumerate(g) if r['kind']=='general'],240)]
 x,mask=pad(a);scores=project(metric,x[mask])@keys.T
 return scores.quantile(.999,dim=0),scores.std(0).clamp_min(.02)
def find(v,keys,cut,scale):
 sim=v@keys.T
 score=(sim-cut)/scale
 top,i=score.topk(4,dim=-1)
 return i,torch.softmax(top*3,-1),torch.sigmoid((top[...,:1]-.30)*2.8)
def readout(out,value):
 ix,coef,gate=out
 return (value[ix]*coef[...,None]).sum(-2),gate
class Live:
 def __init__(self,e,head,ctc,metric,bank,values):
  self.t=e.w.model.thinker;self.orig=self.t.get_audio_features
  self.head=head;self.ctc=ctc;self.metric=metric;self.bank=bank
  self.values=values;self.calls=0;self.scale=1.
 def install(self):
  def attached(t,input_features,feature_attention_mask=None,audio_feature_lengths=None):
   self.calls+=1;parts=[]
   handles=[t.audio_tower.layers[i].register_forward_hook(lambda m,a,o:parts.append(o[0])) for i in [15,21]]
   try:y=self.orig(input_features,feature_attention_mask=feature_attention_mask,audio_feature_lengths=audio_feature_lengths)
   finally:
    for hh in handles:hh.remove()
   x=torch.cat(parts+[y],dim=1)
   n=feature_attention_mask.sum(-1).long()
   sizes=((n%100+7)//8+n//100*13).tolist()
   with torch.autocast('cuda',dtype=torch.bfloat16):v=self.ctc.hidden(x)
   a,mask=pad(v.float().split(sizes));features=project(self.metric,a[mask])
   z,p=readout(find(features,*self.bank),self.values)
   d,_=self.head(torch.cat([x.float(),z,p],1))
   return y+(self.scale*d).to(y.dtype)
  self.t.get_audio_features=types.MethodType(attached,self.t)
  return self
 def remove(self):self.t.get_audio_features=self.orig
@torch.no_grad()
def cache(s,h,g,words,t,tok,metric):
 keys=project(metric,s)
 cut,scale=calibrate(keys,h,g,metric)
 emb=embed(t,tok,words)
 ix=[]
 for j in range(0,len(h),128):
  a,mask=pad(h[j:j+128])
  z=project(metric,a[mask])
  k=find(z,keys,cut,scale)
  ix.extend(list(zip(*(u.split([len(r) for r in h[j:j+128]]) for u in k))))
 return ix,emb,(keys,cut,scale)
def fit(e,g,x,train,aligned,ix,emb):
 t=e.w.model.thinker;tok=e.w.processor.tokenizer
 t.requires_grad_(False);torch.manual_seed(650)
 m=Tutor().cuda()
 labels=[tok.encode(z['text'],add_special_tokens=False)+[151645] for z in g]
 opt=torch.optim.AdamW(m.parameters(),lr=.0013,fused=True)
 words=[i for i,r in enumerate(g) if r['kind']=='word' and r['ref'] in set(train)]
 general=[i for i,r in enumerate(g) if r['kind'] in ('general','phone')]
 path=D/'tutor.resume';begin=0;N=360;tic=time.time()
 if path.exists():
  z=torch.load(path,map_location='cpu',weights_only=True)
  begin=z['step'];m.load_state_dict(z['net']);opt.load_state_dict(z['opt'])
 for j in range(begin,N):
  rng=random.Random(j+650099);torch.manual_seed(j+650099)
  if j%6==0:ids=rng.sample(words,24)
  else:
   cand=([rng.choice(aligned[w]) for w in rng.choices(train,k=125)] if j%6!=5 else rng.sample(general,125))
   size=len(x[cand[0]])
   ids=sorted(cand,key=lambda i:abs(size-len(x[i])))[:max(6,min(18,1350//(size+36)))]
  k=[torch.cat(s) for s in zip(*(ix[i] for i in ids))]
  value,p=readout(k,emb)
  orig=torch.cat([x[i] for i in ids]).cuda()
  xx=torch.cat([orig,value.bfloat16(),p.bfloat16()],dim=1).split([len(x[i]) for i in ids])
  # batch() expects last 2048 dims to be the audio tape.
  class Feed:
   def __call__(self,a):return m(torch.cat([a,value,p],dim=1))
  with torch.autocast('cuda',dtype=torch.bfloat16):
   scores,y,delta=batch(t,[a[:,:4096] for a in xx],[labels[i] for i in ids],Feed())
  ce=F.cross_entropy(scores,y)
  reg=delta.float().square().mean()/.0004;loss=ce+(.28 if j%6!=5 else 1.5)*reg
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.param_groups[0]['lr']=.00135*min(1.,(j+1)/15)*(.15+.85*(1+math.cos(math.pi*j/N))*.5)
  opt.step()
  if j%60==0 or j+1==N:print('[TUTOR]',j+1,round(float(p.mean()),5),float(m.c.detach()),round(float(ce.detach()),3),round(float(reg.detach()),4),round(time.time()-tic,1))
  if j+1 in (120,240,N):
   save(dict(net=m.state_dict(),opt=opt.state_dict(),step=j+1),path)
   save(dict(net=m.state_dict(),step=j+1),D/f'tutor{j+1}.pt')
  del scores,delta,loss
 return m.eval()
def run(mode):
 torch.set_num_threads(2)
 e=old();t=e.w.model.thinker;tok=e.w.processor.tokenizer
 g,x=data();ctc=bare();h=extract(ctc,x)
 train,solo,aligned,s=examples(g,h)
 metric=None
 if mode!='ctc':
  metric=Relate().cuda();metric.load_state_dict(torch.load(D/('relate'+mode+'.pt'),weights_only=True)['net']);metric.eval().requires_grad_(False)
 ix,emb,_=cache(s[:len(train)],h,g,train,t,tok,metric)
 head=fit(e,g,x,train,aligned,ix,emb)
 keys=project(metric,s[-64:]);vals=embed(t,tok,solo);bank=(keys,*calibrate(keys,h,g,metric))
 save(dict(bank=bank,values=vals,mode=mode,words=solo),D/'tutor64.pt')
 d=Live(e,head,ctc,metric,bank,vals).install()
 evaluate(e,'tutor','dev',d)
 d.values=vals.roll(1,0)
 evaluate(e,'tutorrot','dev',d)
 d.remove()
 print('[DONE]')
if __name__=='__main__':run(sys.argv[1])
