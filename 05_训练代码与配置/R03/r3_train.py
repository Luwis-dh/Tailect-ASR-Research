"""Matched R03 experiment, raw Qwen + verified C1 adapters.
Compare the same sequence plan with regular CE and evidence-aware boundary loss.
No test interaction, dev labels never used for updates."""
import json,sys,os,math,hashlib,random,functools,re,collections
from pathlib import Path as P
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import adapt as a
import r3_pairs as rp
from r3_pairs import A
DATA=a.DATA
W=P('runs/R03_signal')
BASE=P('runs/R02_C1')
TRAIN_SHA='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
VAL_SHA='0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1'
C1='381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec'
class Study:
 def __init__(self,arm,parent,seed):
  assert arm in ('ce','evidence') and (parent=='R02_C1' or re.fullmatch('R03_E[0-9a-zA-Z_]+',parent))
  self.arm=arm;self.name=parent;self.seed=seed
  self.parent=P('runs')/parent;f=a.read_obj(self.parent/'best_proxy.json')
  self.pointer=f;self.ckpt=self.parent/f['path']/'adapter.safetensors'
  self.cfg=a.read_obj(self.parent/'config.json')
  assert self.ckpt.resolve().is_relative_to((self.parent/'checkpoints').resolve()) and f['verified_reload']
  assert a.sha(self.ckpt)==f['hashes']['adapter.safetensors']
  if parent=='R02_C1':assert a.sha(self.ckpt)==C1
  else:assert self.cfg['data']['root_adapter']==C1
  assert a.sha(a.__file__)=='582eb99ce38ac53941bc7b3ed71a0274381f94f18f32bb3408498dc83af59e9a'
  self.orig_audio=a.read_audio;self.orig_attach=a.attach;self.orig_checkpoint=a.checkpoint
  self.memo={};self.weights={};self.scores={}
 def make_data(self,args):
  assert args.language=='Tiantai' and args.allow_110 and args.rank==16 and args.layers==28
  assert args.seed==self.seed
  out=P(args.out)
  assert out.parent==P('runs') and out.name.startswith('R03_')
  assert P(args.train_ids)==A/'train.ids' and P(args.val_ids)==A/'validation.ids'
  assert a.sha(DATA/'train.jsonl')==TRAIN_SHA and a.sha(DATA/'validation.jsonl')==VAL_SHA
  assert a.sha(A/'train.ids')==a.read_obj(W/'config.json')['ids']
  hashes=a.read_obj(BASE/'config.json')['data']['hashes']
  orig_d={}
  for split,path in [('train',args.train_ids),('validation',args.val_ids)]:
   ids=a.read_ids(path)
   assert hashlib.sha256(a.encode(sorted(ids)).encode()).hexdigest()==hashes[split+'_allowlist']
   rows={}
   for i,line in enumerate((DATA/(split+'.jsonl')).open(),1):
    if i not in ids:continue
    x=json.loads(line);t=x['text'];assert t.startswith(a.TAG) and t.count('<asr_text>')==1
    assert t[len(a.TAG):].strip() and '<|' not in t
    rows[i]=(i,a.source(x['audio']),x['audio'],t[len(a.TAG):])
   assert set(rows)==ids and i==a.COUNTS[split]
   orig_d[split]=rows
  rows=orig_d['train'];val=list(orig_d['validation'].values())
  assert len(val)==408 and len(rows)==125609
  assert not {r[2] for r in val}.intersection(r[2] for r in rows.values())
  meta=a.read_obj(A/'train_private.json')
  self.byid=rows;self.meta=meta
  n=args.steps*args.batch*args.accum
  plan,counts=rp.schedule(rows,meta,n,args.seed)
  train=[];self.plan=plan;self.info=[]
  for j,x in enumerate(plan):
   seq=x[1];k=rows[seq[0]][1] if len(seq)==1 else x[0]
   train.append((-j-1,k,x,rp.assemble(x,rows)));a.DUR[-j-1]=rp.duration(x,meta)
   assert a.DUR[-j-1]<=30
  self.out=out
  chosen={i for x in plan for i in x[1]}
  cnt=0;idx=set()
  for line in (W/'scores.jsonl').open():
   z=json.loads(line);i=z[0];assert i not in idx
   cnt+=1;idx.add(i)
   if i not in chosen:continue
   assert z[6]==len(z[7])==len(z[8])
   self.scores[i]=z[7:]
  assert cnt==125609 and idx==set(rows) and set(self.scores)==chosen
  assert a.read_obj(W/'config.json')['model']==C1
  seq_path=out/'schedule.json'
  if args.resume:assert a.read_obj(seq_path)==plan
  else:rp.dump(seq_path,plan)
  summary=dict(arm=self.arm,root_adapter=C1,parent=self.name,pointer=self.pointer,train_rows=len(rows),val_rows=len(val),manifest={'train':TRAIN_SHA,'validation':VAL_SHA},driver=a.sha(__file__),schedule_code=a.sha(rp.__file__),schedule=a.sha(seq_path),counts=counts,units=n,unique=len(chosen),occurrences=sum(len(x[1]) for x in plan),scores=a.sha(W/'scores.jsonl'),tag='Tiantai')
  print('[DESIGN]',self.arm,n,counts,len(chosen),summary['schedule'],flush=True)
  return dict(train=train,validation=val),summary
 def audio(self,r):
  if r[0]>0:return self.orig_audio(r)
  import soxr
  kind,ids,gaps,speed,snr,noise_seed=r[2]
  parts=[]
  for j,i in enumerate(ids):
   if j:parts.append(np.zeros(gaps[j-1]*16,dtype=np.float32))
   parts.append(self.orig_audio(self.byid[i]))
  x=parts[0] if len(parts)==1 else np.concatenate(parts)
  if speed!=100:x=soxr.resample(x,speed*160,16000,quality='MQ')
  if snr>0:
   rng=np.random.default_rng(noise_seed)
   peak=np.sqrt(np.mean(np.square(x),dtype=np.float64))
   x=x+rng.standard_normal(x.shape,dtype=np.float32)*np.float32(peak*10**(-snr/20))
   x/=max(1.,float(abs(x).max()))
  assert len(x)<=480000 and abs(len(x)/16000-a.DUR[r[0]])<.001 and np.isfinite(x).all()
  return x
 def attach(self,w,rank,layers):
  for f,h in self.cfg['base'].items():assert a.sha(a.BASE/f)==h
  p=self.orig_attach(w,rank,layers)
  incoming=load_file(str(self.ckpt),device='cpu')
  if self.name=='R02_C1':a.apply(p,incoming)
  m=w.model.thinker
  for l in m.audio_tower.layers[-8:]:
   for n in ['fc1','fc2']:setattr(l,n,a.LowRank(getattr(l,n),16))
  for l in m.model.layers[-14:]:
   for n in ['gate_proj','up_proj','down_proj']:setattr(l.mlp,n,a.LowRank(getattr(l.mlp,n),8))
  p={k:v for k,v in w.model.named_parameters() if v.requires_grad}
  assert len(p)==336
  if self.name!='R02_C1':a.apply(p,incoming)
  print('[CAPACITY]',len(p),sum(v.numel() for v in p.values()),flush=True)
  self.tok=w.processor.tokenizer
  return p
 def checkpoint(self,out,sig,meta,params,opt,sched,progress):
  return self.orig_checkpoint(out,sig,{**meta,'format':'R03-expanded-scale2','arm':self.arm,'parent':self.name},params,opt,sched,progress)
 def token_weight(self,token):
  if token in self.memo:return self.memo[token]
  s=self.tok.decode([token],clean_up_tokenization_spaces=False)
  # Critical markers, not a vocabulary replacement table. No tag is forced at inference.
  weight=1.
  if re.search(r'[不没别甭勿莫非无未否错约多几近才仅再]|左右|大概|或者|改成|差不多|刚才',s):weight=1.22
  if re.search(r'[0-9零二三四五六七八九十百千万亿两幺半点分秒时岁辆斤米元块]',s):weight=max(weight,1.19)
  if s in ('，','。','！','？',',','!','?','.','、','…','：'):weight=.76
  self.memo[token]=weight
  return weight
 def factors(self,rows,labels):
  weights=[];bounds=[]
  for r,lab in zip(rows,labels):
   t=[i for i in lab if i!=-100];assert t[-1]==151645 and len(t)>1
   if self.arm=='ce':
    weights+=[1.]*len(t);continue
   unit=r[2];members=unit[1];body=t[:-1]
   w=[self.token_weight(token) for token in body]
   if len(members)==1:
    nll,gain=self.scores[members[0]]
    assert len(nll)==len(body)
    for j,(l,g) in enumerate(zip(nll,gain)):
     # Bounded attenuation only when difficult AND weakly supported.
     if l>=2.65 and g<.5:
      w[j]*=.80 if w[j]>1 or r[1].startswith('yubao') else .53
     elif l>=.55 and g>=2.5:w[j]*=1.12
   else:
    for k in range(1,len(members)):
     pre=rp.assemble([unit[0],members[:k],unit[2][:k-1]],self.byid)
     ids=self.tok.encode(pre,add_special_tokens=False)
     common=0
     for a1,b in zip(ids,body):
      if a1!=b:break
      common+=1
     # No penalty at a BPE-ambiguous join, only at exact prefix positions.
     if common==len(ids) and 0<common<len(body):
      boundary=common
      if self.tok.decode([body[boundary]]) in ('。','，','？','！') and boundary+1<len(body):boundary+=1
      bounds.append(len(weights)+boundary)
      for j in range(boundary,min(boundary+3,len(w))):w[j]*=1.45
   weights.extend(w+[1.])
  return weights,bounds
 def backward(self,w,rows,language,micro):
  nll=0.;tokens=0;audio=0.;margin_count=0
  for i in range(0,len(rows),micro):
   group=rows[i:i+micro];batch,labs,secs=a.collate(w,group,language,'cuda',torch.bfloat16)
   weights,boundary=self.factors(group,labs.tolist())
   active=labs[:,1:]!=-100;y=labs[:,1:][active]
   model=w.model.thinker
   hook=model.lm_head.register_forward_pre_hook(lambda layer,inputs:(inputs[0][:,:-1][active],))
   try:logits=model(**batch,use_cache=False).logits
   finally:hook.remove()
   assert len(weights)==len(y) and logits.shape[0]==len(y)
   losses=F.cross_entropy(logits.float(),y,reduction='none')
   coef=losses.new_tensor(weights)
   loss=(losses*coef).sum()
   if boundary:
    idx=torch.tensor(boundary,device=y.device,dtype=torch.long)
    assert (y[idx]!=151645).all()
    correct=logits[idx,y[idx]].float();stop=logits[idx,151645].float()
    loss=loss+.5*F.softplus(stop-correct+1.3).sum()
   assert torch.isfinite(loss)
   loss.backward()
   nll+=float(loss.detach());tokens+=len(y);audio+=secs;margin_count+=len(boundary)
   del batch,logits,losses,y,coef,loss,labs
  self.info.append([sum(len(x[2][1])-1 for x in rows),margin_count,tokens])
  return nll/tokens,tokens,audio
 def run(self):
  a.read_data=self.make_data;a.read_audio=self.audio;a.attach=self.attach;a.checkpoint=self.checkpoint;a.backward=self.backward
  result=a.main()
  if self.info:
   tab=np.sum(self.info,axis=0).tolist();print('[BOUNDARIES]',tab)
   a.atomic(self.out/'boundary_last_session.json',dict(totals=tab,fields=['complete_joins','margins','tokens'],steps=len(self.info)))
  return result
if __name__=='__main__':
 if not __debug__:raise RuntimeError('optimized mode not supported')
 import argparse
 p=argparse.ArgumentParser(add_help=False)
 p.add_argument('--arm',choices=['ce','evidence'],required=True)
 p.add_argument('--parent',default='R02_C1')
 p.add_argument('--study-seed',type=int,default=3505)
 opts,rest=p.parse_known_args()
 sys.argv=sys.argv[:1]+rest
 raise SystemExit(Study(opts.arm,opts.parent,opts.study_seed).run())
