"""P01. Correct only the first generated-token preference. Development-only analysis."""
import os, sys, json, time, random, hashlib, collections
from pathlib import Path as P
import numpy as np
import torch
import r3_cand4 as c
import r3_train as tr
import r3_status
a=tr.a; sp=c.sp;ac=sp.ac;m=sp.m
r3_status.enable(m)
MODELS=['R03_F0','R03_E2','R03_E3']
SEED=238813
root=P('runs/R03_Prior')
def prior_inputs():
 assert a.sha(tr.DATA/'train.jsonl')==tr.TRAIN_SHA
 p=tr.A/'train.ids'
 assert a.sha(p)==a.read_obj(tr.W/'config.json')['ids']
 ids=a.read_ids(p); assert len(ids)==125609
 meta=a.read_obj(tr.A/'train_private.json')
 pool=[i for i in sorted(ids) if .6<=meta[i-1][2]<=3.7]
 rng=random.Random(SEED)
 take=set(rng.sample(pool,384))
 selected=[]
 for i,line in enumerate((tr.DATA/'train.jsonl').open(),1):
  if i in take:selected.append((i,'train',json.loads(line)['audio'],''))
 assert len(selected)==384 and {r[0]for r in selected}==take
 return selected
def correction(prior):
 assert prior.ndim==1 and prior.min()>=0 and abs(float(prior.sum())-1)<.003
 delta=.24*(prior.clamp_min(1.e-5).log()-np.log(1.e-5))
 delta=delta.clamp(0,1.6)
 delta[151643:]=0.
 return delta
def modified(v,d):
 assert v.ndim==2 and d.ndim==1
 alt=v-d
 # No change to control-token decisions, no promotion of candidates outside 1.6 log units.
 top=v.argmax(-1)
 ok=(top<151643)&(alt.argmax(-1)<151643)&((v.softmax(-1).amax(-1))<.80)
 return torch.where(ok[:,None],alt,v)
def prior(model,train):
 w=model.w;head=w.model.thinker.lm_head
 total=None
 with torch.inference_mode():
  for j in range(0,len(train),24):
   waves=[a.read_audio(t)for t in train[j:j+24]]
   z=w.processor(text=[w._build_text_prompt('',model.cfg['lang'])]*len(waves),audio=waves,padding=True,truncation=False,return_tensors='pt').to(w.model.device).to(w.model.dtype)
   h=head.register_forward_pre_hook(lambda m,args:(args[0][:,-1:,:],))
   try:p=w.model.thinker(**z,use_cache=False).logits[:,-1].float().softmax(-1)
   finally:h.remove()
   total=p.sum(0)if total is None else total+p.sum(0)
 return total/len(train)
def attempt(model,xs,off):
 # Engine.batch, not recognize: no pause-splitting confound, all waveforms complete.
 top=[]
 def hook(_,args,out):
  if top:return
  v=out[:,-1,:].float()
  # torch.topk can permute ties. Store a stable reported top1 separately for diagnostics.
  top.append(v.topk(20).indices.detach().cpu().tolist())
  if off is not None:
   assert out.shape[1]==1
   return modified(v,off).to(out.dtype)[:,None]
 h=model.w.model.thinker.lm_head.register_forward_hook(hook)
 try:q=model.batch(xs,diagnostic=True)
 finally:h.remove()
 assert len(q)==len(xs) and len(top)==1 and len(top[0])==len(xs)
 return q,top[0]
def summarize(rows,data,tokenizer):
 groups=collections.defaultdict(list)
 for row in rows:
  gid=row['group'];r=m.norm(row['ref'])
  tags=['all','src/'+gid]
  if row['sec']<=4:tags+=['short']
  if gid=='yubao_sentence' and 0<len(r)<=4:tags+=['lex','lex_seen' if row['in_source_train'] else 'lex_other']
  for z in tags:groups[z].append(row)
 final={}
 for group,subset in groups.items():
  stats={name:collections.Counter()for name in ('native','adjusted','sham')}
  for row in subset:
   t=row['ref'].strip();ref=m.norm(t)
   ids=tokenizer.encode(t,add_special_tokens=False)
   u=data[row['id']]
   base=m.norm(u['native']['hyp']);old=ac.Lev.distance(ref,base)
   for name,tally in stats.items():
    candidate=u[name];h=m.norm(candidate['hyp']);diff=ac.Lev.distance(ref,h)
    z=m.score(dict(status=candidate['status'],hyp=candidate['hyp'],ref=t))
    for field in ('errors','insert','delete','neg_miss','neg_extra','number_miss','number_extra','failed','drop6'):
     tally[field]+=int(z[field])
    tally.update(n=1,exact=int(h==ref),fixed=int(h==ref and base!=ref),broke=int(base==ref and h!=ref),
      changed=int(h!=base),better=int(diff<old),worse=int(diff>old),blank=int(not h),chars=len(ref),
      target=int(bool(ids)),first_top1=int(bool(ids) and candidate['token_ids'][:1]==ids[:1]),
      native_top5=int(bool(ids)and ids[0] in u['ranks'][:5]),native_top20=int(bool(ids)and ids[0] in u['ranks']))
  final[group]=stats
 return final
def run():
 os.umask(0o077);root.mkdir(exist_ok=True)
 train=prior_inputs()
 assert ac.digest(sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
 full=sp.subset('dev1');assert len(full)==487
 rows=sorted([r for r in full if r['sec']<=9.],key=lambda x:(x['sec'],x['id']))
 assert set(r[2]for r in train).isdisjoint(r['a']for r in full)
 v=dict(source=ac.digest(__file__),seed=SEED,n=len(rows),train_count=len(train),
        pool=sp.seal([x[0]for x in train]),subset=sp.seal([x['id']for x in rows]),models={tag:c.describe(tag,'1280')for tag in MODELS})
 sp.bind(root/'design.json',v)
 waves={r['id']:ac.read_audio(r['a'])for r in rows};overall={}
 count=0
 for tag in MODELS:
  target=root/(tag+'.json')
  if target.exists():
   overall[tag]=ac.read(target);count+=len(rows);continue
  tick=time.monotonic();model=c.factory(tag,'1280')
  p=prior(model,train);d=correction(p)
  # Preserve the penalty values and scramble identities inside the high-prior subset.
  ix=torch.where(d>0)[0];rng=np.random.default_rng(SEED)
  sham=d.clone();sham[ix]=d[ix[rng.permutation(len(ix)).tolist()]]
  cond=dict(native=None,adjusted=d,sham=sham)
  data={}
  for i in range(0,len(rows),24):
   batch=rows[i:i+24];xs=[waves[r['id']]for r in batch]
   for method,off in cond.items():
    resp,top=attempt(model,xs,off)
    for r,out,rr in zip(batch,resp,top):
     u=data.setdefault(r['id'],dict(ranks=rr))
     assert u['ranks']==rr
     if method=='native' and out['token_ids']:assert out['token_ids'][0] in rr
     u[method]=out
   count+=len(batch)
   ac.write(root/'progress.json',dict(done=count,total=len(rows)*len(MODELS),ts=time.time(),tag=tag))
   print('[PRIOR]',tag,count,len(rows)*len(MODELS),flush=True)
  groups=summarize(rows,data,model.w.processor.tokenizer)
  assert groups['lex']['native']['n']==42
  pub=dict(seconds=time.monotonic()-tick,penalized=int(len(ix)),groups=groups)
  # No logits, tokens, predictions, paths or training sentences in this result.
  ac.write(target,pub);overall[tag]=pub
  print('[FIRST]',tag,[groups['lex'][k]['exact']for k in cond],flush=True)
  del model,data;import gc;gc.collect();torch.cuda.empty_cache()
 ac.write(root/'summary.json',dict(design=ac.digest(root/'design.json'),models=overall))
def test():
 p=torch.zeros(152000);p[3]=.2;p[4]=.8;d=correction(p)
 v=torch.full((3,152000),-1000.)
 v[:,3]=1.;v[:,9]=.8;v[1,3]=8.;v[2,151645]=.98
 z=modified(v,d)
 assert z.argmax(1).tolist()==[9,3,3] and d[151645]==0
 print('[PRIOR PASS]')
if __name__=='__main__':
 assert __debug__
 if sys.argv[1:]==['--self-test']:test()
 else:
  assert not sys.argv[1:]
  run()
