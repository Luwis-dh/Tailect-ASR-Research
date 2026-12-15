"""Lower the implicit prevalence of a real hit in ASR memory.
The original and ambient memory are alternated across epochs for the same 16,384 utterances.
No fake label on a question with a true in-bank phrase in an ambient lesson.
"""
from strictmem8 import *
from background8 import ROOT
class Balanced(Lessons):
 def __init__(self,n,tok):
  super().__init__(n,tok)
  v=load(ROOT);g,_=select(['learn','augment'])
  assert v['spec']['source']==sha(planpath(n))
  self.spec=dict(self.spec,ambient=v['spec'],file=sha(ROOT),parent=sha(R/'core/strictmem8.py'))
  self.extra=[]
  self.prefer=[]
  for b,d in enumerate(v['records']):
   words=d['words']
   assert len(words)==128 and all(safe(w,self.blocked) for w in words)
   self.char.update({w:tok.encode(w,add_special_tokens=False) for w in words if w not in self.char})
   a=[]
   for prefix in ['','a']:
    a.append([[(int(t),words[k],vals) for t,k,vals in zip(times,ks,vs)] for times,ks,vs in zip(d[prefix+'pos'].tolist(),d[prefix+'pick'].tolist(),d[prefix+'v'].tolist())])
   origins={g[i]['sha'] for i in d['refs']};scripts={g[i]['ref'] for i in d['refs']}
   for i,parts in enumerate(zip(*a)):
    j=b*128+i;q=self.rows[j]['q']
    assert d['rows'][i]==q and g[q]['sha'] not in origins and g[q]['ref'] not in scripts
    self.extra.append((*parts,not any(w in g[q]['ref'] for w in words)))
    self.prefer.append(random.Random(j*98761+80817).random()<.5)
  print('[NEGATIVES]',len(self.extra),sum(t[2] for t in self.extra),sum(self.prefer))
 def mixed(self,i,rng,alias,drop,epoch):
  # Half of first-epoch rows see a broader, lower-prevalence library.
  if self.prefer[i]==bool(epoch%2):return self.single(i,rng,alias,drop)
  real,alt,background=self.extra[i]
  renamed=rng.random()<alias and background
  display=alt if renamed else real
  clear=rng.random()<drop
  items=[];text=self.records[i][2]
  if not clear:
   limit=6 if rng.random()>.15 else rng.randint(1,5)
   for when,w,data in display[:limit]:
    if renamed:
     key=rng.choice(self.names)
     while key in text or key==w:key=rng.choice(self.names)
    else:key=w
    items.append((when,self.char[key],data))
  tail=self.real[i]+[EOS]
  return self.tapes[i],items,tail,[1.]*len(tail),False,False,clear,renamed
def run(c):
 torch.set_num_threads(2);torch.manual_seed(c.seed)
 torch.cuda.set_per_process_memory_fraction(.495)
 tic=time.time();e=model('v51');prefix(e)
 l=Learner(e,c.rank,c.layers)
 ds=Balanced(c.samples,l.tok)
 params=l.p
 groups=[dict(params=[p for n,p in params.items() if n.startswith('encoder.')],lr=.001,base=.001),
         dict(params=[p for n,p in params.items() if not n.startswith('encoder.')],lr=c.lr,base=c.lr)]
 opt=torch.optim.AdamW(groups,fused=True,weight_decay=.015)
 spec=dict(omit='same_pcm_or_same_script_any',omitted=len(ds.skip),engine='v51',lessons=ds.spec,adapter=l.spec,alias=c.alias,seed=c.seed,layout=c.layout,n=c.steps,
           count=c.samples,batch=c.batch,drop=c.drop,lr=c.lr,program=sha(__file__),arch=sha(R/'core/mem8.py'))
 spec.update(blocked=fingerprint(ds.blocked),filter=sha(R/'core/filter8.py'))
 savepoint=D/(c.name+'.resume');start=0
 if savepoint.exists():
  old=load(savepoint);assert old['spec']==spec
  l.restore(old['state']);opt.load_state_dict(old['opt']);start=old['step']
  del old
 print('[INIT]',c.name,spec,'step',start,'parameters',sum(x.numel() for x in params.values()),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 acts=[0,0,0,0];acc=[];epoch=-1;sp=0;ticks=time.time()
 for j in range(start,c.steps):
  ep,ii=divmod(j,(c.samples+c.batch-1)//c.batch)
  if ep!=epoch:order=ds.orders(ep,c.batch,c.seed);epoch=ep
  rng=random.Random(j+17*c.seed)
  xs=[ds.mixed(i,rng,c.alias,c.drop,ep) for i in order[ii]]
  tt,plans,tails,weights,*counts=zip(*xs)
  x=l.merge(tt,plans,c.layout);h,y=hidden(l.t,x,tails)
  w=torch.tensor(sum(weights,[]),device='cuda')
  for k,g in enumerate(counts):acts[k]+=sum(g)
  loss=0;pred=0
  for i in range(0,len(h),145):
   z=l.t.lm_head(h[i:i+145]).float();label=y[i:i+145]
   loss=loss+(w[i:i+145]*F.cross_entropy(z,label,reduction='none')).sum()
   pred=pred+(z.argmax(-1)==label).float().sum()
  loss=loss/w.sum()
  opt.zero_grad(set_to_none=True);loss.backward()
  warm=min(1.,(j+1)/75)*(.12+.88*.5*(1+math.cos(math.pi*j/c.steps)))
  for group in opt.param_groups:group['lr']=group['base']*warm
  gn=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True);opt.step()
  acc.append(torch.stack([loss.detach(),gn,pred/len(y)]))
  if j%25==0 or (j+1)%100==0 or j==c.steps-1:
   print('[MEM]',j+1,[round(a,4) for a in torch.stack(acc).mean(0).tolist()],acts,'s',round(time.time()-ticks,2),'peak',torch.cuda.max_memory_allocated()//1048576,'reserved',torch.cuda.max_memory_reserved()//1048576)
   acc=[]
  final=j+1==c.steps
  if j+1 in (25,100,c.steps//2,c.pause) or (j+1)%200==0 or final:
   record=dict(state=l.store(),spec=spec,step=j+1)
   save(dict(**record,opt=opt.state_dict()),savepoint)
   if j+1 in (100,c.steps//2,400,c.pause) or final:save(record,D/(c.name+'-'+str(j+1)+'.pt'))
   if final:save(record,D/(c.name+'.pt'))
   if j+1==c.pause:break
 print('[END]',j+1,round(time.time()-tic,2),sha(savepoint),'rejected',ds.blocked_swaps)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name')
 for name,typ,default in [('samples',int,16384),('rank',int,8),('layers',int,22),('seed',int,88781),('steps',int,3200),('lr',float,.000105),('layout',str,'inline'),('alias',float,.27),('drop',float,.055),('batch',int,10),('pause',int,-1)]:p.add_argument('--'+name,type=typ,default=default)
 run(p.parse_args())
