"""Directly teach an ASR model that a time cue may be a new spoken word, or a confusable negative.
No ASR spelling score enters the detector; real or arbitrary written labels enter after search only.
"""
from strictmem8 import *
from focus8 import CHANNEL
from focustape8 import source
from ticket8 import labels,anchors
class Practice(Lessons):
 def __init__(self,n,tok):
  super().__init__(n,tok)
  plan=load(planpath(n));g,_=select(['learn','augment'])
  times=anchors('hearB')['pos']
  self.samples=[];tape=[];unsafe=samegroup=assigned=extra=usable=0
  for j in range(0,n,128):
   source8=source(j)
   b=load(source8)
   assert b['bound']==sha(path8(n,j)) and b['spec']['plan']==sha(planpath(n))
   assert b['spec']['acoustic']==sha(R/'core/focus8.py') and b['spec']['gate']==sha(D/(CHANNEL+'.json'))
   tape.append(sha(source8))
   candidates,positions,features,scores=[x.tolist() for x in b['batch']]
   defs=plan['context'][j//128]
   for k,(ids,t,ft,ss) in enumerate(zip(candidates,positions,features,scores)):
    many=[];row=self.rows[j+k];q=row['q'];z=g[q];s=z['ref']
    assert z['kind']!='phone' and z['id']==row['id']
    if j+k not in self.skip:
     for idx,when,v,a in zip(ids,t,ft,ss):
      w,i,_=defs[idx]
      if g[i]['group'] is not None and g[i]['group']==z['group']:
       samegroup+=1;continue
      assert g[i]['sha']!=z['sha'] and g[i]['ref']!=z['ref']
      span=None
      if w in s:
       for u in range(len(s)-len(w)+1):
        if not s.startswith(w,u):continue
        at=(times[q][u]+times[q][u+len(w)-1])//2
        if abs(at-when)>4:continue
        value=labels(w,u,u+len(w),z)
        if value and z['text'][value[0]:value[1]]==w:
         span=value;break
       if span:
        assigned+=1
        extra+=int(not row['guided'] or w!=row['label'])
       else:unsafe+=1
      many.append((when,w,v,a,span))
    usable+=any(r[4] for r in many)
    self.samples.append(many)
  self.spec=dict(parent=self.spec,strict=sha(R/'core/strictmem8.py'),channel=CHANNEL,version=sha(R/'core/focus8.py'),tape=tape)
  print('[PRACTICE]',len(self.samples),'same_group_dropped',samegroup,'placed',assigned,'incidental',extra,'usable',usable,'wrong_location',unsafe)
 def single(self,i,rng,alias=.62,drop=.052):
  renamed=rng.random()<alias
  clear=rng.random()<drop or i in self.skip
  text=self.records[i][-1];target=text;items=[];span=None
  if not clear:
   cutoff=rng.uniform(-5.2,.8) if rng.random()<.73 else -25.
   limit=rng.choice([1,2,3,4,6,6])
   for when,w,feat,confidence,region in self.samples[i][:limit]:
    if confidence<cutoff:continue
    name=w
    if renamed:
     candidate=None
     for _ in range(60):
      name=rng.choice(self.names)
      if name in text or name==w or self.char[name] in [row[1] for row in items]:continue
      if region and not span:
       left,right=region
       candidate=text[:left]+name+text[right:]
       if not safe(candidate,self.blocked):
        self.blocked_swaps+=1;candidate=None;continue
      break
     else:raise RuntimeError('no permitted practice label')
     if region:
      if span:continue
      assert candidate is not None
      target=candidate;span=(left,left+len(name))
    elif region and not span:span=region
    items.append((when,self.char[name],feat))
  actual=bool(span and renamed)
  tail=(self.tok.encode(target,add_special_tokens=False) if actual else self.real[i])+[EOS]
  weight=[1.]*len(tail)
  if span:
   l=max(0,len(self.tok.encode(target[:span[0]],add_special_tokens=False))-1)
   h=min(len(tail),len(self.tok.encode(target[:span[1]],add_special_tokens=False))+1)
   weight[l:h]=[2.2 if actual else 1.65]*(h-l)
  if actual:assert safe(target,self.blocked)
  return self.tapes[i],items,tail,weight,actual,bool(span),not items,renamed
def run(c):
 torch.set_num_threads(2);torch.manual_seed(c.seed)
 torch.cuda.set_per_process_memory_fraction(.495)
 tic=time.time();e=model('v51');prefix(e)
 l=Learner(e,c.rank,c.layers)
 ds=Practice(c.samples,l.tok)
 params=l.p
 groups=[dict(params=[p for n,p in params.items() if n.startswith('encoder.')],lr=.001,base=.001),
         dict(params=[p for n,p in params.items() if not n.startswith('encoder.')],lr=c.lr,base=c.lr)]
 opt=torch.optim.AdamW(groups,fused=True,weight_decay=.015)
 spec=dict(omit='same_pcm_or_same_script_any_and_same_group_by_cue',omitted=len(ds.skip),engine='v51',lessons=ds.spec,adapter=l.spec,alias=c.alias,seed=c.seed,layout=c.layout,n=c.steps,
           count=c.samples,batch=c.batch,drop=c.drop,lr=c.lr,program=sha(__file__),arch=sha(R/'core/mem8.py'))
 spec.update(blocked=fingerprint(ds.blocked),filter=sha(R/'core/filter8.py'))
 savepoint=D/(c.name+'.resume');start=0
 if savepoint.exists():
  old=load(savepoint);assert old['spec']==spec
  l.restore(old['state']);opt.load_state_dict(old['opt']);start=old['step']
  del old
 print('[INIT]',c.name,spec['n'],'step',start,'parameters',sum(x.numel() for x in params.values()),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 acts=[0,0,0,0];acc=[];epoch=-1;sp=0;ticks=time.time()
 for j in range(start,c.steps):
  ep,ii=divmod(j,(c.samples+c.batch-1)//c.batch)
  if ep!=epoch:order=ds.orders(ep,c.batch,c.seed);epoch=ep
  rng=random.Random(j+17*c.seed)
  xs=[ds.single(i,rng,c.alias,c.drop) for i in order[ii]]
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
 for name,typ,default in [('samples',int,16384),('rank',int,8),('layers',int,22),('seed',int,88671),('steps',int,2800),('lr',float,.00012),('layout',str,'inline'),('alias',float,.62),('drop',float,.052),('batch',int,10),('pause',int,-1)]:p.add_argument('--'+name,type=typ,default=default)
 run(p.parse_args())

