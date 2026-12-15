"""Generate ASR training dialogues with one real example per target, all 128 candidates searched.
Hard distractors and examples with no match are explicitly retained. Only from allowed clean rows.
"""
from ticket8 import *
from voice8 import features,model
from ear8 import Encoder
from evidence8 import Index
from gridapi8 import GridScorer
from patch8 import Pattern
from listener8 import spanmask
from typing import NamedTuple
GRIDS=['gridA','gridB']
def path8(n,j):return C/f'lesson8.{n}.{j}.pt'
def proj(obj,refs,words):
 q=obj.patch.net;obj.keys,obj.bias=q.key(refs)
 obj.text=q.text(q.charids(words,'cuda'))
 # Training consumes only raw scores; identity placeholders keep batch()'s optional
 # normalized fields defined without fitting a new background for every episode.
 obj.q0=torch.zeros((2,len(words)),device='cuda')
 obj.amps=torch.ones_like(obj.q0)
 for op in obj.grids.values():op.register(refs)
def cues(d,m,k=6,mode='normal'):
 # Time-local selector. No reference transcripts enter the retrieval path.
 r0,r1,w,s=[d[n] for n in ['gridA','gridB','a','b']]
 if mode=='audio':s=s*0+.24
 elif mode=='script':r0=r0*0-1.;r1=r1*0-1.;w=w*0+.26
 grid=.42*r0+.58*r1
 # Give the sound a separate chance to enter the six-element memory.
 audio=grid+8*(w-.3)
 both=.64*grid+6*(w-.3)+14*(s-.3)
 letters=18*(s-.34)
 total=torch.maximum(audio,torch.maximum(both,letters-1.4)).masked_fill(~m[:,:,None],-90.)
 rank,center=total.max(1)
 val,chosen=rank.topk(min(k,rank.size(1)),dim=1)
 pos=center.gather(1,chosen)
 bi=torch.arange(len(pos),device=pos.device)[:,None]
 m0=pos.clamp(0,r0.size(1)-1)
 vals=[]
 for i,r in enumerate([r0,r1,w,s]):
  scale=1/4. if i<2 else 4.
  offset=0 if i<2 else .32
  part=(r-offset)*scale
  peak,at=part.masked_fill(~m[:,:,None],-90.).max(1)
  vals.extend([part[bi,m0,chosen],peak.gather(1,chosen),((at.gather(1,chosen)-pos).abs()/8.).clamp(0.,2.)])
 vf=torch.stack(vals+[val/5.,(val-val[:,:1])/5.,pos/m.sum(1,keepdim=True).clamp_min(1),
                  (m.sum(1,keepdim=True)/100.).expand_as(val)],dim=2)
 return chosen,pos,vf.clamp(-4.,4.)
@torch.inference_mode()
def run(n):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.44)
 g,x=fitdata('hearB')
 plan=load(planpath(n));assert plan['spec']==digest(D/'hearB.pt')
 cropped=load(outpath('hearB',90000,817),mmap=True)['refs'];full=load(out('hearB'),mmap=True)['values']
 index=Index(Encoder(False),GRIDS)
 e=model('v51');pool=ThreadPoolExecutor(4)
 start=time.time()
 spec=dict(seed=plan['seed'],base=plan['spec'],plan=digest(planpath(n)),decoder='V51',grid=[digest(R/'rival/grid8'/f'{t}.pt') for t in GRIDS],patch=digest(D/'manyA.pt'),encoder='hearB',script=digest(Path(__file__)))
 good=aligned=trained=total=largest=0
 for j in range(0,n,128):
  b=j//128;rs=plan['rows'][j:j+128];items=plan['context'][b];words=[w for w,i,r in items]
  p=path8(n,j)
  if p.is_file():
   state=load(p,mmap=True);assert state['spec']==spec and state['words']==words
  else:
   assert len(set(words))==128
   refs=torch.stack([cropped[r] if r>=0 else full[-1-r] for w,i,r in items]).cuda().float()
   proj(index,refs,words)
   cells=[];audio_control=[];ac=[]
   for t in range(0,128,16):
    ix=[a['q'] for a in rs[t:t+16]]
    assert all(g[k]['group'] is not None and g[k]['kind']!='phone' for k in ix)
    waves=list(pool.map(engine.read_audio,[g[k]['audio'] for k in ix]))
    h=nn.utils.rnn.pad_sequence([x[k] for k in ix],batch_first=True).cuda().float()
    mask=spanmask(torch.tensor([len(x[k]) for k in ix],device='cuda'),h.size(1))
    d=index.batch(h,mask)
    c,ti,vals=cues(d,mask)
    cells.append((c,ti,vals))
    audio_control.append(cues(d,mask,mode='audio'))
    z=features(e,waves)
    assert list(map(len,z))==[len(x[k]) for k in ix]
    ac+=list(z)
   c,t,v=[torch.cat(q).cpu() for q in zip(*cells)]
   pc,pt,pv=[torch.cat(q).cpu() for q in zip(*audio_control)]
   assert torch.isfinite(v).all() and torch.isfinite(pv).all()
   state=dict(spec=spec,words=words,ids=[a['id'] for a in rs],pick=c,pos=t,v=v,frames=list(map(len,ac)),audio=torch.cat(ac).cpu())
   state.update(apick=pc,apos=pt,av=pv)
   if os.statvfs(C).f_bavail*os.statvfs(C).f_frsize<3*(1<<30):raise RuntimeError('keep 3GiB shm reserve')
   save(state,p)
  total+=p.stat().st_size
  for r,ix,times in zip(rs,state['pick'].tolist(),state['pos'].tolist()):
   if r['guided']:
    trained+=1
    hits=[p for k,p in zip(ix,times) if words[k]==r['label']]
    good+=int(bool(hits));aligned+=int(any(abs(t-r['t'])<=4 for t in hits))
  if b%6==0:print('[MAKE]',j,trained,good,aligned,round(time.time()-start,1),total//1048576,'MiB',torch.cuda.max_memory_allocated()//1048576)
 print('[DONE]',n,trained,good,aligned,spec,round(time.time()-start,1),total//1048576)
 pool.shutdown()
if __name__=='__main__':run(int(sys.argv[1]))
