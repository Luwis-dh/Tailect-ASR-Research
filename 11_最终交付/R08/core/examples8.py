"""Learn the cost of making a specific edit from 128-way training tasks.
Only numerical evidence and target flags survive this export. The reference transcript is consulted
after the N-best alternatives for each recording are constructed and scored.
"""
from pack8 import *
from trial8 import normalize
from mem8 import fromtape
from repair8 import expand,compute,rich_features
from voice8 import model,prefix
from word8 import Alphabet,stripped
from rapidfuzz.distance import Levenshtein as L
from choice8 import build
from pathlib import Path
import argparse
N=16384
DST=R/'training/gate8'
def training_truth(row,query,items):
 a=normalize(row['raw']);target=query['ref']
 cost=L.distance(target,a)
 alts=row['offers']
 b=[normalize(t) for t in build(row['raw'],alts)[1:]]
 meta=[]
 for y,z in zip(b,alts):
  word=z['word']
  wb=word in a;wy=word in y;wt=word in target
  assert (not wb) and wy
  delta=L.distance(target,y)-cost
  tmp=[v for v in items if v in a and v not in y and v in target]
  # Reject changes causing the loss of any other correct bank entry.
  proper=wt and delta<0 and not tmp
  soft=wt and delta==0 and not tmp
  meta.append([proper,soft,wt,delta,cost,bool(tmp),not z['old'],z['unsafe']])
 return meta
@torch.inference_mode()
def make(c):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.46)
 assert c.start%128==0 and c.end%128==0 and c.end<=N
 DST.mkdir(exist_ok=True)
 g,x=fitdata('hearB')
 plan=load(planpath(N));assert plan['spec']==digest(D/'hearB.pt')
 cropped=load(outpath('hearB',90000,817),mmap=True)['refs'];full=load(out('hearB'),mmap=True)['values']
 ix=Index(Encoder(False),GRIDS)
 e=model('v51');prefix(e)
 pool=ThreadPoolExecutor(4)
 alpha=Alphabet()
 tic=time.perf_counter()
 spec=[digest(p) for p in [Path(__file__),R/'core/choice8.py',R/'core/repair8.py',R/'core/rescore8.py',R/'core/evidence8.py',planpath(N)]]
 skipped=0;tot=Counter()
 for j in range(c.start,c.end,128):
  p=DST/('part%05d.npz'%j)
  if p.exists():
   assert np.load(p)['spec'].tolist()==spec
   continue
  inputs=load(path8(N,j),mmap=True)
  rows=plan['rows'][j:j+128];basis=plan['context'][j//128];words=inputs['words']
  assert words==[w for w,i,r in basis] and inputs['ids']==[r['id'] for r in rows]
  refs=torch.stack([cropped[r] if r>=0 else full[-1-r] for w,i,r in basis])
  ix.install(refs,words)
  tape=list(inputs['audio'].split(inputs['frames']))
  keys=[];ft=[];targets=[];context=[]
  src=set(g[i]['sha'] for w,i,r in basis);texts=set(g[i]['ref'] for w,i,r in basis)
  valid=[t for t,r in enumerate(rows) if g[r['q']]['sha'] not in src and g[r['q']]['ref'] not in texts]
  skipped+=128-len(valid)
  for t in range(0,len(valid),16):
   pick=valid[t:t+16]
   idx=[rows[k]['q'] for k in pick]
   assert all(g[i]['kind']!='phone' for i in idx)
   wave=list(pool.map(engine.read_audio,[g[i]['audio'] for i in idx]))
   current=[tape[k].cuda() for k in pick]
   hyp=fromtape(e,wave,current)
   group=[]
   for a,b in zip(idx,hyp):
    h=x[a].float().cuda()
    detected=ix.listen(h)
    z=expand(stripped(b['hyp']).strip(),words,alpha,ix.encoder.alphabet,detected,{'gridA':.5,'gridB':.5})
    if b['status']!='ok' or not z['aligned'] or '[听不清]' in b['hyp']:z['offers']=[]
    group.append(z)
   compute(e,group,current)
   for k,z,a in zip(pick,group,idx):
    gt=training_truth(z,g[a],words)
    # Additional review branch reads generated hypotheses and proposed spans only.
    # Every such row has already been checked to be non-telephone above. Never export.
    context.append([z['raw'],[{s:u[s] for s in ('word','old','u','v')} for u in z['offers']]])
    targets+=gt
    ft.extend(rich_features(z,u) for u in z['offers'])
    keys.extend([k+j]*len(gt))
    tot['rows']+=1;tot['slots']+=len(gt);tot['positive']+=sum(y[0] for y in gt)
    tot['active']+=any(y[0] for y in gt)
    tot['insert']+=sum(y[0] and y[6] for y in gt)
  data=np.stack(ft)
  assert np.isfinite(data).all() and len(data)==len(keys)==len(targets)
  tmp=p.with_suffix('.partial')
  import json
  buf=np.frombuffer(json.dumps(context,ensure_ascii=False,separators=(',',':')).encode(),dtype='u1')
  with open(tmp,'wb') as f:np.savez_compressed(f,spec=spec,features=data,flags=np.asarray(targets,dtype='int32'),ix=keys,context=buf)
  tmp.replace(p)
  print('[GATE DATA]',j,dict(tot),'skipped',skipped,'sec',round(time.perf_counter()-tic,2),'peak',torch.cuda.max_memory_allocated()//1048576)
 pool.shutdown()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('start',type=int);p.add_argument('end',type=int)
 make(p.parse_args())

