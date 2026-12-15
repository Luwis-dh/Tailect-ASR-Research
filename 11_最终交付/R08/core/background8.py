"""Add real 128-vocabulary tasks with a realistic chance of NO word in the whole utterance.
Each supplementary bank is independently sampled from complete isolated teacher recordings,
short ordinary utterances and re-encoded training excerpts, disjoint from all 128 queries.
"""
from pack8 import *
from filter8 import blocklist,safe
from collections import Counter
from ear8 import nets
ROOT=C/'natural8.pt'
def unit(g,x,i):
 row=g[i];assert row['kind']!='phone'
 y=engine.read_audio(row['audio'])
 l,r=span(y,x[i])
 return resample(x[i][l:r],16)
@torch.inference_mode()
def create(n=16384,seed=808155):
 assert not ROOT.exists()
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.36)
 g,x=fitdata('hearB');p=load(planpath(n));check=blocklist()
 assert p['spec']==digest(D/'hearB.pt')
 cr=load(outpath('hearB',90000,817),mmap=True);d=load(out('hearB'),mmap=True)
 assert cr['digest']==d['checksum']==p['spec']
 rng=random.Random(seed);tic=time.perf_counter()
 pool=[i for i,v in enumerate(g) if v['kind']=='word' and re.fullmatch('[一-鿿]{1,6}',v['ref']) and len(x[i])<=129]
 with ThreadPoolExecutor(3) as workers:values=list(workers.map(lambda i:unit(g,x,i),pool))
 isolated=[(g[i]['ref'],i,q) for i,q in zip(pool,values)]
 ordinary=[(g[i]['ref'],i,d['values'][j]) for j,i in enumerate(d['supports']) if g[i]['kind']!='word' and len(g[i]['ref'])>=2]
 crops=[(w,i,t) for (i,r,k,pos,w,aug),t in zip(cr['plan'],cr['refs'])]
 print('[SOURCES]',len(isolated),len(ordinary),len(crops))
 assert all(g[i]['kind']!='phone' for ls in (isolated,ordinary,crops) for w,i,t in ls)
 index=Index(Encoder(False),GRIDS)
 outdata=[];counts=Counter();sets=set()
 for j in range(0,n,128):
  rows=p['rows'][j:j+128];query=[r['q'] for r in rows]
  src={g[i]['sha'] for i in query};text={g[i]['ref'] for i in query}
  bank={}
  def extend(ls,quota):
   for _ in range(10000):
    w,i,z=rng.choice(ls)
    if w in bank or g[i]['sha'] in src or g[i]['ref'] in text:continue
    bank[w]=(i,z)
    if len(bank)>=quota:return
   raise ValueError('insufficient donors')
  extend(isolated,64)
  extend(ordinary,100)
  extend(crops,128)
  words=list(bank);rng.shuffle(words)
  assert len(words)==128 and all(safe(w,check) for w in words)
  sets.update(words)
  refs=torch.stack([bank[w][1] for w in words]).float().cuda()
  proj(index,refs,words)
  items=[];plain=[]
  for b in range(0,128,16):
   selected=[x[k] for k in query[b:b+16]]
   h=nn.utils.rnn.pad_sequence(selected,batch_first=True).float().cuda()
   m=spanmask(torch.tensor([len(v) for v in selected],device='cuda'),h.size(1))
   z=index.batch(h,m)
   items.append(cues(z,m))
   plain.append(cues(z,m,mode='audio'))
  c,t,v=[torch.cat(part).cpu() for part in zip(*items)]
  pc,pt,pv=[torch.cat(part).cpu() for part in zip(*plain)]
  global_x=dict(rows=query,refs=[bank[w][0] for w in words],words=words,
      pick=c,pos=t,v=v,apick=pc,apos=pt,av=pv)
  outdata.append(global_x)
  for i,top,pure in zip(query,c.tolist(),pc.tolist()):
   y=g[i]['ref'];positive=[w for w in words if w in y]
   counts['events']+=len(positive)
   counts['empty']+=not positive
   counts['selected']+=sum(words[t] in y for t in top)
   counts['sound']+=sum(words[t] in y for t in pure)
  if j%1024==0:print('[BANK]',j,dict(counts),round(time.perf_counter()-tic,2))
 state=dict(spec=dict(source=digest(planpath(n)),program=digest(Path(__file__)),seed=seed,
                 banks=n//128,vocabulary=len(sets),count=dict(counts)),records=outdata)
 save(state,ROOT)
 print('[END]',state['spec'],digest(ROOT),round(time.perf_counter()-tic,2))
if __name__=='__main__':create()

