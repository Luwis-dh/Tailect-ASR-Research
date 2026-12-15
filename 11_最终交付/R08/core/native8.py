"""Pristine Qwen3-ASR encoder view. Independently trained R08 branch.
No older fine-tuned checkpoint, CTC label alignment or decoder is consumed.
The tokenizer/model source in R07/auto is reused as executable Python only.
"""
from cache8 import *
import random,math,re
from torch import nn
Q=R.parents[1]/'Qwen3-ASR-1.7B'
D=R/'models';D.mkdir(exist_ok=True)
MASK=set(json.load(open(O/'solo.json')))
def linesha(xs):return hashlib.sha256(('\n'.join(map(str,xs))+'\n').encode()).hexdigest()
def getpart(part):
 if part=='augment':return rows(R/'panel/augment.jsonl')
 if part=='extra':return rows(R/'sets/extra.jsonl')
 if part=='mine' or part=='practice':return rows(R/'sets'/f'{part}.jsonl')
 return panel(part)
def old_gold(part):
 assert part in ('dev','lock','reserve','transfer','general','short','cold','coldold','fresh','diag','field','foil','stress')
 return rows((O if part in 'dev lock reserve transfer general short'.split() else S)/'panel'/f'{part}.gold.jsonl')
def q8(x):
 return torch.cat([F.layer_norm(t.float(),(t.shape[-1],)) for t in x.split([1024,1024,1024,1024,2048],dim=-1)],-1).mul_(16).round_().clamp_(-127,127).to(torch.int8)
def nto(x):return x.to(torch.bfloat16)/16.
def nfile(part,j):return C/f'native.{part}.{j}.pt'
def qchunks(part):
 g=getpart(part)
 for j in range(0,len(g),512):yield j,g[j:j+512],nfile(part,j)
def native(part):
 xs=[]
 for j,group,p in qchunks(part):
  z=load(p,mmap=True)
  assert [r['id'] for r in group]==z['ids'] and z['source']=='Qwen3-ASR-1.7B'
  xs+=list(z['x'].split(z['lengths']))
 return xs
def select(parts,devlimit=False):
 g=[];ix=[];allids=set();ws=MASK|{r['word'] for p in ('coldref','coldoldref') for r in getpart(p)}
 sp=json.load(open(R/'panel/learn_groups.json'))
 for part in parts:
  assert part in ('learn','augment','extra')
  gg=getpart(part)
  a=[]
  for i,r in enumerate(gg):
   if not r['ref'] or any(w in r['ref'] for w in ws):continue
   if r['id'] in allids:raise ValueError('duplicate training ID')
   if devlimit and r['id']%19==8:continue
   allids.add(r['id']);q=dict(r);q['group']=r.get('group',sp.get(str(r['id'])))
   g.append(q);a.append(i)
  ix.append((part,a))
 permit=set(map(int,open(R.parent/'runs/R02_audit/train.ids')))
 assert allids<=permit
 return g,ix
def getxs(ix):
 xs=[]
 for part,items in ix:
  raw=native(part);xs.extend(raw[i] for i in items)
 return xs
@torch.inference_mode()
def precache(parts):
 torch.set_num_threads(2);pool=ThreadPoolExecutor(5);e=engine.Engine(Q)
 for part in parts:
  tic=time.time();tot=0;frames=0
  for j,group,p in qchunks(part):
   ids=[row['id'] for row in group]
   if p.exists():
    pack=load(p,mmap=True)
    assert pack['ids']==ids and pack['source']==Q.name
   else:
    lens=[];data=[]
    for k in range(0,len(group),24):
     xs=encode(e.w,list(pool.map(engine.read_audio,[z['audio'] for z in group[k:k+24]])))
     lens+=list(map(len,xs))
     u=torch.cat(xs).cuda()
     data.append(q8(u).cpu())
    pack=dict(ids=ids,lengths=lens,source=Q.name,x=torch.cat(data))
    need=pack['x'].numel()
    if os.statvfs(C).f_bavail*os.statvfs(C).f_frsize < need+(2<<30):raise RuntimeError('shm reserve')
    save(pack,p)
   tot+=p.stat().st_size;frames+=sum(pack['lengths'])
   print('[PROGRESS]',part,j,len(ids),round(time.time()-tic,1),'s',tot//1048576,'MiB','gpu',torch.cuda.max_memory_allocated()//1048576)
  print('[DONE]',part,tot,frames)
 pool.shutdown()
if __name__=='__main__':precache(sys.argv[1:])

