"""Opened material only. Matched development contexts, no access to new challenges."""
from voice8 import *
from native8 import getpart,old_gold,C,rows,save,MASK
from concurrent.futures import ThreadPoolExecutor
from rapidfuzz.distance import Levenshtein as L
import re,unicodedata,os,argparse
def normalize(x):
 return ''.join(z.lower() for z in unicodedata.normalize('NFKC',x.replace('[不确定]','').replace('[听不清]','')) if z.isalnum())
def source(label):
 assert label in ('proxy','dev','cold','old','stem','memory','coldold','short')
 parts={'proxy':['practice'],'dev':['dev','lock'],'old':['fresh','foil'],'stem':['dev'],'cold':['cold'],'memory':['memory'],'coldold':['coldold'],'short':['short']}[label]
 data=sum((getpart(t) for t in parts),[])
 if label=='proxy':return data,data
 gold=sum((old_gold(t) for t in parts),[])
 assert [t['id'] for t in gold]==[t['id'] for t in data]
 return data,gold
def wordlist(label):
 if label=='proxy':return [r['word'] for r in getpart('mine')]
 w=set(MASK)
 if label in ('cold','coldold'):w|={r['word'] for r in getpart(label+'ref')}
 return sorted(w)
def counts(w,g,p):
 text=[normalize(s) for s in p]
 ref=[z['ref'] for z in g]
 hit=miss=fp=0;edits=0;ng=nt=0;err=0;allw=0
 for r,a in zip(ref,text):
  edits+=L.distance(r,a);ng+=len(r);nt+=len(a);err+=r!=a
  for t in w:
   hit+=t in a and t in r;miss+=t not in a and t in r;fp+=t in a and t not in r
 return dict(cer=round(edits/max(ng,1),5),edits=edits,ref=ng,len=nt,n=len(p),exact=len(p)-err,hit=hit,event=hit+miss,fp=fp)
def context(label,condition,network):
 w=wordlist(label);n=len(source(label)[0])
 if condition=='free':return [None]*n
 if condition=='all':return ['、'.join(sorted(w))]*n
 if condition=='allhelp':return ['人名及词汇：'+'、'.join(sorted(w))]*n
 a=np.load(C/f'meta8.{network}.{label}.npz')
 assert [str(t['id']) for t in source(label)[0]]==list(map(str,a['ids'])) and w==a['words'].tolist()
 raw=a['raw'];bg=a['bg']
 if condition[0] in 'asbw':
  ix='asbw'.index(condition[0]);score=raw[ix]-.6*np.quantile(bg[ix],.985,axis=0)
  k=int(condition[1:]);order=(-score).argsort(1)
  return ['、'.join(w[j] for j in row[:k]) for row in order]
 raise ValueError(condition)
def dst(v,label,tag,network):
 return R/'training'/f'{label}.{v}.{tag}.{network if tag not in ("free","all","allhelp") else "none"}.jsonl'
def getprev(v,label):
 parts={'dev':['dev','lock'],'old':['fresh','foil'],'cold':['cold']}[label]
 return sum((rows((R.parent/('R06' if label=='dev' else 'R07'))/(part+'.'+v+'.jsonl')) for part in parts),[])
def show(v,label,condition,network='patchA'):
 if condition=='legacy':r=getprev(v,label)
 else:r=rows(dst(v,label,condition,network))
 data,gold=source(label);w=wordlist(label)
 assert [x['id'] for x in r]==[x['id'] for x in data]
 sub=[x for x in w if x not in MASK]
 a=counts(w,gold,[x['text'] for x in r]);b=counts(sub,gold,[x['text'] for x in r])
 out=dict(**a,new=b['hit'],newN=b['event'],newfp=b['fp'])
 print('[SCORE]',v,label,condition,out)
 return out
@torch.inference_mode()
def run(e,v,label,conditions,network,bs):
 g,_=source(label)
 # Paths and keys only from the declared development material.
 ordered=sorted(range(len(g)),key=lambda i:os.stat(g[i]['audio']).st_size)
 pool=ThreadPoolExecutor(3)
 waves=list(pool.map(engine.read_audio,[z['audio'] for z in g]));pool.shutdown()
 assert all(0<len(x)<=30*16000 for x in waves)
 store=C/f'voice8.{label}.{v}.pt'
 for cond in conditions:
  p=dst(v,label,cond,network);p.parent.mkdir(exist_ok=True)
  if not p.exists():
   job=p.with_suffix('.journal')
   done={z['id']:z for z in rows(job)} if job.exists() else {}
   prompts=context(label,cond,network);tic=time.perf_counter();cache=[None]*len(g)
   rec=cond=='free' and not done
   with open(job,'a') as f:
    for j in range(0,len(g),bs):
     ids=ordered[j:j+bs]
     if all(g[i]['id'] in done for i in ids):continue
     xs=[waves[i] for i in ids]
     with Recorder(e) as rx:
      u=context_batch(e,xs,None if cond=='free' else [prompts[i] for i in ids])
     if rec:
      n=[(len(x)+159)//160 for x in xs]
      sizes=[(t%100+7)//8+t//100*13 for t in n]
      assert len(rx.ob)==1 and sum(sizes)==len(rx.ob[0]),(sizes,len(rx.ob[0]))
      for i,t in zip(ids,rx.ob[0].split(sizes)):cache[i]=t.cpu().clone()
     for i,z in zip(ids,u,strict=True):
      key=g[i]['id'];row=dict(id=key,text=z['hyp'],raw=z.get('raw',''),tokens=z['token_ids'],prob=z['prob'],status=z['status'],context=prompts[i])
      if key not in done:print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
      done[key]=row
     f.flush()
     if not j or j%(bs*8)==0:print('[DECODE]',v,label,cond,j,round(time.perf_counter()-tic,1),'peak',torch.cuda.max_memory_allocated()//1048576)
   assert len(done)==len(g)
   if rec:save(dict(ids=[z['id'] for z in g],audios=cache),store)
   with open(p,'x') as f:
    for z in g:print(json.dumps(done[z['id']],ensure_ascii=False),file=f)
  show(v,label,cond,network)
if __name__=='__main__':
 torch.set_num_threads(2)
 p=argparse.ArgumentParser();p.add_argument('v');p.add_argument('label');p.add_argument('conditions',nargs='+')
 p.add_argument('--network',default='patchA');p.add_argument('--batch',type=int,default=22)
 a=p.parse_args()
 if a.conditions==['legacy']:show(a.v,a.label,'legacy')
 else:
  e=model(a.v);prefix(e)
  for t in a.label.split(','):run(e,a.v,t,a.conditions,a.network,a.batch)
