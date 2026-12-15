"""Review the edited sentences offline before freezing any R08 candidate. No new panels."""
from trial8 import *
from ear8 import Encoder
from evidence8 import Index
from inspectmeta8 import material
from word8 import Alphabet,stripped
from terms8 import resample
from rescore8 import views,compute
from native8 import load
from choice8 import build
def dest(v,label,name):
 return R/'training'/f'{label}.{v}.proposals.{name}.jsonl'
def report(v,label,name,mode):
 data,gold=source(label);w=wordlist(label);q=rows(dest(v,label,name))
 assert [z['id'] for z in q]==[z['id'] for z in data]
 from collections import Counter
 tally=Counter();grp=Counter();plus=[];minus=[]
 for row,g in zip(q,gold):
  base=normalize(row['raw']);ref=g['ref']
  seen={s['word'] for s in row['offers']}
  tally['slots']+=len(row['offers']);tally['attempt']+=bool(row['offers']);tally['align']+=row['aligned']
  for word in w:
   if word in ref:
    key='old' if word in MASK else 'new'
    if word not in base:
     tally[key+'Miss']+=1;tally[key+'Proposed']+=word in seen
     group=[v for v in row['offers'] if v['word']==word]
     cost=L.distance(ref,base)
     if group:
      gaps=[L.distance(ref,normalize(t))-cost for t in build(row['raw'],group)[1:]]
      tally[key+'CanImprove']+=min(gaps)<0
      best=min(zip(gaps,range(len(gaps))))
      a=group[best[1]]
      plus.append(a)
      if mode and len(plus)<18:print('[ERROR]',key,a['old'],word,best[0],{k:round(a[k],2) for k in ('g','b','prox','ll','right','txt','tRight')})
    else:tally[key+'Hit']+=1
  for slot in row['offers']:
   if slot['word'] not in ref:minus.append(slot)
  if mode and ('暑假工' in ref or ('柚子' in ref and '油' in base)):
   print('[CASE]',ref[:22],base[:22],[(z['old'],z['word'],[round(z[k],2) for k in ('g','b','ct','prox','ll','txt','tRight')]) for z in row['offers'] if z['word'] in ('水果','柚子')])
 print('[COVER]',v,label,name,len(q),dict(tally))
 for fr,a in [('right',plus),('other',minus)]:
  if not a:continue
  print('[DIST]',fr,len(a),{k:np.round(np.quantile([z[k] for z in a],[.25,.5,.9]),2).tolist() for k in ('g','b','ct','ll','right','txt','tRight')})
def clean(v):
 if isinstance(v,dict):return {k:clean(t) for k,t in v.items()}
 if isinstance(v,(tuple,list)):return [clean(t) for t in v]
 if isinstance(v,np.generic):return v.item()
 return v
def records(v,label):
 raw=dst(v,label,'free','')
 if raw.exists():return rows(raw)
 assert v=='v51';old=getprev('V51',label)
 return [dict(z,raw=stripped(z['text'])) for z in old]
@torch.inference_mode()
def probe(e,index,args,label):
 x,gold=source(label);v=args.v;name=args.name
 words,rt,xs,dummy,_=material('hearB',label);r=records(v,label)
 assert [t['id'] for t in x]==[z['id'] for z in r]==[z['id'] for z in dummy]
 meta=C/f'voice8.{label}.{v}.pt'
 if meta.is_file():
  prev=load(meta,mmap=True);assert prev['ids']==[z['id'] for z in r]
  audios=prev['audios']
 else:audios=None
 index.install(torch.stack([resample(a,16) for a in rt]),words)
 alpha=Alphabet()
 outfile=dest(v,label,name)
 if outfile.is_file():return report(v,label,name,False)
 journal=outfile.with_suffix('.journal')
 done=rows(journal) if journal.exists() else []
 assert [z['id'] for z in done]==[t['id'] for t in x[:len(done)]]
 start=time.time();cases=errors=0;tot=0;skipped=0
 with open(journal,'a') as f:
  for j in range(len(done),len(x),8):
   ti=time.time();rr=r[j:j+8];xx=xs[j:j+8]
   if audios is None:
    w=[engine.read_audio(t['audio']) for t in x[j:j+8]]
    assert all(len(z)<=480000 for z in w)
    unseen=features(e,w)
   else:unseen=[u.cuda() for u in audios[j:j+len(rr)]]
   current=[]
   for ob,u in zip(rr,xx):
    q=index.listen(u.cuda().float())
    z=views(ob['raw'],words,alpha,index.encoder.alphabet,q,{k:1. for k in args.grids},args.limit)
    z['id']=ob['id'];z['original']=ob['text'];z['status']=ob.get('status','ok')
    current.append(z)
   compute(e,current,unseen)
   for z in current:
    cases+=len(z['offers'])
    print(json.dumps(clean(z),separators=(',',':'),ensure_ascii=False,allow_nan=False),file=f)
   f.flush()
   if j%96==0:print('[SCAN]',v,label,name,j,cases,round(time.time()-start,2),round(time.time()-ti,2),torch.cuda.max_memory_allocated()//1048576)
 assert len(rows(journal))==len(x)
 journal.replace(outfile)
 report(v,label,name,True)
if __name__=='__main__':
 torch.set_num_threads(2)
 p=argparse.ArgumentParser();p.add_argument('v');p.add_argument('name');p.add_argument('labels',nargs='+')
 p.add_argument('--grids',nargs='+',default=['gridA']);p.add_argument('--limit',type=int,default=10);p.add_argument('--report',action='store_true')
 c=p.parse_args()
 if c.report:
  for label in c.labels:report(c.v,label,c.name,True)
 else:
  e=model(c.v);prefix(e);index=Index(Encoder(False),grids=c.grids)
  for label in c.labels:probe(e,index,c,label)
