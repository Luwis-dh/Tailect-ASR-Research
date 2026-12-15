"""Evaluate an independent ambiguity panel without ever changing the transcript.
Uses only already-opened development hypotheses. No challenge paths or final answer keys."""
from replaydev8 import load_cache,openrule,source,wordlist,ROOT,assignment,normalize,in8,infer,sha_file
from listen8 import Engine,engine,torch,detach
from voice8 import features
from echo8 import alternatives,rescore,review
from collections import Counter
import os,sys,json,time
def path(k):return ROOT/'training'/('echo.'+k+'.jsonl')
@torch.inference_mode()
def bake():
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.42)
 e=Engine(dict(factory=False))
 for label in ['meaning','proxy','cold']:
  tic=time.monotonic();p=path(label)
  if p.is_file():print('[RETAIN]',label,sha_file(p));continue
  old=load_cache('v51','before','normal',label,None)
  e.configure(assignment(label),'normal')
  tmp=p.with_suffix('.tmp')
  with open(tmp,'w') as dst:
   m=0
   for i,(r,inp) in enumerate(zip(old,in8(label),strict=True)):
    assert r['id']==inp['id']
    items=[];x=engine.read_audio(inp['audio'])
    for q,(a,b,cut) in zip(r['parts'],engine.bounds(x,pauses=False),strict=True):
     assert q['a']==a/16000. and q['seconds']==(b-a)/16000.
     extra=[]
     if q['aligned'] and not q.get('caution') and q['status']=='ok' and len(q['raw'])<=166 and not q.get('replay'):
      h=e.encode_sound(x[a:b])
      d=e.index.listen(h)
      extra=alternatives(q,e.words,e.alphabet,e.index.encoder.alphabet,d)
      if extra:
       f=features(e.original,[x[a:b]])[0]
       rescore(e.original,q['raw'],extra,f)
     m+=len(extra);items.append(detach(extra))
    print(json.dumps(dict(id=r['id'],more=items),allow_nan=False,ensure_ascii=False),file=dst)
    if i%96==0:print('[OTHER]',label,i,m,round(time.monotonic()-tic,2))
  tmp.replace(p)
  print('[WROTE]',label,len(old),m,sha_file(p))
def assess(label,gate):
 data=load_cache('v51','before','normal',label,openrule(gate))
 if label=='meaning':
  w=sorted({v['word'] for v in json.load(open(ROOT/'models/factory8.json'))+assignment(label)['entries']});gold=None
 else:w=wordlist(label);gold=source(label)[1]
 saved=[json.loads(l) for l in open(path(label))]
 measures={};keys=['narrow','medium','wide']
 examples=[];initial=Counter()
 for i,(r,v) in enumerate(zip(data,saved,strict=True)):
  assert v['id']==r['id']
  x,y,hits=infer(r,w,'manual',-.5,-.6)
  if gold:
   t=gold[i]['ref'];assert gold[i]['id']==r['id']
  for q,u in zip(r['parts'],v['more'],strict=True):
   q['echo']=u
   initial['parts']+=1;initial['extra']+=len(u);initial['affected']+=bool(u)
  for k in keys:
   v=measures.setdefault(k,Counter())
   for q in r['parts']:
    plus=review(q,hits,q['seconds'],q['a'],k)
    for a in plus:
     v['alerts']+=1;word=a['word']
     if gold:
      if word in t:
       v['correct']+=1
       v['rescued']+=word not in normalize(y)
      else:v['false']+=1
     if (a['alternative'],word) in [('油','柚子'),('暑假','水果')]:
      examples.append([i,k,a['alternative'],word,a['reason']])
      print('[REVIEW]',gate,label,i,k,a['reason'])
 print('[BALANCE]',gate,label,initial,measures)
 return dict(initial=initial,measures=measures,examples=examples,digest=sha_file(path(label)))
if __name__=='__main__':
 os.umask(0o077);bake()
 output={k:{v:assess(v,k) for v in ['cold','proxy','meaning']} for k in ['editB','editC']}
 with open(ROOT/'logs/echotest8.json','x') as dst:json.dump(output,dst,ensure_ascii=False,allow_nan=False,indent=1)
