"""Single-recording development probes. The only eligible sources are historical panels.
Cache generation and numeric evidence separately, preserve the original, and never join gold here.
"""
from intake8 import in8,assignment,DIAG,sha_file,bank8,path8,ROOT
from listen8 import Engine,likely_equal,engine,detach,soundscore
from word8 import stripped
from repair8 import expand,compute
from collections import Counter
from pathlib import Path
import torch,time,json,os,sys
DIR=ROOT/'training/daily'
def dest(label,base,mode,run):
 return DIR/(label+'.'+base+'.'+mode+'.'+run+'.jsonl')
def header(p):
 if not p.exists():return []
 with open(p,'rb+') as f:
  a=[]
  while True:
   at=f.tell();line=f.readline()
   if not line:break
   if not line.endswith(b'\n'):
    f.truncate(at);break
   a.append(json.loads(line))
  return a
def acoustic(e,x,r,h,feature):
 if h is None or not e.words:return dict(original=r['hyp'],raw=stripped(r['hyp']),aligned=False,offers=[],kept=[],status=r['status'],alerts=[])
 d=e.index.listen(h)
 if e.mode=='script':
  for k in e.grids:d[k]=torch.full_like(d[k],-1.)
  d['an']=torch.full_like(d['an'],.8);d['a']=torch.full_like(d['a'],.27)
 hyp=stripped(r['hyp']).strip()
 rec=expand(hyp,e.words,e.alphabet,e.index.encoder.alphabet,d,e.grids)
 rec.update(status=r['status'],original=r['hyp'],
    caution=bool(r.get('used_parts') or r.get('critical_review') or r.get('check_incomplete') or r.get('recovered') or '[听不清]' in r['hyp']),
    replay=likely_equal(x,h,e.lookup),alerts=[])
 if e.mode!='script':
  value=soundscore(d,{'gridB':1.},2.8)
  at=(d['gridB']+2.8*(d['an']-1.)).argmax(0)
  rec['alerts']=[dict(word=w,t=t,value=q) for w,t,q in zip(e.words,at.tolist(),value.tolist()) if q>=3.]
 if rec['offers'] and feature is not None and not rec['caution'] and len(hyp)<=166 and rec['status']=='ok' and not rec['replay']:
  try:compute(e.original,[rec],[feature])
  except ValueError as err:
   if str(err) not in ('special token','length'):raise
   rec['caution']=True
 return rec
@torch.inference_mode()
def run(e,label,mode,runid):
 assert label in ('cold','proxy','meaning')
 p=dest(label,e.base,mode,runid)
 rows=in8(label);e.configure(assignment(label),mode)
 if p.is_file():
  assert [v['id'] for v in header(p)]==[v['id'] for v in rows]
  print('[KEEP]',label,len(rows),sha_file(p));return
 journal=p.with_suffix('.journal');done=header(journal)
 assert [v['id'] for v in done]==[v['id'] for v in rows[:len(done)]]
 tic=time.monotonic()
 with open(journal,'a') as f:
  for i,t in enumerate(rows):
   if i<len(done):continue
   x=engine.read_audio(t['audio'])
   records=[]
   start=time.perf_counter()
   for j,(a,b,cut) in enumerate(engine.bounds(x,pauses=False)):
    y=x[a:b];r,feature,h=e.recognize_base(y)
    rec=acoustic(e,y,r,h,feature)
    rec.update(a=a/16000.,seconds=len(y)/16000.,hard=bool(cut))
    records.append(detach(rec))
   item=dict(id=t['id'],parts=records,duration=len(x)/16000.,sec=round(time.perf_counter()-start,6))
   print(json.dumps(item,ensure_ascii=False,separators=(',',':'),allow_nan=False),file=f)
   if i%48==0:
    f.flush()
    print('[DAILY]',label,mode,i,round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 assert len(header(journal))==len(rows)
 journal.replace(p)
 print('[DEV]',label,mode,len(rows),p.stat().st_size,sha_file(p))
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.4);DIR.mkdir(exist_ok=True)
 base,mode,runid,*labels=sys.argv[1:]
 assert labels and runid.isalnum() and base.isalnum()
 e=Engine(dict(factory=False),base=base)
 for label in labels:run(e,label,mode,runid)

