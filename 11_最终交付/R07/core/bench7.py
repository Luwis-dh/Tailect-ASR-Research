"""Matched execution in fixed batches without access to gold transcripts or target words."""
from pathlib import Path
import json,sys,torch,soundfile as sf,time,hashlib,os
R=Path(__file__).resolve().parent;O=R.parent/'R06'
sys.path.insert(0,str(R/'auto'))
from autoword import Engine,read_audio,BASE
import engine
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def run(e,p,name,config=None,bs=16):
 path=R/'panel'/(p+'.inputs.jsonl')
 if not path.is_file():path=O/'panel'/(p+'.inputs.jsonl')
 v=rows(path);assert all(set(t)<=set(['audio','id']) for t in v)
 out=R/(p+'.'+name+'.jsonl')
 if out.exists():
  assert [z['id'] for z in rows(out)]==[r['id'] for r in v];return
 job=out.with_suffix('.journal')
 pred={z['id']:z for z in rows(job)} if job.exists() else {}
 todo=sorted(v,key=lambda z:sf.info(z['audio']).frames)
 start=time.time();sec=0
 with open(job,'a') as log:
  for j in range(0,len(v),bs):
   g=todo[j:j+bs]
   if all(z['id'] in pred for z in g):continue
   xs=[read_audio(z['audio']) for z in g]
   sec+=sum(map(len,xs))/16000
   d=getattr(e,'router',None)
   if d:d.last=[];d.calls=0
   if max(map(len,xs))>30*16000:
    hy=[];obs=[]
    for a in xs:
     u=e.transcribe(a)
     hy.append(dict(hyp=u['text'],tokens=sum(s['tokens'] for s in u['segments']),status='ok' if u['complete'] else 'partial'));obs.append(u.get('hits',[]))
   else:
    hy=e.recognize(xs);obs=[[] for x in xs]
    if d:
     ids=[i for i,t in enumerate(hy) if t['status']!='silent']
     assert d.calls==int(bool(ids))
     for i,y in zip(ids,d.events([hy[i] for i in ids],True),strict=True):obs[i]=y
   for r,z,o in zip(g,hy,obs,strict=True):
    u=dict(id=r['id'],text=z['hyp'],tokens=z['tokens'],status=z['status'],hits=o)
    if u['id'] not in pred:print(json.dumps(u,ensure_ascii=False,allow_nan=False),file=log)
    pred[u['id']]=u
   log.flush()
   if j%160==0:print('decoded',p,name,j,round(time.time()-start,1),torch.cuda.max_memory_allocated()//2**20)
 tmp=out.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(pred[r['id']],ensure_ascii=False)+'\n' for r in v));tmp.replace(out)
 print('done',p,name,len(v),int(sec),round(time.time()-start,1))
def main():
 torch.set_num_threads(2)
 name,args=sys.argv[1:3]
 if args in ['base','guard']:
  e=engine.Engine(BASE/'model');e.cfg['pauses']=args=='guard'
 elif args=='tutor':
  sys.path.insert(0,str(O/'word_asr'));import cue_asr
  e=engine.Engine(BASE/'model');e.cfg['pauses']=False
  d=cue_asr.loadstudent(e);b=torch.load(O/'tutor64.pt',weights_only=True,map_location='cuda')
  d.bank=b['bank'];d.values=b['values'];d.install()
 elif args=='six':
  sys.path.insert(0,str(O/'release'));import runtime6
  e=runtime6.Engine()
 else:
  config=json.loads(Path(os.environ['LEX7']).read_text()) if os.environ.get('LEX7') else {}
  e=Engine(mode=args,config=config)
 for p in sys.argv[3:]:run(e,p,name)
if __name__=='__main__':main()
