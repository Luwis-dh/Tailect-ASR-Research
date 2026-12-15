from data6 import *
from fusion import Dialect
import soundfile as sf
def prepare():
 def store(k,g):
  for name,data0 in [('inputs',[dict(id=v['id'],audio=v['audio']) for v in g]),('gold',[dict(id=v['id'],ref=v['ref']) for v in g])]:
   path=P/f'{k}.{name}.jsonl'
   text=''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in data0)
   if path.exists():assert path.read_text()==text
   else:path.write_text(text)
 v=rows(D.parents[1]/'tiantai_ready_1214/validation.jsonl')
 r=[dict(id='validation-'+str(i),audio=v[i-1]['audio'],ref=t) for i,s,d,h,t,*_ in json.load(open(D.parent/'runs/R02_audit/validation_private.json')) if '/vocabulary/' in v[i-1]['audio']]
 store('short',r)
 w=rows(D/'words.jsonl')
 random.Random(611).shuffle(w)
 store('memory',[dict(**{k:z[k] for k in ['audio','ref']},id='train-'+str(z['id'])) for z in w[:144]])
 g=rows(P/'dev.gold.jsonl');a={z['id']:z['audio'] for z in rows(P/'dev.inputs.jsonl')}
 rng=random.Random(611);rng.shuffle(g)
 b=[z for z in g if z['kind']=='hard']+[z for z in g if z['kind']!='hard'][:123]
 store('probe',[dict(**z,audio=a[z['id']]) for z in b])
 print('prepared',len(r),len(b))
def evaluate(e,name,part,branch=None,batch=16):
 inp=rows(P/f'{part}.inputs.jsonl')
 out=D/f'{part}.{name}.jsonl'
 if out.exists():
  assert [x['id'] for x in rows(out)]==[x['id'] for x in inp]
  return
 work=D/f'{part}.{name}.journal'
 predictions={x['id']:x for x in rows(work)} if work.exists() else {}
 todo=sorted(inp,key=lambda z:sf.info(z['audio']).frames)
 begin=time.time();sec=elapsed=0.;calls=0
 with open(work,'a') as log:
  for j in range(0,len(todo),batch):
   sub=todo[j:j+batch]
   if all(v['id'] in predictions for v in sub):continue
   waves=[engine.read_audio(z['audio']) for z in sub]
   if branch:branch.calls=0
   t=time.time()
   if max(map(len,waves))>30*16000:
    a=[]
    for x in waves:
     z=e.transcribe(x);a.append(dict(hyp=z['text'],status='ok' if z['complete'] else 'partial',tokens=sum(k['tokens'] for k in z['segments'])))
   else:a=e.recognize(waves)
   elapsed+=time.time()-t
   if branch:calls+=branch.calls
   sec+=sum(len(x) for x in waves)/16000
   for v,r in zip(sub,a,strict=True):
    z=dict(id=v['id'],text=r['hyp'],tokens=r['tokens'],status=r['status'])
    if v['id'] not in predictions:print(json.dumps(z,ensure_ascii=False),file=log)
    predictions[v['id']]=z
   log.flush()
   if j%160==0:print('[PRED]',part,name,j,round(time.time()-begin,2))
 tmp=out.with_suffix('.tmp')
 tmp.write_text(''.join(json.dumps(predictions[v['id']],ensure_ascii=False)+'\n' for v in inp));os.replace(tmp,out)
 print('[DONE]',part,name,len(inp),round(sec,1),round(elapsed,2),calls,torch.cuda.max_memory_allocated()//2**20)
def baseline(which):
 e=engine.Engine(APP/('model' if which=='F1' else 'guard51/model'))
 if which!='V51guard':e.cfg['pauses']=False
 return e
if __name__=='__main__':
 torch.set_num_threads(2)
 if sys.argv[1]=='prepare':prepare()
 else:
  name=sys.argv[1]
  if name in ['V51','F1','V51guard']:
   e=baseline(name);b=None
  else:
   e=old();k,gain=name.split('_')
   b=Dialect(e,D/(k+'.pt'),float(gain)).install()
  for key in sys.argv[2:]:evaluate(e,name,key,b)
