"""Paired generation. Test access requires frozen model and protocol."""
if not __debug__:raise RuntimeError("optimized mode disabled")
from contract import check
from probe import *
import R02_metrics as metrics
from engine import Engine,bounds,read_audio,silence_or_noise
import transformers,subprocess,argparse
from safetensors.torch import load_file
transformers.logging.set_verbosity_error()
J=P('runs/R02_J2')
C=P('runs/R02_C1')
A=P('runs/R02_audit')
DEP=ROOT/'Tiantai_ASR_R02'
def read(p):return json.loads(P(p).read_text())
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(split):
 if split=='test':
  f=check()
  a=read(A/'final.json')
  assert not any(a['shared_pcm'].values()) and a['test']['n']==6247
  assert digest(D/'test.jsonl')==a['test']['sha256']
def roster(split,scope,step,extra=0):
 guard(split)
 assert split in ('test','validation','long_validation')
 if split=='test':assert scope in ('all','latency')
 ids=None
 if scope=='dev':
  ids=set(map(int,(A/'validation.ids').read_text().split()))
  ids.update(int(s.split('-')[1]) for s in read(R/'ids.json'));ids.update((637,3131,3435,4095))
 if scope=='probe':ids={int(i.split('-')[1]) for i in read(R/'ids.json')}
 md=read(A/(split+'_private.json'))
 import adapt
 adapt.FIXED_SIZE=32
 meta=read(A/'train_private.json')
 adapt.DUR={z[0]:z[2] for z in meta}
 pool=[(i,) for i in map(int,(A/'train.ids').read_text().split())]
 taken=adapt.sample_at(pool,0,step*32,1214,{})
 assert len(taken)==step*32
 if extra:
  lineage=read(C/'lineage.json')[:extra*32]
  assert len(lineage)==extra*32 and step==read(C/'config.json')['data']['parent']['step']
  taken.extend((i,) for q in lineage for i in q[:2])
 raw_train={z[4] for z in meta}
 keys={meta[i-1][4] for i, in taken}
 rows=[]
 for i,x in enumerate(map(json.loads,(D/(split+'.jsonl')).open()),1):
  if ids and i not in ids:continue
  r=md[i-1];assert r[0]==i and group(x['audio'])==r[1] and 0<r[2]
  t=x['text'].split('<asr_text>')[-1].strip()
  rows.append(dict(id=split+'-'+str(i),group=r[1],sec=r[2],a=x['audio'],ref=t,seen=r[4] in keys,in_source_train=r[4] in raw_train))
 assert i==len(md) and len(rows)==(len(ids) if ids else len(md))
 if scope=='latency':
  rng=random.Random(2197);b=defaultdict(list)
  for x in rows:b[x['group']].append(x)
  rows=[]
  for k,z in sorted(b.items()):
   m=max(z,key=lambda x:x['sec']);z.remove(m);rng.shuffle(z)
   rows.extend([m]+z[:(35 if k=='magic' else 11)])
  rng.shuffle(rows)
 return rows
def merge(w,path):
 path=P(path)
 assert digest(path)==read(path.parent/'checksums.json')['adapter.safetensors']
 sd=load_file(str(path),device='cpu')
 modules=dict(w.model.named_modules());count=0
 with torch.no_grad():
  for name,a in sd.items():
   if not name.endswith('.A'):continue
   stem=name[:-2];m=modules[stem];b=sd[stem+'.B']
   assert isinstance(m,torch.nn.Linear) and a.shape[0]==b.shape[1]
   delta=(b.float()@a.float())*2
   m.weight.copy_((m.weight.detach().cpu().float()+delta).to(m.weight.dtype));count+=1
 assert count*2==len(sd) and count>0
 return w
def ckpt(step):return J/'checkpoints'/('step-%08d'%step)/'adapter.safetensors'
def make(tag,step,extra=0):
 if tag=='v51':return load(V)
 if tag=='base':return load(B)
 if tag=='release':
  assert (read(DEP/'MODEL.json')['step'],read(DEP/'MODEL.json')['extra'])==(step,extra)
  return Engine(DEP/'model',read(DEP/'policy.json'))
 if tag=='vguard':
  return Engine(wrapper=load(V),cfg=dict(read('policy.json'),packed=False))
 if tag=='joint':
  p=C/'checkpoints'/('step-%08d'%extra)/'adapter.safetensors' if extra else ckpt(step)
  return Engine(wrapper=merge(load(B),p))
 raise ValueError('model')
def parts(m,x):
 spans=list(bounds(x,pauses=False))
 return [(x[i:j],(idx>0 and spans[idx-1][2],cliff)) for idx,(i,j,cliff) in enumerate(spans)]
def runbatch(m,rows):
 xs=[read_audio(r['a']) for r in rows]
 if not isinstance(m,Engine):
  if max(map(len,xs))<=480000:return decode(m,xs)
  assert len(rows)==1
  cuts=list(bounds(xs[0],pauses=False))
  seq=[decode(m,[xs[0][a:b]])[0] for a,b,_ in cuts]
  return [dict(hyp='\n'.join(x['hyp'] for x in seq),pieces=seq,status=next((p['status'] for p in seq if p['status']!='ok'),'ok'),tokens=sum(p['tokens'] for p in seq))]
 groups=[parts(m,x) for x in xs];allparts=[a for g in groups for a,_ in g]
 ys=m.recognize(allparts,diagnostic=True)
 out=[];pos=0
 for g in groups:
  sub=ys[pos:pos+len(g)];pos+=len(g)
  text='\n'.join(('[不确定]' if left else '')+v['hyp']+('[不确定]' if right else '') for v,(_,(left,right)) in zip(sub,g))
  stat=next((v['status'] for v in sub if v['status'] not in ('ok','silent')),'ok')
  out.append(dict(hyp=text,tokens=sum(v['tokens'] for v in sub),status=stat,pieces=sub))
 return out
def execute(m,rows,mode,out):
 rows=rows if mode=='single' else sorted(rows,key=lambda r:r['sec'])
 existing={}
 if out.exists():
  for x in map(json.loads,out.open()):
   assert x['id'] not in existing and x['mode']==mode;existing[x['id']]=x
 assert set(existing)<={x['id'] for x in rows}
 todo=[r for r in rows if r['id'] not in existing]
 if not todo:return
 warm=next(x for x in data('validation') if x['id']=='validation-4095')
 warm_t=time.monotonic();warm_result=runbatch(m,[warm])
 print('[WARM]',out.name,warm_result[0]['status'],round(time.monotonic()-warm_t,3))
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 start=time.monotonic();i=0;last=-60;size=1 if mode=='single' else 40
 with out.open('a') as f:
  while i<len(todo):
   n=1 if mode=='single' else min(size,40 if todo[i]['sec']<8 else 20 if todo[i]['sec']<16 else 10)
   block=todo[i:i+n];t=time.monotonic()
   try:
    results=runbatch(m,block);torch.cuda.synchronize()
   except torch.cuda.OutOfMemoryError:
    if n==1:raise
    torch.cuda.empty_cache();size=max(1,n//2);continue
   elapsed=time.monotonic()-t
   for r,pred in zip(block,results,strict=True):
    q={**r,**pred,'mode':mode,'elapsed':elapsed if mode=='single' else None,'group_wall':elapsed,'group_size':len(block),'group_first':block[0]['id']}
    print(json.dumps(q,ensure_ascii=False),file=f)
   f.flush();i+=len(block)
   if time.monotonic()-last>=15 or i>=len(todo):
    last=time.monotonic()
    print('[DECODE]',out.name,i,len(todo),round(last-start,1),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20))
    write('state/progress.json',dict(run='R02_dev' if out.parent.name.startswith('R02_dev_') else out.parent.name,status='评估',ts=time.time(),step=i,total=len(todo),issue=out.parent.name+' / '+out.name+' · 当前模型进度',eta=(last-start)*(len(todo)-i)/i))
 assert len(list(out.open()))==len(rows)
def inspect_result(out,rows):
 values=list(map(json.loads,out.open()))
 assert {r['id'] for r in rows}=={x['id'] for x in values} and len(values)==len(rows)
 grp=defaultdict(list)
 for x in values:
  for g in ('all',x['group']):grp[g].append(x)
 quick={}
 for k,z in grp.items():
  pairs=[(metrics.norm(x['ref']),metrics.norm(x['hyp'])) for x in z]
  count=sum(len(a) for a,b in pairs)
  quick[k]=[len(z),round(sum(Lev.distance(a,b) for a,b in pairs)/max(count,1),4)]
 print('[QUICK]',out.name,quick,dict(Counter(x['status'] for x in values)),sum('[' in x['hyp'] for x in values))
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('directory')
 ap.add_argument('--split',default='validation')
 ap.add_argument('--scope',default='dev')
 ap.add_argument('--step',type=int,required=True)
 ap.add_argument('--extra',type=int,default=0)
 ap.add_argument('--models',nargs='+',default=['v51','base','joint'])
 ap.add_argument('--mode',choices=['single','batch'],default='batch')
 args=ap.parse_args()
 if args.split=='test':
  assert (args.scope,args.mode) in (('all','batch'),('latency','single'))
  assert (args.step,args.extra)==(read('state/frozen.json')['step'],read('state/frozen.json')['extra'])
  assert all(t in ('base','v51','vguard','release') for t in args.models)
 assert re.fullmatch(r'R02_[a-zA-Z0-9_]+',args.directory)
 out=P('runs')/args.directory;out.mkdir(exist_ok=True)
 stamp={'split':args.split,'scope':args.scope,'step':args.step,'extra':args.extra,'mode':args.mode,'models':args.models,'code':digest(__file__),'policy':digest('policy.json'),'freeze':digest('state/frozen.json') if args.split=='test' else None}
 if (out/'binding.json').exists():assert stamp==read(out/'binding.json')
 else:
  assert not list(out.glob('*.jsonl'))
  write(out/'binding.json',stamp)
 rows=roster(args.split,args.scope,args.step,args.extra)
 ids=[x['id'] for x in rows];selection=out/'ids.json'
 if selection.exists():assert ids==read(selection)
 else:write(selection,ids)
 print('[EVAL]',args,len(ids))
 for tag in args.models:
  file=out/((tag+str(args.step)+('_c'+str(args.extra) if args.extra else '') if tag=='joint' else tag)+'.jsonl')
  t=time.monotonic()
  model=make(tag,args.step,args.extra)
  print('[LOAD_TIME]',tag,round(time.monotonic()-t,3))
  execute(model,rows,args.mode,file);inspect_result(file,rows)
  del model;torch.cuda.empty_cache()
 print('[DONE]')
if __name__=='__main__':main()