"""Register system identity and plan before any new validation results.
One-way draw -> decode -> anonymous review -> reveal. No training, no test interface."""
if not __debug__: raise RuntimeError('checks required')
import fcntl
import r3_regwork as work
import sys,os,re,json,hashlib,time,argparse,socket,random,subprocess
from pathlib import Path as P
from types import SimpleNamespace as NS
import r3_cand5 as c
import r3_listening as li
import r3_exposure3 as xp
sp=c.sp
import r3_status
r3_status.enable(sp.m)
# Pause review may preserve one voiced half while the other half fails. Keep this failure explicit.
sp.m.STATUSES=(*sp.m.STATUSES,'partial')
ac=sp.ac
guards=sp.guard
PROFILE=('v51','base','r02','vcontrol','bcontrol')
AUX={'vcontrol','bcontrol'}
ROOT=P('runs')
def technical():
 return {k:ac.digest(k) for k in ('adapt.py','accept.py','contract.py','probe.py','policy.json','engine.py','R02_metrics.py','r3_split.py','r3_cand5.py','r3_dev.py','r3_uncertainty.py','r3_listening.py','r3_exposure3.py','r3_register6.py','r3_regwork.py','r3_local_listen3.py','r3_status.py','r3_reviewengine.py','r3_stream.py','r3_slices3.py')}
def paths(scope):
 assert scope in ('dev2','lock')
 return (P('state')/('R03_dev2.json' if scope=='dev2' else 'R03_frozen.json'),
         ROOT/('R03_reg_'+scope),ROOT/('R03_listening_'+scope))
def loadplan(a):
 f,reg,listen=paths(a.scope)
 assert not f.is_symlink() and ac.digest(f)==a.authorization
 d=ac.read(f)
 assert d['scope']==a.scope and d['partition_sha256']==guards.PARTITION
 cfg=proof(a.scope,'decision',d['decision'])
 assert cfg['candidates'] and d['local_listener']==ac.digest('r3_local_listen3.py')
 assert d['technical']==technical() and d['listening_sha256']==ac.digest(li.__file__)
 assert d['all_models']=={k:sp.seal(v)for k,v in d['manifest'].items()}
 assert d['models']=={k:v for k,v in d['all_models'].items() if k not in AUX}
 assert set(PROFILE)<=d['all_models'].keys()
 assert d['protocol']==('R03_DEV2_V1' if a.scope=='dev2' else guards.PROTOCOL)
 assert set(d['order'])==set(d['all_models']) and len(d['order'])==len(d['all_models'])
 for k,v in d['manifest'].items():
  assert v['name']==k and v['model']['tag']==v['spec'][0]
  if k in PROFILE:assert v['spec']==[k,'best']
 if a.scope=='lock':
  auth=guards.frozen(f.read_bytes(),a.authorization,ac.digest(guards.__file__),ac.digest(sp.m.__file__))
  for k in ('scope','partition_sha256','protocol','models'):assert auth[k]==d[k]
 else:auth={**d,'freeze_sha256':a.authorization}
 return d,auth
def info(k,spec):
 tag,step=spec
 if tag not in PROFILE:
  assert re.fullmatch('R03_(F[012]|E[A-Za-z]*[0-9]+)',tag) and re.fullmatch('[1-9][0-9]*',step)
  assert c.checkpoint(tag,step)[1]['step']==int(step)
 trace=xp.trace(tag,step)[1] if tag not in PROFILE else (xp.trace('R02_C1',480)[1] if tag=='r02' else None)
 return dict(name=k,spec=spec,model=c.describe(*spec),exposure=trace)
def proof(scope,what,h):
 path=P('R03_'+scope+'_'+what+'.json')
 assert re.fullmatch('[0-9a-f]{64}',h or '') and not path.is_symlink() and ac.digest(path)==h
 doc=ac.read(path)
 assert doc['scope']==scope and doc['event']==what
 return doc
def decision(a):
 doc=proof(a.scope,'decision',a.decision)
 assert doc['candidates']==a.candidates and doc['protocol'] and doc['limits']
 assert ac.digest('r3_local_listen3.py')==a.local_listener
 if a.scope=='lock':
  f,r,l=paths('dev2')
  assert doc['report']==ac.digest(r/'report.json') and doc['dev2']==ac.digest(f)==a.dev2
  assert doc['reveal']==ac.digest(l/'reveal.json') and doc['judged']==ac.digest(r/'judged.json')
  prior=ac.read(f)
  assert prior['technical']==technical() and prior['local_listener']==a.local_listener
  rep=ac.read(r/'report.json')
  assert rep['freeze']==a.dev2 and rep['scope']=='dev2'
  for item in ('outputs','slices','exposures'):
   assert rep[item]==ac.digest(r/(('receipts' if item=='outputs' else item)+'.json'))
  review('dev2',r,l,a.dev2)
def review(scope,reg,listen,freeze):
 record=ac.read(reg/'judged.json')
 assert record['freeze']==freeze and record['blinded']==ac.digest(listen/'blinded.json')
 obs=ac.read(reg/'observed.json')
 assert obs==dict(freeze=freeze,observation=record['observation'],draw=ac.digest(listen/'draw.json'),predictions=ac.digest(reg/'receipts.json'))
 for name,key in [('observation','draw'),('judgments','blinded')]:
  doc=proof(scope,name,record[name])
  assert doc[key]==ac.digest(listen/(key+'.json')) and doc['freeze']==freeze
 revealed=ac.read(listen/'reveal.json')
 assert revealed==dict(scope=scope,blind=record['observation'],judgments=record['judgments'],key=ac.read(listen/'key_private.json'),selection=ac.read(listen/'selection_private.json'))
 attest_masks(reg,listen,False)
def evidence(a,listen,k,h,target):
 x=proof(a.scope,k,h)
 assert x['freeze']==a.authorization and x[target]==ac.digest(listen/(target+'.json'))
 assert set(x['records'])=={s['alias'] for s in ac.read(listen/'draw.json')['cards']}
 assert all(re.fullmatch('[a-f0-9]{64}',s)for s in x['records'].values())
 assert x['records'] and re.fullmatch('[a-f0-9]{64}',x['local_file_sha256'])
def freeze(a):
 decision(a)
 f,reg,listen=paths(a.scope)
 assert not any(q.exists() or q.is_symlink() for q in (f,reg,listen))
 assert re.fullmatch('[a-f0-9]{64}',a.decision or '')
 assert re.fullmatch('[a-f0-9]{64}',a.local_listener or '')
 specs={k:[k,'best']for k in PROFILE}
 assert a.candidates and (a.scope=='dev2' or len(a.candidates)==1)
 for item in a.candidates:
  name,step=item.split('@');assert re.fullmatch('E[A-Za-z]*[0-9]+|F[012]',name)
  key=name if a.scope=='dev2' else 'new'
  assert key not in specs
  specs[key]=['R03_'+name,step]
 sp.verified()
 if a.scope=='lock':
  assert a.dev2 and ac.digest(paths('dev2')[0])==a.dev2
  prior=ac.read(paths('dev2')[0])
  name=specs['new'][0].replace('R03_','')
  assert prior['manifest'][name]['spec']==specs['new']
 manifest={k:info(k,spec)for k,spec in specs.items()}
 if a.scope=='lock':
  for k,v in manifest.items():
   for key in ('spec','model','exposure'):assert v[key]==prior['manifest'][k if k!='new' else name][key]
 order=list(manifest); random.Random(373318).shuffle(order)
 d=dict(scope=a.scope,protocol=('R03_DEV2_V1' if a.scope=='dev2' else guards.PROTOCOL),
        all_models={k:sp.seal(v)for k,v in manifest.items()},order=order,manifest=manifest,
        models={k:sp.seal(v)for k,v in manifest.items() if k not in AUX},auxiliary=sorted(AUX),
        decision=a.decision,local_listener=a.local_listener,dev2=a.dev2,technical=technical(),ts=time.time(),
        latency='sp.latency same subset; longest per group + random; warm row validation-4095',
        first='batch then single, record all, resume unfinished only',
        seen='original official manifest; audited files share nominated candidate effective exposure',
        partition_sha256=guards.PARTITION,listening_sha256=ac.digest(li.__file__))
 if a.scope=='lock':
  d['uncertainty']=dict(protocol=d['protocol'],scope='lock',partition_sha256=guards.PARTITION,models=d['models'],
                        script_sha256=ac.digest(guards.__file__),metrics_sha256=ac.digest(sp.m.__file__))
 work.once(f,work.pack(d));a.authorization=ac.digest(f)
 loadplan(a)
 print('[FREEZE]',a.scope,a.authorization,order,flush=True)
def prediction(reg,k,mode):return reg/(k+'_'+mode+'.jsonl')
def audit_receipts(a,d,reg,items):
 outputs={}
 for k in d['order']:
  assert ac.read(reg/(k+'_model.json'))==dict(freeze=a.authorization,identity=d['all_models'][k])
  for mode,rows in [('batch',items),('single',sp.latency(items))]:
   p=prediction(reg,k,mode)
   r=ac.read(p.with_suffix('.receipt.json'))
   assert r['identity']==d['all_models'][k] and r['mode']==mode and r['freeze']==a.authorization
   assert r['sha256']==ac.digest(p) and r['n']==len(rows)
   sp.predicted(p,rows,mode)
   assert len(work.prefix(p,work.ordered(rows,mode),mode,a.authorization)[1])==len(rows)
   outputs[k+'_'+mode]=r
 return outputs
def run(a,d,reg,items):
 import torch,gc
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 modes=[('batch',items),('single',sp.latency(items))]
 for k in d['order']:
  spec=d['manifest'][k]['spec']
  assert info(k,spec)==d['manifest'][k]
  identity=d['all_models'][k]
  token=reg/(k+'_model.json')
  if not token.exists():assert not any(prediction(reg,k,m).exists() for m,rows in modes)
  sp.bind(token,dict(freeze=a.authorization,identity=identity))
  model=None;load_s=None
  for mode,rows in modes:
   path=prediction(reg,k,mode);done=path.with_suffix('.receipt.json')
   if done.exists():
    assert ac.read(done)['sha256']==ac.digest(path)
    sp.predicted(path,rows,mode);continue
   if model is None:
    start=time.monotonic()
    model=c.factory(*spec)
    torch.cuda.synchronize()
    load_s=time.monotonic()-start
   start=time.monotonic()
   have=len(work.prefix(path,work.ordered(rows,mode),mode,a.authorization)[1])
   print('[BEGIN]',k,mode,len(rows),have,flush=True)
   with (reg/'attempts.jsonl').open('a') as f:print(json.dumps(dict(model=k,mode=mode,partial=have,ts=time.time())),file=f)
   work.execute(model,rows,mode,path,a.authorization)
   rec=dict(freeze=a.authorization,identity=identity,mode=mode,n=len(rows),resume_rows=have,
      sha256=ac.digest(path),load_s=load_s,last_session=time.monotonic()-start,ts=time.time(),
      peak_mib=torch.cuda.max_memory_allocated()/1048576)
   work.once(done,work.pack(rec))
   print('[RECEIPT]',k,mode,rec['sha256'],round(rec['last_session'],2),flush=True)
  del model;gc.collect();torch.cuda.empty_cache()
 outputs=audit_receipts(a,d,reg,items)
 sp.bind(reg/'receipts.json',outputs)
 print('[COMPLETE]',len(outputs),ac.digest(reg/'receipts.json'))
def audit_seen(a,d,reg,items,outputs):
 alias='new'
 flags,doc=xp.annotate(items,*d['manifest'][alias]['spec'])
 dest=reg/'audited';dest.mkdir(mode=0o700,exist_ok=True)
 paths={}
 for k in d['models']:
  p=prediction(reg,k,'batch');q=dest/p.name
  expected=[]
  for row in map(json.loads,p.open()):
   row['seen']=flags[row['id']]
   expected.append(row)
  if not q.exists():
   tmp=q.with_suffix('.tmp')
   with tmp.open('w') as f:
    for v in expected:print(json.dumps(v,ensure_ascii=False),file=f)
   tmp.replace(q)
  assert list(map(json.loads,q.open()))==expected
  paths[k]=q
 sp.bind(dest/'binding.json',dict(freeze=a.authorization,lineage=doc,
  raw={k:outputs[k+'_batch']['sha256'] for k in paths},files={k:ac.digest(f)for k,f in paths.items()}))
 return paths

def attest_masks(reg,listen,first):
 summary={k:ac.digest(listen/(k+'.json')) for k in ('key_private','selection_private','draw','blinded')}
 summary.update(observed=ac.digest(reg/'observed.json'),receipts=ac.digest(reg/'receipts.json'))
 if not first:assert ac.read(reg/'masked_receipt.json')==summary
 else:sp.bind(reg/'masked_receipt.json',summary)
 mapping=ac.read(listen/'key_private.json')
 sel=ac.read(listen/'selection_private.json')
 display=ac.read(listen/'blinded.json')['comparison']
 assert set(mapping)==set(display)==set(sel)
 paths=ac.read(reg/'batch_paths.json')
 wanted={x['id'] for x in sel.values()}
 rows={k:{r['id']:r['hyp'] for r in map(json.loads,P(p).open()) if r['id'] in wanted} for k,p in paths.items()}
 for alias,v in mapping.items():
  assert sorted(v)==sorted(paths)
  answers=[rows[k][sel[alias]['id']]for k in v]
  assert display[alias]==(answers if all(li.safe(s) for s in answers) else None)
 print('[MASK BOUND]',ac.digest(reg/'masked_receipt.json'))
def inputs(reg,items):
 import soundfile as sf
 h=hashlib.sha256()
 meta=ac.read(ac.A/'validation_private.json')
 for x in items:
  path=P(x['a'])
  assert path.resolve().is_relative_to((ac.D/'audio').resolve())
  data,sr=sf.read(path,always_2d=True,dtype='float32')
  digest=hashlib.sha256(str((sr,data.shape)).encode()+data.tobytes()).hexdigest()
  idx=int(x['id'].split('-')[1])
  assert meta[idx-1][3]==digest
  h.update((x['id']+' '+digest+'\\n').encode())
 record=dict(pcm_manifest=h.hexdigest(),rows=len(items),metadata=ac.digest(ac.A/'validation_private.json'),
             ordered_batch=sp.seal([x['id']for x in sorted(items,key=lambda y:y['sec'])]),
             ordered_single=sp.seal([x['id']for x in sp.latency(items)]))
 sp.bind(reg/'input_receipt.json',record)
 return record
def main(a):
 os.umask(0o077)
 assert sys.flags.optimize==0
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 lock=open('state/R03_registry.lck','a+b')
 fcntl.flock(lock.fileno(),fcntl.LOCK_NB|fcntl.LOCK_EX)
 if a.do=='freeze':return freeze(a)
 f,reg,listen=paths(a.scope)
 d,auth=loadplan(a)
 original=sp.subset
 def authorized(scope,*,authorization=None):
  if scope!='dev1':
   assert scope==a.scope and authorization and authorization['freeze_sha256']==a.authorization
  return original(scope,authorization=authorization)
 sp.subset=authorized
 reg.mkdir(mode=0o700,exist_ok=True)
 req=NS(scope=a.scope,authorization=a.authorization,mode=a.do,blind_sha=a.blind,judgments=a.judgments,paths=reg/'batch_paths.json')
 if a.do=='draw':
  assert not (reg/'attempts.jsonl').exists()
  li.main(req)
  return
 draw=ac.read(listen/'draw.json')
 assert draw['freeze']==a.authorization
 sp.bind(reg/'draw_receipt.json',dict(freeze=a.authorization,sha256=ac.digest(listen/'draw.json')))
 items=sp.subset(a.scope,authorization=auth)
 if a.do=='run':
  inputs(reg,items)
  run(a,d,reg,items)
  inputs(reg,items)
  return
 out=audit_receipts(a,d,reg,items)
 assert out==ac.read(reg/'receipts.json')
 batch={k:prediction(reg,k,'batch') for k in d['order']}
 single={k:prediction(reg,k,'single') for k in d['order']}
 if a.do in ('mask','decode-key'):
  assert re.fullmatch('[a-f0-9]{64}',a.blind or '')
  evidence(a,listen,'observation',a.blind,'draw')
  sp.bind(req.paths,{k:str(v) for k,v in batch.items() if k in d['models']})
  sp.bind(reg/'observed.json',dict(freeze=a.authorization,observation=a.blind,draw=ac.digest(listen/'draw.json'),predictions=ac.digest(reg/'receipts.json')))
  if a.do=='decode-key':
   attest_masks(reg,listen,False)
   assert re.fullmatch('[a-f0-9]{64}',a.judgments or '')
   evidence(a,listen,'judgments',a.judgments,'blinded')
   sp.bind(reg/'judged.json',dict(freeze=a.authorization,observation=a.blind,judgments=a.judgments,blinded=ac.digest(listen/'blinded.json')))
  li.main(req)
  if a.do=='mask':attest_masks(reg,listen,True)
  return
 assert a.do=='report'
 assert (listen/'reveal.json').is_file() and (reg/'judged.json').is_file()
 review(a.scope,reg,listen,a.authorization)
 inputs(reg,items)
 import r3_slices3
 z=r3_slices3.report(batch,single)
 assert z['inputs']['sha256']=={m:{k:out[k+'_'+m]['sha256']for k in d['order']}for m in ['batch','single']}
 sp.bind(reg/'slices.json',json.loads(json.dumps(z,allow_nan=False)))
 exposure={k:xp.annotate(items,*v['spec'])[1] for k,v in d['manifest'].items() if k not in PROFILE}
 for k,q in exposure.items():assert all(q[key]==v for key,v in d['manifest'][k]['exposure'].items())
 sp.bind(reg/'exposures.json',exposure)
 receipt=dict(scope=a.scope,freeze=a.authorization,outputs=ac.digest(reg/'receipts.json'),slices=ac.digest(reg/'slices.json'),exposures=ac.digest(reg/'exposures.json'))
 if a.scope=='lock':
  q=audit_seen(a,d,reg,items,out)
  dest=reg/'uncertainty'
  if not dest.exists():
   tmp=reg/('uncertainty_pending_'+str(time.time_ns()))
   guards.run(NS(**q,out=tmp,partition_dir=sp.PART,freeze=f,freeze_sha256=a.authorization))
   assert ac.read(tmp/'summary.json')['tables_sha256']==ac.digest(tmp/'tables.json.gz')
   tmp.rename(dest)
  result=ac.read(dest/'summary.json')
  assert result['tables_sha256']==ac.digest(dest/'tables.json.gz')
  assert result['binding']['predictions_sha256']=={k:ac.digest(v)for k,v in q.items()}
  receipt['tables']=result['tables_sha256'];receipt['uncertainty']=ac.digest(dest/'summary.json')
 sp.bind(reg/'report.json',receipt)
 print('[REPORT]',a.scope,ac.digest(reg/'report.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('scope',choices=['dev2','lock'])
 p.add_argument('do',choices=['freeze','draw','run','report','mask','decode-key'])
 p.add_argument('--authorization');p.add_argument('--decision');p.add_argument('--dev2');p.add_argument('--local-listener')
 p.add_argument('--candidates',nargs='+');p.add_argument('--blind');p.add_argument('--judgments')
 main(p.parse_args())
