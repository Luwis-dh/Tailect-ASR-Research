"""Frozen open-vocabulary search. No reference text or expected dictionary membership is passed to query scoring."""
import torch,time,json,os,sys,re,traceback
from pathlib import Path
from freeze8 import verify,immutable,ROOT,sha_file
from run8 import with_lock
from sound8 import Acoustic,run,queries
from sonar8 import Extra,shuffled
def entries(plan):
 out={}
 for name,z in plan['sound'].items():
  if z.get('swap'):
   assert z['swap'] in ('salt','swap') and z['source'] in plan['sound'] and plan['sound'][z['source']]['cut']==z['cut']
   assert name==z['source']+'_'+z['swap']
  else:
   family=z['family']
   assert family in ['legacy','ssl','fine','joint','order','edge'] or family.startswith('sonar')
   assert not name.endswith(('_swap','_salt'))
   out.setdefault(family,[]).append(name)
 assert 'legacy' in out
 return out
def work(plan,sig,panel,family):
 labels=entries(plan)
 names=labels[family]
 assert panel in plan['sound_panels']
 folder=ROOT/'formal'/plan['label']/'hear'/family
 dest=folder/panel;dest.mkdir(exist_ok=True,parents=True,mode=0o700)
 out=dest/'completed.json'
 with with_lock(dest/'operation.lock'):
  if out.is_file():
   ok=json.loads(out.read_text());assert ok['signature']==sig
   assert all(sha_file(dest/k)==v for k,v in ok['hashes'].items())
   print('[RETAIN8]',panel,family);return
  tic=time.monotonic()
  torch.cuda.reset_peak_memory_stats()
  if family=='legacy':model=Acoustic()
  elif family.startswith('sonar'):model=Extra(names)
  elif family=='joint':
   from court8 import Compare
   model=Compare(names)
  elif family=='edge':
   from edgetest8 import EdgeEval
   model=EdgeEval(names)
  elif family=='order':
   from orderdev8 import OrderEval
   model=OrderEval(names)
  elif family=='ssl':
   from sslecho8 import SSL
   model=SSL(names)
  elif family=='fine':
   from microscan8 import FineScan
   model=FineScan(names)
  else:raise ValueError('family')
  torch.cuda.synchronize();built=time.monotonic()-tic
  resumed=len(list(dest.glob('scores*.npz')))
  run(model,panel,folder)
  assert set(names)<=set(model.methods)
  torch.cuda.synchronize()
  elapsed=time.monotonic()-tic
  allnames=list(names)
  for k,z in plan['sound'].items():
   if z.get('swap') and z['source'] in names:
    shuffled(dest/(z['source']+'.npz'),dest/(k+'.npz'),z['swap'])
    allnames.append(k)
  hashes={v+'.npz':sha_file(dest/(v+'.npz')) for v in allnames}
  record=dict(signature=sig,panel=panel,group=family,hashes=hashes,ready=round(built,6),elapsed=round(elapsed,6),
    n=len(queries(panel)),resumed=resumed,peak=int(torch.cuda.max_memory_allocated()//1048576),
    reserved=int(torch.cuda.max_memory_reserved()//1048576))
  print('[ACOUSTIC8]',panel,family,len(hashes),record['peak'],record['reserved'],immutable(out,record))
def main(args):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.427)
 os.umask(0o077)
 panel,family,sig=args
 plan=verify(sig)
 os.environ['FROZEN8']=sig
 work(plan,sig,panel,family)
if __name__=='__main__':
 try:main(sys.argv[1:])
 except Exception as e:
  print('[ERROR]',type(e).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(e.__traceback__)])
  sys.exit(1)

