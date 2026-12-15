"""Deployed session, identical earlier non-call examples only. No selection from the lock partition."""
from pathlib import Path as P
import os,sys,hashlib,json,time,subprocess,tempfile,signal
import r3_split as sp
import r3_listening as li
ac=sp.ac
D=P('/root/autodl-tmp/Tiantai_ASR_R03')
def cases():
 roster={r['id']:r for r in sp.subset('dev1')}
 assert len(roster)==487
 word=ac.read('runs/R03_Words/draw.json')['cards']
 words={q['alias']:q['pcm']for q in word}
 meta=ac.read(ac.A/'validation_private.json')
 wids={meta[int(i.split('-')[1])-1][3]:i for i in roster}
 ids={'short':'validation-2071','dialect':'validation-4245','tail1':'validation-5517','tail2':'validation-5842'}
 ids.update({k:wids[words[k]] for k in ['W09','W22','W24','W27','W28','W37']})
 small=ac.read('runs/R03_D01_1/private.json')
 ids.update({k:small[k] for k in ('C01','C02','C09','C12','C17','C19')})
 picks={}
 for k,i in ids.items():
  x=roster[i];p=P(x['a'])
  assert x['group']in li.SOURCES and '110_audio' not in str(p) and p.resolve().is_relative_to(ac.D.resolve()) and p.is_file() and x['sec']<=30
  picks[k]=x
 return picks
def main():
 assert __debug__
 os.umask(0o077)
 inputs=cases()
 if sys.argv[1]=='pre':
  print('[DEMO]',len(inputs),sum(li.safe(r['ref'])for r in inputs.values()))
  return
 assert sys.argv[1]=='run'
 model=ac.read(D/'MODEL.json')
 assert model['freeze']==ac.digest('state/R03_frozen.json') and model['script']['session.py']==ac.digest(D/'session.py')
 dest=P('runs/R03_Show');dest.mkdir(mode=0o700)
 with tempfile.TemporaryDirectory(dir=dest) as tmp:
  env={k:v for k,v in os.environ.items() if k in ('PATH','LANG','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH')}
  env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUTF8='1',HOME=str(P(tmp).resolve()),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
  stream=''.join(json.dumps({'audio':v['a']})+'\n'for v in inputs.values())
  start=time.monotonic()
  a=subprocess.Popen([str(D/'runtime/bin/python'),'-B','-u',str(D/'session.py')],cwd=D,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,start_new_session=True)
  try:
   data,_=a.communicate(stream,timeout=480)
  except subprocess.TimeoutExpired:
   os.killpg(a.pid,signal.SIGTERM)
   a.wait(timeout=15)
   raise
  assert a.returncode==0
  decoded=[json.loads(x) for x in data.splitlines()]
  assert len(decoded)==len(inputs)
  results={}
  for (k,r),q in zip(inputs.items(),decoded):
   text=q['text']
   results[k]=dict(duration=r['sec'],elapsed=q.get('elapsed'),complete=q['complete'],segments=len(q['segments']),output=text if li.safe(text) and li.safe(r['ref']) else None,marked=('不确定' in text or '听不清' in text),sha256=hashlib.sha256(text.encode()).hexdigest())
  out=dict(model=ac.digest(D/'MODEL.json'),script=ac.digest(__file__),rows=results,wall=time.monotonic()-start)
  sp.bind(dest/'summary.json',out)
  print('[DEMO]',len(results),sum(x['complete']for x in results.values()))
if __name__=='__main__':main()
