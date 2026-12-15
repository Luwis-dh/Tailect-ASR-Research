"""Real previously opened recordings and a silent control. No new challenge predictions.
Extra release smoke before switching the comparison command or freezing the main protocol."""
from release8 import Release,settings,torch,engine,R,CONFIG,Path
from intake8 import assignment,in8
from lesson8 import rename
from listen8 import detach
import time,sys,hashlib,json,numpy as np
def rank(item):
 return hashlib.sha256(json.dumps([item['text'],item['hits'],item['complete']],sort_keys=True,allow_nan=False).encode()).hexdigest()
def check(z,w,seconds):
 for h in z['hits']:
  assert h['word'] in w and h['state'] in ['写入','原稿已有','保持原稿','待听']
  assert 0<=h['start']<h['end']<=seconds+.0015
  assert 0<=h['score']<=1 and np.isfinite(h['score'])
  if h['used']:assert h['word'] in z['text']
@torch.inference_mode()
def run(options):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.44)
 from earside8 import extra
 cfg=extra(assignment('cold'),'cold');data=in8('cold')
 tic=time.monotonic();e=Release(cfg,options=options);print('[READY]',options,len(e.words))
 assert len(e.words)==74
 xs=[engine.read_audio(row['audio']) for row in data[:7]]
 xs+=[np.zeros(48000,np.float32)]
 # Exercise multiple segments and an empty bank on the exact same samples.
 xs+=[np.tile(np.concatenate((xs[2],np.zeros(16000,np.float32),*xs[:4])),3)[:16000*54]]
 outputs={};det=[]
 for mode in ['normal','script','swap','salt','empty','normal']:
  e.configure(cfg,mode)
  arr=[]
  for j,x in enumerate(xs):
   z=e.transcribe(x,trace=True)
   check(z,e.words,len(x)/16000.)
   arr.append(rank(z))
   if j==len(xs)-2 or mode=='empty':assert not z['hits']
   for r in z['trace']:
    if r is None:continue
    if mode=='script':
     assert not r['alerts'] and not r['replay'] and all('heard' not in a for a in r['offers'])
    for a in r['offers']:
     if 'll' in a:
      assert 'decision' in a and a['right']>=a['left']
      assert 'heard' in a or mode=='script'
   if mode=='normal' and 'normal' not in outputs:det.append((len(z['segments']),len(z['hits'])))
  if mode in outputs:assert outputs[mode]==arr
  outputs[mode]=arr
  print('[CHECKED]',mode,len(xs),round(time.monotonic()-tic,3),torch.cuda.max_memory_allocated()//1048576)
 assert det[-1][0]>=2
 print('[FLOW]',det,'startup_and_seconds',round(time.monotonic()-tic,3))
if __name__=='__main__':run(settings(Path(sys.argv[1]) if len(sys.argv)>1 else CONFIG))

