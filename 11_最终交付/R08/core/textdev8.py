"""Re-evaluate only legacy development alternatives by a separate local, masked text model."""
from reader8 import Read
from replaydev8 import load_cache,wordlist,sha_file,ROOT,source,normalize
from choice8 import build
from rapidfuzz.distance import Levenshtein as L
import torch,time,json,sys,numpy as np
def demonstrate(read,labels):
 for label in labels:
  for r in load_cache('v51','before','normal',label,None):
   for a in r['parts']:
    s=a['raw']
    tests=[z for z in a['offers'] if ('ll' in z and (z['word'],z['old']) in [('柚子','油'),('水果','暑假'),('盖子','盖'),('做饭','烧饭'),('不认识','不知道')])]
    if not tests:continue
    for z,k in zip(tests,read.evidence(s,tests)):
     print('[LEGACY]',label,z['old'],z['word'],round(z['ll'],2),round(z['txt'],2),round(z['here'],2),np.round(k[:7].astype(float),2).tolist())
def location(label,part='read8'):
 return ROOT/'training'/(part+'.'+label+'.npz')
def process(read,label):
 assert label in ('cold','proxy','meaning')
 v=load_cache('v51','before','normal',label,None)
 a=[];tic=time.monotonic();offsets=[0]
 for i,r in enumerate(v):
  for q in r['parts']:
   sub=[z for z in q['offers'] if 'll' in z]
   if not sub:continue
   a+=read.evidence(q['raw'],sub)
  offsets.append(len(a))
  if i%60==0:print('[SEM]',label,i,len(a),round(time.monotonic()-tic,2))
 output=location(label)
 if not output.exists():
  t=output.with_suffix('.partial')
  with open(t,'wb') as file:np.savez(file,data=a,offsets=offsets,sha=sha_file(ROOT/'core/reader8.py'))
  t.replace(output)
 print('[DONE]',label,len(a),round(time.monotonic()-tic,2),sha_file(output))
if __name__=='__main__':
 torch.set_num_threads(2)
 if sys.argv[1]=='cpu':demonstrate(Read('cpu'),sys.argv[2:])
 else:
  torch.cuda.set_per_process_memory_fraction(.32);read=Read()
  for p in sys.argv[1:]:process(read,p)

