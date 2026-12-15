"""Private CPU audition. Only pass selected non-phone clips; no predictions loaded."""
from make import *
import sys,base64,io
import soundfile as sf
import numpy as np
def make(part,idx,cut=0):
 g=rows(P/(part+'.gold.jsonl'));a=rows(P/(part+'.inputs.jsonl'))
 bundle=[];meta=[]
 for i in idx:
  z=g[i]
  assert '110' not in z['source']
  assert z['id']==a[i]['id']
  assert z['kind']=='hard'
  x,s=sf.read(a[i]['audio'],dtype='float32');assert s==16000
  w=next(t for t in z['keywords'] if t in HARD)
  j=z['ref'].index(w)
  if cut:
   left=max(0,int((j/len(z['ref'])*len(x)/s-cut)*s))
   right=min(len(x),int(((j+len(w))/len(z['ref'])*len(x)/s+cut)*s))
   x=x[left:right]
  x=x*(.8/max(.02,np.max(abs(x))))
  bundle.extend([x,np.zeros(8000)])
 f=io.BytesIO();sf.write(f,np.concatenate(bundle),16000,format='WAV');print(base64.b64encode(f.getvalue()).decode())
if __name__=='__main__':make(sys.argv[1],list(map(int,sys.argv[2].split(','))),float(sys.argv[3]))
