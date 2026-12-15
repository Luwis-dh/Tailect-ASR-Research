"""E3, preserve E2 order and censoring. Only add digital silence, never cut source audio."""
import hashlib,random,sys,json,collections,math
from pathlib import Path as P
import numpy as np
from r3_censored import Censored,a
def pads(i,seconds):
 # Controlled separately from the sampling, noise and speed RNGs.
 assert int(i)<0 and 0<seconds<=30
 rng=random.Random(17513+(-i)*379)
 if rng.random()<.42 or seconds>=29.:return (0,0)
 # Not restricted to whole samples of any downsampled frame.
 n=rng.randrange(0,6416);m=rng.randrange(0,4496)
 assert math.ceil(seconds*16000)+n+m+2<=480000
 return n,m
class Phase(Censored):
 def make_data(self,args):
  data,meta=super().make_data(args)
  assert meta['untrusted_stop']==170
  recorded=a.read_obj(P('runs/R03_E2_pre2/summary.json'))
  assert meta==recorded
  z=[pads(r[0],a.DUR[r[0]]) for r in data['train']]
  meta.update(phase_sha=a.sha(__file__),silence_n=sum(x+y>0 for x,y in z),pad_seconds=sum(x+y for x,y in z)/16000,
              pad_schedule=hashlib.sha256(a.encode(z).encode()).hexdigest())
  print('[PAD]',meta['silence_n'],meta['pad_seconds'],meta['pad_schedule'])
  # The ordering is unaltered. Actual duration in training logs comes from the final waveform.
  return data,meta
 def audio(self,row):
  x=super().audio(row)
  i=row[0]
  if i>=0:return x
  n,m=pads(i,a.DUR[i])
  if not n+m:return x
  y=np.pad(x,(n,m))
  assert y.dtype==x.dtype and len(y)==len(x)+n+m and len(y)<=480000
  return y
def pretest():
 import argparse
 out=P('runs/R03_E3_pre')
 out.mkdir(mode=0o700)
 cfg=json.load(open('runs/R03_E0/config.json'))
 a.DUR={v[0]:v[2]for v in a.read_obj(P('runs/R02_audit/train_private.json'))}
 args=argparse.Namespace(**dict(cfg['args'],out=str(out),resume=None))
 p=Phase('ce','R02_C1',3505)
 data,meta=p.make_data(args)
 rows=data['train']
 z=sorted(rows,key=lambda x:a.DUR[x[0]])[-32:]+rows[::153]
 changed=0
 for r in z:
  x=Censored.audio(p,r)
  y=p.audio(r)
  n,m=pads(r[0],a.DUR[r[0]])
  assert np.array_equal(x,y[n:n+len(x)]) and not y[:n].any() and not y[n+len(x):].any()
  changed+=bool(n+m)
 for r in data['validation'][:24]:assert np.array_equal(p.audio(r),p.orig_audio(r))
 assert changed>0 and len(rows)==40960
 print('[PAD_CHECK]',len(z),changed,24)
 a.atomic(out/'summary.json',meta)
if __name__=='__main__':
 assert __debug__
 if '--pretest' in sys.argv:pretest()
 else:raise SystemExit(Phase('ce','R02_C1',3505).run())
