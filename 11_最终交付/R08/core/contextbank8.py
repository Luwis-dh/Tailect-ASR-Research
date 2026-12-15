"""Countercheck sentence fit by bidirectional context on controlled training episodes.
Local, only the ASR output and candidate spans are passed into the text-only model.
No recordings, transcripts, or targets leave this instance.
"""
from reader8 import Read
from forest8 import BASE,checksum
import time,sys,torch,os,json,numpy as np
DST=BASE/'training/gate8'
def material(j):
 return DST/('part%05d.npz'%j)
def more(j):
 return DST/('part%05d.extra.npz'%j)
def fresh(j):
 z=np.load(more(j))
 assert z['sha'].item()==checksum(material(j))
 assert z['program'].item()==checksum(BASE/'core/reader8.py')
 return z['extras']
@torch.inference_mode()
def run(device,start,stop):
 torch.set_num_threads(2)
 if device=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
 read=Read(device)
 tic=time.monotonic();n=0
 assert 0<=start<stop<=16384 and start%128==stop%128==0
 for j in range(start,stop,128):
  f=material(j);out=more(j)
  if out.exists():
   assert len(fresh(j))==len(np.load(f)['features']);continue
  raw=np.load(f);inputs=json.loads(raw['context'].tobytes())
  extra=[]
  for x,offers in inputs:
   if offers:extra+=read.evidence(x,offers)
  assert len(extra)==len(raw['features'])
  extras=np.stack(extra)
  assert extras.shape==(len(extra),21) and np.isfinite(extras).all()
  tmp=out.with_suffix('.partial')
  with open(tmp,'wb') as fp:
   np.savez_compressed(fp,sha=checksum(f),program=checksum(BASE/'core/reader8.py'),extras=extras,device=device)
  tmp.replace(out)
  n+=len(extra)
  print('[AUGMENT]',j,n,round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

