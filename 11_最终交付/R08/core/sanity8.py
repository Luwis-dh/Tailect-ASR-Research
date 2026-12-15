"""Exercise guarded engines on opened, non-telephone development examples only."""
import sys,torch
from banks8 import R,full,config,engine,source,readrows
sys.path.insert(0,str(R))
from compare8 import Trio,detach,run
from trial8 import source as panel
from word8 import stripped
import numpy as np,json
def main():
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.54)
 e=Trio(config('cold'))
 print('[BOOT]',len(e.c.words),torch.cuda.max_memory_allocated()//1048576)
 s=readrows(source('cold'))
 data,g=panel('cold')
 cases=[t for t,v in zip(data,g) if '柚子' in v['ref']]
 assert len(cases)>=1
 teach=next(t for t in s if t['word']=='柚子')
 lines=[teach]+cases
 xs=[engine.read_audio(t['audio']) for t in lines]
 for i,x in enumerate(xs+[np.zeros(16000,dtype='float32'),np.concatenate([xs[0],np.zeros(16000*24,dtype='float32'),xs[1]])]):
  out=e.compare(x)
  assert out['complete']
  print('[EXAMPLE]',i, [tuple(z[k] for k in ('old_hyp','r07_hyp','hyp')) for z in out['segments']], [(v['word'],v['state'],v['source']) for v in out['hits']],out['old_calls'],out['r07_calls'],out['new_calls'],out['new_decodes'])
  if not i:assert any(z['source']=='登记音复现' for z in out['hits'])
  json.dumps(out,allow_nan=False)
 e.configure(config('proxy'))
 for i,z in enumerate(panel('proxy')[0][:5]):
  x=engine.read_audio(z['audio'])
  o=e.compare(x)
  print('[ITEM]',i,o['complete'],len(o['hits']),o['new_sec'])
  for mode in ['salt','swap','script','empty','normal']:
   e.c.configure(config('proxy'),mode)
   t=e.c.transcribe(x,trace=True)
   json.dumps(t,allow_nan=False)
   if mode=='normal':assert t['text']==o['text'] and t['hits']==o['hits']
   if mode=='empty':assert t['text']==o['segments'][0]['old_hyp']
 print('[PASS]',torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':main()

