"""Alternating single-call test. Keep both objects resident but account for model and temporary tensors separately."""
from compare6 import *
from collections import Counter
import numpy as np,soundfile as sf,random,hashlib
from engine import Engine as Base
def rows(p):return list(map(json.loads,open(D/'panel'/(p+'.inputs.jsonl'))))
def summarize(r):
 v=np.array([a['elapsed'] for a in r])
 return dict(n=len(r),sec=sum(a['length'] for a in r),time=sum(v),p50=np.median(v),p95=np.quantile(v,.95),rtf=sum(v)/sum(a['length'] for a in r),max_mib=max(z['peak'] for z in r),calls=sum(z['calls'] for z in r),decodes=sum(z['decodes'] for z in r),tokens=sum(z['tokens'] for z in r),complete=sum(z['complete'] for z in r))
def main():
 torch.set_num_threads(2)
 engines={};modelsize={}
 for k,load in [('V51',lambda:Base(G/'model')),('R06',Engine)]:
  base=torch.cuda.memory_allocated()
  engines[k]=load();modelsize[k]=torch.cuda.memory_allocated()-base
  engines[k].cfg['pauses']=False
 engines['guard']=r3_stream.Engine(G/'model',wrapper=engines['V51'].w)
 modelsize['guard']=modelsize['V51']
 def one(k,x,key):
  e=engines[k];delta=torch.cuda.memory_allocated()-modelsize[k]
  torch.cuda.reset_peak_memory_stats()
  calls,h=count(e)
  generate=e.w.model.generate;gen=[]
  def watch(*args,**kwargs):
   gen.append(1)
   return generate(*args,**kwargs)
  e.w.model.generate=watch
  try:
   torch.cuda.synchronize();s=time.perf_counter()
   a=e.transcribe(x)
   torch.cuda.synchronize();s=time.perf_counter()-s
  finally:
   h.remove();e.w.model.generate=generate
  if k!='guard':assert len(calls)==len(gen)<=len(a['segments'])
  return dict(model=k,id=key,length=len(x)/16000,elapsed=s,peak=int((torch.cuda.max_memory_allocated()-delta)//2**20),complete=a['complete'],calls=len(calls),decodes=len(gen),tokens=sum(z['tokens'] for z in a['segments']),status=[v['status'] for v in a['segments']],hash=hashlib.sha256(a['text'].encode()).hexdigest(),marks=a['text'].count('[不确定]'))
 rng=random.Random(663)
 test=[]
 for part in ['general','lock','transfer']:
  data=sorted(rows(part),key=lambda z:sf.info(z['audio']).frames)
  test+=[data[i] for i in np.linspace(1,len(data)-2,16).astype(int)]
 rng.shuffle(test)
 for k in engines:
  for row in test[:2]:one(k,sf.read(row['audio'],dtype='float32')[0],row['id'])
 records={k:[] for k in engines}
 for j,item in enumerate(test):
  x=read_audio(item['audio'])
  for k in (['V51','R06','guard'] if j%2==0 else ['guard','R06','V51']):
   r=one(k,x,item['id']);records[k].append(r)
  if j%6==5:print('[TEST]',j+1)
 summary={k:summarize(v) for k,v in records.items()}
 v=np.array([[z['elapsed'] for z in records[k]] for k in ['R06','V51']])
 means=v[:,np.random.default_rng(6).integers(48,size=(5000,48))].sum(2)
 summary['paired_ratio']=np.quantile(means[0]/means[1],[.025,.975]).tolist()
 controls={}
 a=read_audio(test[2]['audio'])
 for k in engines:
  cases=[np.zeros(48000,dtype='float32'),np.random.default_rng(600).normal(0,.018,64000).astype('float32'),np.r_[a,np.zeros(21600,'float32'),a],np.tile(np.r_[a,np.zeros(12000,'float32')],int(40/(len(a)/16000+.75))+1)]
  controls[k]=[one(k,x,'control'+str(i)) for i,x in enumerate(cases)]
 print(summary)
 (D/'speed.json').write_text(json.dumps(dict(summary=summary,records=records,controls=controls),indent=1))
 print('[DONE]')
if __name__=='__main__':main()
