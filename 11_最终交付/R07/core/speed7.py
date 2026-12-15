"""Alternating comparison including guard. Charge only model plus active temporary tensors."""
from compare7 import *
import engine
import statistics,random,hashlib,numpy as np,soundfile as sf
D=R.parent/'R06'
def rows(p):return list(map(json.loads,open(D/'panel'/(p+'.inputs.jsonl'))))
def summary(r):
 a=np.array([i['elapsed'] for i in r])
 return dict(n=len(r),seconds=sum(i['sec'] for i in r),time=sum(a),median=np.median(a),p95=np.quantile(a,.95),rtf=sum(a)/sum(i['sec'] for i in r),peak=max(i['peak'] for i in r),complete=sum(i['complete'] for i in r),calls=sum(i['calls'] for i in r),decodes=sum(i['decodes'] for i in r),tokens=sum(i['tokens'] for i in r),marks=sum(i['marks'] for i in r))
def main():
 torch.set_num_threads(2);engines={};size={}
 for name,new in [('V51',lambda:engine.Engine(G/'model')),('R07',Engine)]:
  m=torch.cuda.memory_allocated();engines[name]=new()
  size[name]=torch.cuda.memory_allocated()-m;engines[name].cfg['pauses']=False
 engines['guard']=r3_stream.Engine(G/'model',wrapper=engines['V51'].w);size['guard']=size['V51']
 def one(k,x,key):
  delta=torch.cuda.memory_allocated()-size[k]
  torch.cuda.reset_peak_memory_stats()
  a,s,n,d=run(engines[k],x)
  if k!='guard':assert n==d<=len(a['segments'])
  return dict(id=key,sec=len(x)/16000,elapsed=s,peak=int((torch.cuda.max_memory_allocated()-delta)//2**20),complete=a['complete'],calls=n,decodes=d,tokens=sum(v['tokens'] for v in a['segments']),status=[v['status'] for v in a['segments']],hash=hashlib.sha256(a['text'].encode()).hexdigest(),marks=a['text'].count('[不确定]'),hints=len(a.get('hits',[])))
 rng=random.Random(663);test=[]
 for part in ['general','lock','transfer']:
  data=sorted(rows(part),key=lambda z:sf.info(z['audio']).frames)
  test+=[data[i] for i in np.linspace(1,len(data)-2,16).astype(int)]
 rng.shuffle(test)
 for k in engines:
  for row in test[:2]:one(k,read_audio(row['audio']),row['id'])
 records={k:[] for k in engines}
 for j,row in enumerate(test):
  x=read_audio(row['audio'])
  for k in (['V51','R07','guard'] if j%2==0 else ['guard','R07','V51']):
   records[k].append(one(k,x,row['id']))
  if j%6==5:print('timed',j+1,flush=True)
 table={k:summary(v) for k,v in records.items()}
 a=np.array([[z['elapsed'] for z in records[k]] for k in ['R07','V51']])
 means=a[:,np.random.default_rng(7).integers(48,size=(5000,48))].sum(2)
 table['time_ratio_ci']=np.quantile(means[0]/means[1],[.025,.975]).tolist()
 controls={}
 x=read_audio(test[2]['audio'])
 for k in engines:
  cases=[np.zeros(48000,dtype='float32'),np.random.default_rng(600).normal(0,.018,64000).astype('float32'),np.r_[x,np.zeros(21600,'float32'),x],np.tile(np.r_[x,np.zeros(12000,'float32')],int(40/(len(x)/16000+.75))+1)]
  controls[k]=[one(k,u,'control'+str(i)) for i,u in enumerate(cases)]
 print(table)
 (R/'speed.json').write_text(json.dumps(dict(summary=table,records=records,controls=controls,model_allocated=size),indent=1))
if __name__=='__main__':main()
