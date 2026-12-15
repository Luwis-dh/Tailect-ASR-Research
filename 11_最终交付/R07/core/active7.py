"""Supplementary single-stream benchmark. Select on batch intervention, never on gold or quality."""
from speed7 import *
from collections import Counter
import re
def read(f):return list(map(json.loads,open(f)))
def norm(t):return ''.join(c for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',t) if c.isalnum())
def main():
 torch.set_num_threads(2)
 chosen=[]
 for p in ['fresh','foil']:
  d=read(R/'panel'/(p+'.inputs.jsonl'))
  new=read(R/(p+'.R07.jsonl'));old=read(R/(p+'.V51.jsonl'))
  for a,b,c in zip(d,old,new,strict=True):
   assert a['id']==b['id']==c['id']
   if any(z['used'] for z in c['hits']):chosen.append((p,a,b,c))
 assert len(chosen)==131
 random.Random(701).shuffle(chosen)
 engines={};size={}
 for name,new in [('V51',lambda:engine.Engine(G/'model')),('R07',Engine)]:
  m=torch.cuda.memory_allocated();engines[name]=new()
  size[name]=torch.cuda.memory_allocated()-m;engines[name].cfg['pauses']=False
 def one(k,x,key,batch):
  delta=torch.cuda.memory_allocated()-size[k]
  torch.cuda.reset_peak_memory_stats()
  a,s,n,d=run(engines[k],x)
  assert n==d<=len(a['segments'])
  return dict(id=key,sec=len(x)/16000,elapsed=s,peak=int((torch.cuda.max_memory_allocated()-delta)//2**20),complete=a['complete'],calls=n,decodes=d,tokens=sum(v['tokens'] for v in a['segments']),hash=hashlib.sha256(norm(a['text']).encode()).hexdigest(),marks=a['text'].count('[不确定]'),same=norm(a['text'])==norm(batch['text']),used=any(h['used'] for h in a.get('hits',[])),same_used=set(h['word'] for h in a.get('hits',[]) if h['used'])==set(h['word'] for h in batch.get('hits',[]) if h['used']))
 for k in engines:
  for _,row,a,b in chosen[:2]:one(k,read_audio(row['audio']),row['id'],b if k=='R07' else a)
 records={k:[] for k in engines}
 for j,(p,row,a,b) in enumerate(chosen):
  x=read_audio(row['audio'])
  for k in (['V51','R07'] if j%2==0 else ['R07','V51']):
   records[k].append(one(k,x,row['id'],b if k=='R07' else a))
  if j%10==9:print('timed',j+1,flush=True)
 table={k:summary(v) for k,v in records.items()}
 for k in records:
  for name in ['same','used','same_used']:table[k][name]=sum(z[name] for z in records[k])
 table['changed']=sum(x['hash']!=y['hash'] for x,y in zip(*records.values()))
 a=np.array([[z['elapsed'] for z in records[k]] for k in ['R07','V51']])
 means=a[:,np.random.default_rng(7).integers(len(chosen),size=(5000,len(chosen)))].sum(2)
 table['time_ratio_ci']=np.quantile(means[0]/means[1],[.025,.975]).tolist()
 print(table)
 (R/'active.json').write_text(json.dumps(dict(summary=table,records=records,model_allocated=size),indent=1))
if __name__=='__main__':main()
