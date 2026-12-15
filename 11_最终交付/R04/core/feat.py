import os,sys,json,time,random,re
from pathlib import Path
import torch,numpy as np
D=Path(__file__).resolve().parent
APP=D.parents[1]/'Tiantai_ASR_R03'
sys.path.insert(0,str(APP))
import engine
T=D.parents[1]/'tiantai_ready_1214'
CACHE=Path('/dev/shm/r04_v51_l21')
def norm(t):return ''.join(c for c in re.sub(r'\[.*?\]','',t) if c.isalnum())
def items(split):
 a=json.load(open(D.parent/'runs/R02_audit'/f'{split}_private.json'))
 b=[json.loads(l) for l in open(T/f'{split}.jsonl')]
 return {i:(b[i-1]['audio'],norm(t),s,sec) for i,s,sec,h,t,*_ in a}
def old():return engine.Engine(APP/'guard51/model')
@torch.inference_mode()
def features(w,xs):
 p=w.processor
 z=p.feature_extractor(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt')
 m=z.attention_mask.cuda()
 n=m.sum(1).long()
 lens=((n%100+7)//8+n//100*13).tolist()
 t=w.model.thinker
 a=[]
 h=t.audio_tower.layers[20].register_forward_hook(lambda _,args,out:a.append(out[0]))
 try:t.get_audio_features(z.input_features.cuda().bfloat16(),m)
 finally:h.remove()
 return a[0].split(lens)
def read(p):return engine.read_audio(p)
if __name__=='__main__':
 from concurrent.futures import ThreadPoolExecutor
 CACHE.mkdir(mode=0o700,exist_ok=True)
 w=old().w
 data=items('train')
 ids=list(map(int,open('runs/R02_audit/train.ids')))
 ids.sort(key=lambda i:data[i][3])
 pool=ThreadPoolExecutor(6)
 def batch(g):
  for j in range(0,len(g),64):
   k=g[j:j+64]
   yield k,list(pool.map(read,[data[i][0] for i in k]))
 start=time.time()
 for j in range(0,len(ids),2048):
  path=CACHE/f'{j:06d}.pt'
  if path.exists():continue
  save={}
  for k,x in batch(ids[j:j+2048]):
   a=features(w,x)
   save.update(zip(k,[v.cpu() for v in a]))
  torch.save(save,path.with_suffix('.part'))
  os.replace(path.with_suffix('.part'),path)
  print('[PROGRESS]',j+len(save),round(time.time()-start,1),torch.cuda.max_memory_allocated()//2**20)
 print('[DONE]')
