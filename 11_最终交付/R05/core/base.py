import json,os,sys,random,time,math,hashlib
import torch,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
P=D/'panel';M=D/'mine'
CACHE=Path('/dev/shm/r05')
CACHE.mkdir(exist_ok=True,mode=0o700)
sys.path.insert(0,str(D.parent/'R04'))
from feat import items,read,engine,APP
def loadrows(f):return [json.loads(l) for l in open(f)]
def save(obj,path):
 t=path.with_suffix('.part')
 torch.save(obj,t)
 os.replace(t,path)
def backbone():
 return engine.Engine(D.parents[1]/'Qwen3-ASR-1.7B').w
@torch.inference_mode()
def encode(w,xs):
 z=w.processor.feature_extractor(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt')
 mask=z.attention_mask.cuda()
 n=mask.sum(1).long();lens=((n%100+7)//8+n//100*13).tolist()
 t=w.model.thinker
 hidden=[]
 hooks=[t.audio_tower.layers[i-1].register_forward_hook(lambda _,args,out:hidden.append(out[0])) for i in (6,12,18,21,24)]
 try:t.get_audio_features(z.input_features.cuda().bfloat16(),mask)
 finally:
  for h in hooks:h.remove()
 return torch.stack(hidden,1).cpu().split(lens)
def selected():
 a=items('train')
 ids=list(map(int,open(P/'allowed.ids')))
 illegal={str(z['id']) for z in loadrows(M/'m0.jsonl')}
 q={i for i in ids if 'train-'+str(i) not in illegal}
 rng=random.Random(55)
 def pick(src,n):
  cand=sorted(i for i in q if a[i][2] in src and 1.0<=a[i][3]<=14 and 3<=len(a[i][1])<=65)
  return rng.sample(cand,min(len(cand),n))
 bg=pick(['magic'],224)
 train=pick(['magic'],24576)+pick(['ttrjs','douyin','luyin','scene'],3000)
 train+=sorted(i for i in q if '/vocabulary/' in a[i][0] and 'yubao_sentence/' in a[i][0])
 train=sorted(set(train),key=lambda i:(a[i][3],i))
 return a,bg,train
def extract():
 pool=ThreadPoolExecutor(5)
 w=backbone()
 start=time.time()
 def one(key,paths,small=False):
  f=CACHE/(key+'.pt')
  if f.exists():return
  paths=list(paths);x=[]
  for j in range(0,len(paths),40):
   waves=list(pool.map(read,paths[j:j+40]))
   ys=encode(w,waves)
   x.extend([v[:,[1,2,3]].clone() if small else v.clone() for v in ys])
  save(x,f)
  print('[FEATURES]',key,len(x),round(time.time()-start,2),torch.cuda.max_memory_allocated()//2**20)
 for key in sys.argv[1:]:
  if key=='train' or key=='bg':
   a,bg,train=selected()
   one('bg',[a[i][0] for i in bg])
   if key=='train':
    if (D/'train.ids').exists():assert train==list(map(int,open(D/'train.ids')))
    else:(D/'train.ids').write_text(''.join(str(i)+'\n' for i in train))
    for j in range(0,len(train),1024):one('train'+str(j),[a[i][0] for i in train[j:j+1024]],True)
  else:
   folder=M if key.startswith('mine.') else P
   one(key,[z['audio'] for z in loadrows(folder/(key.removeprefix('mine.')+'.jsonl'))])
 print('[DONE]')
if __name__=='__main__':extract()
