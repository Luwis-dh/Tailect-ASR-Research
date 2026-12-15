from pathlib import Path
import numpy as np,re,os,torch,json,sys,random,time,hashlib
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
APP=D.parents[1]/'Tiantai_ASR_R03'
sys.path.insert(0,str(APP))
import engine
C=Path('/dev/shm/r06')
P=D/'panel'
def rows(p):return [json.loads(x) for x in open(p)]
def norm(s):return ''.join(x.lower() for x in re.sub(r'\[[^\]]*\]','',s) if x.isalnum())
def ids(p):return set(map(int,open(p)))
def save(o,p):
 tmp=p.with_suffix('.partial');torch.save(o,tmp);os.replace(tmp,p)
def meta():
 path=D.parents[1]/'tiantai_ready_1214/train.jsonl'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
 aud=rows(path)
 permit=ids(D.parent/'runs/R02_audit/train.ids')
 return {i:dict(id=i,src=s,sec=sec,sha=h,audio=aud[i-1]['audio'],text=aud[i-1]['text'].split('<asr_text>')[-1].strip(),ref=t) for i,s,sec,h,t,*_ in json.load(open(D.parent/'runs/R02_audit/train_private.json')) if i in permit}
def vocab(v):return '/vocabulary/' in v['audio'] or v['src']=='yubao_vocabulary'
def wordset(a):
 r5=D.parent/'R05/panel'
 pref={z['word']:z['id'] for k in ['dev','lock'] for z in rows(r5/(k+'.queries.jsonl'))}
 chosen={};extra=[]
 for v in sorted(a.values(),key=lambda v:(v['id']!=pref.get(v['ref']),v['id'])):
  if not vocab(v) or not v['ref']:continue
  if v['ref'] in chosen:extra.append(v)
  else:chosen[v['ref']]=v
 return list(chosen.values()),extra
def select(a):
 r5=D.parent/'R05/panel'
 allowed=ids(P/'train.ids')
 assert allowed<=set(a)
 ban={v['id'] for k in ['dev','lock','freq','freqdev'] for v in rows(r5/(k+'.inputs.jsonl'))}
 held={a[i]['sha'] for i in ban| (set(a)-allowed)}
 words,_=wordset(a)
 wds=set((r5/'banned.txt').read_text().split())
 filterwords=set(v['ref'] for v in words if len(v['ref'])>=2)
 single={w for w in wds if int(hashlib.sha256(('solo'+w).encode()).hexdigest(),16)%2==0}
 rng=random.Random(606)
 groups={k:[] for k in ['word','yubao','native','withword','general','phone']}
 for v in sorted([a[i] for i in allowed],key=lambda x:x['id']):
  i,s,d,t=v['id'],v['src'],v['sec'],v['ref']
  if v['sha'] in held or i in ban or not t or len(t)>70 or d>12:continue
  if vocab(v):
   if v in words:groups['word'].append(v)
   continue
  if d<.65 or len(t)/d>7 or any(x in t for x in single):continue
  if s.startswith('yubao'):key='yubao'
  elif s=='magic':key='withword' if any(x in t for x in filterwords) else 'general'
  elif '110' in s:key='phone'
  else:key='native'
  groups[key].append(v)
 out=[];used=set()
 for k,n in zip(groups,[1600,1500,3900,6400,4000,1900]):
  g=groups[k];rng.shuffle(g);cnt=0
  for v in g:
   if v['sha'] in used:continue
   used.add(v['sha']);out.append(dict(**v,kind=k));cnt+=1
   if cnt>=n:break
  print(k,len(g),cnt)
 json.dump(sorted(single),open(D/'solo.json','w'),ensure_ascii=False)
 out.sort(key=lambda v:(v['sec'],v['id']))
 return out
def old():
 e=engine.Engine(APP/'guard51/model');e.cfg['pauses']=False
 return e
@torch.no_grad()
def encode(w,xs):
 p=w.processor
 z=p.feature_extractor(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt')
 m=z.attention_mask.cuda()
 n=m.sum(1).long();lens=((n%100+7)//8+n//100*13).tolist()
 t=w.model.thinker
 a=[]
 hooks=[t.audio_tower.layers[i-1].register_forward_hook(lambda _,args,out:a.append(out[0])) for i in [16,22]]
 try:y=t.get_audio_features(z.input_features.cuda().bfloat16(),m)
 finally:
  for h in hooks:h.remove()
 return torch.cat(a+[y],dim=-1).cpu().split(lens)
def extract():
 C.mkdir(mode=0o700,exist_ok=True)
 a=meta()
 if 'words' in sys.argv:
  plan,extra=wordset(a);key='words'
  print(len(plan),len(extra))
 else:plan=select(a);key='learn'
 path=D/(key+'.jsonl')
 blob=''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in plan)
 if path.exists():assert path.read_text()==blob
 else:path.write_text(blob)
 w=old().w
 tok=w.processor.tokenizer
 pool=ThreadPoolExecutor(5);start=time.time()
 fn=w._build_text_prompt('','Tiantai')
 p=w.processor(text=[fn],audio=[np.zeros(16000,np.float32)],return_tensors='pt')
 print(fn,p.input_ids.tolist())
 print('MODEL',w.model.thinker.audio_tower.proj2.weight.shape)
 for j in range(0,len(plan),512):
  f=C/f'{key}{j}.pt'
  if f.exists():continue
  g=plan[j:j+512];out=[]
  for l in range(0,len(g),36):
   waves=list(pool.map(engine.read_audio,[v['audio'] for v in g[l:l+36]]))
   out.extend(encode(w,waves))
  save(out,f)
  print('[CACHE]',key,j,len(out),round(time.time()-start,1),torch.cuda.max_memory_allocated()//2**20)
  if j==0:print('RMS',[round(float(x.float().square().mean().sqrt()),5) for x in torch.cat(out).split([1024,1024,2048],dim=1)])
 print('[DONE]')
def data(key='learn'):
 g=rows(D/(key+'.jsonl'))
 x=[]
 for j in range(0,len(g),512):x.extend(torch.load(C/f'{key}{j}.pt',weights_only=True,mmap=True))
 assert len(x)==len(g)
 if key=='learn':
  selected=[k for k,v in enumerate(g) if v['id'] not in (93063,98279,82597)]
  g=[g[k] for k in selected];x=[x[k] for k in selected]
 return g,x
if __name__=='__main__':extract()
