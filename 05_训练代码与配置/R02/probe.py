import os,sys,time,json,math,random,re,hashlib
from pathlib import Path as P
from collections import defaultdict,Counter
import numpy as np, soundfile as sf, torch
from rapidfuzz.distance import Levenshtein as Lev
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import parse_asr_output
ROOT=P('/root/autodl-tmp')
D=ROOT/'tiantai_ready_1214'
B=ROOT/'Qwen3-ASR-1.7B'
V=ROOT/'Tailect_v5.1'
R=P('runs/R02_probe')
def group(a):
 parts=P(a).relative_to(D/'audio').parts
 for k in parts[:-1]:
  if k in '110_audio magic scene ttrjs douyin yubao_sentence yubao_vocabulary luyin'.split():
   if k=='110_audio' and parts[parts.index(k)-1]=='audio':return 'audio/110_audio'
   return k
 raise ValueError('unknown source')
def norm(s):return re.sub(r'[\W_]+','',s.lower())
def wav(a):
 y,s=sf.read(a,dtype='float32')
 if y.ndim>1:y=y.mean(axis=1)
 if s!=16000:
  import soxr
  y=soxr.resample(y,s,16000)
 assert np.isfinite(y).all() and 0<len(y)
 return y
def data(split):
 assert split in ['train','validation','long_validation']
 for i,x in enumerate(map(json.loads,(D/(split+'.jsonl')).open()),1):
  a=x['audio'];t=x['text'].split('<asr_text>')[-1].strip()
  yield dict(id=split+'-'+str(i),group=group(a),ref=t,a=a)
def write(p,d):
 p=P(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False));q.replace(p)
def load(p):
 print('[LOAD]',p,flush=True)
 return Qwen3ASRModel.from_pretrained(str(p),dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True,attn_implementation='flash_attention_2')
@torch.inference_mode()
def decode(w,ws,lang=None,cap=512,timeout=20):
 assert max(map(len,ws))<=480000
 z=w.processor(text=[w._build_text_prompt('',lang)]*len(ws),audio=ws,padding=True,truncation=False,return_tensors='pt').to(w.model.device).to(w.model.dtype)
 out=w.model.generate(**z,max_new_tokens=cap,do_sample=False,max_time=timeout).sequences[:,z.input_ids.shape[1]:].tolist()
 res=[]
 for ids in out:
  n=next((i for i,v in enumerate(ids) if v in (151645,151643)),len(ids))
  raw=w.processor.tokenizer.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
  language,hyp=parse_asr_output(raw,user_language=lang)
  res.append(dict(hyp=hyp,raw=raw,lang=language,tokens=n,status='ok' if n<len(ids) else ('cap' if n>=cap else 'timeout')))
 return res
def dev():
 seen={norm(x['ref']) for x in data('train')}
 pools=defaultdict(list)
 for x in data('validation'):
  h=sf.info(x['a']);x['sec']=h.frames/h.samplerate;x['seen']=norm(x['ref']) in seen
  pools[x['group']].append(x)
 ans=[]
 for k,z in sorted(pools.items()):
  random.Random(1214).shuffle(z);print(k,len(z))
  m=max(z,key=lambda x:x['sec']);z.remove(m)
  ans.extend([m]+z[:(28 if k=='magic' else 12)])
 return ans
def progress(step,total,status='评估',issue=''):
 write('state/progress.json',dict(ts=time.time(),step=step,total=total,status=status,run='R02_probe',issue=issue))
if __name__=='__main__':
 R.mkdir(exist_ok=True); rows=dev()
 assert len(rows)>30
 write(R/'ids.json',[x['id'] for x in rows])
 for j,(name,path) in enumerate([('v51',V),('base',B)]):
  w=load(path)
  decode(w,[wav(rows[0]['a'])],cap=5)
  torch.cuda.synchronize()
  with (R/(name+'.jsonl')).open('x') as f:
   t0=time.monotonic();err=den=0;status=Counter();wall=[]
   for i,x in enumerate(rows,1):
    t=time.monotonic()
    y=decode(w,[wav(x['a'])])[0]
    dt=time.monotonic()-t;wall.append(dt);status[y['status']]+=1
    a,b=norm(x['ref']),norm(y['hyp']);den+=len(a);err+=Lev.distance(a,b)
    print(json.dumps({**x,**y,'elapsed':dt,'mode':'single'},ensure_ascii=False),file=f,flush=True)
    progress(j*len(rows)+i,2*len(rows),issue=f'{name} · 非正常停止 {i-status["ok"]} 条，最长 {max(wall):.2f} 秒')
    if i%10==1 or i==len(rows):
     print('[METRIC]',name,i,round(err/max(den,1),4),round(time.monotonic()-t0,1),dict(status),round(max(wall),3))
  del w;torch.cuda.empty_cache()
 progress(2*len(rows),2*len(rows),'完成','待分析逐条比较')
 print('[DONE]')