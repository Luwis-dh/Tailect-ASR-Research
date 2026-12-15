"""One-shot reference format: float16 speech summaries, no serialization of arbitrary objects."""
import base64,hashlib,json,torch,numpy as np
from pathlib import Path
import engine,nets
BASE=Path(__file__).resolve().parent
FORMAT='V51-R07-ctc8991405a4166-v1'
def valid(w):return isinstance(w,str) and w.isalnum() and 1<=len(w)<=8
def checksum(word,data):
 return hashlib.sha256((FORMAT+'|'+word+'|'+data).encode()).hexdigest()
def decode7(entry):
 w=entry.get('word');x=entry.get('sample','')
 if not valid(w) or entry.get('format')!=FORMAT or len(x)!=8192 or entry.get('digest')!=checksum(w,x):raise ValueError('词条版本或摘要不匹配')
 y=np.frombuffer(base64.b64decode(x,validate=True),dtype='<f2')
 if y.size!=3072 or not np.isfinite(y).all() or np.abs(y).max()>100:raise ValueError('无效语音特征')
 return torch.from_numpy(y.copy().reshape(8,384)).float()
@torch.inference_mode()
def entry7(e,ctc,w,x):
 if not valid(w):raise ValueError('请填写一至八个汉字、字母或数字')
 if not 3200<=len(x)<=160000 or engine.silence_or_noise(x) or not np.isfinite(x).all():raise ValueError('需要 0.2 到 10 秒清晰单词录音')
 a,b=nets.wordrange(x)
 if b-a<1280 or np.max(np.abs(x))<.001:raise ValueError('有效发音过短或太轻')
 y=nets.encode(e.w,[x])[0].cuda()
 with torch.autocast('cuda',dtype=torch.bfloat16):h=ctc.hidden(y).float()
 h=h[int(a*13/16000):max(int(a*13/16000)+1,round(b*13/16000))]
 if len(h)==0:raise ValueError('未找到发音区间')
 v=torch.cat([h.mean(0,keepdim=True),nets.frame7(h)])
 s=base64.b64encode(v.cpu().numpy().astype('<f2').tobytes()).decode()
 z=dict(word=w,format=FORMAT,sample=s,digest=checksum(w,s),span=[int(a)/16000,int(b)/16000])
 decode7(z)
 return z
def lexicon(config):
 if not isinstance(config,dict):raise ValueError('词库格式错误')
 use=config.get('factory',True);blocked=config.get('disabled',[]);entries=config.get('entries',[])
 if type(use)!=bool or not isinstance(entries,list) or len(entries)>128 or not isinstance(blocked,list) or not all(map(valid,blocked)):raise ValueError('词库设置有误')
 factory=json.loads((BASE/'factory7.json').read_text()) if use else []
 data={e['word']:e for e in factory if e['word'] not in blocked}
 for entry in entries:data[entry['word']]=entry
 words=sorted(data)
 return words,torch.stack([decode7(data[w]) for w in words]).cuda() if words else None
