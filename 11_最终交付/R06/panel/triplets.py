"""A matched lexical triplet per word. Isolated recording, short non-Magic example, Magic where available."""
from make import *
import soundfile as sf
import numpy as np
import base64,io
PAIRS="""休息 510 444
做饭 135 119
名字 281
味道 408 107
外面 527
天气 440
太阳 60 604
头发 566 50
学校 82 51
容易 88 203
小孩 616 244
师傅 488 62
干什么 574 43
打工 205 458
明天 81 59
水果 600 330
爸爸 327 252
生日 277 398
生气 399 489
眼睛 224 28
筷子 593
肚子 267 192
背后 216 292"""
def specs():
 gold=rows(P/'lock.gold.jsonl');src=rows(P/'lock.inputs.jsonl')
 learned=rows(P.parent/'learn.jsonl')
 solo=set(json.load(open(P.parent/'solo.json')))
 out=[]
 for spec in PAIRS.splitlines():
  w,*ii=spec.split()
  assert w in solo
  query=next(z for z in learned if z['ref']==w and z['kind']=='word')
  group=[dict(word=w,id=query['id'],audio=query['audio'])]
  for i in map(int,ii):
   z=gold[i];r=src[i]
   assert w in z['keywords'] and z['kind']!='hard' and z['source'] in ('magic','douyin','luyin','ttrjs')
   group.append(dict(word=w,id=z['id'],audio=r['audio'],ref=z['ref'],index=i))
  out.append(group)
 return out
def extract(z):
 x,sr=sf.read(z['audio'],dtype='float32')
 assert sr==16000
 if 'ref' not in z:
  e=np.std(np.pad(x,(0,-len(x)%320)).reshape(-1,320),axis=1)
  ix=np.flatnonzero(e>=e.max()*.16)
  x=x[max(0,ix[0]*320-2400):ix[-1]*320+3600]
 else:
  ref=z['ref'];w=z['word'];i=ref.index(w)
  l=max(0,int(i/len(ref)*len(x))-14000)
  r=int((i+len(w))/len(ref)*len(x))+14000
  x=x[l:r]
 return x*(.8/max(.04,np.max(np.abs(x))))
def emit(ix):
 specs0=specs()
 all=[]
 for j in ix:
  for z in specs0[j]:all.extend([extract(z),np.zeros(5200)])
  all.append(np.zeros(5100))
 f=io.BytesIO();sf.write(f,np.concatenate(all),16000,format='WAV')
 print(base64.b64encode(f.getvalue()).decode())
if __name__=='__main__':
 if len(sys.argv)<2:print(len(specs()),sum(len(g)-1 for g in specs()))
 else:emit(list(map(int,sys.argv[1:])))
