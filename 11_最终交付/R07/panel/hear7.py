"""Deterministic, non-telephone blind subset. This script never reads predictions."""
from pool7 import *
import io,base64,soundfile as sf
def pack(path):
 x,s=sf.read(path,dtype='float32')
 assert s==16000 and x.ndim==1
 f=io.BytesIO()
 sf.write(f,x,s,format='WAV',subtype='PCM_16')
 return base64.b64encode(f.getvalue()).decode()
def allowed(z):
 return z['source'] in ['scene','douyin','ttrjs','magic','luyin'] and 1.1<=z['sec']<=9 and not re.search('电话|号码|微信|身份|身份证|地址|住址|联系|[零〇一二三四五六七八九幺0-9]{5}',z['ref'])
def choose():
 gold=[];audio={}
 for p in ('fresh','foil'):
  gold.extend([z for z in rows(D/(p+'.gold.jsonl')) if allowed(z)])
  audio.update({z['id']:z['audio'] for z in rows(D/(p+'.inputs.jsonl'))})
 chosen=[];voices=set();words=set()
 def take(cohort,focus=None):
  candidates=[r for r in gold if r['cohort']==cohort and r['group'] not in voices and (focus is None or (r.get('target')==focus if r.get('target') else focus in r['positive']))]
  if not candidates:return False
  def term(z):
   return z['target'] or min(z['positive'],key=lambda w:(w in words,h('h7'+w)))
  z=min(candidates,key=lambda z:(term(z) in words,(z.get('acoustic') or {}).get('rank',0),h('hear7'+z['id'])))
  t=term(z);voices.add(z['group']);words.add(t)
  chosen.append((z,t))
  return True
 for word in ('今天','今年','姐姐','帽子','明天','去年'):take('contrast',word)
 for word in ('姐姐','帽子','今天','今年'):take('dtw',word)
 for tag,n in [('nonmagic',4),('unseen',4),('seen',3),('neighbor',2),('sense',1)]:
  for _ in range(n):take(tag)
 while len(chosen)<24:assert take('seen')
 v={z['ref']:z['audio'] for z in rows(P.parent/'learn.jsonl') if z['kind']=='word' and z['ref'] in SOLO}
 blind=[];key=[]
 for j,(z,w) in enumerate(sorted(chosen,key=lambda c:h('seven-ear'+c[0]['id'])),1):
  number='H%02d'%j
  blind.append(dict(number=number,word=pack(v[w]),utterance=pack(audio[z['id']])))
  key.append(dict(number=number,part=z['part'],id=z['id'],cohort=z['cohort'],word=w,ref=z['ref'],lure=z['lure'],source=z['source'],target_interval=z['acoustic']))
 lines7('blind7.private.jsonl',blind)
 lines7('blind7.key.jsonl',key)
 print('blind',len(key),Counter(z['cohort'] for z in key),len(words),sha(D/'blind7.private.jsonl'),sha(D/'blind7.key.jsonl'))
if __name__=='__main__':choose()
