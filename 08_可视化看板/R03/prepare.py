"""Match development clips by decoded PCM digest, never by a local row number."""
import hashlib,pathlib,json,os
import soundfile as sf
from collections import Counter
P=pathlib.Path
HERE=P(__file__).resolve().parent
LIB=P(r'E:\浙江省方言内网数据交付_20261101\浙江省\台州市\天台方言')
SOURCES={'magic','scene','luyin','yubao_sentence','ttrjs','douyin'}
def digest(x,s):return hashlib.sha256(str((s,x.shape)).encode()+x.tobytes()).hexdigest()
def sourcefile(name):
 f=(LIB/name).resolve(strict=True)
 rel=f.relative_to(LIB.resolve(strict=True))
 if not SOURCES.intersection(rel.parts) or '110_audio' in name:raise ValueError('not a listening card')
 return f
def main():
 c=HERE/'cards.json'
 assert hashlib.sha256(c.read_bytes()).hexdigest()=='cd8ff5e7178145daef156389aaa4eecf469d5aaa37145802e8fe25aa70893e2b'
 data=json.loads(c.read_bytes());by={x['pcm']:x for x in data};matched={}
 assert len(data)==len(by)
 sizes={round(r['seconds'],3) for r in data}
 for line in (LIB/'validation.jsonl').open(encoding='utf-8'):
  if '110_audio' in line:continue
  name=json.loads(line)['audio']
  if not SOURCES.intersection(P(name).parts):continue
  try:f=sourcefile(name);info=sf.info(f)
  except (FileNotFoundError,ValueError,RuntimeError):continue
  if not any(round(info.duration+t,3) in sizes for t in (-.0001,0,.0001)):continue
  y,s=sf.read(f,dtype='float32',always_2d=True)
  key=digest(y,s)
  if key in by and by[key]['source'] in f.parts:matched[key]=str(f.relative_to(LIB.resolve()))
 rows=[dict(z,local=matched[z['pcm']]) for z in data if z['pcm'] in matched]
 assert len(rows)>=10 and len({x['id'] for x in rows})==len(rows)
 tmp=HERE/'matched.tmp';tmp.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8');tmp.replace(HERE/'matched.json')
 print('paired',len(rows),'of',len(data),dict(Counter(x['source'] for x in rows)))
if __name__=='__main__':main()
