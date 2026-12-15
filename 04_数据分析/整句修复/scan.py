from pathlib import Path
import wave, hashlib, json, io, os, collections, time
def inspect(f):
 data=f.read_bytes()
 with wave.open(io.BytesIO(data)) as w:
  n=w.getnframes(); r=w.getframerate(); c=w.getnchannels(); s=w.getsampwidth()
  pcm=w.readframes(n)
  assert n>0 and len(pcm)==n*c*s and pcm.strip(b'\0')
  return [n/r,r,c,s,hashlib.sha256(pcm).hexdigest(),hashlib.sha256(data).hexdigest()]
if __name__=='__main__':
 base=Path('../天台方言')
 stats={};bad=[];start=time.time()
 for line in (base/'manifest.jsonl').open():
  p=json.loads(line)['audio']
  if p in stats:continue
  try:stats[p]=inspect(base/p)
  except Exception as e:bad.append([p,type(e).__name__])
  if len(stats)%20000==0:print(len(stats),round(time.time()-start),flush=True)
 Path('oldstats.json').write_text(json.dumps(stats,ensure_ascii=False))
 Path('bad.json').write_text(json.dumps(bad))
 print(len(stats),len(bad),collections.Counter(tuple(z[1:4]) for z in stats.values()))
