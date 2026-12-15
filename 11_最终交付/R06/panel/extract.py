"""Write the twelve original PCM clips to the authorized local service's private folder."""
from pathlib import Path
import os,json,io,wave,base64,hashlib
root=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R06'
page=root/'盲辨'/'回听.html'
s=page.read_text(encoding='utf8').split('const cases=',1)[1]
data,_=json.JSONDecoder().raw_decode(s)
assert len(data)==12 and len(set(z['id'] for z in data))==12
audio=root/'实测原声';audio.mkdir(parents=True,exist_ok=True)
ok=set()
for i,z in enumerate(data,1):
 assert '110' not in z['source']
 raw=base64.b64decode(z['wav'],validate=True)
 digest=hashlib.sha256(raw).hexdigest()
 assert digest not in ok
 ok.add(digest)
 with wave.open(io.BytesIO(raw),'rb') as f:
  assert f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==16000
  duration=round(f.getnframes()/f.getframerate(),4)
  assert 0.5<duration<=8
 dest=audio/f'B{i:02d}.wav'
 if dest.exists():assert dest.read_bytes()==raw
 else:
  with dest.open('xb') as out:out.write(raw)
 print(dest.name,duration,digest)
print('Exported',len(ok))
