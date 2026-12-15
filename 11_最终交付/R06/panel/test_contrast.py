"""Extract and test the six post-hoc comparisons on the private host."""
from pathlib import Path
import io,wave,json,base64,os,hashlib
from playwright.sync_api import sync_playwright
root=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R06'
page=root/'盲辨'/'六句复盘.html'
src=page.read_text(encoding='utf8')
cases,_=json.JSONDecoder().raw_decode(src.split('const cases=',1)[1])
audio=root/'实测原声';audio.mkdir(exist_ok=True)
assert len(cases)==6 and len({z['id'] for z in cases})==6
for i,c in enumerate(cases,1):
 assert c['key']==f'T{i:02d}' and c['word'] in c['ref']
 raw=base64.b64decode(c['wav'],validate=True)
 with wave.open(io.BytesIO(raw),'rb') as f:
  assert f.getsampwidth()==2 and f.getnchannels()==1 and f.getframerate()==16000
  d=f.getnframes()/16000
  assert 0<=c['start']<d<18
 dest=audio/(c['key']+'.wav')
 if dest.exists():assert dest.read_bytes()==raw
 else:
  with dest.open('xb') as w:w.write(raw)
 print(dest.name,d,hashlib.sha256(raw).hexdigest())
with sync_playwright() as p:
 b=p.chromium.launch(channel='msedge',headless=True)
 for width in (390,1200):
  t=b.new_page(viewport={'width':width,'height':870});t.set_default_timeout(3800)
  errors=[];t.on('pageerror',lambda e:errors.append(str(e)))
  t.goto(page.as_uri())
  for i,c in enumerate(cases):
   t.locator('#tabs button').nth(i).click()
   assert not t.locator('#answer').is_visible()
   assert c['key'] in t.locator('#title').inner_text()
   t.locator('#slow').click()
   t.wait_for_function('s=>document.querySelector("audio").currentTime>s+0.05',arg=c['start'])
   assert t.locator('audio').evaluate('x=>x.playbackRate')==.8
   t.locator('#play').click()
   t.wait_for_function('s=>document.querySelector("audio").currentTime>s+0.05',arg=c['start'])
   assert t.locator('audio').evaluate('x=>x.playbackRate')==1
   t.locator('#show').click()
   assert c['remark']==t.locator('#remark').inner_text()
   assert c['text'][0]==t.locator('#a').inner_text() and c['text'][1]==t.locator('#b').inner_text()
   assert t.evaluate('document.body.scrollWidth')<=width
   t.locator('#swap').click()
   assert cases[i^1]['key'] in t.locator('#title').inner_text()
  t.close()
  assert not errors,errors
  print('[OK]',width,'6x normal/slow, paired, reveal, no overflow')
 b.close()
