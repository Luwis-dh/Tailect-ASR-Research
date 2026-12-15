"""Local-only test of audio, links to the seven transcripts, cue and blind panel visibility."""
from pathlib import Path
import io,wave,json,base64,os,hashlib
from playwright.sync_api import sync_playwright
root=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R06'
page=root/'盲辨'/'单词复盘.html'
src=page.read_text('utf8')
cases,_=json.JSONDecoder().raw_decode(src.split('const cases=',1)[1])
assert len(cases)==12 and len({c['id'] for c in cases})==12
for c in cases:
 assert c['word'] in c['ref'] and len(c['seven'])==7 and c['seven'][1]==c['seven'][6]
 for name in ('query','sentence'):
  with wave.open(io.BytesIO(base64.b64decode(c[name],validate=True)),'rb') as f:
   assert f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==16000
   d=f.getnframes()/f.getframerate()
   assert 0<d<20
   if name=='sentence':assert c['cue']<d
with sync_playwright() as p:
 b=p.chromium.launch(channel='msedge',headless=True)
 for width in [390,1200]:
  t=b.new_page(viewport={'width':width,'height':900})
  t.set_default_timeout(5000)
  errors=[];t.on('pageerror',lambda e:errors.append(str(e)))
  t.on('request',lambda q:errors.append(q.url[:100]) if q.url.startswith('http') else None)
  t.goto(page.as_uri())
  for i,c in enumerate(cases):
   if width==390:t.locator('#choose').select_option(index=i)
   else:t.locator('nav button').nth(i).click()
   assert c['key'] in t.locator('#title').inner_text()
   assert not t.locator('#results').is_visible()
   if width==390 or i<2:
    t.locator('#both').click()
    t.wait_for_function('()=>document.querySelector("#q").currentTime>0.02')
    t.wait_for_function('cue=>document.querySelector("#s").currentTime>cue+0.04',arg=c['cue'])
    assert t.locator('#s').evaluate('el=>el.playbackRate')==1
   t.locator('#slow').click()
   t.wait_for_function('cue=>document.querySelector("#s").currentTime>cue+0.03 && document.querySelector("#s").playbackRate===.8',arg=c['cue'])
   t.locator('#answer').click()
   assert t.locator('#lines span').all_text_contents()==[c['ref'],*c['text']]
   assert not t.locator('#abl').is_visible()
   t.locator('summary').click()
   assert t.locator('#abl span').all_text_contents()==c['seven']
   assert t.locator('#obs').inner_text()==c['obs']
   assert t.evaluate('document.body.scrollWidth')<=width,(width,c['key'])
  assert not errors,errors
  t.close();print('[OK]',width,'12 cases, slow replay, both sets of transcripts, offline',flush=True)
 b.close()
print('SHA256',hashlib.sha256(page.read_bytes()).hexdigest())
