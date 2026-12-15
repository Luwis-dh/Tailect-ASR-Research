from pathlib import Path
import os,hashlib,json
from playwright.sync_api import sync_playwright
f=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R06'/'盲辨'/'姐姐.html'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='a868f990dcdd429994f56047a27778ccaa0de79c24f4b2e763fd90c96b8fd038'
packet=json.JSONDecoder().raw_decode(f.read_text('utf8').split('const packet=',1)[1])[0]
with sync_playwright() as p:
 b=p.chromium.launch(channel='msedge',headless=True)
 for width in [390,1200]:
  t=b.new_page(viewport={'width':width,'height':930});t.set_default_timeout(4500)
  errors=[];t.on('pageerror',lambda e:errors.append(str(e)));t.goto(f.as_uri())
  for j,z in enumerate(packet['sample']):
   el=t.locator('#cases section').nth(j)
   el.locator('button').first.click()
   t.wait_for_function('()=>document.querySelector("#solo").currentTime>0.04')
   t.wait_for_function('([j,c])=>document.querySelectorAll("#cases audio")[j].currentTime>c+.05',arg=[j,z['start']])
   el.locator('button').nth(1).click()
   t.wait_for_function('j=>document.querySelectorAll("#cases audio")[j].playbackRate===.8',arg=j)
   el.locator('summary').click()
   assert el.locator('.item span').all_text_contents()==[z['ref'],*z['text']]
   assert t.evaluate('document.body.scrollWidth')<=width
  assert not errors,errors
  print('[OK]',width,'two speakers, sequential playback, slow mode, 4 conditions')
  t.close()
 b.close()
