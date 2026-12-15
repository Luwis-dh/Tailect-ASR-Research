"""Offline replay test on this run's existing real reports. No audio uploaded."""
import hashlib,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from listen import ARCHIVE,sha
def wait_until(page,cond):
 for _ in range(80):
  if page.evaluate(cond):return
  page.wait_for_timeout(50)
 raise RuntimeError(cond)
def run(folder,page):
 raw=(folder/'result.json').read_bytes()
 meta=json.loads((folder/'record.json').read_text('utf8'))
 data=json.loads(raw)
 assert meta['result_sha256']==sha(raw)
 assert meta['audio_sha256']==sha((folder/'audio.wav').read_bytes())
 assert data['complete']
 ref=meta.get('reference')
 duration=meta['seconds']
 items=[]
 for z in data['segments']:
  for n in z['notes']:
   if n.get('reference_id'):
    assert z['start']-.002<=n['start']<n['end']<=z['end']+.002
    items.append({k:n[k] for k in ('score','manual_only','start','end')})
    if 'alternative' in n:
     alt=n['alternative']
     assert z['start']<=alt['start']<alt['end']<=z['end']+.002
     items[-1]['alternative']=alt
 page.goto((folder/'回听.html').as_uri())
 wait_until(page,"document.querySelector('#player').readyState>=1")
 if page.locator('#blind').is_checked():page.locator('#blind').uncheck()
 if ref:
  assert ref['sha256']==sha((folder/'reference.wav').read_bytes())
  if items:
   page.locator('#locate').click()
   assert page.locator('article:visible').count()>0
   page.locator('.myref').first.get_by_text('▶ 参考原声').first.click()
   wait_until(page,"!document.querySelector('#referenceplayer audio').paused && document.querySelector('#referenceplayer audio').currentTime>0.02")
   page.locator('.myref').first.get_by_text('▶ 约').first.click()
   wait_until(page,"!document.querySelector('#player').paused && document.querySelector('#player').currentTime>0.02")
   assert page.locator('#referenceplayer audio').evaluate('el=>el.paused')
   for i,z in enumerate(items):
    if 'alternative' in z:
     page.locator('.myref').nth(i).get_by_text('▶ 另一处').click()
     wait_until(page,"Math.abs(document.querySelector('#player').currentTime-"+str(z['alternative']['start'])+")<0.3")
   page.locator('#reset').click()
 else:
  page.locator('#resume').click()
  wait_until(page,"!document.querySelector('#player').paused && document.querySelector('#player').currentTime>0.02")
 assert page.locator('article:visible').count()==len(data['segments'])
 return dict(folder=folder.name,name=meta['name'],duration=duration,n=len(data['segments']),elapsed=data['elapsed'],peak=data['peak_mib'],stages=data['stages'],revision=data.get('search_revision'),hits=items,ref=ref,hash=meta['result_sha256'])
if __name__=='__main__':
 import sys
 reports=[ARCHIVE/k for k in sys.argv[1:]]
 assert reports
 with sync_playwright() as p:
  b=p.chromium.launch(channel='msedge',headless=True)
  page=b.new_page();page.set_default_timeout(4000)
  err=[];page.on('pageerror',lambda e:err.append(str(e)))
  out=[]
  for folder in reports:
   print('Replay',folder.name,flush=True)
   out.append(run(folder,page))
  assert not err,err
  b.close()
 target=Path(__file__).resolve().parents[1]/'实测/live.json'
 target.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
 print('Passed',len(out))
