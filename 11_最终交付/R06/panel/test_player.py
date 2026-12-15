"""Test the offline page without querying any remote service."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import os,sys,tempfile,json,wave,io,base64
ROOT=Path(__file__).resolve().parent
def check(page,path):
 errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.on('dialog',lambda d:(errors.append(d.message),d.dismiss()))
 page.set_default_timeout(4000)
 page.set_viewport_size({'width':390,'height':860})
 page.goto(path.as_uri())
 assert page.evaluate('document.body.scrollWidth<=390')
 for i in range(12):
  assert not page.locator('#choice').is_visible()
  assert not page.locator('#answer').is_visible()
  page.locator('#sound').evaluate('el=>el.play()');page.wait_for_timeout(200)
  assert page.locator('#sound').evaluate('el=>el.currentTime')>.05
  page.locator('#memo').fill('测试'+str(i))
  page.locator('#compare').click()
  assert page.locator('#choice').is_visible() and not page.locator('#answer').is_visible()
  page.locator('#decision').select_option(index=1+i%5)
  page.locator('#reveal').click()
  assert 'V5.1' in page.locator('#name').inner_text() and 'R06' in page.locator('#name').inner_text()
  assert page.evaluate('document.body.scrollWidth<=390')
  if i<11:page.locator('#next').click()
 page.locator('#prev').click()
 assert page.locator('#memo').input_value()=='测试10'
 with page.expect_download() as dl:page.locator('#save').click()
 result=json.loads(dl.value.path().read_text('utf8'))
 assert len(result)==12 and result[-1]['memo']=='测试11'
 assert not errors,errors
 print('[OK] 12 play, reveal, export, mobile',path.name)
def main():
 with tempfile.TemporaryDirectory() as temp,sync_playwright() as p:
  if 'mock' in sys.argv:
   f=io.BytesIO()
   with wave.open(f,'wb') as v:v.setparams((1,2,16000,0,'NONE','NONE'));v.writeframes(bytes(32000))
   a=dict(wav=base64.b64encode(f.getvalue()).decode(),text=['两个','测试'],names=['V5.1','R06'],ref='关注用词',word='倾听',source='模拟',rough='na',id='mock')
   path=Path(temp)/'mock.html'
   path.write_text((ROOT/'listen_template.html').read_text('utf8').replace('__PACK__',json.dumps([a]*12)),encoding='utf8')
  else:path=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R06'/'盲辨'/'回听.html'
  b=p.chromium.launch(channel='msedge',headless=True);check(b.new_page(),path);b.close()
if __name__=='__main__':main()
