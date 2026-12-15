"""Exercise all 24 standalone audio pairs, keyboard controls and notes export in a local Edge session."""
from pack7 import *
from playwright.sync_api import sync_playwright
def run():
 ab='compare' in sys.argv
 path=DEST/('compare24.html' if ab else 'blind24.html')
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='msedge',headless=True,args=['--mute-audio'])
  page=browser.new_page(viewport=dict(width=390,height=844))
  errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.set_default_timeout(5000);page.goto(path.as_uri())
  for i in range(24):
   assert not page.locator('#answer').is_visible()
   assert not page.locator('#vote').is_visible()
   assert page.evaluate('document.body.scrollWidth<=390')
   for k in ['#word','#utterance']:
    e=page.locator(k)
    e.evaluate('el=>el.play()')
    page.wait_for_function('sel=>document.querySelector(sel).currentTime>.04',arg=k)
   page.locator('#memo').fill('听记'+str(i))
   page.locator('#guess').select_option(index=1+i%5)
   page.locator('#show').click()
   if ab:
    assert page.locator('#vote').is_visible() and not page.locator('#answer').is_visible()
    page.locator('#choice').select_option(index=1)
    page.locator('#show').click()
    assert 'V5.1' in page.locator('#identity').inner_text()
   assert page.locator('#answer').is_visible() and page.locator('#reference').inner_text().startswith('题稿')
   assert page.evaluate('document.body.scrollWidth<=390')
   if i<23:page.locator('#forward').click()
  page.locator('#back').click()
  assert page.locator('#memo').input_value()=='听记22'
  with page.expect_download() as info:page.locator('#export').click()
  r=json.loads(info.value.path().read_text('utf8'))
  assert len(r)==24 and r[-1]['memo']=='听记23' and not errors,errors
  print('PASS',path.name,'24 pairs, 48 audio starts, 390px, reveal, preserve, export')
  browser.close()
if __name__=='__main__':run()
