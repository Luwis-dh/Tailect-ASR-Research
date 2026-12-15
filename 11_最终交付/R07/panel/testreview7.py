from packreview7 import *
from playwright.sync_api import sync_playwright
def run():
 path,n=make('fresh' not in sys.argv)
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='msedge',headless=True,args=['--mute-audio'])
  page=browser.new_page(viewport=dict(width=390,height=850))
  errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.set_default_timeout(5000);page.goto(path.as_uri())
  assert page.locator('#where option').count()==n
  for i in range(n):
   assert not page.locator('#answer').is_visible() and not page.locator('#vote').is_visible()
   assert not page.locator('#identity').inner_text() and not page.locator('#chosen').inner_text()
   assert page.evaluate('document.body.scrollWidth<=390')
   for k in ['#word','#utterance']:
    page.locator(k).evaluate('el=>el.play()')
    page.wait_for_function('sel=>document.querySelector(sel).currentTime>.04',arg=k)
   page.locator('#memo').fill('test'+str(i))
   page.locator('#guess').select_option(index=1+i%5)
   page.locator('#show').click()
   assert page.locator('#vote').is_visible() and not page.locator('#answer').is_visible()
   assert not page.locator('#identity').inner_text() and not page.locator('#reference').inner_text()
   page.locator('#choice').select_option(index=1)
   page.locator('#show').click()
   assert 'V5.1' in page.locator('#identity').inner_text() and 'R07' in page.locator('#identity').inner_text()
   assert page.locator('#answer').is_visible() and page.locator('#reference').inner_text().startswith('题稿')
   assert page.evaluate('document.body.scrollWidth<=390')
   if i<n-1:page.locator('#forward').click()
  page.locator('#back').click()
  assert page.locator('#memo').input_value()=='test'+str(n-2)
  with page.expect_download() as info:page.locator('#export').click()
  a=json.loads(info.value.path().read_text('utf8'))
  assert len(a)==n and a[-1]['memo']=='test'+str(n-1) and len({z['order'][0] for z in a})==2 and not errors,errors
  print('PASS',path.name,n,'pairs, both audio starts, A/B hidden until reveal, 390px, notes preserved and exported')
  browser.close()
if __name__=='__main__':run()
