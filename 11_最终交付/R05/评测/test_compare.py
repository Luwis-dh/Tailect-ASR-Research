"""Offline browser smoke test. Does not access a network."""
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 browser=p.chromium.launch(channel='msedge',headless=True)
 page=browser.new_page(viewport={'width':390,'height':844})
 errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.set_default_timeout(7000)
 page.goto(Path(__file__).with_name('compare.html').resolve().as_uri())
 page.locator('#memo').fill('临时记号')
 page.locator('#judge').select_option(label='不确定')
 for i in range(15):
  assert page.locator('#answer').is_hidden()
  for _ in range(60):
   if page.evaluate("[...document.querySelectorAll('audio')].every(x=> x.duration > 0 && x.readyState>0)"):break
   page.wait_for_timeout(100)
  else:raise AssertionError("invalid audio")
  for k in ('a','b'):
   page.locator('#'+k).evaluate('(a)=>a.play()')
   page.wait_for_timeout(60)
   assert page.locator('#'+k).evaluate('a=>!a.paused')
  page.locator('#show').click()
  assert page.locator('#answer').is_visible() and page.locator('#chips span').count()==3
  assert 'undefined' not in page.locator('#type').inner_text()
  assert page.evaluate('document.documentElement.scrollWidth<=390')
  if i<14:page.locator('#next').click()
 assert page.locator('#next').is_disabled()
 for i in range(14):page.locator('#prev').click()
 assert page.locator('#memo').input_value()=='临时记号'
 assert page.locator('#judge').input_value()=='不确定'
 with page.expect_download() as m:page.locator('#save').click()
 assert not m.value.failure()
 assert not errors,errors
 browser.close()
 print('15 GROUPS, 30 AUDIO, PRIVATE OFFLINE TEST PASSED')
