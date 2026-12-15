from playwright.sync_api import sync_playwright
import sys
cash='--cash' in sys.argv
if cash:from render_cash import build
else:from render import build
import json
def main():
 page=build().as_uri()
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='msedge',headless=True,args=['--mute-audio'])
  p=browser.new_page(viewport={'width':390,'height':840})
  errors=[]
  p.on('pageerror',lambda e:errors.append(str(e)))
  p.goto(page)
  p.set_default_timeout(7000)
  assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
  for i in range(10):
   assert p.is_hidden('#show') and p.is_disabled('#reveal')
   p.click('#qa');p.wait_for_function("rows[i].heard.includes(rows[i].example)")
   assert p.is_disabled('#reveal')
   p.click('#qb');p.wait_for_function("rows[i].heard.includes(rows[i].input)")
   p.fill('#memo',f'盲听{i+1}');p.click('#choices button:last-child')
   p.click('#reveal')
   assert p.is_visible('#show') and not p.is_editable('#memo')
   assert p.text_content('#score')
   if p.is_visible('#hit'):
    assert '报出门限' in p.text_content('#score')
    p.click('#hit');p.wait_for_function("rows[i].heard.includes(rows[i].input+'_hit')")
   if cash and i in (4,8):
    assert '同段，不计' in p.text_content('#score')
    for j,k in enumerate('hspt'):
     p.locator('#deck button').nth(j).click()
     p.wait_for_function("rows[i].heard.includes(rows[i].input+'_"+k+"')")
   p.fill('#after','复核')
   if i<9:p.click('#next')
  p.click('#prev')
  assert p.input_value('#memo')=='盲听9'
  with p.expect_download() as event:p.click('#save')
  a=json.loads(event.value.path().read_text('utf-8'))
  assert len(a['items'])==10 and all(t['after']=='复核' and t['choice']=='听不清' for t in a['items'])
  assert not errors,errors
  browser.close()
 print('PASS offline playback, blind UI, download, all ten groups')
if __name__=='__main__':main()
