"""Optional end-to-end test of the branch's own offline page. Playwright + Edge, no network."""
from makeview8 import D,build
import hashlib,json,re,sys
from playwright.sync_api import sync_playwright
def run():
 html=build()
 f=D/'备选纠错.html'
 assert f.read_bytes()==html.encode('utf8')
 rows=json.loads((D/'review8.json').read_text(encoding='utf8'))['results']
 errors=[];requests=[];cases=0
 with sync_playwright() as p:
  browser=p.chromium.launch(channel='msedge',headless=True,args=['--mute-audio','--disable-background-networking'])
  version=browser.version
  for width in [360,768,1240]:
   ctx=browser.new_context(viewport={'width':width,'height':960},offline=True)
   page=ctx.new_page()
   page.on('pageerror',lambda e:errors.append(str(e)))
   page.on('request',lambda x:requests.append(x.url.split(':')[0]))
   page.goto(f.as_uri(),wait_until='load')
   assert page.locator('article').count()==2 and page.title().startswith('备选词')
   if '--preview' in sys.argv and width==1240:
    pic=D/'preview8.png'
    assert not pic.exists()
    page.screenshot(path=str(pic))
   for label,key in [('high','full1'),('low','full10')]:
    page.locator('label[for='+label+']').click()
    assert page.locator('#'+label).is_checked()
    for rule in ['exists','time','text','both','thin']:
     page.locator('#rule').select_option(rule)
     assert page.locator('#rule').input_value()==rule
     for name in ['proxy','cold']:
      t=rows[name][key]['tables']['all'][rule]
      values=[int(z) for z in page.locator('#'+name+' .num').all_text_contents()]
      right=t['initial_hit'];end=right+t['wrong_alternative_hit']-t['would_spoil']
      assert values==[t['flagged'],t['wrong_alternative_hit'],t['would_spoil']]
      assert f'{right} → {end}' in page.locator('#'+name+' .net').inner_text()
      cases+=1
     assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
   for z in page.locator('summary').all():
    z.click()
    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
   ctx.close()
  browser.close()
 assert not errors and set(requests)=={'file'} and cases==60,(errors,requests,cases)
 print('PASS',cases,'cards at 360/768/1240, offline, Edge',version,hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':run()
