"""Verify the local UI and private offline output without sending recordings."""
from teach_one import *
import tkinter as tk
from playwright.sync_api import sync_playwright
def check(report):
 d=report.parent;z=json.loads((d/'trial.json').read_text(encoding='utf8'))
 for key,attr in [('support','support_sha'),('query','test_sha')]:assert sha((d/(key+'.wav')).read_bytes())==z[attr]
 if 'sha' in z:assert sha((d/'extra.pt').read_bytes())==z['sha']
 with sync_playwright() as tool:
  browser=tool.chromium.launch(channel='msedge',headless=True)
  try:
   for width in [390,1200]:
    page=browser.new_page(viewport=dict(width=width,height=800));err=[]
    page.on('pageerror',lambda e:err.append(str(e)))
    page.goto(report.as_uri())
    page.locator('section button').first.click()
    page.wait_for_function("document.querySelector('#q').currentTime>0.01",timeout=5000)
    page.locator('summary').first.click()
    assert z['registered']['segments'][0]['hyp'] in page.locator('details').first.inner_text()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth') and not err
    page.close()
  finally:browser.close()
 return dict(id=d.name,support_sha=z['support_sha'],test_sha=z['test_sha'],reference=z['word'],context=z.get('context',False),same=z['original']['text']==z['registered']['text'],mib=z['mib'],elapsed=z['elapsed'])
def startup():
 def probe(win):
  win.update_idletasks()
  children=win.winfo_children()
  assert len([w for w in children if isinstance(w,tk.Radiobutton)])==2
  assert all((w.winfo_y()+w.winfo_height()<=win.winfo_height()) for w in children)
  win.destroy()
 tk.Tk.mainloop=probe;gui();print('GUI OK')
if __name__=='__main__':
 startup()
 results=[check(ARCHIVE/'试教'/i/'回听.html') for i in sys.argv[1:]]
 if results:
  print(results)
  Path(__file__).with_name('试教验收.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
