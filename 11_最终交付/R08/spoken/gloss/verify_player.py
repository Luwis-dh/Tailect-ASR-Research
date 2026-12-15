"""Local muted end-to-end test. Test only historical material in the authorized archive.
No persistent browser profile, audio copy, model inference, personal annotation or screen capture."""
from pathlib import Path
import sys,os,time,json,threading,tempfile,urllib.request,urllib.error
sys.dont_write_bytecode=True
import hear_gloss as ui

def main():
    items=ui.cards(False)
    server,url=ui.server(items)
    def start():
        while not server.closing:server.handle_request()
    worker=threading.Thread(target=start,daemon=True)
    worker.start()
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        invalid=[url+'deck/0',url+'audio/999/0',url+'wave/40',url+'hidden',
            urllib.request.Request(url+'deck',headers={'Origin':'https://invalid.example'})]
        for request in invalid:
            try:opener.open(request,timeout=3).read()
            except urllib.error.HTTPError as e:assert e.code==404
            else:raise ValueError('invalid endpoint was accessible')
        with tempfile.TemporaryDirectory(dir=ui.ROOT) as sandbox:
            for k in ('TEMP','TMPDIR','TMP'):os.environ[k]=sandbox
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                browser=pw.chromium.launch(headless=True,channel='msedge',downloads_path=sandbox,
                    args=['--mute-audio','--disable-sync','--disable-component-update','--disable-background-networking'])
                try:
                    page=browser.new_page(viewport=dict(width=375,height=850),accept_downloads=True)
                    errors=[];outside=[]
                    page.on('pageerror',lambda exc:errors.append(type(exc).__name__))
                    page.on('request',lambda r:outside.append('unexpected') if not r.url.startswith((url,'blob:','data:')) else None)
                    page.set_default_timeout(8000)
                    page.goto(url)
                    page.wait_for_selector('#work')
                    assert page.is_disabled('#prev')
                    windows=0
                    for i,item in enumerate(items):
                        if i==8:page.set_viewport_size(dict(width=1200,height=860))
                        page.wait_for_function('i=>page===i&&!busy',arg=i)
                        assert page.is_hidden('#answer') and page.is_disabled('#show')
                        assert page.text_content('#label')==item['concept']
                        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                        page.wait_for_function('()=>Number.isFinite(query.duration)&&Number.isFinite(demo.duration)')
                        page.select_option('#speed','0.8')
                        page.locator('#sounds button').nth(2).click()
                        page.locator('#senses button').nth(2).click()
                        assert page.is_disabled('#show')
                        page.evaluate('demo=>demo.play()',page.query_selector('#demo'))
                        page.wait_for_function('()=>current().demo')
                        page.evaluate('query=>query.play()',page.query_selector('#query'))
                        page.wait_for_function('()=>current().query')
                        page.evaluate('query.pause()')
                        if item['answer']['span']:
                            windows+=1
                            left,right=item['answer']['span']
                            page.evaluate('n=>query.currentTime=n',left);page.click('#left')
                            page.evaluate('n=>query.currentTime=n',right);page.click('#right')
                            assert page.is_enabled('#again')
                            page.click('#again')
                            page.wait_for_function('()=>query.paused&&edgeStop===null')
                        page.click('#show')
                        page.wait_for_function('()=>!!current().answer&&!busy')
                        assert page.is_visible('#answer')
                        assert page.is_visible('#old')==bool(item['answer']['span'])
                        assert page.text_content('#note')==item['answer']['note']
                        assert page.is_disabled('#show')
                        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                        if item['answer']['span']:
                            page.evaluate('excerpt.play()');page.wait_for_function('()=>excerpt.currentTime>0')
                            assert '100%' in page.text_content('#compare')
                        if i<len(items)-1:page.click('#next')
                    assert page.is_disabled('#next')
                    page.click('#prev');page.wait_for_function('()=>page===14&&!busy')
                    assert page.is_visible('#answer') and page.is_disabled('#show')
                    page.click('#next');page.wait_for_function('()=>page===15&&!busy')
                    with page.expect_download() as response:page.click('#export')
                    download=response.value;raw=json.loads(download.path().read_text(encoding='utf8'))
                    assert len(raw['notes'])==16 and all(z['revealed'] for z in raw['notes'])
                    assert all(set(z)=={'position','code','heardDemo','heardQuery','sound','meaning','from','to','revealed'}
                               and z['heardDemo'] and z['heardQuery'] and z['sound']=='没听清' and z['meaning']=='拿不准' for z in raw['notes'])
                    page.click('#stop')
                    page.wait_for_selector('#status')
                    assert server.closing and not outside and not errors
                    print(json.dumps(dict(cards=len(items),windows=windows,denied=len(invalid),external=len(outside),errors=len(errors),
                                          widths=[375,1200],export_checked=True,muted=True,stopped=server.closing)))
                finally:browser.close()
    finally:
        server.closing=True;worker.join(2);server.server_close()
if __name__=='__main__':main()

