"""Offline regression test for this generated local HTML only, using isolated ephemeral profiles."""
from listen8 import *
from playwright.sync_api import sync_playwright, expect
from tempfile import TemporaryDirectory
import time

def test():
    stats={'page':sha(TARGET.read_bytes()),'profiles':[]}
    with sync_playwright() as p:
        b=p.chromium.launch(channel='msedge',headless=True,args=['--mute-audio'])
        stats['browser']=b.version
        for w,h in [(1280,900),(390,844),(320,740)]:
            c=b.new_context(viewport={'width':w,'height':h},accept_downloads=True)
            web=[];errors=[]
            page=c.new_page()
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda req:web.append(req.url) if req.url.startswith('http') else None)
            page.goto(TARGET.as_uri()+'#6')
            page.set_default_timeout(6000)
            assert page.locator('#navigator button').count()==8 and not page.locator('#result').is_visible()
            assert page.locator('#num').inner_text().startswith('第 06')
            assert page.locator('#note').input_value()==''
            assert not any(q in page.locator('body').inner_text() for q in ['柚子','油','水果','暑假工'])
            page.fill('#note','自动检查，仅测试浏览器')
            page.select_option('#confidence','大概')
            page.click('#reveal');page.wait_for_selector('#result')
            assert '吃点油' in page.locator('#old').inner_text()
            page.click('[data-bad]')
            expect(page.locator('#status')).to_contain_text('已播完')
            assert '检索错位' in page.locator('#status').inner_text()
            page.click('#peers button:last-child')
            expect(page.locator('#status')).to_contain_text('参照第 03 段')
            page.fill('#note','复核记录')
            page.reload()
            assert page.locator('#note').input_value()=='复核记录'
            page.select_option('#speed','.8')
            n=0
            for i,k in enumerate(ORDER):
                page.locator('#navigator button').nth(i).click()
                assert not page.locator('#result').is_visible()
                page.click('#part')
                expect(page.locator('#status')).to_contain_text('已播完')
                assert page.evaluate("buffers.get(idx).duration>0")
                page.click('#around');expect(page.locator('#status')).to_contain_text('正在播放');page.click('#stop')
                page.click('#all');expect(page.locator('#status')).to_contain_text('正在播放');page.click('#stop')
                page.click('#reveal')
                assert page.locator('#title').inner_text().endswith(DATA[k]['ref'])
                assert page.locator('#traceGraph').is_visible()
                assert ('水果' if k in ('F04','Fruit') else '柚子') in page.locator('#traceTitle').inner_text()
                assert '参照线' in page.locator('#traceNote').inner_text()
                assert page.evaluate("!!document.querySelector('#traceGraph').getContext('2d').getImageData(0,0,200,85).data.some(n=>n)")
                page.click('#tracePlay')
                expect(page.locator('#peakStatus')).to_contain_text('已播完')
                assert '逐音图峰值' in page.locator('#peakStatus').inner_text()
                assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
                if i==5 and w==1280:
                    with TemporaryDirectory() as d:
                        snap=Path(d)/'scan.png'
                        page.screenshot(path=str(snap),full_page=True)
                        assert snap.stat().st_size>30000
                n+=1
            with page.expect_download() as evt:page.click('#save')
            exported=evt.value.path().read_text('utf8')
            x=json.loads(exported)
            assert len(x['items'])==8 and 'audio' not in exported
            row=x['items'][5]['note']
            assert row['text']=='复核记录' and row['before']['text']=='自动检查，仅测试浏览器'
            assert x['items'][2]['note']['cue'] and x['items'][2]['note']['before']['cued']
            assert not web and not errors,(web,errors)
            stats['profiles'].append(dict(width=w,height=h,short_finished=n,context_started=n,whole_started=n,trace_finished=n,
                                             peer=1,wrong_peak=1,reloaded=True,exported=len(x['items']),requests=len(web),errors=len(errors)))
            c.close();print('[PASS]',w,h)
        b.close()
    (HERE/'listen8.check.json').write_text(json.dumps(stats,ensure_ascii=False,indent=1)+'\n','utf8')
    print('[DONE]',stats)
if __name__=='__main__':test()
