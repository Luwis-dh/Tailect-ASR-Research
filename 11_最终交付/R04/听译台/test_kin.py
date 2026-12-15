from playwright.sync_api import sync_playwright
import json
from kin import build
from notes import collect

def check():
    target=build()
    with sync_playwright() as p:
        b=p.chromium.launch(channel='msedge',headless=True)
        page=b.new_page()
        page.set_default_timeout(8000)
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(target.as_uri())
        assert page.locator('#show').is_disabled()
        assert all(t not in page.locator('body').inner_text() for t in ['爷爷','老姨','老易','老娘','妻','奶奶','公公','母亲','F1','姥','称呼'])
        page.locator('textarea').first.fill('试听记录')
        lengths=[]
        for i,a in enumerate(page.locator('audio').all()):
            lengths.append(a.evaluate('a=>a.duration'))
            a.evaluate('a=>{a.playbackRate=4;return a.play()}')
            page.locator('#count').get_by_text(f'已播放 {i+1} / 4 段',exact=True).wait_for()
        assert lengths==[4,2.94,5.6,13],lengths
        page.locator('#show').click()
        assert page.locator('section').count()==4
        assert page.locator('textarea').first.is_editable()==False
        page.locator('textarea').nth(1).fill('核听后')
        with page.expect_download() as task:
            page.locator('#save').click()
        path=task.value.path()
        row=json.loads(path.read_bytes())['items'][0]
        assert row['before']=='试听记录' and row['meaning']=='核听后'
        assert len(list(collect([path])))==1
        page.reload()
        assert page.locator('#show').is_enabled()
        assert page.locator('textarea').first.input_value()=='试听记录'
        assert not errors,errors
        b.close()
        print('PASS',lengths,round(sum(lengths),2))

if __name__=='__main__':check()
