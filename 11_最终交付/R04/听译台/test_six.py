from test_review import *
from six import DEST,SAMPLES
from notes import collect
def check():
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page()
        page.set_default_timeout(5000)
        page.goto((DEST/'回听.html').as_uri())
        assert page.locator('.hyp:visible').count()==0
        assert page.locator('.card').count()==len(SAMPLES)
        page.locator('.card button.primary').first.click()
        page.wait_for_timeout(400)
        assert page.locator("audio").evaluate("el=>el.currentTime")>.1
        page.locator('.card textarea').first.fill("模拟听记")
        page.get_by_text("看参考与两稿",exact=True).first.click()
        assert page.locator('.hyp:visible').count()==1
        assert page.locator('.hyp').first.text_content()=='零钱'
        page.locator('.card textarea').first.fill("模拟修改")
        page.locator("#retest summary").click()
        with page.expect_download() as event:page.locator("#saveNotes").click()
        row=json.loads(event.value.path().read_bytes())['items'][0]
        assert row['before']=="模拟听记" and row['heard']=="模拟修改"
        assert len(list(collect([event.value.path()]*2)))==1
        print('SIX PASS',page.locator('audio').evaluate('el=>el.duration'))
        browser.close()
if __name__=='__main__':check()
