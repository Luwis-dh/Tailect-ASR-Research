"""Run a muted, isolated Edge check against the temporary loopback server.
No audio, screen captures or trial notes remain when the test exits.
"""
import os, sys, tempfile, threading, json, time, urllib.request, urllib.error
from pathlib import Path
import hear
import recheck

def main():
    cards=hear.create_cards(shuffle=False)
    checked=[]
    server,url=hear.make_server(cards)
    def run():
        while not server.closing:server.handle_request()
    thr=threading.Thread(target=run,daemon=True)
    thr.start()
    t=time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=hear.HERE) as d:
            for v in ("TEMP","TMP","TMPDIR"):os.environ[v]=d
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for s in ("../","wave/1000","audio/90","not_an_item"):
                try:opener.open(url+s,timeout=2).read()
                except urllib.error.HTTPError as exc:assert exc.code==404
                else:raise AssertionError("unknown route")
            req=urllib.request.Request(url+"deck",headers={"Origin":"https://example.invalid"})
            try:opener.open(req,timeout=2).read()
            except urllib.error.HTTPError as exc:assert exc.code==404
            else:raise AssertionError("cross-origin request")
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                b=pw.chromium.launch(channel="msedge",headless=True,downloads_path=d,
                    args=["--mute-audio","--disable-sync","--disable-component-update","--disable-background-networking"])
                try:
                    page=b.new_page(viewport={"width":390,"height":844},accept_downloads=True)
                    outside=[]
                    errors=[]
                    page.on("request",lambda r:outside.append(r.url.partition(":")[0]) if not r.url.startswith((url,"blob:","data:")) else None)
                    page.on("pageerror",lambda e:errors.append(str(e)))
                    page.set_default_timeout(5000)
                    page.goto(url)
                    btn=page.locator("#tracks button")
                    page.wait_for_selector("#tracks button")
                    if "--screen" in sys.argv:
                        page.screenshot(path=str(hear.HERE/"proof-mobile.png"),full_page=True)
                    for n,c in enumerate(cards):
                        page.wait_for_selector("#stage0")
                        assert page.is_hidden("#answer") and page.is_hidden("#stage2") and page.is_disabled("#step1")
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        page.locator("#heard").fill("人工测试 "+str(n))
                        btn.first.click()
                        page.wait_for_selector("#step1:enabled")
                        if n==0:
                            page.locator("#tracks .audio").first.get_by_role("button",name="重听").wait_for(timeout=12000)
                        page.click("#step1")
                        assert page.is_hidden("#answer") and page.is_disabled("#step2")
                        btn.nth(1).click()
                        if n==0:
                            page.locator("#tracks .audio").nth(1).get_by_role("button",name="重听").wait_for(timeout=12000)
                        page.locator("#soundChoices button").nth(3).click()
                        page.click("#step2")
                        page.wait_for_selector("#stage2")
                        assert page.is_hidden("#answer") and page.is_disabled("#step3")
                        assert page.text_content("#target")==c["concept"]
                        page.locator("#senseChoices button").nth(3).click()
                        page.click("#step3")
                        page.wait_for_selector("#answer")
                        page.wait_for_function("!state.busy")
                        assert page.text_content("#explain")==c["answer"]["note"]
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        if c["answer"]["extra"]:
                            items=page.locator("#extras button")
                            for j in (0,1):
                                items.nth(j).click()
                                page.wait_for_function("n=>state.tracks[n].audio.currentTime>0",arg=j+2)
                            checked.append(c["answer"]["tag"])
                        page.fill("#comment","补充")
                        if n==0:
                            page.select_option("#speed",".8")
                            page.set_viewport_size({"width":1220,"height":920})
                            if "--screen" in sys.argv:page.screenshot(path=str(hear.HERE/"proof-desktop.png"),full_page=True)
                        if n==3:page.set_viewport_size({"width":390,"height":844})
                        if n+1<len(cards):page.click("#next")
                        if n%20==0:print("played",n+1,flush=True)
                    page.click("#prev")
                    page.wait_for_selector("#answer")
                    assert page.input_value("#comment")=="补充"
                    assert page.is_disabled("#fresh")
                    page.click("#related")
                    with page.expect_download() as one:
                        page.click("#save")
                    out=json.loads(one.value.path().read_bytes())
                    lookup={c["answer"]["tag"]:c["answer"] for c in cards}
                    parsed=recheck.parse(out,"A",lookup)
                    assert parsed[0]["analytic"] and sum(x["analytic"] for x in parsed)==1
                    assert any(z["sameTargetSeen"] for z in out["items"])
                    assert "补充" not in json.dumps(parsed,ensure_ascii=False)
                    assert recheck.aggregate(parsed)["retained"]==1
                    assert len(out["items"])==len(cards)==69
                    for x in out["items"]:
                        assert x["firstSound"]=="拿不准" and x["firstSense"]=="无法判断" and all(x["started"])
                        assert x["correction"]=="补充" and not x["assisted"] and not x["skipped"]
                        assert "audio" not in x and "answer" not in x
                    assert set(checked)=={"C14","C21"}
                    page.reload()
                    page.click("#quick")
                    page.wait_for_selector("#answer")
                    page.wait_for_function("!state.busy")
                    page.click("#related")
                    page.wait_for_selector("#stage0")
                    assert "提示" in page.text_content("#prompted")
                    with page.expect_download() as two:
                        page.click("#quick")
                        page.wait_for_selector("#answer")
                        page.click("#save")
                    second=json.loads(two.value.path().read_bytes())["items"]
                    assert len(second)==2 and all(x["skipped"] for x in second)
                    assert sum(x["assisted"] for x in second)==1
                    assert not any(r["analytic"] for r in recheck.parse(json.loads(two.value.path().read_bytes()),"B",lookup))
                    assert not errors,errors
                    assert not outside,outside
                    page.on("dialog",lambda d:d.accept())
                    page.click("#close")
                    page.wait_for_selector("#desk",state="hidden")
                    print(b.version,"all 69 played, 4 cut controls, reveal, paired revisit, 2 exports, blocked foreign origins, no external page requests")
                finally:b.close()
    finally:
        server.closing=True
        thr.join(timeout=3)
        server.server_close()
    print("PASS",round(time.monotonic()-t,1),"s")

if __name__=="__main__":main()

