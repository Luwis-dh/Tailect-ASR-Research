"""本机离线回归，不调用 AutoDL，不使用真实录音。"""
import json
from pathlib import Path
import tempfile
import wave
from playwright.sync_api import sync_playwright
from listen import sha,render


def report(root,run,hyp):
    d=root/run; d.mkdir()
    audio=d/"audio.wav"
    with wave.open(str(audio),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","NONE"))
        f.writeframes(bytes(32000*8))
    meta={"name":"音频 & 甲 </script><script>alert(1)</script>.wav","seconds":8,"run":run,
          "audio_sha256":sha(audio.read_bytes()),"elapsed":3.5}
    data={"complete":True,"text":hyp+"第二段","segments":[
        {"start":0,"end":4,"hyp":hyp,"old_hyp":"测试甲","f1_hyp":hyp,
         "notes":[{"start":1,"end":2,"word":"测试","meaning":"示例","reason":"疑似","source":"模拟"}]},
        {"start":4,"end":8,"hyp":"第二段","old_hyp":"第二段","f1_hyp":"第二段"}]}
    (d/"result.json").write_text(json.dumps(data),"utf8")
    meta["result_sha256"]=sha((d/"result.json").read_bytes())
    (d/"record.json").write_text(json.dumps(meta),"utf8")
    return render(d).as_uri()


def test():
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        root=Path(folder)
        browser=p.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page()
        issues=[]
        page.on("pageerror",lambda exc:issues.append(str(exc)))
        page.on("dialog",lambda d:(issues.append(d.message),d.dismiss()))
        page.set_default_timeout(5000)
        page.goto(report(root,"trial","测试")+'#blind')
        assert not page.locator(".hyp").first.is_visible()
        page.locator(".primary").nth(1).click()
        page.wait_for_timeout(300);assert page.locator("audio").evaluate("el=>el.currentTime")>.1
        page.get_by_text("看初稿",exact=True).first.click()
        assert page.locator(".hyp").first.is_visible()
        page.locator("#blind").uncheck()
        assert page.locator(".compare p").nth(0).inner_text()=="测试甲"
        assert page.locator(".compare p").nth(1).inner_text()=="测试"
        page.locator(".note button").click()
        page.wait_for_timeout(2000);assert page.locator("audio").evaluate("el=>el.paused")
        assert 2.2<=page.locator("audio").evaluate("el=>el.currentTime")<2.6
        page.locator("#filter").select_option('diff')
        assert page.locator(".card:visible").count()==1
        page.locator(".card summary").first.click()
        page.locator(".card details textarea").first.fill("订正")
        page.locator("#retest summary").click()
        with page.expect_download() as event:page.locator("#saveNotes").click()
        note=root/"correction.json";event.value.save_as(note)
        page.goto(report(root,"next","订正"))
        page.locator("#retest summary").click()
        page.locator("#open").set_input_files(note)
        page.get_by_text("本次 1/1",exact=False).wait_for()
        assert "原报告 0/1" in page.locator("#feedback").inner_text()
        page.set_viewport_size({"width":390,"height":840})
        assert page.evaluate("document.body.scrollWidth<=390")
        page.reload()
        assert page.locator(".card details textarea").first.input_value()=="订正"
        assert not issues,issues
        browser.close()
        print("OFFLINE REVIEW PASS")


if __name__=="__main__":test()


