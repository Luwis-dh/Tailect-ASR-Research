"""本机离线检查参考词播放、筛选、文本转义、指纹与手动检索标签。"""
import tempfile,wave,json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from listen import render,sha
with tempfile.TemporaryDirectory() as folder,sync_playwright() as p:
 d=Path(folder)
 with wave.open(str(d/'audio.wav'),'wb') as f:
  f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(bytes(32000*7))
 shutil.copyfile(d/'audio.wav',d/'reference.wav')
 hf=sha((d/'audio.wav').read_bytes())
 data=dict(text="语音",complete=True,segments=[
  dict(start=0,end=3,hyp="第一段",notes=[dict(reference_id="user",word="示例",manual_only=True,start=.5,end=1.3,score=.1234)]),
  dict(start=3,end=7,hyp="第二段",notes=[dict(word="普通",start=4,end=5)])])
 raw=json.dumps(data,ensure_ascii=False).encode()
 meta=dict(name='模拟',seconds=7,elapsed=10,run='mock05',same_recording=True,audio_sha256=hf,result_sha256=sha(raw),
           reference=dict(meaning="测试</script><script>alert('xss')</script>",form="测试",seconds=7,sha256=hf))
 (d/'record.json').write_text(json.dumps(meta),'utf-8');(d/'result.json').write_bytes(raw)
 u=render(d).as_uri()
 b=p.chromium.launch(channel='msedge',headless=True);page=b.new_page();errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.on('dialog',lambda d:(errors.append(d.message),d.dismiss()))
 page.set_default_timeout(4000);page.goto(u+'#blind')
 assert not page.locator('#sample').is_visible()
 page.locator('#blind').uncheck()
 assert '原录复现' in page.locator('#same').inner_text()
 assert '手动比较' in page.locator('#summary').inner_text()
 page.locator('#locate').click()
 assert page.locator('article:visible').count()==1
 page.get_by_text('▶ 参考原声').click()
 page.wait_for_timeout(300)
 assert page.locator('#referenceplayer audio').evaluate('el=>el.currentTime')>.1
 page.locator('.myref button').last.click()
 page.wait_for_timeout(300)
 assert page.locator('#player').evaluate('el=>el.currentTime')>.3
 assert page.locator('#referenceplayer audio').evaluate('el=>el.paused')
 page.locator('#reset').click()
 assert page.locator('article:visible').count()==2
 page.set_viewport_size({'width':390,'height':844})
 assert page.evaluate('document.body.scrollWidth<=390')
 assert not errors,errors
 b.close()
 (d/'reference.wav').write_bytes(b'broken')
 try:render(d)
 except ValueError:pass
 else:raise AssertionError('参考文件损坏未拦截')
 print('REFERENCE PASS')
