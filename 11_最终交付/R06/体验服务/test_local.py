"""Loopback browser and transport controls. This test cannot submit audio to AutoDL."""
import os,tempfile,threading,sys,json,urllib.request,urllib.error,shutil,wave,time
from pathlib import Path
import compare
from playwright.sync_api import sync_playwright
def fake(wav,update,ref=None):
    for state in ['identity','transfer','gpu','verify']:
        update(state);time.sleep(.12)
    extra={}
    if ref:
        assert ref.name=='ref.wav' and wav.name=='audio.wav'
        assert compare.peaks(ref)==compare.peaks(wav)
        extra=dict(query=[dict(start=1.035,end=1.89,rank=1,score=.89211),dict(start=3,end=4,rank=2,score=.421)],ref_calls=1)
    return compare.emit_json(dict(**extra,version='R06 模拟结果',complete=True,elapsed=2.8,old_sec=.29,new_sec=.31,old_calls=2,new_calls=1,peak_mib=4120,
                   segments=[dict(start=0,end=1.3,old_hyp='这个毛头，',hyp='这个帽子，'),
                             dict(start=1.3,end=2.4,old_hyp='还差两块钱。',hyp='还差五块钱。'),
                             dict(start=2.4,end=3.6,old_hyp='好啊。',hyp='好啊！'),
                             dict(start=3.6,end=5,old_hyp='一起回家。',hyp='一起回家。')])).encode(),''
def make_wav(path):
    import array,math
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(array.array('h',(int(2600*math.sin(i/180)*math.cos(i/3100)) for i in range(80000))).tobytes())
def failure(q):
    try:urllib.request.urlopen(q,timeout=5).read()
    except urllib.error.HTTPError as e:return e.code
    raise AssertionError('request was unexpectedly accepted')
def ready(page,query):
    for i in range(150):
        if page.evaluate(query):return
        page.wait_for_timeout(30)
    raise AssertionError(str(query)+' '+page.locator('#alert').text_content())
def run():
    with tempfile.TemporaryDirectory() as d,sync_playwright() as p:
        base=Path(d)
        root=base/'R06'
        (root/'实测原声').mkdir(parents=True)
        demo=root/'实测原声'/'模拟.wav'
        make_wav(demo)
        import base64,re
        from unittest.mock import patch
        def wrapper(mode,*args,stage=None):
            if mode=='run':return f'{compare.HOST}\n{compare.BASE}\n'.encode()
            assert mode=='script'
            script=Path(args[0]).read_text('ascii')
            assert ('python R06/query6.py "$d/input.wav" "$d/output.json" "$d/ref.wav"' in script)==bool(reference)
            assert ('python R06/compare6.py "$d/input.wav" "$d/output.json" ' in script)==(not reference)
            files=re.findall("<<'END_R06_AUDIO'\n(.*?)\nEND_R06_AUDIO",script,re.DOTALL)
            assert len(files)==1+int(bool(reference))
            for encoded in files:assert base64.b64decode(encoded)==demo.read_bytes()
            assert 'ref_note' not in script
            return f'R06RESULT {compare.sha(b"sample")}\nc2FtcGxl\nR06DONE\n'.encode()
        for reference in [None,demo]:
            with patch.object(compare,'ad',wrapper):
                assert compare.exchange(demo,lambda stage:None,reference)==(b'sample','')
        import array
        stereo=base/'double.wav'
        with wave.open(str(stereo),'wb') as f,wave.open(str(demo)) as mono:
            f.setparams((2,2,16000,0,'NONE','NONE'))
            f.writeframes(array.array('h',(v for x in array.array('h',mono.readframes(80000)) for v in [x,-x])).tobytes())
        opts={}
        assert compare.decode(stereo,base/'normalized.wav',opts)==5
        assert opts.get('channel')==1 and max(compare.peaks(base/'normalized.wav'))>1000
        server=compare.make_server(0,root,fake)
        th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
        url='http://'+server.localhost
        assert failure(url+'/index')==403
        assert failure(urllib.request.Request(url+'/',headers={'Host':'example.invalid'}))==403
        assert failure(urllib.request.Request(url+'/run',data=b'x'))==403
        b=p.chromium.launch(channel='msedge',headless=True)
        page=b.new_page(viewport={'width':1400,'height':860})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('dialog',lambda e:(errors.append(e.message),e.dismiss()))
        page.set_default_timeout(7000)
        try:
            page.goto(url)
            page.locator('#sampleList button').first.wait_for()
            page.locator('#sampleList button').first.click()
            ready(page,"document.querySelector('#localPlayer').readyState>=1")
            page.locator('#localPlayer').evaluate('el=>el.play()')
            ready(page,"document.querySelector('#localPlayer').currentTime>.05")
            if '--screens' in sys.argv:page.screenshot(path='qa-home.png')
            page.locator('#clear').click()
            page.locator('#file').set_input_files(dict(name='语音</script><script>alert(2)</script>.wav',mimeType='audio/wav',buffer=demo.read_bytes()))
            page.locator('#start').click()
            page.locator('#progress').wait_for()
            page.locator('#cards article').first.wait_for()
            assert page.locator('article').count()==4
            assert not page.locator('article .pair').first.is_visible()
            page.locator('article .segtime').first.click()
            ready(page,"document.querySelector('#audio').currentTime>.15")
            assert '编码 2 次' in page.locator('#stats').text_content()
            page.locator('#loopShow').click()
            page.locator('#repeat').click()
            page.wait_for_timeout(1760)
            ready(page,"document.querySelector('#audio').currentTime<1.3&&!document.querySelector('#audio').paused")
            page.locator('#repeat').click()
            page.locator('#loopShow').click()
            page.locator('#hide').click()
            assert page.locator('article .new mark').first.text_content()=='帽子'
            assert not errors,errors
            if '--screens' in sys.argv:page.screenshot(path='qa-detail.png')
            page.locator('[data-filter=diff]').click()
            assert page.locator('article:visible').count()==2
            page.locator('[data-filter=important]').click()
            assert page.locator('article:visible').count()==1
            page.locator('article:visible').first.locator('select').select_option('R06 更准')
            page.locator('article:visible').first.get_by_text('查看听记').click()
            page.locator('article:visible textarea').fill('应为五块钱。')
            page.locator('article:visible input').fill('五块钱')
            with page.expect_download() as dd:page.locator('#export').click()
            path=base/'test.json';dd.value.save_as(path)
            data=json.loads(path.read_text('utf8'))
            assert data['notes'][1]['edit']=='应为五块钱。'
            assert data['notes'][1]['vote']=='R06 更准'
            page.locator('#back').click()
            page.locator('#historyList button').first.click()
            page.locator('article').first.wait_for()
            page.locator('#notesIn').set_input_files(path)
            ready(page,"document.querySelector('#reviewNote').textContent.includes('已导入')")
            page.locator('[data-filter=notes]').click()
            assert page.locator('article:visible textarea').input_value()=='应为五块钱。'
            page.locator('#transcript summary').click()
            with page.expect_download() as out:page.locator('#srt').click()
            out.value.save_as(base/'result.srt')
            assert '00:00:01,300' in (base/'result.srt').read_text('utf8')
            page.set_viewport_size({'width':390,'height':844})
            if '--screens' in sys.argv:page.screenshot(path='qa-mobile.png')
            assert page.evaluate('document.body.scrollWidth<=390'),page.evaluate('document.body.scrollWidth')
            page.locator('#back').click()
            assert page.evaluate('document.body.scrollWidth<=390')
            page.locator('#file').set_input_files(dict(name='bad.wav',mimeType='audio/wav',buffer=b'broken'))
            page.locator('#start').click()
            page.locator('#alert').wait_for()
            assert '解码' in page.locator('#alert').text_content()
            report=next(root.glob('20*/回听.html'))
            page.goto(report.as_uri())
            assert not page.locator('#home').is_visible()
            page.locator('article .segtime').first.click()
            ready(page,"document.querySelector('#audio').currentTime>.08")
            assert not errors,errors
            assert not page.locator('#matches').is_visible()
            assert not list(root.glob('incoming-*'))
            refdemo=root/'实测原声'/'Hat.wav'
            shutil.copyfile(demo,refdemo)
            page.goto(url)
            page.locator('#sampleList button').first.click()
            page.locator('#reference summary').click()
            page.locator('#demoRef').select_option(index=1)
            page.locator('#dropRef').wait_for()
            page.locator('#dropRef').click()
            assert '开始双版识别'==page.locator('#start').text_content()
            short=base/'short.wav'
            with wave.open(str(short),'wb') as f:
                f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(bytes(1600))
            page.locator('#refFile').set_input_files(short)
            page.locator('#start').click()
            page.locator('#alert').wait_for()
            assert '参考音频' in page.locator('#alert').text_content()
            assert not list(root.glob('incoming-*'))
            page.locator('#refFile').set_input_files(demo)
            phrase='词条备注 </script><script>alert(3)</script>'
            page.locator('#noteRef').fill(phrase)
            assert page.evaluate('document.body.scrollWidth<=390')
            if '--screens' in sys.argv:page.screenshot(path='qa-choose.png')
            page.locator('#start').click()
            page.locator('#matches').wait_for()
            assert phrase in page.locator('#term').text_content()
            assert page.locator('#matchList .hitPlay').count()==2
            page.locator('#listenRef').evaluate('el=>el.play()')
            ready(page,"document.querySelector('#listenRef').currentTime>.08")
            page.locator('.hitPlay').first.click()
            ready(page,"document.querySelector('#audio').currentTime>1.04&&document.querySelector('#listenRef').paused")
            assert page.evaluate('document.body.scrollWidth<=390')
            if '--screens' in sys.argv:page.screenshot(path='qa-find.png')
            rid=page.evaluate('entry.meta.run')
            assert page.url==url+'/#report='+rid
            assert compare.sha((root/rid/'ref.wav').read_bytes())==page.evaluate('entry.meta.ref_sha256')
            page.locator('.locateHit').last.click()
            ready(page,"document.querySelector('#audio').currentTime>3.04")
            page.locator('#back').click()
            assert '#report=' not in page.url
            page.locator('#historyList button').first.click()
            page.locator('#matches').wait_for()
            page.reload()
            page.locator('#matches').wait_for()
            assert phrase in page.locator('#term').text_content()
            page.goto((root/rid/'回听.html').as_uri())
            page.locator('#listenRef').evaluate('el=>el.play()')
            ready(page,"document.querySelector('#listenRef').currentTime>.08")
            assert phrase in page.locator('#term').text_content()
            page.locator('.hitPlay').first.click()
            ready(page,"document.querySelector('#audio').currentTime>1.04&&document.querySelector('#listenRef').paused")
            assert not errors,errors
            assert not list(root.glob('incoming-*'))
            print('PASS transport, optional reference selection, length, preview, ranked matches, seek, local note, history and offline replay')
            print('PASS mock upload, routing, progress, playback, local history, notes, SRT, mobile, invalid file, offline HTML')
        except Exception:
            print('ERROR',errors,page.locator('#alert').text_content())
            raise
        finally:
            b.close();server.shutdown();server.server_close()
if __name__=='__main__':run()
