"""Loopback browser and transport controls. This test cannot submit audio to AutoDL."""
import os,tempfile,threading,sys,json,urllib.request,urllib.error,shutil,wave,time
from pathlib import Path
import compare
from playwright.sync_api import sync_playwright

requests=[]
def fake(wav,update,bank=None,word=''):
    update("gpu");time.sleep(.18)
    if word:
        assert bank is None
        if word=='无效':return b'{"rejected":"sample rejected"}',''
        return compare.emit_json(dict(entry=dict(word=word,embedding=[1,0.123]))).encode(),''
    assert bank is not None
    config=json.loads(bank.read_bytes())
    requests.append(config)
    assert '私密备注' not in bank.read_text('utf8')
    hits=[]
    if config['factory'] and '帽子' not in config['disabled']:hits.append(dict(word='帽子',start=.28,end=1.12,score=.781,used=True,reason='近音分歧，请对照 V5.1 的「毛头」'))
    if config['entries']:hits.append(dict(word=config['entries'][0]['word'],start=2,end=2.3,score=.413,used=False))
    extra=dict(hits=hits,review_count=sum('近音分歧' in h.get('reason','') for h in hits))
    return compare.emit_json(dict(**extra,version='R07 模拟结果',complete=True,elapsed=2.8,old_sec=.29,new_sec=.31,old_calls=2,new_calls=1,peak_mib=4120,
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
        root=base/'R07'
        (base/'R05'/'实测原声').mkdir(parents=True)
        demo=base/'R05'/'实测原声'/'72081.wav'
        make_wav(demo)
        (base/'R06'/'实测原声').mkdir(parents=True)
        shutil.copyfile(demo,base/'R06'/'实测原声'/'Grandfather.wav')
        import base64,re
        from unittest.mock import patch
        def wrapper(mode,*args,stage=None):
            if mode=='run':return f'{compare.HOST}\n{compare.BASE}\n'.encode()
            assert mode=='script'
            script=Path(args[0]).read_text('ascii')

            assert ('python -B R07/register7.py "$d/input.wav" "$d/output.json"' in script)==bool(word)
            assert ('python -B R07/review7.py "$d/input.wav" "$d/output.json" "$d/bank.json"' in script)==(not word)
            files=re.findall("<<'END_R07_AUDIO'\n(.*?)\nEND_R07_AUDIO",script,re.DOTALL)
            assert len(files)==1+int(not word)
            assert base64.b64decode(files[0])==demo.read_bytes()
            if word:assert base64.b64encode(word.encode()).decode() in script
            else:assert base64.b64decode(files[1])==b'{}'
            assert 'ref_note' not in script
            return f'R07RESULT {compare.sha(b"sample")}\nc2FtcGxl\nR07DONE\n'.encode()
        bank=base/'bank.json';bank.write_bytes(b'{}')
        for word in ['', '手指']:
            with patch.object(compare,'ad',wrapper):
                assert compare.exchange(demo,lambda stage:None,None if word else bank,word)==(b'sample','')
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

            assert failure(urllib.request.Request(url+'/library',data=b'{}'))==403
            assert failure(urllib.request.Request(url+'/teach',data=b'empty'))==403
            assert failure(urllib.request.Request(url+'/',headers={'Origin':'https://example.invalid'}))==403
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
            assert not page.locator('article .spokenWarn').first.is_visible()
            page.locator('#matchTitle').click()
            assert '毛头' in page.locator('#matchList .conflictText').text_content()
            page.locator('#onlyConflict').click()
            assert page.locator('#matchList .conflict:visible').count()==1
            page.locator('#matchTitle').click()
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
            assert page.locator('article .spokenWarn').first.is_visible()
            assert not errors,errors
            if '--screens' in sys.argv:page.screenshot(path='qa-detail.png')
            page.locator('[data-filter=diff]').click()
            assert page.locator('article:visible').count()==2
            page.locator('[data-filter=important]').click()
            assert page.locator('article:visible').count()==1
            page.locator('article:visible').first.locator('select').select_option('R07 更准')
            page.locator('article:visible').first.get_by_text('查看听记').click()
            page.locator('article:visible textarea').fill('应为五块钱。')
            page.locator('article:visible input').fill('五块钱')
            with page.expect_download() as dd:page.locator('#export').click()
            path=base/'test.json';dd.value.save_as(path)
            data=json.loads(path.read_text('utf8'))
            assert data['notes'][1]['edit']=='应为五块钱。'
            assert data['notes'][1]['vote']=='R07 更准'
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

            page.locator('#matches summary').first.click()
            assert '已介入' in page.locator('#matchList').text_content()
            assert not list(root.glob('incoming-*'))
            page.goto(url)
            page.locator('#book').click()
            page.locator('#spelling').fill('无效')
            page.locator('#demoRef').select_option(index=1)
            ready(page,"reference?.name==='Grandfather.wav'")
            page.locator('#teach').click()
            page.locator('#alert').wait_for()
            assert '未通过' in page.locator('#alert').text_content()
            assert not compare.Library(root).read()['records']
            page.locator('#spelling').fill('爷爷')
            page.locator('#noteRef').fill('私密备注</script><img src=x onerror=alert(2)>')
            page.locator('#teach').click()
            page.locator('#wordNotice').wait_for()
            assert '已登记' in page.locator('#wordNotice').text_content()
            assert page.evaluate('document.body.scrollWidth<=390'),page.evaluate('document.body.scrollWidth')
            page.locator('#entries .listen').click()
            ready(page,"document.querySelector('#listenRef').currentTime>.05")
            page.locator('#entries .select').click()
            ready(page,"library.enabled.length===0&&library.records.length===1")
            page.locator('#modeRow [data-mode=personal]').click()
            ready(page,"library.mode==='personal'")
            assert '没有生效' in page.locator('#modeInfo').text_content()
            page.locator('#entries .select').click()
            ready(page,"library.enabled.length===1")
            page.locator('#spelling').fill('爷爷')
            page.locator('#refFile').set_input_files(demo)
            page.locator('#teach').click()
            ready(page,"library.enabled.length===1&&library.records.length===2")
            older=compare.Library(root).read()['records'][-1]['id']
            assert compare.Library(root).read()['enabled']!=[older]
            page.locator('#entries .select').last.click()
            ready(page,"library.enabled[0]===library.records[1].id")
            assert compare.Library(root).read()['enabled']==[older]
            if '--screens' in sys.argv:page.screenshot(path='qa-words.png',full_page=True)
            server.shutdown();server.server_close()
            server=compare.make_server(0,root,fake)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            url='http://'+server.localhost
            page.goto(url)
            ready(page,"library?.mode==='personal'&&library?.enabled.length===1")
            def compare_demo():
                page.locator('#sampleList button').first.click()
                page.locator('#start').click()
                page.locator('#cards article').first.wait_for()
                page.locator('#matchTitle').click()
                assert page.evaluate('document.body.scrollWidth<=390'),page.evaluate('document.body.scrollWidth')
                assert '私密备注' not in page.evaluate('JSON.stringify(entry)')
            compare_demo()
            assert not requests[-1]['factory'] and requests[-1]['entries'][0]['word']=='爷爷'
            assert '仅供回听' in page.locator('#matchList').text_content()
            assert '已介入' not in page.locator('#matchList').text_content()
            page.locator('.hitPlay').first.click()
            ready(page,"document.querySelector('#audio').currentTime>=1.99")
            page.locator('#back').click();page.locator('#book').click()
            page.locator('[data-mode=mixed]').click()
            ready(page,"library.mode==='mixed'")
            page.locator('#viewBank summary').click()
            page.locator('#factoryWords button').filter(has_text='帽子').click()
            ready(page,"library.disabled.includes('帽子')")
            page.locator('#goHome').click()
            compare_demo()
            assert requests[-1]['factory'] and requests[-1]['disabled']==['帽子'] and len(requests[-1]['entries'])==1
            page.locator('#back').click();page.locator('#book').click()
            page.locator('#factoryReset').click()
            ready(page,"library.mode==='factory'&&!library.disabled.length")
            page.locator('#goHome').click()
            compare_demo()
            assert requests[-1]==dict(factory=True,disabled=[],entries=[])
            page.locator('#reuse').click()
            ready(page,"chosen!==null")
            assert page.locator('#start').is_enabled()
            page.locator('#quick summary').click()
            page.locator('#oneClick button').first.click()
            page.locator('#cards article').first.wait_for()
            assert page.evaluate("entry.meta.name==='72081.wav'")
            assert requests[-1]==dict(factory=True,disabled=[],entries=[])
            assert page.evaluate('document.body.scrollWidth<=390')
            assert not list(root.glob('*/bank.json'))
            assert not list(root.glob('incoming-*'))
            assert not errors,errors
            print('PASS Edge UI, FFmpeg, transport, reports, replay, state reload, version switching, factory reset')
        except Exception:
            print('Browser errors',errors)
            print('Page alert',page.locator('#alert').text_content())
            raise
        finally:
            b.close();server.shutdown();server.server_close()
if __name__=='__main__':run()
