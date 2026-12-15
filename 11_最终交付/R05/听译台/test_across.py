"""Synthetic clips only. No remote communication or real archives."""
import tempfile
import json
import wave
from pathlib import Path
from unittest.mock import patch
from playwright.sync_api import sync_playwright
import across,listen,notes


def wavefile(file,amplitude,n=48000):
    with wave.open(str(file),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'))
        f.writeframes(bytes([amplitude,0])*n)


def report(name,audio=2,ref=1,span=None,meaning='样例',version='R05',items=None,complete=True):
    d=root/name;d.mkdir()
    wavefile(d/'audio.wav',audio)
    wavefile(d/'reference.wav',ref)
    defaults=[dict(reference_id='user',score=.1,manual_only=True,start=.1,end=.6)]
    arr=[dict(word='内置',score=100)]+(items if items is not None else defaults)
    (d/'result.json').write_text(json.dumps(dict(version=version,complete=complete,
            segments=[dict(hyp='句',notes=arr,start=0,end=3)])),'utf-8')
    r=dict(sha256=across.checksum(d/'reference.wav'),meaning=meaning,form='听记',seconds=3)
    if span is not None:r['span']=span
    meta=dict(reference=r,audio_sha256=across.checksum(d/'audio.wav'),result_sha256=across.checksum(d/'result.json'),
              name='音频 #'+name,run=name,seconds=3,elapsed=1)
    (d/'record.json').write_text(json.dumps(meta),'utf-8')
    return listen.render(d)


with tempfile.TemporaryDirectory() as temp:
    root=Path(temp).resolve()
    a=report('01 中文#',meaning='测试</script><script>alert(1)</script>')
    report('02',version='R05.1',items=[dict(reference_id='user',score=.22,manual_only=False,start=.1,end=.6),
        dict(reference_id='user',score=-1,manual_only=True,start=.12,end=.65),
        dict(reference_id='user',score=.14,start=.5,end=.8),
        dict(reference_id='user',score=10,start=10,end=11)])
    report('03',audio=3,complete=False)
    report('04',audio=1,items=[])
    report('05',ref=5)
    b=report('06',span=[.1,.6])
    report('07',span=[.1,.6])
    report('08',span=[.2,.6])
    corrupt=report('09')
    (corrupt.parent/'audio.wav').write_bytes(b'broken')
    page=across.render(root,a)
    d=across.gather(root,a.parent)
    assert len(d['runs'])==4 and len(d['groups'])==4 and d['unique_audio']==3
    assert d['groups'][0][0]['score']==.22 and len(d['groups'][0])==2
    assert d['invalid']==1 and d['skipped']==['09']
    assert len(across.gather(root,b.parent)['runs'])==2
    assert len(across.gather(root,b.parent)['groups'])==1
    try:across.render(root,corrupt)
    except ValueError:pass
    else:raise AssertionError('selected corrupted audio accepted')
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        tab=browser.new_page(viewport={'width':390,'height':844})
        errors=[];tab.set_default_timeout(4500)
        tab.on('pageerror',lambda e:errors.append(str(e)))
        tab.on('dialog',lambda d:(errors.append(d.message),d.dismiss()))
        tab.goto(page.as_uri())
        assert tab.locator('article').count()==4
        assert '0.2200' in tab.locator('article').first.inner_text()
        assert tab.evaluate('document.documentElement.scrollWidth<=390')
        tab.locator('#filter').select_option('changed')
        assert tab.locator('article').count()==1
        tab.locator('article details summary').click()
        assert tab.locator('article details a').count()==2
        with tab.expect_popup() as popped:
            tab.locator('article details a').last.click()
        other=popped.value
        other.wait_for_load_state()
        assert other.url==a.as_uri()
        other.close()
        for label in ['▶ 听这处','对照词音','前后各 2 秒']:
            tab.get_by_text(label,exact=True).click();tab.wait_for_timeout(320)
            assert tab.locator('#player').evaluate('x=>x.currentTime>.1&&!x.paused')
        tab.locator('#filter').select_option('manual')
        assert tab.locator('article').count()==2
        tab.goto(across.render(root,b).as_uri())
        tab.locator('#sample').click();tab.wait_for_timeout(900)
        assert tab.locator('#player').evaluate('x=>x.currentTime>=.6&&x.currentTime<.8&&x.paused')
        assert not errors,errors
        browser.close()
    export=root/'notes.json'
    export.write_text(json.dumps(dict(version=1,meta=json.loads((b.parent/'record.json').read_bytes()),
        items=[dict(start=0,end=2,meaning='人工')])),'utf-8')
    assert next(notes.collect([export]))['reference']['span']==[.1,.6]
    with patch.object(listen,'exchange',side_effect=RuntimeError('mock reached')):
        for n in (3199,3200):
            wavefile(root/'probe.wav',80,n)
            try:listen.process(a.parent/'audio.wav',root,root/'probe.wav','参考')
            except ValueError as exc:assert n==3199 and '0.2' in str(exc)
            except RuntimeError as exc:assert n==3200 and 'mock reached' in str(exc)
            else:raise AssertionError('missing boundary check')
    print('OFFLINE HISTORY, REFERENCE DURATION, NOTES PASS')
