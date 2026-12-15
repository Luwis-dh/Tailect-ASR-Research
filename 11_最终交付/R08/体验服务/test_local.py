"""Local smoke+regression tests. Use a generated tone, a mock inference peer and random ports.
No connection to AutoDL and no real microphone, vocabulary or historical audio.
"""
from __future__ import annotations
import argparse, array, base64, hashlib, json, math, os, re, shutil, sys, tempfile, threading, time, wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from urllib.parse import quote
from playwright.sync_api import sync_playwright
import compare

TEST_ROOT=compare.ARCHIVE/'独立测试'
SCREENS=TEST_ROOT/'screens'

def tone(path,seconds=5,freq=150,channels=1):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as f:
        f.setparams((channels,2,16000,0,'NONE','NONE'))
        samples=array.array('h')
        for i in range(round(16000*seconds)):
            value=int(3200*math.sin(2*math.pi*freq*i/16000)*math.cos(i/3500))
            samples.append(value)
            if channels==2:samples.append(-value)
        f.writeframes(samples.tobytes())

class MockPeer:
    def __init__(self):
        self.requests=[]
        self.release='R08-MOCK-01'
        self.policy='17'*32
        self.expanded=False
        self.wait=threading.Event()
        self.wait.set()
    def __call__(self,wav,update,bank=None,word=''):
        assert 'incoming-' in str(wav) and wav.name=='audio.wav'
        assert TEST_ROOT in wav.resolve().parents
        update('gpu')
        assert self.wait.wait(15)
        time.sleep(.08)
        if word:
            assert bank is None
            self.requests.append(dict(word=word))
            if word=='无效':return b'{"rejected":"sample rejected"}',''
            return compare.emit_json(dict(entry=dict(word=word,format='mock',sample='synthetic',version=8))).encode(),''
        assert bank
        config=json.loads(bank.read_bytes())
        assert set(config)=={'factory','disabled','entries'}
        assert '私密备注' not in bank.read_text('utf8')
        assert '本机私有备注' not in bank.read_text('utf8') and '登记原话' not in bank.read_text('utf8')
        assert all(set(r)=={'word','format','sample','version'} for r in config['entries'])
        self.requests.append(config)
        use=config['factory'] and '帽子' not in config['disabled']
        tests=config['entries']
        old='这个毛头，'
        middle='这个帽子，' if use else old
        new=middle if not tests else '这个'+tests[0]['word']+'，'
        v7=[];v8=[]
        if use:
            base=dict(word='帽子',start=.28,end=1.12,score=.781,used=True,reason='近音分歧，请对照 V5.1 的「毛头」')
            v7.append(base.copy())
            v8.append(dict(**base,source='模拟声学定位',alternative='毛头',state='写入'))
        if tests:
            v8.append(dict(word=tests[0]['word'],start=2,end=2.3,score=.413,used=False,state='待听',source='模拟线索'))
        if self.expanded:
            for i,w in enumerate(('爸爸','姐姐','今年','去年','味道','今天','热水','苹果','肚子','相亲','老鼠','太阳')):
                if not config['factory'] or w in config['disabled']:continue
                v8.append(dict(word=w,start=.36+.21*i,end=.73+.21*i,score=.998,used=False,state='待听',
                    source='整句竞争',reason='仅作文字候选，登记音弱。示范音不支持，整句差 -3.2，只看文字差 -1.1',
                    alternative='别的说法'))
            if tests:
                v8.append(dict(word=tests[0]['word'],start=.55,end=1.18,score=.998,used=False,state='原稿已有',
                    reason='原稿已有字样，定位按原稿对齐。登记音在此处支持弱，请听上下文',source='原文对齐'))
                v8.append(dict(word=tests[0]['word'],start=2.72,end=3.13,score=.618,used=False,state='待听',
                    reason='有相似的连续声音，整句没有足够依据，保留原话',source='只按登记音'))
                v8.append(dict(word=tests[0]['word'],start=3.9,end=4.55,score=.225,used=False,state='保持原稿',
                    reason='相近候选，保留原话。声音强，整句差 -1.7，只看文字差 0.1',source='整句竞争',alternative='回家'))
                if len(tests)>1:
                    v8.append(dict(word=tests[1]['word'],start=3.8,end=4.8,score=.828,used=True,state='写入',
                        reason='整句与相邻声音支持。声音有限',source='补入原稿空隙'))
            v8.sort(key=lambda h:h['start'])
        result=dict(version='R08 模拟',hits=v8,r07_hits=v7,complete=True,elapsed=2.8,old_sec=.29,r07_sec=.31,new_sec=.37,
            old_calls=2,r07_calls=1,new_calls=1,old_decodes=2,r07_decodes=1,new_decodes=1,peak_mib=8640,
            segments=[dict(start=0,end=1.3,old_hyp=old,r07_hyp=middle,hyp=new),
                      dict(start=1.3,end=2.4,old_hyp='还差两块钱。',r07_hyp='还差五块钱。',hyp='还差五块钱。'),
                      dict(start=2.4,end=3.6,old_hyp='好啊。',r07_hyp='好啊，',hyp='好啊！'),
                      dict(start=3.6,end=5,old_hyp='一起回家。',r07_hyp='一起回家。',hyp='一起回家。')])
        if self.release:result.update(release=self.release,policy_sha256=self.policy)
        return compare.emit_json(result).encode(),''

@contextmanager
def mock_desk(root,peer):
    with patch.object(compare,'ad',side_effect=AssertionError('Remote transport must not be used')):
        app=compare.make_server(0,root,peer)
        th=threading.Thread(target=app.serve_forever,daemon=True)
        th.start()
        try:yield 'http://'+app.localhost,app
        finally:
            peer.wait.set()
            app.shutdown()
            app.server_close()
            th.join(timeout=5)

def ready(page,expr,timeout=8000):
    try:page.wait_for_function('() => !!('+expr+')',timeout=timeout)
    except Exception:
        print('Expected',expr,'alert:',page.locator('#alert').text_content())
        raise

def prepare(base):
    root=base/'R08'
    demos=root/'实测原声'
    demo=base/'R05'/'实测原声'/'72081.wav'
    tone(demo)
    tone(base/'R06'/'实测原声'/'Grandfather.wav',seconds=1.8)
    tone(base/'R07'/'实测原声'/'Summer.wav',seconds=5)
    tone(base/'R07'/'实测原声'/'Grandmother.wav',seconds=1.2)
    for i in range(1,8):tone(base/'R06'/'实测原声'/f'B{i:02d}.wav')
    tone(demos/'Pomelo1.wav')
    tone(demos/'BadHash.wav')
    manifest=[
        dict(name='Pomelo1.wav',scene='新录音示例',sha256=compare.sha((demos/'Pomelo1.wav').read_bytes())),
        dict(name='BadHash.wav',scene='不可出现',sha256='0'*64),
        dict(name='../72081.wav',scene='不可出现'),
    ]
    compare.dump(demos/'samples.json',manifest)
    return root,demo

def transport(base,demo):
    calls=[]
    def wrapper(mode,*args,stage=None):
        if mode=='run':return f'{compare.HOST}\n{compare.BASE}\n'.encode()
        assert mode=='script'
        script=Path(args[0]).read_text('ascii')
        calls.append(script)
        assert ('python -B R08/register8.py "$d/input.wav" "$d/output.json"' in script)==bool(word)
        assert ('python -B R08/compare8.py "$d/input.wav" "$d/output.json" "$d/bank.json"' in script)==(not word)
        files=re.findall("<<'END_R08_AUDIO'\n(.*?)\nEND_R08_AUDIO",script,re.DOTALL)
        assert len(files)==1+int(not word)
        assert base64.b64decode(files[0])==demo.read_bytes()
        assert compare.sha(demo.read_bytes()) in script
        assert 'trap clean_request EXIT' in script
        if word:assert base64.b64encode(word.encode()).decode() in script
        else:assert base64.b64decode(files[1])==b'{}'
        assert 'ref_note' not in script and demo.name not in script
        return f'R08RESULT {compare.sha(b"sample")}\nc2FtcGxl\nR08DONE\n'.encode()
    bank=base/'bank.json';bank.write_bytes(b'{}')
    for word in ['', '手指']:
        with patch.object(compare,'ad',wrapper):
            assert compare.exchange(demo,lambda stage:None,None if word else bank,word)==(b'sample','')
    assert len(calls)==2
    with patch.object(compare,'ad',return_value=b'wrong host') as bad:
        try:compare.exchange(demo,lambda stage:None,bank)
        except compare.UserError:pass
        else:raise AssertionError('unexpected instance accepted')
        assert bad.call_count==1
    stereo=base/'anti-phase.wav'
    tone(stereo,channels=2)
    opts={}
    assert compare.decode(stereo,base/'mono.wav',opts)==5
    assert opts.get('channel')==1 and max(compare.peaks(base/'mono.wav'))>1000
    print('PASS isolated mock transport, instance identity and exact upload, FFmpeg antiphase recovery')

def response(url,path,data=None,headers=None,code=200):
    try:
        with urlopen(Request(url+path,data=data,headers=headers or {}),timeout=5) as res:
            assert res.status==code,(res.status,code)
            return res.read()
    except HTTPError as exc:
        assert exc.code==code,(exc.code,code,path,exc.read())
        return b''

def assert_private(url):
    response(url,'/index',code=403)
    response(url,'/',headers={'Host':'example.invalid'},code=403)
    response(url,'/',headers={'Origin':'https://example.invalid'},code=403)
    for path in ['/review','/ledger','/cancel','/run','/teach','/library','/stop']:
        response(url,path,b'{}',code=403)

def queue(url,app,root,demo,peer):
    token=json.loads(re.search(rb'const init=(.*?);\n',response(url,'/'))[1])['token']
    h={'X-Session':token,'X-Library':'0'}
    def read():return json.loads(response(url,'/status',headers=h))
    def post(extra=None,code=202):
        result=response(url,'/run',demo.read_bytes(),dict(h,**(extra or {})),code)
        return json.loads(result)['id'] if result else None
    post({'X-Word':quote('提示')},409)
    post({'X-Library':'9'},409)
    peer.wait.clear()
    first=post()
    for _ in range(100):
        if read()['phase']=='gpu':break
        time.sleep(.03)
    assert read()['phase']=='gpu'
    waiting=[post() for _ in range(3)]
    assert [j['id'] for j in read()['queued']]==waiting
    post(code=409)
    response(url,'/library',b'{"rev":0,"op":"reset"}',h,409)
    response(url,'/teach',demo.read_bytes(),dict(h,**{'X-Word':quote('示范')}),409)
    response(url,'/cancel',json.dumps({'id':first}).encode(),h,409)
    response(url,'/stop',b'',{'X-Control':app.control},409)
    response(url,'/cancel',json.dumps({'id':waiting[1]}).encode(),h)
    peer.wait.set()
    for _ in range(100):
        if not read()['busy']:break
        time.sleep(.1)
    jobs=read()['recent']
    assert not read()['busy'] and len(jobs)==4,jobs
    assert [j['id'] for j in reversed(jobs) if j['phase']=='done']==[first,waiting[0],waiting[2]],jobs
    assert len(peer.requests)==3 and not (root/waiting[1]).exists()
    assert not list(root.glob('incoming-*'))
    print('PASS FIFO capacity, queued cancellation, active request safety, state revision and loopback controls')

def boundary(base):
    """Integrity checks stay inside the temporary test archive."""
    root,demo=prepare(base)
    worker=compare.Desk(root,MockPeer())
    ident='20261215_190000_123456789abc'
    report_dir=root/ident
    report_dir.mkdir()
    (report_dir/'source.bin').write_bytes(demo.read_bytes())
    compare.process(report_dir,'file.wav',lambda stage:None,worker.remote,worker.library)
    def expect_error(fn):
        try:fn()
        except (compare.UserError,ValueError):return
        raise AssertionError('Expected failed validation')
    current=worker.read_report(ident)
    first=current['rows'][0]
    assert first['kind']=='change'
    m=current['meta']
    assert m['pcm_sha256']==compare.pcm_sha(demo)
    raw=json.loads((report_dir/'result.json').read_bytes())
    assert m['release']==current['release']=='R08-MOCK-01'
    assert m['policy_sha256']==current['policy_sha256']=='17'*32
    legacy={key:value for key,value in raw.items() if key not in ('release','policy_sha256')}
    old_meta={key:value for key,value in m.items() if key not in ('release','policy_sha256')}
    legacy_bytes=compare.emit_json(legacy).encode()
    old_report=compare.report(dict(old_meta,result_sha256=compare.sha(legacy_bytes)),legacy_bytes)
    assert not old_report['release'] and not old_report['policy_sha256']
    expect_error(lambda:compare.report(dict(m,release='WRONG'),(report_dir/'result.json').read_bytes()))
    invalid=[
        {**raw,'release':'模型'},
        {**raw,'policy_sha256':'af'},
        {**raw,'hits':[dict(raw['hits'][0],word='不存在')]},
        {**raw,'r07_hits':[dict(raw['r07_hits'][0],score=-1)]},
        {**raw,'segments':[dict(raw['segments'][0],start=-.1)]},
        {**raw,'hits':[dict(raw['hits'][0],end=51)]},
    ]
    for item in invalid:
        blob=compare.emit_json(item).encode()
        expect_error(lambda:compare.report(dict(m,result_sha256=compare.sha(blob)),blob))
    expect_error(lambda:compare.report(m,b'{}'))
    old_audio=(report_dir/'audio.wav').read_bytes()
    (report_dir/'audio.wav').write_bytes(b'broken')
    expect_error(lambda:worker.read_report(ident,'audio'))
    (report_dir/'audio.wav').write_bytes(old_audio)
    expect_error(lambda:compare.parent_of_capture(root,ident+'/0/30000',demo))
    data={k:m[k] for k in ('run','audio_sha256','result_sha256')}
    data.update(rev=0,notes=[dict(start=r['start'],end=r['end'],**dict.fromkeys(
       [*compare.RATINGS,*compare.NOTE_FIELDS],'')) for r in current['rows']])
    data['notes'][0].update(word='帽子',edit='原先的听记',person='换人')
    saved=worker.save_review(data)
    assert saved['rev']==1
    expect_error(lambda:worker.save_review(data))
    saved['notes'][0]['edit']='更新后的听记'
    assert worker.save_review(saved)['rev']==2
    assert json.loads((report_dir/'听记-1.json').read_bytes())['notes'][0]['edit']=='原先的听记'
    assert worker.ledger()['rows'][0]['edit']=='更新后的听记'
    (report_dir/'听记.json').write_bytes(b'not JSON')
    assert worker.read_report(ident)['review_error']
    expect_error(lambda:worker.save_review(saved))
    assert worker.ledger()['missing']==1
    assert not list(root.glob('*/bank.json'))
    # The maximum active size is by unique word. Replacing an active version
    # does not consume an additional slot.
    lib=worker.library
    state=lib.read()
    for i in range(compare.MAX_WORDS+1):
        rid='20261215_195500_'+f'{i:012x}'
        state['records'].append(dict(id=rid,word='词'+str(i)))
        if i<compare.MAX_WORDS:lib.select(state,rid,True)
    expect_error(lambda:lib.select(state,state['records'][-1]['id'],True))
    # select acts on an ephemeral copy. No unsaved changes reach the real index.
    assert not lib.read()['records']
    ids=state['enabled'][:compare.MAX_WORDS]
    state['enabled']=ids
    state['records'][-1]['word']=state['records'][0]['word']
    lib.select(state,state['records'][-1]['id'],True)
    assert len(state['enabled'])==compare.MAX_WORDS and state['records'][0]['id'] not in state['enabled']
    # FFmpeg must reject overlong demonstrations before calling the peer.
    too_long=base/'long.wav'
    tone(too_long,10.2)
    expect_error(lambda:compare.decode(too_long,base/'long_out.wav',reference=True))
    print('PASS identity, malformed reports, audio and excerpt fingerprints, annotation revision and corrupt sidecar isolation, enrollment capacity, length bounds')

def long_wav(base):
    """Probe the documented local duration cap without GPU or generated speech."""
    base.mkdir(parents=True)
    for n in (1800,1801):
        source=base/f'long-{n}.wav'
        out=base/f'normalized-{n}.wav'
        block=b'\0'*32000
        with wave.open(str(source),'wb') as f:
            f.setparams((1,2,16000,0,'NONE','NONE'))
            for _ in range(n):f.writeframesraw(block)
        if n==1800:
            assert compare.decode(source,out)==1800
            assert compare.pcm_sha(source)==compare.pcm_sha(out)
            assert len(compare.peaks(out))==460
        else:
            try:compare.decode(source,out)
            except ValueError as exc:assert '30 分钟' in str(exc)
            else:raise AssertionError('duration limit ignored')
    print('PASS local FFmpeg 1800 s exact PCM, waveform peaks and rejection at 1801 s')

def screen(page,name,enabled):
    if enabled:
        SCREENS.mkdir(parents=True,exist_ok=True)
        page.screenshot(path=SCREENS/(name+'.png'),full_page=True)
def width(page,w):
    page.set_viewport_size({'width':w,'height':844})
    page.wait_for_timeout(80)
    size=page.evaluate('document.documentElement.scrollWidth')
    assert size<=w,(w,size,page.evaluate("[...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+1).map(n=>[n.tagName,n.id,n.className,n.getBoundingClientRect().right]).slice(0,5)"))

def smoke(base,pw,shots,short=False):
    root,demo=prepare(base)
    peer=MockPeer()
    browser=pw.chromium.launch(channel='msedge',headless=True,args=['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'])
    page=browser.new_page(viewport={'width':1376,'height':900},accept_downloads=True)
    page.set_default_timeout(6000)
    errors=[];external=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('dialog',lambda e:(errors.append(e.message),e.dismiss()))
    def restrict(route):
        if re.match(r'^(http://127\.0\.0\.1:\d+/|file:|blob:|data:)',route.request.url):route.continue_()
        else:external.append(route.request.url);route.abort()
    page.route('**/*',restrict)
    L=page.locator
    try:
        with mock_desk(root,peer) as (url,app):
            assert_private(url)
            page.goto(url)
            L('#sampleList button').first.wait_for()
            assert '不可出现' not in L('#oneClick').text_content()
            screen(page,'home',shots)
            for w in (320,390,768,910,1150,1376):
                width(page,w)
                if w==390:screen(page,'mobile',shots)
            if short:return
            L('#sampleList button').first.click()
            ready(page,"document.querySelector('#localPlayer').currentTime>.05")
            L('#clear').click()
            L('#file').set_input_files(dict(name='语音</script><script>alert(2)</script>.wav',mimeType='audio/wav',buffer=demo.read_bytes()))
            L('#start').click()
            L('#progress').wait_for()
            L('#cards article').first.wait_for()
            assert L('article').count()==4
            assert not L('article .pair').first.is_visible()
            assert not L('article .spokenWarn').first.is_visible()
            L('#matchTitle').click()
            assert '毛头' in L('#matchList .conflictText').text_content()
            assert '模拟声学定位' in L('#matchList').text_content()
            L('#onlyConflict').click()
            assert L('#matchList .conflict:visible').count()==1
            L('[data-engine=R07]').click()
            assert '模拟声学定位' not in L('#matchList').text_content()
            L('[data-engine=R08]').click()
            L('#matchTitle').click()
            L('article .segtime').first.click()
            ready(page,"document.querySelector('#audio').currentTime>.15")
            assert '编码 2 次' in L('#stats').text_content()
            L('#loopShow').click();L('#repeat').click()
            page.wait_for_timeout(1740)
            ready(page,"audio.currentTime<1.3&&!audio.paused")
            L('#repeat').click();L('#loopShow').click()
            L('#hide').click()
            assert L('article .new mark').first.text_content()=='帽子'
            assert L('article .spokenWarn').first.is_visible()
            assert not errors,errors
            screen(page,'detail',shots)
            L('[data-filter=diff]').click()
            assert L('article:visible').count()==2
            L('[data-filter=important]').click()
            assert L('article:visible').count()==1
            L('article:visible .foot select,article:visible select[aria-label="哪一版意思更准"]').first.select_option('R08 更准')
            L('article:visible').first.get_by_text('查看听记').click()
            L('article:visible textarea').fill('应为五块钱。')
            L('article:visible input').first.fill('五块钱')
            L('article:visible .notegrid select').nth(0).select_option('换人')
            L('article:visible .notegrid select').nth(1).select_option('自然对话')
            L('article:visible .notegrid select').nth(2).select_option('说了这个词')
            L('article:visible .notegrid select').nth(3).select_option('意思正确')
            L('#storeReview').click()
            ready(page,'reviewRev===1&&!draft')
            with page.expect_download() as out:L('#export').click()
            path=base/'test.json';out.value.save_as(path)
            data=json.loads(path.read_text('utf8'))
            assert data['notes'][1]['edit']=='应为五块钱。'
            assert data['notes'][1]['vote']=='R08 更准'
            assert data['notes'][1]['heard']=='说了这个词'
            L('#back').click();L('#library').click()
            L('#historyList button').first.click()
            L('article').first.wait_for()
            ready(page,'reviewRev===1')
            L('#notesIn').set_input_files(path)
            ready(page,"document.querySelector('#reviewNote').textContent.includes('已导入')")
            L('[data-filter=notes]').click()
            assert L('article:visible textarea').input_value()=='应为五块钱。'
            L('#transcript summary').click()
            for key in ('old_hyp','r07_hyp','hyp'):
                L('#which').select_option(key)
                with page.expect_download() as out:L('#srt').click()
                out.value.save_as(base/(key+'.srt'))
                assert '00:00:01,300' in (base/(key+'.srt')).read_text('utf8')
            L('#hide').click()
            for w in (320,390,768,910,1150):
                width(page,w)
                if w==390:screen(page,'notes',shots)
            L('#back').click()
            L('#file').set_input_files(dict(name='bad.wav',mimeType='audio/wav',buffer=b'broken'))
            L('#start').click();L('#alert').wait_for()
            assert '解码' in L('#alert').text_content()
            report=next(root.glob('20*/回听.html'))
            page.goto(report.as_uri())
            assert not L('#home').is_visible()
            L('article .segtime').first.click()
            ready(page,"audio.currentTime>.08")
            L('#matchTitle').click()
            assert '写入' in L('#matchList').text_content()
            assert not list(root.glob('incoming-*'))
            assert not errors,errors
            page.goto(url);L('#book').click()
            L('#ledger summary').click()
            ready(page,"document.querySelector('#ledgerRows').textContent.includes('五块钱')")
            L('#ledger summary').click()
            L('#spelling').fill('无效')
            L('#demoRef').select_option(index=1)
            ready(page,"reference?.name==='Grandfather.wav'")
            L('#teach').click();L('#alert').wait_for()
            assert '未通过' in L('#alert').text_content()
            assert not compare.Library(root).read()['records']
            L('#spelling').fill('爷爷')
            L('#noteRef').fill('私密备注</script><img src=x onerror=alert(2)>')
            L('#teach').click();L('#wordNotice').wait_for()
            assert '已登记' in L('#wordNotice').text_content()
            L('#entries .listen').click();ready(page,'listenRef.currentTime>.05')
            L('#entries .select').click()
            ready(page,"library.enabled.length===0&&library.records.length===1")
            L('#modeRow [data-mode=personal]').click();ready(page,"library.mode==='personal'")
            assert '没有生效' in L('#modeInfo').text_content()
            L('#entries .select').click();ready(page,"library.enabled.length===1")
            L('#entries .reteach').click();assert L('#spelling').input_value()=='爷爷'
            L('#refFile').set_input_files(demo)
            L('#teach').click();ready(page,"library.enabled.length===1&&library.records.length===2")
            older=compare.Library(root).read()['records'][-1]['id']
            assert compare.Library(root).read()['enabled']!=[older]
            L('#entries .select').last.click();ready(page,"library.enabled[0]===library.records[1].id")
            assert compare.Library(root).read()['enabled']==[older]
            L('#viewBank summary').click()
            for w in (320,390,768,910,1376):
                width(page,w)
                if w==1376:screen(page,'words',shots)
            L('#mic').click()
            ready(page,"recorder?.state==='recording'")
            page.wait_for_timeout(400);L('#mic').click()
            ready(page,"reference?.name.startsWith('我的录音')&&!capturing")
            assert page.evaluate("micStream===null")
            L('#dropRef').click()
        with mock_desk(root,peer) as (url,app):
            page.goto(url)
            ready(page,"library?.mode==='personal'&&library?.enabled.length===1")
            def compare_demo():
                L('#sampleList button').first.click()
                L('#start').click();L('#cards article').first.wait_for();L('#matchTitle').click()
                assert '私密备注' not in page.evaluate('JSON.stringify(entry)')
            compare_demo()
            assert not peer.requests[-1]['factory'] and peer.requests[-1]['entries'][0]['word']=='爷爷'
            assert '待听' in L('#matchList').text_content()
            assert '写入' not in L('#matchList').text_content()
            L('#listenFirstHits').uncheck()
            L('.hitRef').first.click()
            ready(page,"document.querySelector('#trainingClip').currentTime>.03")
            L('.hitPlay').first.click()
            ready(page,'audio.currentTime>=1.99')
            L('#repeatCompare summary').click();L('#repeatChoice').select_option(index=1)
            ready(page,"document.querySelectorAll('.repeatItem').length===4")
            assert '启用 爷爷' in L('#bankDiff').text_content()
            L('#loopShow').click();L('#clip').click()
            ready(page,"reference?.name==='选段.wav'&&origin")
            L('#spelling').fill('爷爷');L('#teach').click()
            ready(page,"library?.records.length===3")
            assert compare.Library(root).read()['records'][0]['parent_pcm']
            L('[data-mode=mixed]').click();ready(page,"library.mode==='mixed'")
            if not L('#factoryWords').is_visible():L('#viewBank summary').click()
            L('#factoryWords button').filter(has_text='帽子').click();ready(page,"library.disabled.includes('帽子')")
            L('#goHome').click();compare_demo()
            assert peer.requests[-1]['factory'] and peer.requests[-1]['disabled']==['帽子'] and len(peer.requests[-1]['entries'])==1
            assert '同源' in L('#warning').text_content()
            L('#back').click();L('#book').click();L('#factoryReset').click();ready(page,"library.mode==='factory'&&!library.disabled.length")
            L('#goHome').click();compare_demo()
            assert peer.requests[-1]==dict(factory=True,disabled=[],entries=[])
            L('#reuse').click();ready(page,'chosen!==null')
            assert L('#start').is_enabled()
            L('[data-kind=scene]').click();L('#oneClick button').first.click()
            L('#cards article').first.wait_for();assert page.evaluate("entry.meta.name==='Pomelo1.wav'")
            assert peer.requests[-1]==dict(factory=True,disabled=[],entries=[])
            # Queue a second job, cancel while wholly local, and keep the first.
            L('#back').click()
            peer.wait.clear()
            prior=len(peer.requests)
            L('#file').set_input_files(demo);L('#start').click()
            ready(page,"status.phase==='gpu'")
            L('#file').set_input_files(demo);L('#start').click()
            ready(page,'status.queued.length===1')
            L('#pending button').first.click()
            ready(page,"status.queued.length===0&&status.recent.some(row=>row.phase==='cancelled')")
            peer.wait.set()
            ready(page,'!status.busy&&watched.size===0')
            assert len(peer.requests)==prior+1
            assert not list(root.glob('*/bank.json'))
            assert not list(root.glob('incoming-*'))
            assert not errors,errors
            assert not external,external
            print('PASS Edge upload, audio, three versions, uncertainty, blind listening, replay, structured reviews, exact clip source, ledger, SRT export, offline, restart, version rollback, mock media and mobile')
    except Exception:
        print('Page errors',errors)
        print('Page URL',page.url)
        if L('#alert').count():print('Page alert',L('#alert').text_content())
        screen(page,'failure',True)
        raise
    finally:browser.close()

def mock_live(base,pw):
    """Check the exact live-test driver without a network transport or real recordings."""
    import test_live
    root,demo=prepare(base)
    peer=MockPeer()
    browser=pw.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':390,'height':844})
    page.set_default_timeout(12000)
    try:
        with patch.object(compare,'ad',side_effect=AssertionError('Unexpected remote transport')):
            with test_live.endpoint(root,remote=peer) as url:
                registration=test_live.teach(page,url,base/'R07'/'实测原声'/'Grandmother.wav','奶奶',root)
                assert registration['kind']=='register'
            with test_live.endpoint(root,remote=peer) as url:
                row=test_live.check(page,url,demo,root,'mixed')
                assert row['mode']=='mixed' and row['private']==1 and row['factory']==64
                assert row['complete'] and row['online'] and row['offline']
                assert row['glosses']==row['gloss_online']==row['gloss_offline']==1
            assert '本机私有备注' in (root/row['id']/'record.json').read_text('utf8')
            assert '本机私有备注' in (root/row['id']/'回听.html').read_text('utf8')
            backup=base/'copy'
            backup.mkdir()
            test_live.copy_report(root/row['id'],backup)
            assert sorted(f.name for f in (backup/row['id']).iterdir())==sorted(['audio.wav','回听.html','result.json','record.json'])
            for name in ('audio.wav','result.json'):
                assert (root/row['id']/name).read_bytes()==(backup/row['id']/name).read_bytes()
            for name in ('record.json','回听.html'):
                assert '本机私有备注' not in (backup/row['id']/name).read_text('utf8')
            with test_live.endpoint(backup,remote=peer) as url:
                page.goto(url+'#report='+row['id'])
                audit=test_live.inspect_report(page,backup/row['id'])
                assert audit['pcm_hash']==row['pcm_hash']
                assert audit['glosses']==audit['gloss_online']==audit['gloss_offline']==0
                assert len(peer.requests)==2
            print('PASS live browser driver with mock inference, restart, copy verification and read-only reopen')
    finally:browser.close()

def evidence_test(base,pw,shots):
    """Many weak alternatives, a strong acoustic hint, a stale profile and a clean retest."""
    root,demo=prepare(base)
    peer=MockPeer();peer.expanded=True;peer.release=None
    browser=pw.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1376,'height':900})
    page.set_default_timeout(9000)
    L=page.locator
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    try:
        with mock_desk(root,peer) as (url,app):
            page.goto(url)
            L('#file').set_input_files(demo);L('#start').click()
            L('#cards article').first.wait_for()
            first=page.evaluate('entry.meta.run')
            assert '未记录' in L('#stats').text_content()
            assert not L('#repeatCompare').is_visible()
            L('#changeAndTry').click();L('#retestBar').wait_for()
            assert len(peer.requests)==1
            for index,word in enumerate(('爷爷','奶奶')):
                L('#spelling').fill(word)
                L('#refFile').set_input_files(base/('R06' if index==0 else 'R07')/'实测原声'/('Grandfather.wav' if index==0 else 'Grandmother.wav'))
                L('#teach').click()
                ready(page,'library.records.length==='+str(index+1)+'&&!status.busy')
            assert '个人 2' in L('#retestSettings').text_content()
            assert len(peer.requests)==3
            peer.release='R08-MOCK-02'
            L('#retestNow').click()
            ready(page,"entry?.release==='R08-MOCK-02'")
            assert len(peer.requests)==4
            assert '17'*32 in L('#stats').text_content()
            assert L('#repeatCompare').is_visible()
            L('#matchTitle').click()
            assert L('#matchList .hit').count()>=18
            assert L('#matchList .evidence:visible').count()==0
            L('#recentWord').click()
            assert L('#matchList .hit').count()==4
            assert '奶奶' not in L('#hitExplain').text_content()
            L('#audioOnly').click()
            assert L('#matchList .hit').count()==1
            L('#matchList .hitPlay').first.click()
            ready(page,'audio.currentTime>2.7')
            assert L('#matchList .evidence:visible').count()==0
            L('#matchList .revealHit').first.click()
            assert '仅有相似音段' in L('#matchList .evidence:visible').text_content()
            assert '奶奶' in L('#matchList .evidence:visible').text_content()
            L('#matchList .revealHit').click()
            assert L('#matchList .evidence:visible').count()==0
            L('#listenFirstHits').uncheck()
            assert '奶奶' in L('#hitExplain').text_content()
            L('#onlyConflict').click()
            assert L('#matchList .hit').count()==1
            assert '登记音支持强' in L('#matchList .hit').text_content()
            assert '0.2250' in L('#matchList .hit').text_content()
            assert '不能当成正确率' in L('.scoreNote').text_content()
            L('#allPersonal').click()
            L('#writtenOnly').click()
            assert L('#matchList .hit').count()==1
            assert '爷爷' in L('#matchList .hit').text_content()
            assert '登记音支持有限' in L('#matchList .hit').text_content()
            L('#resetHits').click()
            L('#hitSearch').fill('爸爸')
            assert '登记音不支持' in L('#matchList .hit').text_content()
            assert '0.9980' in L('#matchList .hit').text_content()
            L('#resetHits').click()
            L('#recentWord').click()
            L('[data-engine=R07]').click()
            assert L('#hitsEmpty').is_visible()
            L('[data-engine=R08]').click()
            for w in (320,390,768,1160,1376):
                width(page,w)
                if w in (390,1376):screen(page,'evidence'+str(w),shots)
            L('#matchTitle').click()
            L('#repeatCompare summary').click()
            ready(page,'prior?.meta?.run==='+json.dumps(first))
            assert '发布信息缺失' in L('#releaseDiff').text_content()
            assert L('#repeatWord').input_value()=='奶奶'
            assert '未启用' in L('#repeatSummary').text_content()
            assert '个人词' in L('#repeatSummary').text_content()
            L('#repeatChanged').check()
            L('#repeatWord').select_option('爷爷')
            assert '爷爷' in L('#repeatSummary').text_content()
            assert L('.repeatItem:visible').count()==1
            for w in (320,390,1376):width(page,w)
            screen(page,'repeat',shots)
            L('#repeatCompare summary').click()
            L('#hide').click()
            L('.spokenWarn button').first.click()
            assert '第 1 段' in L('#term').text_content()
            assert L('#onlyConflict').get_attribute('aria-pressed')=='true'
            assert L('#matchList .hit:not(.conflict)').count()==0
            current=page.evaluate('entry.meta.run')
            L('#changeAndTry').click()
            L('#modeRow [data-mode=factory]').click()
            ready(page,"library.mode==='factory'&&!editing")
            peer.policy='ff'*32
            L('#retestNow').click()
            ready(page,'entry?.policy_sha256==='+json.dumps('ff'*32))
            L('#repeatCompare summary').click()
            ready(page,'prior?.meta?.run==='+json.dumps(current))
            assert '版本或策略不同' in L('#releaseDiff').text_content()
            assert '启用' in L('#repeatSummary').text_content()
            assert 'ff'*32 in L('#stats').text_content()
            assert len(peer.requests)==5
            assert peer.requests[-1]['entries']==[]
            page.goto((root/current/'回听.html').as_uri())
            assert 'R08-MOCK-02' in L('#stats').text_content()
            L('#matchTitle').click();L('#recentWord').click();L('#audioOnly').click()
            assert L('.hitPlay').count()==1 and L('.evidence:visible').count()==0
            assert L('#changeAndTry').is_hidden() and L('#repeatCompare').is_hidden()
            assert not errors,errors
            print('PASS blind candidate clips, bank + source filters, explicit acoustic support independent of score, direct retest, historical and changed policy hashes')
    except Exception:
        print('Page errors',errors)
        if L('#alert').count():print('Page alert',L('#alert').text_content())
        screen(page,'filter-failure',True)
        raise
    finally:browser.close()

def ledger_test(base,pw,shots):
    """Local review aggregation from authentic archive schemas and invented labels."""
    root,_=prepare(base/'incoming-ledger')
    peer=MockPeer()
    worker=compare.Desk(root,peer)
    counter=0
    def submit(freq,word='',clip=''):
        nonlocal counter
        counter+=1
        run='20261216_010000_'+f'{counter:012x}'
        folder=root/run
        tone(folder/'source.bin',.5 if clip else 5,freq)
        compare.process(folder,'更名复测'+str(counter)+'.wav',lambda stage:None,peer,worker.library,
                        word=word,note='私密备注',clip=clip)
        return run
    def review(run,*specs):
        result=worker.read_report(run)
        data={k:result['meta'][k] for k in ('run','audio_sha256','result_sha256')}
        data.update(rev=0,notes=[dict(start=r['start'],end=r['end'],**dict.fromkeys(
            [*compare.RATINGS,*compare.NOTE_FIELDS],'')) for r in result['rows']])
        for n,values in zip(data['notes'],specs):
            n.update(zip(('word','person','scene','heard','meaning'),values))
            n.update(edit='本机私密听记',dialect='近音自报</script><img src=x onerror=alert(1)>' if not n['person'] else '重听这句，留意近音。')
        worker.save_review(data)
    right=('帽子','换人','自然对话','说了这个词','意思正确')
    wrong=('帽子','换人','自然对话','近音异义','意思有误')
    peer.release=None
    review(submit(160),right,('汗巾',))
    peer.release='R08-MOCK-01'
    one=submit(190,'帽子')
    review(submit(190),right)  # Same PCM as the enrolled voice despite the contradictory user label.
    source=submit(170)
    review(source,right,wrong,('帽子',),('帽子','身份不明','来源不明','听不清','无法判断'))
    peer.policy='a1'*32
    review(submit(170),right,wrong)
    review(submit(180),('帽子','同人重说','新句','近音异义','意思正确'))
    review(submit(200),('帽子','原声复放','孤词','说了这个词','意思正确'))
    review(submit(200),right)  # Subjective replay exclusion extends to the renamed copy.
    two=submit(170,'帽子',source+'/0/8000')
    review(submit(170),right)  # Captured clip and full parent are a known shared source.
    review(submit(180),('帽子','换人','自然对话','说了这个词','漏掉'))
    empty=submit(210,'海潮')
    calls=len(peer.requests)
    assert '本机私密听记' not in str(peer.requests) and '私密备注' not in str(peer.requests)
    browser=pw.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1376,'height':950},accept_downloads=True)
    page.set_default_timeout(7500)
    L=page.locator
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('dialog',lambda e:(errors.append(e.message),e.dismiss()))
    try:
        with mock_desk(root,peer) as (url,app):
            def only_local(route):
                if route.request.url.startswith((url+'/', 'blob:', 'data:')):route.continue_()
                else:errors.append(route.request.url);route.abort()
            page.route('**/*',only_local)
            page.goto(url+'#words')
            L('#ledger summary').click()
            ready(page,"ledger?.rows.length===14")
            assert '独立实证' in L('.ledgerGuide').text_content()
            assert L('#ledgerRows .ledgerWord').count()==3
            assert '5 份不同录音' in L('#ledgerCounts').text_content()
            ver=lambda rid:L('#ledgerRows [data-version="'+rid+'"]')
            assert '暂无目标词听记' in ver(empty).text_content()
            assert '个人第 1 版' in ver(one).text_content() and '多种发布版本或策略' in ver(one).text_content()
            assert '个人第 2 版' in ver(two).text_content() and '当前生效' in ver(two).text_content()
            assert '未记录' in ver('factory').text_content()
            assert '当时未启用' in ver('off').text_content()
            assert '4 份录音 · 10 条听记' in ver(one).text_content()
            def counts(rid):
                return ver(rid).locator('[data-metric]').evaluate_all(
                    "all=>Object.fromEntries(all.map(e=>[e.dataset.metric,Number(e.querySelector('b').textContent)]))")
            assert counts(one)==dict(same=1,replayed=1,missing=1,unclear=1,again=1,changed=1,fresh=1,
                                     natural=1,correct=1,errors=1,foil=2,confused=1),counts(one)
            assert counts(two)==dict(same=1,replayed=0,missing=0,unclear=0,again=0,changed=1,fresh=0,
                                     natural=1,correct=0,errors=1,foil=0,confused=0),counts(two)
            assert ver(one).locator('.ledgerJoint b').text_content().startswith('1 份')
            assert ver(two).locator('.ledgerJoint b').text_content()=='0 份'
            ver(one).locator('.ledgerJoint').click()
            assert '1 份录音 · 2 条听记' in ver(one).locator('.ledgerDetails').text_content()
            L('#ledgerKind').select_option('off')
            assert L('.ledgerWord').count()==1 and ver('off').is_visible()
            L('#ledgerReset').click()
            L('#ledgerSearch').fill('帽子')
            L('#ledgerMerge').check()
            assert L('#ledgerRows .ledgerVersion').count()==1
            # Grouping by word excludes the 170 Hz recording since another
            # version was explicitly registered from that report.
            assert counts('combined')==dict(same=2,replayed=1,missing=1,unclear=1,again=1,changed=2,fresh=1,
                                             natural=2,correct=1,errors=1,foil=1,confused=0),counts('combined')
            ver('combined').locator('.showAllNotes').click()
            all_notes=ver('combined').locator('.ledgerDetails').text_content()
            assert '另版与示范同源' in all_notes and '个人第 1 版' in all_notes and '出厂词' in all_notes
            assert '5 份录音 · 13 条听记' in all_notes
            L('#ledgerKind').select_option('personal')
            assert counts('combined')['changed']==1 and counts('combined')['correct']==0
            L('#entries .checkWord').last.click()
            ready(page,"document.querySelector('.ledgerSelected')?.dataset.version==="+json.dumps(one))
            assert L('#ledgerSearch').input_value()=='帽子'
            assert L('#ledgerRows .ledgerVersion').count()==3
            assert '5 份不同录音' in L('#ledgerCounts').text_content()
            assert '13 条听记' in L('#ledgerCounts').text_content()
            ver(one).locator('[data-metric=missing]').click()
            assert '词义未标注' in ver(one).locator('.ledgerRow').text_content()
            assert 'onerror' in ver(one).locator('.ledgerRow').text_content() and not L('#ledger img').count()
            ver(one).locator('[data-metric=confused]').click()
            assert '1 份录音 · 2 条听记' in ver(one).locator('.ledgerDetails').text_content()
            assert ver(one).locator('.hearReview').count()==2
            assert '同份录音' in ver(one).locator('.ledgerRow').first.text_content()
            assert not L('#ledger img').count()
            for w in (320,390,620,660,785,791,910,1150,1376):
                width(page,w)
                overflow=L('#ledger').evaluate("""el=>[el,...el.querySelectorAll('section,div,button,span,b')].filter(
                    x=>x.offsetWidth && x.scrollWidth>x.clientWidth+1 && x.clientWidth>0
                ).map(e=>[e.className,e.clientWidth,e.scrollWidth])""")
                assert not overflow,(w,overflow)
                if shots and w in (390,1376):
                    SCREENS.mkdir(parents=True,exist_ok=True)
                    L('#ledger').evaluate("e=>e.scrollIntoView({block:'start'})")
                    ver(one).evaluate("e=>e.scrollIntoView({block:'start'})")
                    L('#ledger').screenshot(path=SCREENS/('ledger'+str(w)+'.png'))
            ver(one).locator('.hearReview').last.click()
            ready(page,"entry?.meta.run==="+json.dumps(source)+"&&selected===1&&audio.currentTime>1.31")
            assert not L('article .pair').nth(1).is_visible()
            assert L('#back').text_content()=='返回核对记录'
            L('#back').click()
            ready(page,"document.querySelector('.ledgerRow.ledgerSelected')?.dataset.note==="+json.dumps(source+'-1'))
            ver(one).locator('.showAllNotes').click()
            assert ver(one).locator('.ledgerRow').count()==10
            assert '有自报复放' in ver(one).locator('.ledgerDetails').text_content()
            ver(one).get_by_text('听示范',exact=True).click()
            ready(page,'listenRef.currentTime>.03')
            with page.expect_download() as out:L('#saveLedger').click()
            dest=base/'reviews.json';out.value.save_as(dest)
            data=json.loads(dest.read_text('utf8'))
            assert len(data['rows'])==14 and data['missing']==0 and '私密备注' not in str(data)
            assert '未独立复核' in data['scope']
            assert set(w['word'] for w in data['summary'])=={'帽子','汗巾'}
            hat=next(w for w in data['summary'] if w['word']=='帽子')
            assert hat['recordings']==5 and len(hat['versions'])==3
            assert hat['combined']['confused']==0 and hat['combined']['same']==2
            assert hat['combined']['joint']==1 and data['labels']['joint'].startswith('同句自报')
            # Two different sentences must never combine into a false success.
            split=page.evaluate("""()=>ledgerFacts([
                {pcm_sha256:'a',person:'换人',scene:'孤词',heard:'近音异义',meaning:'意思正确'},
                {pcm_sha256:'a',person:'同人重说',scene:'自然对话',heard:'说了这个词',meaning:'意思正确'},
                {pcm_sha256:'a',person:'换人',scene:'自然对话',heard:'没说这个词',meaning:'误添'}
            ]).counts""")
            assert split['joint']==0 and split['confused']==0 and split['all']==1
            # An imported report may preserve the personal version only in its
            # snapshot. It must not silently switch to the current local voice.
            with patch.object(compare,'ad',side_effect=AssertionError('No remote transport')):
                archive=base/'imported'
                (archive/source).mkdir(parents=True)
                for f in ('audio.wav','result.json','record.json','听记.json'):
                    shutil.copyfile(root/source/f,archive/source/f)
                page.unroute('**/*',only_local)
                with mock_desk(archive,peer) as (backup_url,backup_app):
                    def local_backup(route):
                        if route.request.url.startswith((backup_url+'/', 'blob:', 'data:')):route.continue_()
                        else:errors.append(route.request.url);route.abort()
                    page.route('**/*',local_backup)
                    page.goto(backup_url+'#words')
                    L('#ledger summary').click()
                    ready(page,'ledger?.rows.length===4')
                    assert '个人版 · '+one[-12:] in ver(one).text_content()
                    assert not ver(one).get_by_text('听示范',exact=True).count()
                    ver(one).locator('[data-metric=confused]').click()
                    ver(one).locator('.hearReview').click()
                    ready(page,'entry?.meta.run==='+json.dumps(source)+'&&selected===1&&audio.currentTime>1.31')
                    # Correcting the review removes it from the old filter.
                    # Returning to the ledger should still reveal that same note.
                    card=L('#cards article').nth(1)
                    card.get_by_text('查看听记').click()
                    card.locator('.notegrid select').last.select_option('意思正确')
                    card.locator('.noteSave').click()
                    ready(page,'reviewRev===2&&!draft&&!storing')
                    L('#back').click()
                    ready(page,"!ledgerPending&&document.querySelector('.ledgerRow.ledgerSelected')?.textContent.includes('意思正确')")
                    assert counts(one)['confused']==0 and counts(one)['foil']==1
                    assert ver(one).locator('.ledgerRow').count()==4
                    assert (archive/source/'result.json').read_bytes()==(root/source/'result.json').read_bytes()
                    assert json.loads((root/source/'听记.json').read_bytes())['rev']==1
            assert next(v for v in hat['versions'] if v['personal_id']==one)['recordings']['confused']==1
            assert len(peer.requests)==calls and not errors,(peer.requests,errors)
            print('PASS review notebook by version, exact PCM deduplication, replay and clip exclusions, unmarked and wrong-meaning separation, direct replay, local export, source isolation and mobile')
    except Exception:
        print('Ledger errors',errors)
        if L('#alert').count():print('Page alert',L('#alert').text_content())
        screen(page,'ledger-failure',True)
        raise
    finally:browser.close()

def gloss_test(base,pw,shots):
    """Historical word definitions are local, literal, on-demand and never model outputs."""
    root,demo=prepare(base)
    class Dual(MockPeer):
        def __call__(self,wav,update,bank=None,word=''):
            blob,warning=super().__call__(wav,update,bank,word)
            if not word:
                result=json.loads(blob)
                result['r07_hits']+= [x for x in result['hits'] if x['word']=='爷爷']
                blob=compare.emit_json(result).encode()
            return blob,warning
    peer=Dual()
    note1='登记原话一 </script><img src=x onerror=alert(3)>「称呼」 & “长辈”'
    note2='登记原话二  在家里指父亲的父亲。听见相似读音时，先听清整句话。'
    unused='未进候选的本机登记原话'
    browser=pw.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1376,'height':920},accept_downloads=True)
    page.set_default_timeout(8000)
    errors=[];fetches=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('dialog',lambda e:(errors.append(e.message),e.dismiss()))
    L=page.locator
    try:
        with mock_desk(root,peer) as (url,app):
            def local_only(route):
                p=route.request.url
                if p.startswith(url+'/gloss/'):fetches.append(p)
                if p.startswith((url+'/', 'file:', 'blob:', 'data:')):route.continue_()
                else:errors.append(p);route.abort()
            page.route('**/*',local_only)
            page.goto(url+'#words')
            def register(w,n,num):
                L('#spelling').fill(w);L('#noteRef').fill(n)
                L('#refFile').set_input_files(base/'R06'/'实测原声'/'Grandfather.wav')
                L('#teach').click()
                ready(page,'library.records.length==='+str(num)+'&&!status.busy')
                return page.evaluate('library.records[0].id')
            def recognize():
                L('#goHome').click();L('#file').set_input_files(demo);L('#start').click()
                L('#cards article').first.wait_for()
                return page.evaluate('entry.meta.run')
            other=register('汗巾',unused,1)
            original=register('爷爷',note1,2)
            first=recognize()
            folder=root/first
            meta=json.loads((folder/'record.json').read_bytes())
            raw=(folder/'result.json').read_bytes()
            packet=meta['local_glosses']
            assert list(packet['items'])==[original]
            assert packet['items'][original]['note']==note1
            assert unused not in (folder/'回听.html').read_text('utf8') and unused not in str(packet)
            assert '</script><img' not in (folder/'回听.html').read_text('utf8')
            assert '登记原话' not in raw.decode() and '登记原话' not in str(peer.requests)
            headers={'X-Session':page.evaluate('init.token')}
            endpoint='/gloss/'+first+'/'+original
            response(url,endpoint,code=403)
            response(url,endpoint,headers={**headers,'Origin':'https://example.invalid'},code=403)
            response(url,'/gloss/'+first+'/'+other,headers=headers,code=404)
            assert '登记原话' not in response(url,'/result/'+first,headers=headers).decode()
            assert '登记原话' not in response(url,'/ledger',headers=headers).decode()
            assert not L('#detail .glossText').count() and not L('article .segmentGloss:visible').count()
            assert '登记原话' not in L('#detail').text_content()
            L('#matchTitle').click();L('#recentWord').click()
            assert not L('.hitGloss:visible').count() and not fetches
            L('.hitPlay').click();ready(page,'audio.currentTime>=2')
            assert not L('.hitGloss:visible').count() and not fetches
            L('.revealHit').click()
            assert L('.hitGloss').is_visible() and '登记原话' not in L('#detail').text_content()
            assert not fetches
            L('.hitGloss').click()
            L('.glossText').wait_for()
            assert L('.glossText').text_content()==note1 and not L('#detail img').count()
            assert fetches==[url+endpoint]
            assert '未参与远端识别' in L('.glossBox:visible').text_content()
            with page.expect_download() as out:L('#raw').click()
            dest=base/'raw.json';out.value.save_as(dest)
            assert '登记原话' not in dest.read_text('utf8') and 'gloss_ids' not in dest.read_text('utf8')
            L('.revealHit').click()
            assert not L('.glossText').count()
            L('#listenFirstHits').uncheck();L('[data-engine=R07]').click()
            L('.hitGloss').click();L('.glossText').wait_for()
            assert L('.glossText').text_content()==note1
            L('#matchTitle').click()
            ready(page,"!document.querySelector('.glossText')")
            L('#back').click();L('#book').click()
            newer=register('爷爷',note2,3)
            second=recognize()
            assert newer!=original and second!=first
            L('#hide').click()
            L('article .segmentGloss').click();L('article .glossText').wait_for()
            assert L('article .glossText').text_content()==note2
            L('#hitsEmpty').evaluate('e=>e.parentElement.open=true')
            L('.hitGloss').click();L('#matchList .glossText').wait_for()
            assert L('#matchList .glossText').text_content()==note2
            for w in (320,390,768,1376):
                width(page,w)
                assert L('#matchList').evaluate('e=>e.scrollWidth<=e.clientWidth+1')
                if shots and w in (390,1376):
                    SCREENS.mkdir(parents=True,exist_ok=True)
                    L('#matches').screenshot(path=SCREENS/('gloss'+str(w)+'.png'))
            L('#hide').click()
            assert not L('.glossText').count()
            page.goto(url+'#report='+first)
            ready(page,'entry?.meta.run==='+json.dumps(first))
            L('#hide').click()
            L('article .segmentGloss').click();L('article .glossText').wait_for()
            assert L('article .glossText').text_content()==note1
            assert '登记原话' not in page.evaluate('JSON.stringify(entry)')
            before=len(fetches)
            page.goto((folder/'回听.html').as_uri())
            L('#matchTitle').click();L('#recentWord').click();L('.revealHit').click()
            assert not L('.glossText').count()
            L('.hitGloss').click()
            assert L('.glossText').text_content()==note1 and not L('#detail img').count()
            assert len(fetches)==before
            # A changed binding and a modified definition both fail closed,
            # while the immutable audio and hypotheses remain available.
            for mode in ('wrong_id','wrong_word','modified'):
                broken=json.loads(json.dumps(meta))
                p=broken['local_glosses']
                if mode=='wrong_id':p['items'][other]=p['items'].pop(original)
                if mode=='wrong_word':p['items'][original]['word']='汗巾'
                if mode=='modified':p['items'][original]['note']='私自改写'
                else:p['sha256']=compare.gloss_digest(broken,p['items'])
                compare.dump(folder/'record.json',broken)
                response(url,endpoint,headers=headers,code=409)
                public=json.loads(response(url,'/result/'+first,headers=headers))
                assert '已隐藏释义' in public['gloss_warning'] and 'gloss_ids' not in public
                assert '登记原话' not in str(public) and len(public['rows'])==4
            # An older report without definitions never borrows the new voice's note.
            meta.pop('local_glosses')
            compare.dump(folder/'record.json',meta)
            response(url,endpoint,headers=headers,code=404)
            # A stale offline wrapper must be scrubbed even if somebody has
            # already removed the private packet from the local manifest.
            import test_live
            backup=base/'sanitized';backup.mkdir()
            test_live.copy_report(folder,backup)
            assert '登记原话一' not in (backup/first/'回听.html').read_text('utf8')
            page.goto(url+'#report='+first)
            ready(page,'entry?.meta.run==='+json.dumps(first))
            L('#hide').click()
            assert not L('.hitGloss,.segmentGloss,.glossText').count() and L('#alert').is_hidden()
            assert len(peer.requests)==5 and not errors,(peer.requests,errors)
            print('PASS on-demand personal definitions, historical versions and offline playback, output privacy, hit-only eligibility, tamper isolation, injection, legacy and mobile')
    except Exception:
        print('Gloss checks',errors,fetches)
        if L('#alert').count():print('Page alert',L('#alert').text_content())
        screen(page,'gloss-failure',True)
        raise
    finally:browser.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--screens',action='store_true')
    parser.add_argument('--short',action='store_true')
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--evidence-only',action='store_true',help='只测候选试听、筛选与复测')
    parser.add_argument('--ledger-only',action='store_true',help='只测本机听记汇总、去重和回听')
    parser.add_argument('--gloss-only',action='store_true',help='只测本机登记释义及无释义展示副本')
    parser.add_argument('--long',action='store_true',help='另测 1800 与 1801 秒的本机格式和时长边界')
    args=parser.parse_args()
    TEST_ROOT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEST_ROOT) as folder:
        base=Path(folder)
        if args.gloss_only:
            with sync_playwright() as pw:
                mock_live(base/'driver',pw)
                gloss_test(base/'definitions',pw,args.screens)
            return
        if args.ledger_only:
            with sync_playwright() as pw:ledger_test(base/'notebook',pw,args.screens)
            return
        if args.evidence_only:
            with sync_playwright() as pw:evidence_test(base/'many',pw,args.screens)
            return
        if args.long:long_wav(base/'duration')
        if not args.short:
            boundary(base/'incoming-limits')
            root,demo=prepare(base/'api')
            transport(base,demo)
            peer=MockPeer()
            with mock_desk(root,peer) as (url,app):
                assert_private(url)
                queue(url,app,root,demo,peer)
        if not args.no_browser:
            with sync_playwright() as pw:
                if not args.short:mock_live(base/'driver',pw)
                if not args.short:evidence_test(base/'many',pw,args.screens)
                if not args.short:ledger_test(base/'notebook',pw,args.screens)
                if not args.short:gloss_test(base/'definitions',pw,args.screens)
                smoke(base/'web',pw,args.screens,args.short)
if __name__=='__main__':main()
