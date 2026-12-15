"""Isolated and muted. Verify transport and every answer against the frozen aggregate.
No data leaves the workstation and no test user response is retained.
"""
from pathlib import Path
import urllib.request,urllib.error,os,tempfile,threading,time,sys,json,hashlib
from playwright.sync_api import sync_playwright
import listen
def reject(op,url):
    try:op.open(url,timeout=2).read()
    except urllib.error.HTTPError as exc:assert exc.code==404
    else:raise AssertionError
def run():
    start=time.perf_counter()
    mod,cards=listen.ready(shuffle=True)
    result={'samples':len(mod.EARLY),'questions':len(cards)}
    mod2,other=listen.ready(extra=False,shuffle=False)
    assert len(other)==22 and len(mod2.EARLY)==20
    result['fallback']=len(other)
    survey=json.loads((listen.D/'report.json').read_text(encoding='utf8'))
    controls=json.loads((listen.D/'challenge.json').read_text(encoding='utf8'))
    known={(x['tag'],x['group']):x for x in survey['old']}
    detail={(x['tag'],x['group']):x['out'] for x in controls['windows']}
    groups={q['id']:q for q in listen.verify()}
    for i,raw in enumerate(cards):
        a=raw['answer'];q=raw['concept'];k=a['tag'],a['grp'];s=groups[a['grp']]
        assert q['choices'][a['reference']]==s['answers'][known[k]['label']]
        assert set(q['choices'])==set(s['answers'])
        assert q['choices'][a['abstain']]==s['answers'][2]
        for name,b in a['detail'].items():
            def restore(ys):return [s['answers'].index(q['choices'][y]) for y in ys]
            for key in ('six','forms'):assert restore(b[key])==detail[k][name][key]
            for key in ('decision','two'):assert restore([b[key]])[0]==detail[k][name][key]
        assert [restore(row) for row in a['order']]==[list(row) for row in listen.ORDER]
    server,url=mod.make_server(cards)
    def serve():
        while not server.closing:server.handle_request()
    th=threading.Thread(target=serve,daemon=True);th.start()
    try:
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for bad in ('../','audio/333','audio/0/1','answer/333','bad','audio/0?x=3'):reject(op,url+bad)
        reject(op,urllib.request.Request(url+'deck',headers={'Origin':'https://example.invalid'}))
        result['rejected']=7
        with tempfile.TemporaryDirectory(dir=listen.D) as tmp:
            for v in ('TEMP','TMP','TMPDIR'):os.environ[v]=tmp
            with sync_playwright() as pw:
                browser=pw.chromium.launch(channel='msedge',headless=True,downloads_path=tmp,
                         args=['--mute-audio','--disable-sync','--disable-component-update','--disable-background-networking'])
                try:
                    result['edge']=browser.version
                    page=browser.new_page(viewport={'width':375,'height':815},accept_downloads=True)
                    outside=[];errors=[];bad=[]
                    page.on('request',lambda r:outside.append(r.url.split(':')[0]) if not r.url.startswith((url,'blob:','data:')) else None)
                    page.on('pageerror',lambda v:errors.append(str(v)[:120]))
                    page.on('response',lambda r:bad.append(r.status) if r.status>=400 else None)
                    page.set_default_timeout(6000);page.goto(url);page.wait_for_selector('#play:enabled')
                    visible=lambda:page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                    assert visible() and page.is_hidden('#result') and page.is_hidden('#question')
                    for i,u in enumerate(cards):
                        page.wait_for_function('i=>!state.loading && state.i===i && state.buffer!==null',arg=i)
                        q=u['concept'];r=u['answer']
                        if i==3:page.set_viewport_size({'width':1120,'height':900})
                        elif i==8:page.set_viewport_size({'width':375,'height':815})
                        assert page.is_hidden('#result') and page.is_hidden('#question') and visible()
                        assert page.text_content('#msg')==''
                        page.click('#play');page.wait_for_function('()=>state.audio.currentTime>.025')
                        page.wait_for_selector('#question');assert page.is_disabled('#reveal')
                        assert page.text_content('#prompt')==q['question'][0]+'？'
                        if i==0:
                            page.select_option('#rate','.7')
                            page.click('#again');page.wait_for_function('()=>state.audio.currentTime>.09')
                            page.click('#back');page.wait_for_function('()=>state.audio.playbackRate===.7')
                            page.locator('#range').evaluate("el=>{el.value=.13;el.dispatchEvent(new Event('input'))}")
                            assert page.evaluate('state.audio.currentTime>=.12')
                        page.click('#toggle')
                        assert page.text_content('#prompt')==q['question'][1]+'？'
                        page.locator('.choice').nth(i%3).click()
                        assert page.is_hidden('#result')
                        page.click('#reveal');page.wait_for_function("()=>!state.loading&&!document.getElementById('result').hidden")
                        assert page.text_content('#note')==r['note'] and r['tag'] in page.text_content('#tag')
                        assert visible() and page.locator('#models .row').count()==6
                        assert page.locator('#models .dot').count()==36
                        assert page.locator('#orders tr').count()==7
                        def verify(mode):
                            x=page.locator('#models .row .answer').all_text_contents()
                            for j,key in enumerate(['plain','joint','jointCross','mixed','hear','reference']):
                                assert x[j].endswith(q['choices'][r['detail'][key][mode]])
                        verify('decision')
                        page.click('#forced');verify('two')
                        page.click('#allow');verify('decision')
                        page.click('details summary >> nth=0');assert visible()
                        page.click('details summary >> nth=1');assert visible()
                        page.fill('#notes','模拟 '+str(i))
                        if i==0 and '--screen' in sys.argv:
                            page.screenshot(path=str(listen.D/'proof.png'),full_page=True)
                        if i+1<len(cards):page.click('#next')
                    page.click('#prev')
                    page.wait_for_function('()=>!state.loading')
                    assert page.input_value('#notes')=='模拟 '+str(len(cards)-2)
                    page.fill('#lookup','M074');page.click('#locate');page.wait_for_function('()=>!state.loading')
                    assert 'M074.q04' in page.text_content('#tag')
                    with page.expect_download() as click:page.click('#save')
                    dump=click.value.path().read_text(encoding='utf8')
                    assert 'audio' not in dump and 'source' not in dump and 'http' not in dump and '卷号' not in dump
                    notes=json.loads(dump)['听记']
                    assert len(notes)==len(cards) and all(v['已播放'] and v['旧编号'] and v['我的听记']=='模拟 '+str(i) for i,v in enumerate(notes))
                    page.reload();page.wait_for_selector('#play:enabled');page.click('#skip')
                    assert page.is_hidden('#result') and page.input_value('#notes')==''
                    page.fill('#lookup','badid');page.click('#locate');page.wait_for_function("()=>!state.loading&&document.getElementById('msg').textContent.length>0")
                    page.fill('#lookup','C09');page.click('#locate');page.wait_for_function('()=>!state.loading')
                    assert page.is_hidden('#result')
                    page.on('dialog',lambda d:d.accept())
                    page.click('#close');page.wait_for_selector('#stopped')
                    assert not errors,errors
                    assert not bad,bad
                    assert not outside,outside
                    result.update(errors=len(errors),outside=len(outside),mobile=375,desktop=1120,notes=len(notes),choices_reconciled=True)
                finally:browser.close()
    finally:
        server.closing=True;th.join(timeout=3);server.server_close()
    result.update(elapsed=round(time.perf_counter()-start,3),sources={f:hashlib.sha256((listen.D/f).read_bytes()).hexdigest() for f in ('listen.py','hearing.html','checkdesk.py','先听再问.cmd')})
    return result
if __name__=='__main__':
    p=run();print('[PASS]',p)
    if '--record' in sys.argv:
        with open(listen.D/'desk.json','x',encoding='utf8') as f:json.dump(p,f,ensure_ascii=False,sort_keys=True,indent=1)
