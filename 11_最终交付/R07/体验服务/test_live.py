"""Exercise the actual upload path. Requires a running compare.py and explicit WAV inputs."""
import argparse,json,sys,time
from pathlib import Path
from playwright.sync_api import sync_playwright
from compare import existing,ARCHIVE,HERE,sha
from test_local import ready

import threading,re,shutil
from contextlib import contextmanager
from compare import make_server,Library,WORD

@contextmanager
def endpoint(archive):
    if archive==ARCHIVE:
        state=existing()
        if not state:raise RuntimeError('请先启动 6027 对比台。')
        yield 'http://127.0.0.1:'+str(state[0])+'/'
    else:
        server=make_server(0,archive)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:yield 'http://'+server.localhost+'/'
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

def submit(page,button,success):
    page.locator(button).click()
    page.locator('#progress').wait_for()
    phases=[]
    t0=time.monotonic()
    while time.monotonic()-t0<7200:
        if page.locator(success).is_visible():break
        if page.locator('#alert').is_visible():raise RuntimeError(page.locator('#alert').text_content())
        phase=page.locator('#task').text_content()
        if not phases or phases[-1]!=phase:phases.append(phase);print(phase,flush=True)
        page.wait_for_timeout(400)
    else:raise TimeoutError
    elapsed=time.monotonic()-t0

    return elapsed,phases

def teach(page,url,path,word,archive):
    page.goto(url+'#words')
    page.locator('#spelling').fill(word)
    page.locator('#refFile').set_input_files(path)
    page.locator('#noteRef').fill('本机私有备注，仅供测试')
    page.locator('#previewRef').evaluate('el=>el.play()')
    ready(page,"document.querySelector('#previewRef').currentTime>.025")
    elapsed,phases=submit(page,'#teach','#wordNotice')
    page.locator('#entries .listen').first.click()
    ready(page,"document.querySelector('#listenRef').currentTime>.03")
    state=Library(archive).read()
    row=state['records'][0]
    assert row['word']==word and row['id'] in state['enabled']
    directory=archive/'词库'/row['id']
    blob=(directory/'entry.json').read_bytes()
    assert sha(blob)==row['entry_sha256'] and json.loads(blob)['word']==word and '本机私有备注' not in blob.decode()
    assert sha((directory/'audio.wav').read_bytes())==row['audio_sha256']
    return dict(kind='register',id=row['id'],source=path.name,source_hash=sha(path.read_bytes()),
                seconds=row['duration'],parameter_bytes=len(blob),wall=round(elapsed,3),phase=phases,
                audio_hash=row['audio_sha256'],entry_hash=row['entry_sha256'])

def check(page,url,path,archive,mode):
    page.goto(url)
    ready(page,'library!==null')
    if mode:
        page.locator('#book').click()
        if page.evaluate('library.mode')!=mode:
            page.locator('[data-mode='+mode+']').click()
            ready(page,"library.mode==='"+mode+"'")
        if page.locator('#entries .listen').count():
            page.locator('#entries .listen').first.click()
            ready(page,"document.querySelector('#listenRef').currentTime>.03")
        page.locator('#goHome').click()
    page.locator('#file').set_input_files(path)
    page.locator('#localPlayer').evaluate('el=>el.play()')
    ready(page,"document.querySelector('#localPlayer').currentTime>.03")
    elapsed,phases=submit(page,'#start','#detail')
    ready(page,"document.querySelector('#audio').readyState>=1")
    rid=page.evaluate('entry.meta.run')
    d=archive/rid
    meta=json.loads((d/'record.json').read_bytes())
    raw=(d/'result.json').read_bytes()
    result=json.loads(raw)
    assert meta['name']==path.name and meta['audio_sha256']==sha((d/'audio.wav').read_bytes())
    assert meta['result_sha256']==sha(raw) and result['complete']
    n=len(result['segments'])
    assert page.locator('article:visible').count()==n and n

    assert '本机私有备注' not in raw.decode() and '本机私有备注' not in page.evaluate('JSON.stringify(entry)')
    assert mode is None or meta['bank']['mode']==mode
    def replay():
        page.locator('#matchTitle').click()
        assert page.locator('#matchList .hitPlay').count()==len(result['hits'])
        assert page.locator('#matchList .advised').count()==sum(v['used'] for v in result['hits'])
        if 'review_count' in result:
            assert page.locator('#matchList .conflict').count()==result['review_count']
        if result['hits']:
            page.locator('#matchList .hitPlay').first.click()
            hit=result['hits'][0]
            ready(page,"document.querySelector('#audio').currentTime>"+str(min(hit['start']+.015,hit['end']-.005)))
    replay()
    assert not page.locator('article .pair').first.is_visible()
    page.locator('article .segtime').first.click()
    ready(page,"document.querySelector('#audio').currentTime>.04")
    page.locator('#hide').click()
    assert page.locator('article .new .words:visible').count()==n
    for j,s in enumerate(result['segments']):
        for key,side in [('old_hyp','old'),('hyp','new')]:
            if s[key]:
                assert page.locator('article').nth(j).locator('.'+side+' .words').text_content()==s[key]
    page.locator('[data-filter=diff]').click()
    differences=page.locator('article:visible').count()
    page.locator('#back').click()
    page.locator('#historyList button').first.wait_for()
    page.goto((d/'回听.html').as_uri())
    replay()
    page.locator('article .segtime').last.click()
    last=result['segments'][-1]
    ready(page,"document.querySelector('#audio').currentTime>"+str(min(last['end']-.04,last['start']+.06)))
    assert page.locator('#audio').evaluate('el=>el.duration')>0
    row=dict(id=rid,source=path.name,source_hash=sha(path.read_bytes()),seconds=meta['duration'],s=n,diff=differences,
             upload_to_page_sec=round(elapsed,3),phase=phases,audio_hash=meta['audio_sha256'],result_hash=meta['result_sha256'],
             complete=True,offline=True,online=True)
    for key in ['version','old_sec','new_sec','old_calls','new_calls','old_decodes','new_decodes','review_count','peak_mib','elapsed']:
        row[key]=result.get(key)

    row.update(kind='comparison',mode=meta['bank']['mode'],factory=len(meta['bank']['factory_words']),
               private=len(meta['bank']['entries']),candidates=len(result['hits']),used=sum(v['used'] for v in result['hits']))
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='*',type=Path,help='已授权上传的实测对话')
    p.add_argument('--study',help='仅验收时用于隔离演示词库的本机编号')
    p.add_argument('--enroll',type=Path,help='已授权的示范原声，仅可用于独立验收词库')
    p.add_argument('--word',help='与示范原声对应的标准写法')
    p.add_argument('--mode',choices=['mixed','personal','factory'])
    p.add_argument('--copy-reports',action='store_true',help='把验收对话报告复制到本机历史，仅用于获准的样例')
    args=p.parse_args()
    if not args.inputs and not args.enroll:p.error('请指定要上传的验收录音。')
    if bool(args.enroll)!=bool(args.word) or args.word and not WORD.fullmatch(args.word):p.error('登记需要提供标准写法和示范原声。')
    if any((args.enroll,args.mode,args.copy_reports)) and not args.study:p.error('词库写入只允许在 --study 独立验收空间内。')
    if args.study and not re.fullmatch(r'[A-Za-z0-9_-]{1,32}',args.study):p.error('请使用简单的英文或数字标识。')
    targets=[v.resolve(strict=True) for v in args.inputs]
    archive=ARCHIVE if not args.study else ARCHIVE/'独立验收'/args.study
    out=HERE/'实测验收.jsonl'
    def log(row):
        row.update(study=args.study)
        print(row,flush=True)
        with out.open('a',encoding='utf8') as f:print(json.dumps(row,ensure_ascii=False),file=f)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        try:
            page=browser.new_page()
            page.set_default_timeout(12000);errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            if args.enroll:
                with endpoint(archive) as url:log(teach(page,url,args.enroll.resolve(strict=True),args.word,archive))
                assert not errors,errors
            for path in targets:
                with endpoint(archive) as url:row=check(page,url,path,archive,args.mode)
                assert not errors,errors
                if args.copy_reports:
                    report=archive/row['id']
                    target=ARCHIVE/row['id']
                    if target.exists():raise FileExistsError(target)
                    tmp=ARCHIVE/('qa-report-'+row['id'])
                    shutil.copytree(report,tmp)
                    for f in report.iterdir():assert sha(f.read_bytes())==sha((tmp/f.name).read_bytes())
                    tmp.rename(target)
                    row.update(copied=True)
                log(row)
        finally:browser.close()
if __name__=='__main__':main()
