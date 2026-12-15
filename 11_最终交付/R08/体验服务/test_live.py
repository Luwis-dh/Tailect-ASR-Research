"""Exercise the actual browser upload path with authorized, explicitly specified inputs.

    python -X utf8 -B test_live.py --study case01 --word 奶奶 --enroll seed.wav --mode mixed query.wav
    python -X utf8 -B test_live.py --study case01 --mode factory --copy-reports query.wav
    python -X utf8 -B test_live.py --audit-only 20261215_180000_abcdef012345

Without --study the already running R08 service is used. With --study a private
ephemeral port is opened; registration closes before recognition to test reload.
--audit-only reopens a local report and does not perform remote inference.
"""
from __future__ import annotations
import argparse, contextlib, json, re, shutil, threading, time
from pathlib import Path
from playwright.sync_api import sync_playwright
from compare import ARCHIVE,HERE,Library,REPORT,WORD,existing,make_server,sha,pcm_sha,emit_json,report,checked_glosses,save,template

@contextlib.contextmanager
def endpoint(archive,remote=None):
    if archive==ARCHIVE:
        state=existing()
        if not state:raise RuntimeError('请先启动 6028 对比台。')
        yield 'http://127.0.0.1:'+str(state[0])+'/'
        return
    server=make_server(0,archive,**({'remote':remote} if remote else {}))
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:yield 'http://'+server.localhost+'/'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

def ready(page,condition):
    page.wait_for_function('() => !!('+condition+')',timeout=18000)

def submit(page,button,success):
    initial=time.monotonic()
    page.locator(button).click()
    phases=[]
    while time.monotonic()-initial<7500:
        if page.locator(success).is_visible():break
        if page.locator('#alert').is_visible():raise RuntimeError(page.locator('#alert').text_content())
        phase=page.locator('#task').text_content()
        if not phases or phases[-1]!=phase:phases.append(phase);print(phase,flush=True)
        page.wait_for_timeout(350)
    else:raise TimeoutError('识别仍未完成，请核对本机进度和本次临时目录。')
    return time.monotonic()-initial,phases

def teach(page,url,path,word,archive):
    page.goto(url+'#words')
    ready(page,'library!==null')
    page.locator('#spelling').fill(word)
    page.locator('#refFile').set_input_files(path)
    page.locator('#noteRef').fill('本机私有备注，仅供测试')
    page.locator('#previewRef').evaluate('el=>el.play()')
    ready(page,'previewRef.currentTime>.02')
    elapsed,phases=submit(page,'#teach','#wordNotice')
    page.locator('#entries .listen').first.click()
    ready(page,'listenRef.currentTime>.03')
    state=Library(archive).read()
    row=state['records'][0]
    assert row['word']==word and row['id'] in state['enabled']
    directory=archive/'词库'/row['id']
    blob=(directory/'entry.json').read_bytes()
    assert sha(blob)==row['entry_sha256'] and json.loads(blob)['word']==word
    assert '本机私有备注' not in blob.decode()
    assert sha((directory/'audio.wav').read_bytes())==row['audio_sha256']
    assert pcm_sha(directory/'audio.wav')==row['pcm_sha256']
    return dict(kind='register',id=row['id'],source=path.name,source_hash=sha(path.read_bytes()),
        seconds=row['duration'],parameter_bytes=len(blob),wall=round(elapsed,3),phase=phases,
        audio_hash=row['audio_sha256'],pcm_hash=row['pcm_sha256'],entry_hash=row['entry_sha256'])

def inspect_report(page,directory):
    """Validate every transcript and both candidate lists online and offline."""
    meta=json.loads((directory/'record.json').read_bytes())
    raw=(directory/'result.json').read_bytes()
    result=json.loads(raw)
    parsed=report(meta,raw)
    private=checked_glosses(meta,parsed)
    meanings={r['word']:private[r['id']] for r in meta['bank']['entries'] if r['id'] in private}
    checked=[]
    assert meta['run']==directory.name
    assert meta['audio_sha256']==sha((directory/'audio.wav').read_bytes())
    assert meta['pcm_sha256']==pcm_sha(directory/'audio.wav')
    assert meta['result_sha256']==sha(raw)
    n=len(result['segments'])
    assert '本机私有备注' not in raw.decode()
    for online in [True,False]:
        if not online:page.goto((directory/'回听.html').as_uri())
        ready(page,'entry?.meta.run==='+json.dumps(directory.name)+' && audio.readyState>=1')
        assert '本机私有备注' not in page.evaluate('JSON.stringify(entry)')
        assert not page.evaluate("'local_glosses' in entry.meta")
        assert not page.locator('article .segmentGloss:visible, .glossBox:visible, .glossText').count()
        opened=set()
        assert page.locator('#cards article:visible').count()==n and n
        assert not page.locator('article .pair').first.is_visible()
        if parsed.get('release'):
            assert parsed['release'] in page.locator('#stats').text_content()
        if parsed.get('policy_sha256'):
            assert parsed['policy_sha256'] in page.locator('#stats').text_content()
        page.locator('#matchTitle').click()
        blind=page.locator('#listenFirstHits')
        if blind.count() and blind.is_checked():
            assert not page.locator('#matchList .evidence:visible').count()
            assert not page.locator('#matchList .hitGloss:visible, #matchList .glossText').count()
            blind.uncheck()
        for engine,key in [('R08','hits'),('R07','r07_hits')]:
            page.locator('[data-engine='+engine+']').click()
            assert page.locator('#matchList .hitPlay').count()==len(result[key])
            assert page.locator('#matchList .advised').count()==sum(v['used'] for v in result[key])
            for i,hit in enumerate(parsed[key]):
                candidate=page.locator('#matchList .hit').nth(i)
                text=candidate.text_content()
                assert all(str(hit[k]) in text for k in ('word','reason','state','source','alternative') if hit[k])
                if hit['word'] in meanings and hit['word'] not in opened:
                    button=candidate.locator('.hitGloss')
                    assert button.is_visible() and not candidate.locator('.glossText').count()
                    button.click()
                    candidate.locator('.glossText').wait_for()
                    assert candidate.locator('.glossText').text_content()==meanings[hit['word']]
                    button.click()
                    assert not candidate.locator('.glossText').count()
                    opened.add(hit['word'])
            assert page.locator('#matchList .hitGloss').count()==sum(h['word'] in meanings for h in parsed[key])
            if result[key]:
                page.locator('#matchList .hitPlay').first.click()
                hit=result[key][0]
                ready(page,'audio.currentTime>='+str(max(0,min(hit['start']+.01,hit['end']-.02))))
        page.locator('#matchTitle').click()
        page.locator('article .segtime').last.click()
        segment=result['segments'][-1]
        ready(page,'audio.currentTime>='+str(max(0,min(segment['end']-.02,segment['start']+.025))))
        page.locator('#hide').click()
        assert opened==set(meanings)
        if meanings and page.locator('article .segmentGloss').count():
            segment=page.locator('article:visible .segmentGloss').first
            segment.click()
            page.locator('article .glossText').first.wait_for()
            assert page.locator('article .glossText').first.text_content() in meanings.values()
            segment.click()
            assert not page.locator('article .glossText').count()
        elif meanings:
            assert not any(h['word'] in meanings and h['start']<s['end'] and h['end']>s['start']
                           for k in ('hits','r07_hits') for h in parsed[k] for s in parsed['rows'])
        else:assert not page.locator('.segmentGloss,.hitGloss').count()
        checked.append(len(opened))
        for key,side in [('old_hyp','old'),('r07_hyp','seven'),('hyp','new')]:
            elements=page.locator('article .'+side+' .words')
            assert elements.count()==n
            assert elements.all_text_contents()==[r[key] or '未输出文字' for r in result['segments']]
        page.locator('[data-filter=diff]').click()
        differences=page.locator('article:visible').count()
        assert differences==sum(r['kind'] in ('critical','change') for r in parsed['rows'])
        assert page.evaluate('audio.duration')>0
        assert not page.locator('#alert').is_visible()
    row=dict(id=directory.name,source=meta['name'],seconds=meta['duration'],s=n,diff=differences,
        glosses=len(private),gloss_online=checked[0],gloss_offline=checked[1],
        audio_hash=meta['audio_sha256'],result_hash=meta['result_sha256'],pcm_hash=meta['pcm_sha256'],
        complete=parsed['complete'],offline=True,online=True)
    fields=['version','elapsed','peak_mib','review_count','r07_review_count']
    fields.extend(p+'_'+q for p in ('old','r07','new') for q in ('sec','calls','decodes'))
    for key in fields:row[key]=result.get(key)
    bank=meta['bank']
    row.update(release=parsed.get('release'),policy_sha256=parsed.get('policy_sha256'),
        mode=bank['mode'],factory=len(bank['factory_words']),private=len(bank['entries']),
        candidates=len(result['hits']),used=sum(v['used'] for v in result['hits']),
        r07_candidates=len(result['r07_hits']),r07_used=sum(v['used'] for v in result['r07_hits']))
    return row

def check(page,url,path,archive,mode):
    page.goto(url)
    ready(page,'library!==null')
    if mode:
        page.locator('#book').click()
        if page.evaluate('library.mode')!=mode:
            page.locator('[data-mode='+mode+']').click()
            ready(page,'library.mode==='+json.dumps(mode)+' && !editing')
        if page.locator('#entries .listen').count():
            page.locator('#entries .listen').first.click()
            ready(page,'listenRef.currentTime>.03')
        page.locator('#goHome').click()
    page.locator('#file').set_input_files(path)
    page.locator('#localPlayer').evaluate('el=>el.play()')
    ready(page,'player.currentTime>.02')
    elapsed,phases=submit(page,'#start','#detail')
    rid=page.evaluate('entry.meta.run')
    row=inspect_report(page,archive/rid)
    assert row['source']==path.name
    assert mode is None or row['mode']==mode
    row.update(kind='comparison',source_hash=sha(path.read_bytes()),upload_to_page_sec=round(elapsed,3),phase=phases)
    return row

def copy_report(folder,archive):
    # Only the demonstration is copied. Regenerate both local wrappers from
    # the public result if a private definition was attached to a candidate.
    dest=archive/folder.name
    if dest.exists():raise FileExistsError(dest)
    tmp=archive/('qa-report-'+folder.name)
    tmp.mkdir(exist_ok=False)
    names=('record.json','result.json','audio.wav','回听.html')
    for name in names:
        src=folder/name
        if src.is_symlink() or not src.is_file():raise ValueError('报告文件缺失或为链接。')
    meta=json.loads((folder/'record.json').read_bytes())
    scrub='local_glosses' in meta or b'"glossary":{' in (folder/'回听.html').read_bytes()
    for name in (('result.json','audio.wav') if scrub else names):
        src=folder/name
        shutil.copyfile(src,tmp/name)
        assert sha(src.read_bytes())==sha((tmp/name).read_bytes())
    if scrub:
        clean=report(meta,(tmp/'result.json').read_bytes())
        assert clean['meta']['run']==folder.name and 'local_glosses' not in clean['meta']
        assert sha((tmp/'audio.wav').read_bytes())==meta['audio_sha256']
        save(tmp,clean)
        assert json.loads((tmp/'record.json').read_bytes())==clean['meta']
        assert (tmp/'回听.html').read_text('utf-8')==template(dict(offline=clean))
    tmp.rename(dest)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='*',type=Path,help='已授权上传的实测对话')
    parser.add_argument('--study',help='仅验收时用于隔离演示词库的本机编号')
    parser.add_argument('--enroll',type=Path,help='已授权的示范原声，用于独立验收词库')
    parser.add_argument('--word',help='与示范原声对应的标准写法')
    parser.add_argument('--mode',choices=['mixed','personal','factory'])
    parser.add_argument('--copy-reports',action='store_true',help='把授权示例的报告复制到正式目录')
    parser.add_argument('--audit-only',nargs='+',metavar='报告编号',help='复核本机已有结果，不发起识别')
    args=parser.parse_args()
    if not args.inputs and not args.enroll and not args.audit_only:parser.error('请指定录音或已有报告。')
    if bool(args.enroll)!=bool(args.word) or args.word and not WORD.fullmatch(args.word):parser.error('登记需同时给出词语和示范。')
    if any((args.enroll,args.mode,args.copy_reports)) and not args.study:parser.error('词库写入只允许在 --study 独立验收空间内。')
    if args.study and not re.fullmatch('[A-Za-z0-9_-]{1,32}',args.study):parser.error('请使用简单的英文或数字标识。')
    if args.audit_only and (args.inputs or args.enroll or args.mode or args.copy_reports or
                              not all(REPORT.fullmatch(r) for r in args.audit_only)):
        parser.error('仅复核需要提供有效的本机报告编号，不可同时提交推理任务。')
    inputs=[p.resolve(strict=True) for p in args.inputs]
    archive=ARCHIVE if not args.study else ARCHIVE/'独立验收'/args.study
    out=HERE/('重开验收.jsonl' if args.audit_only else '实测验收.jsonl')
    def log(row):
        row.update(study=args.study)
        print(emit_json(row),flush=True)
        with out.open('a',encoding='utf8') as f:print(emit_json(row),file=f)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        try:
            page=browser.new_page()
            page.set_default_timeout(18000);errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            if args.audit_only:
                with endpoint(archive) as url:
                    for rid in args.audit_only:
                        page.goto(url+'#report='+rid)
                        data=inspect_report(page,archive/rid)
                        assert not errors,errors
                        log(dict(**data,kind='reopen'))
                return
            if args.enroll:
                with endpoint(archive) as url:row=teach(page,url,args.enroll.resolve(strict=True),args.word,archive)
                assert not errors,errors
                log(row)
            for path in inputs:
                with endpoint(archive) as url:row=check(page,url,path,archive,args.mode)
                assert not errors,errors
                if args.copy_reports:
                    copy_report(archive/row['id'],ARCHIVE)
                    row['copied']=True
                    row['copy_glosses_removed']=row['glosses']
                log(row)
        finally:browser.close()

if __name__=='__main__':main()
