"""Exercise the actual upload path. Requires a running compare.py and explicit WAV inputs."""
import argparse,json,sys,time
from pathlib import Path
from playwright.sync_api import sync_playwright
from compare import existing,ARCHIVE,HERE,sha
from test_local import ready

def check(page,url,path,reference=None):
    page.goto(url)
    page.locator('#file').set_input_files(path)
    if reference:
        page.locator('#reference summary').click()
        page.locator('#refFile').set_input_files(reference)
        page.locator('#noteRef').fill('术语备注仅本机 · '+reference.stem)
        page.locator('#previewRef').evaluate('el=>el.play()')
        ready(page,"document.querySelector('#previewRef').currentTime>.025")
    page.locator('#start').wait_for()
    page.locator('#start').click()
    page.locator('#progress').wait_for()
    phases=[]
    t0=time.monotonic()
    while time.monotonic()-t0<7200:
        if page.locator('#detail').is_visible():break
        if page.locator('#alert').is_visible():raise RuntimeError(page.locator('#alert').text_content())
        phase=page.locator('#task').text_content()
        if not phases or phases[-1]!=phase:phases.append(phase);print(phase,flush=True)
        page.wait_for_timeout(400)
    else:raise TimeoutError
    elapsed=time.monotonic()-t0
    ready(page,"document.querySelector('#audio').readyState>=1")
    rid=page.evaluate('entry.meta.run')
    d=ARCHIVE/rid
    meta=json.loads((d/'record.json').read_bytes())
    raw=(d/'result.json').read_bytes()
    result=json.loads(raw)
    assert meta['name']==path.name and meta['audio_sha256']==sha((d/'audio.wav').read_bytes())
    assert meta['result_sha256']==sha(raw) and result['complete']
    n=len(result['segments'])
    assert page.locator('article:visible').count()==n and n
    assert page.locator('#matches').is_visible()==bool(reference)
    def replay():
        assert result['ref_calls']==1
        page.locator('#listenRef').evaluate('el=>el.play()')
        ready(page,"document.querySelector('#listenRef').currentTime>.03")
        assert page.locator('#matchList .hitPlay').count()==len(result['query'])
        if result['query']:
            first=min(result['query'],key=lambda h:h['rank'])
            page.locator('#matchList .hitPlay').first.click()
            ready(page,"document.querySelector('#audio').currentTime>"+str(first['start']+.04)+"&&document.querySelector('#listenRef').paused")
    if reference:
        assert '术语备注仅本机' in meta['ref_note'] and '术语备注仅本机' not in raw.decode()
        assert sha((d/'ref.wav').read_bytes())==meta['ref_sha256']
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
    if reference:replay()
    page.locator('article .segtime').last.click()
    last=result['segments'][-1]
    ready(page,"document.querySelector('#audio').currentTime>"+str(min(last['end']-.04,last['start']+.06)))
    assert page.locator('#audio').evaluate('el=>el.duration')>0
    row=dict(id=rid,source=path.name,source_hash=sha(path.read_bytes()),seconds=meta['duration'],s=n,diff=differences,
             upload_to_page_sec=round(elapsed,3),phase=phases,audio_hash=meta['audio_sha256'],result_hash=meta['result_sha256'],
             complete=True,offline=True,online=True)
    for key in ['version','old_sec','new_sec','old_calls','new_calls','peak_mib','elapsed']:
        row[key]=result.get(key)
    if reference:
        row.update(reference=reference.name,reference_hash=sha(reference.read_bytes()),ref_hash=meta['ref_sha256'],query=result['query'],ref_calls=result['ref_calls'])
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',type=Path,help='已经获准上传的实测样例')
    p.add_argument('--reference',type=Path,help='可选，额外上传一条已获准实测的孤词录音')
    args=p.parse_args()
    targets=[v.resolve(strict=True) for v in args.inputs]
    reference=args.reference.resolve(strict=True) if args.reference else None
    service=existing()
    if not service: raise RuntimeError('请先启动本机对比台。')
    url='http://127.0.0.1:'+str(service[0])+'/'
    out=HERE/'实测验收.jsonl'
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        try:
            page=browser.new_page()
            page.set_default_timeout(8000);errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            for path in targets:
                row=check(page,url,path,reference)
                assert not errors,errors
                print(row,flush=True)
                with out.open('a',encoding='utf8') as f:print(json.dumps(row,ensure_ascii=False),file=f)
        finally:browser.close()
if __name__=='__main__':main()
