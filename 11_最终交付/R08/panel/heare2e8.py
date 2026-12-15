"""Synthetic in-memory-matrix and command-line integration exercise on the authorized host.
Temporary redirected inputs are generated inside panel/ and removed at exit. No real predictions.
"""
from hearscore8 import *
import tempfile,contextlib
def exercise(part,folder):
    meta=metadata(part);rng=np.random.default_rng(812002)
    root=folder/part;root.mkdir()
    qi=rng.permutation(meta.n);ri=rng.permutation(meta.m)
    paths=[];manual=[]
    for k in range(2):
        path=root/(str(k)+'.npz');paths.append(path)
        raw=rng.uniform(0.,1.,meta.y.shape).astype('f')
        score=raw+rng.uniform(-.1,.1,raw.shape).astype('f')
        score[meta.y]+=np.float32(.6*k)
        t=(rng.uniform(0.,1.,meta.y.shape)*meta.sec[:,None]).astype('f')
        np.savez(path,qid=np.asarray(meta.qid)[qi],rid=np.asarray(meta.words)[ri],
            raw=raw[np.ix_(qi,ri)],score=score[np.ix_(qi,ri)],t=t[np.ix_(qi,ri)])
        pred=score>=.995
        expected=meta.y&meta.new;pos=pred&meta.new
        events=int(expected.sum())
        hits=int((expected&pos).sum());bad=int((~expected&pos).sum())
        manual.append((events,hits,bad))
    target=root/'summary.json';sensitive=root/'detail.json'
    cli=['hearscore8.py',part,'A=0.995,'+str(paths[0]),'B=0.995,'+str(paths[1]),'--out',str(target)]
    args=sys.argv
    try:
        sys.argv=cli+['--private',str(sensitive)]
        with contextlib.redirect_stdout(io.StringIO()):
            if meta.private:
                try:execute()
                except AssertionError:pass
                else:raise AssertionError('private output for calls was not rejected')
                assert not target.exists() and not sensitive.exists()
                sys.argv=cli
            execute()
    finally:sys.argv=args
    obj=json.loads(target.read_text())
    assert obj['base']=='A' and set(obj['models'])=={'A','B'}
    assert not re.search(r'[\u4e00-\u9fff]|\.wav|/root/|"qid"|"rid"|"word"\s*:\s*"',target.read_text())
    assert sensitive.exists()!=meta.private
    if not meta.private:detail=json.loads(sensitive.read_text())
    for k,name in enumerate(('A','B')):
        e,hits,bad=manual[k]
        tab=obj['models'][name]['groups']['new']
        assert tab['n']==e and tab['accept']['hit']==hits and tab['accept']['fp']==bad
        assert tab['changes']['hit']['net']==hits-manual[0][1] and tab['changes']['fp']['net']==bad-manual[0][2]
        if not meta.private:
            assert len(detail[name]['terms'])==meta.m
            assert sum(z['accept']['fp'] for z in detail[name]['terms'] if z['kind']=='new')==bad
            assert sum(z['kind']=='new' for z in detail[name]['terms'])==int(meta.new.sum())
    print('[CHECK]',part,'paired matrices, privacy and output passed',flush=True)
if __name__=='__main__':
    try:
        assert len(sys.argv)==1
        with tempfile.TemporaryDirectory(dir=ROOT8,prefix='simulated_') as tmp:
            for part in ('core','cut','phone','general','playback'):exercise(part,Path(tmp))
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[a.lineno for a in traceback.extract_tb(ex.__traceback__)],flush=True)
        raise SystemExit(1)
