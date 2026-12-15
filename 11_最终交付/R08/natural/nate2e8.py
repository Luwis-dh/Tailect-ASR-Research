"""After-seal regression on wholly artificial input. This check is separate from the locked scorer.
The directory root for simulated model files is an empty temporary folder, never the project formal tree.
"""
from natmetrics8 import *
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout,chdir
from types import SimpleNamespace
import io
import natscore8 as s
LOCK='9fa47d91291a7f7cbaa4a73bdb65390fe49ef979dd3e156df0bc8908c9fe7151'
def fake(width):
    n=196;k=width//2;words=['x%04dz'%i for i in range(width)]
    tags=[dict(word=w,grade=int(i%k>=7),freq=0 if k==60 else 2,edge=i%3==0,sources=(i%5)+1,matched=i%k,pos=i<k) for i,w in enumerate(words)]
    g=[dict(id='d'+str(i),ref='a'+(words[i%k] if i<k else 'm')+'b',sec=2.,group='g'+str(i)) for i in range(n)]
    parts=dict(all=list(range(n)),strict=list(range(10,39)),clear=list(range(10,23)),long=list(range(43)))
    return g,access(g,tags,parts)
def check(part,width):
    # During this function every relative path points into a new empty simulation sandbox.
    assert not Path('R08').exists()
    Path('R08/natural').mkdir(parents=True)
    area=Path('R08/formal/artificial')/part
    area.mkdir(parents=True)
    g,m=fake(width)
    candidate=dict()
    a=['natscore8.py',part,'--seal',LOCK,'--text']
    for k in MODELS:
        rows=[]
        for i,z in enumerate(g):
            t=z['ref'] if k=='r08' else 'nonsense'
            row=dict(id=z['id'],text=t,complete=True,perf=dict(duration=2.,time=.1,peak=0))
            if k in ('r07','r08','script','swap'):row['hits']=[]
            rows.append(row)
        p=area/(k+'.jsonl')
        p.write_text(''.join(canonical(z)+'\n' for z in rows))
        a.append(k+'='+str(p));candidate[k]=p
    a.append('--sound')
    rand=np.random.default_rng(507)
    for k in ACOUSTIC:
        p=area/(k+'.npz')
        score=rand.random(m.y.shape)
        np.savez(p,score=score,raw=score,t=np.zeros_like(score),qid=np.array(m.qid),rid=np.array(m.words))
        a.append(k+'='+('none' if k=='r07' else '0.5')+','+str(p))
    # Only the already verified manifest lookup, host binding and artificial fixtures are injected.
    def verify(t):assert t==LOCK
    s.host=lambda:None;s.checkpanel=lambda _: (g,m);s.verify=verify
    sys.argv=a
    with redirect_stdout(io.StringIO()):
        s.main()
        p=N/(part+'_score.json')
        original=sha(p);x=json.loads(p.read_text())
        assert x['seal']==LOCK and x['forms']==width and x['segments']==196
        assert x['results']['all']['asr']['r08']['literal']['recall']==1.
        assert x['results']['all']['asr']['r07']['literal']['recall']==0.
        assert p.stat().st_mode&0o777==0o600
        s.main()
        assert sha(p)==original
        with candidate['v51'].open('a') as stream:stream.write('\n')
        try:s.main()
        except AssertionError:pass
        else:raise AssertionError()
        assert sha(p)==original
        q=N/'private.jsonl';q.write_text('dummy')
        sys.argv[5]='v51='+str(q)
        try:s.main()
        except AssertionError:pass
        else:raise AssertionError()
    return dict(n=196,cols=width,stable=True,rejected_drift=True,rejected_outside=True,mode600=True)
def main():
    assert not os.getenv('CUDA_VISIBLE_DEVICES') and sys.flags.optimize==0
    s.verify(LOCK)
    checks={}
    for k,n in [('natural',120),('scarce',92)]:
        with TemporaryDirectory(dir=N,prefix='artificial-') as tmp:
            with chdir(tmp):checks[k]=check(k,n)
    public(N/'e2e8.json',dict(checks=checks,source=sha(__file__),seal=LOCK))
if __name__=='__main__':
    try:main()
    except Exception as e:fail(e)
