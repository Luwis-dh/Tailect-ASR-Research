"""Swap and duplicate nonoverlapping speech windows within a single old utterance.
Interventions exist only in memory. Clean and intervened scores, no audio, are kept privately.
"""
from probe import *
AREA=HERE/'private3'
def change(x,span,t):
    a,b=[round(tick*16000) for tick in span]
    off=round(t*16000)
    n=b-a
    assert min(a,off)>=0 and max(a,off)+n<=len(x) and abs(a-off)>=n+1280
    mix=np.ones(n,dtype=x.dtype)
    n0=min(192,n//5)
    mix[:n0]=np.linspace(0.,1.,n0);mix[-n0:]=np.linspace(1.,0.,n0)
    r=x.copy();r[a:b]=x[a:b]*(1.-mix)+x[off:off+n]*mix
    d=x.copy();d[off:off+n]=x[off:off+n]*(1.-mix)+x[a:b]*mix
    s=r.copy();s[off:off+n]=d[off:off+n]
    assert np.allclose(s[a:b]+s[off:off+n],x[a:b]+x[off:off+n],atol=1e-6)
    assert np.array_equal(d[a:b],x[a:b]) and np.array_equal(r[off:off+n],x[off:off+n])
    return s,d,r
@torch.inference_mode()
def main():
    tic=time.monotonic()
    ref,tests=fixed();sig=setup()
    assert sig=='96af8e567e66375324455c9441f079f3dc890fad81db2bed75282e7c24f1b61e'
    assert not AREA.is_symlink()
    AREA.mkdir(exist_ok=True,mode=0o700);assert (AREA.stat().st_mode&0o077)==0
    write_once(AREA/'identity.json',dict(parent=sig,script=sha(Path(__file__))))
    version=sha(AREA/'identity.json')
    model=Detector();model.teach(ref)
    checks=0
    print('[START]',version,len(tests))
    for i,(c,path,g,entry) in enumerate(tests):
        fn='%03d.npz'%i
        with np.load(FOLDER/fn) as data:
            assert str(data['identity'])==sig and int(data['index'])==i
            t=float(data['off'])
            if t<0:continue
            x=sound(path,g)
            _,a,db=masks(x,c['span']);assert a==t and abs(db-float(data['db']))<1e-6
            z=AREA/fn
            if checks<3 or i%11==0:
                q=model.query(x)[1]
                assert np.allclose(q,data['grid'][0],atol=1e-6)
                checks+=1
        if z.exists():
            with np.load(z) as r:assert r['identity']==version and r['index']==i
            continue
        clips=change(x,c['span'],t)
        scores=np.stack([model.query(s)[1] for s in clips])
        tmp=z.with_suffix('.writing')
        with open(tmp,'wb') as f:
            np.savez_compressed(f,index=i,identity=version,parent=sha(FOLDER/fn),grid=scores)
            f.flush();os.fsync(f.fileno())
        tmp.replace(z)
        if not i or (i+1)%8==0:print('[MOVE]',i+1,round(time.monotonic()-tic,2))
    print('[MOVE READY]',len(list(AREA.glob('*.npz'))),checks,round(time.monotonic()-tic,2))
if __name__=='__main__':main()
