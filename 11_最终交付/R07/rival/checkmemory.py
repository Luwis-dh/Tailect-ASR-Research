"""Run inside the authorized project. No reference text used for search."""
from memory import *
from acoustic import train_data
from blind import L
import tempfile,time,json

def test():
    torch.set_num_threads(2)
    _,_,supports=train_data()
    words=sorted(json.load(open("R06/solo.json")))
    m=Memory()
    for w in words:m.enroll(w,supports[w],w)
    m.enroll("hidden-id",supports[words[0]])
    a=dict(np.load("/dev/shm/r07/dev_ctc.npz"))
    h=a["h"][:a["offsets"][1]]
    v=m.scan(h,-1e6)
    assert len(v)==65
    with tempfile.TemporaryDirectory(dir=L) as d:
        path=Path(d)/"memory.npz"
        m.save(path)
        try:m.save(path)
        except FileExistsError:pass
        else:raise AssertionError("unsafe overwrite")
        r=Memory().load(path)
        assert r.scan(h,-1e6)==v
        print("reload verified",len(v),"entries",path.stat().st_size,"bytes")
        for n in (1,2,5,7,25,92):assert len(r.scan(h[:n],-1e6))==65
        rng=np.random.default_rng(270)
        assert len(r.scan(rng.normal(size=(11,4096)).astype(np.float32),-1e6))==65
        t=[]
        for _ in range(32):
            t0=time.perf_counter()
            r.scan(h)
            t.append((time.perf_counter()-t0)*1000)
        print("scan ms, median/p95",np.quantile(t,[.5,.95]).round(3))
        print("valid short segments and concatenated encoder tape passed")
if __name__=="__main__":test()
