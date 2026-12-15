"""Independent inference-only smoke checks on R06 development audio."""
from blind import *
from ctcpath import checkdp
from acoustic import train_data
import torch

def run():
    torch.set_num_threads(2)
    checkdp()
    m=matcher()
    a=dict(np.load("/dev/shm/r07/dev.npz"))
    h=hidden("dev",a)
    t=int(a["offsets"][1])
    scores=a["scores"][:t]
    def predict(m,ix):
        return m.scan(h[:t],[0,t],scores[:,ix],a["cut"][ix],a["sd"][ix])["joint"]
    ix=np.arange(len(m.names))
    z=predict(m,ix)
    expected=np.load(L/"blind_dev.npz")["joint"][:1]
    np.testing.assert_allclose(z,expected,atol=.0002)
    rng=np.random.default_rng(74)
    order=rng.permutation(len(m.names))
    vocab=Matcher(m.clf)
    _,_,ss=train_data()
    for j in order:
        w=m.names[j]
        vocab.enroll(w,ss[w],w)
    np.testing.assert_allclose(predict(vocab,order),z[:,order],atol=.0002)
    single=Matcher(m.clf)
    single.enroll("arbitrary",ss[m.names[0]],spelling="🟢")
    assert np.isfinite(predict(single,np.array([0]))).all()
    times=[]
    for _ in range(24):
        t0=time.perf_counter()
        predict(m,ix)
        times.append((time.perf_counter()-t0)*1000)
    print("exact and permutation checks passed, anonymous registration passed")
    print("audio frames",t,"queries",len(ix),"CPU joint ms median/p95",np.quantile(times,[.5,.95]).round(3))
if __name__=="__main__":run()
