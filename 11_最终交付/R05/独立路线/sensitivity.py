"""Changing the number of acoustically unrelated enrolled words. No refit on targets."""
from deploy import *
from dev import truth,score as metrics
def piece(bank,a,b):
    p=(bank['idx']>=a)&(bank['idx']<b)
    qcuts=bank['qcuts'];lo,hi=np.where(p)[0][[0,-1]]
    out={**bank,'idx':bank['idx'][p]-a,'qcuts':qcuts[lo:hi+2]-qcuts[lo],'q98':bank['q98'][a:b]}
    for l in LAYERS:out[f'q{l}']=bank[f'q{l}'][qcuts[lo]:qcuts[hi+1]]
    return out
def expand(bank,n):
    k=len(bank['q98'])
    rep=(n+k-1)//k
    out=dict(bank)
    out['idx']=np.concatenate([bank['idx']+i*k for i in range(rep)])
    out['qcuts']=np.r_[0,np.cumsum(np.tile(np.diff(bank['qcuts']),rep))].astype(np.int32)
    for l in LAYERS:out[f'q{l}']=np.tile(bank[f'q{l}'],(rep,1))
    out['q98']=np.tile(bank['q98'],rep)
    return piece(out,0,n)
def test():
    b=load(HERE/'dev.bank_avg.npz')
    xs=read('dev','inputs')
    y=truth()
    env=load_env()
    orig=read('dev','queries')
    vs=read('dev','altbridge')
    waves=[sf.read(json.loads(l)['audio'],dtype='float32')[0] for l in open(PANEL/'dev.queries.jsonl')]
    t=time.time()
    # Replay an actual cached utterance and its eight encoder outputs for an isolated registration timing.
    padded=[]
    for (_,_,_,_,lo,hi,m),z in zip(json.loads((HERE/'dev.bridge.json').read_text())['records'][:8],vs[:8]):
        i=lo//16000*13+(lo%16000)//1280
        n=m//16000*13+((m%16000)+1279)//1280
        g=z.new_zeros((n,*z.shape[1:]));g[i:i+len(z)]=z;padded.append(g)
    v=iter([orig[:1],padded])
    saved=HERE/'self.single.npz'
    base=build([waves[0]],lambda a:next(v),saved)
    r1,l1=infer(base,xs[:2]);r2,l2=infer(load(saved),xs[:2])
    assert np.array_equal(r1,r2) and np.array_equal(l1,l2)
    print('[ONE]',round(time.time()-t,3),saved.stat().st_size)
    for n in [1,60,300,500]:
        q=base if n==1 else [expand(one,n) for one in b]
        for frames in [65,260]:
            x=[torch.cat(xs[:10],0)[:frames]]
            infer(q,x)
            dt=[]
            for j in range(8):
                begin=time.perf_counter();s,l=infer(q,x)
                dt.append((time.perf_counter()-begin)*1e3)
            print('[TIMING]',n,frames,np.percentile(dt,[50,95]).round(2).tolist(),s.shape)
    ref=np.load(HERE/'dev.port_avg.npy')
    print('[BASE]',metrics(y,ref))
    for chunk in (30,15):
        t=time.time()
        pred=[]
        for start in range(0,len(waves),chunk):
            stops=start+chunk
            banks=[fit(*crop_query(waves[start:stops],orig[start:stops]),env,'direct'),fit(*bridged(vs[start*8:stops*8],False),env,'avg')]
            pred.append(np.vstack([infer(banks,xs[i:i+80])[0] for i in range(0,len(xs),80)]))
        u=np.hstack(pred)
        print('[SUBBANK]',chunk,round(time.time()-t,2),metrics(y,u),np.quantile(abs(u-ref),[.5,.9,.99]).round(4).tolist(),float(np.corrcoef(u.ravel(),ref.ravel())[0,1]))
        np.save(HERE/f'chunk{chunk}.npy',u)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2,user_api='blas'):test()
    print('[DONE]')
