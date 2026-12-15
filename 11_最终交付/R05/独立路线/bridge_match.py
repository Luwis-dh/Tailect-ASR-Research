from matcher import *
import torch.nn.functional as F

def avg(group):
    n=round(float(np.median([len(z) for z in group])))
    return torch.stack([F.interpolate(z.float().reshape(len(z),-1).T[None],size=n,mode='linear',align_corners=False)[0].T.reshape(n,*z.shape[1:]) for z in group]).mean(0)

def bank_query(part,kind):
    from bridge import CFG
    x=read(part,'altbridge')
    orig,idx=segments(read(part,'queries'),part,0,False)
    N=len(CFG)
    groups=[x[j:j+N] for j in range(0,len(x),N)]
    assert len(groups)==len(orig)
    ans=[]
    for g,r in zip(groups,orig):
        if kind=='raw':ans.append(g[0])
        elif kind=='two':ans.append(avg(g[:2]))
        elif kind=='speed':ans.append(avg(g[2:4]))
        elif kind=='pitch':ans.append(avg(g[4:]))
        elif kind=='avg':ans.append(avg(g))
        elif kind=='avg_center':ans.append(avg(g)[1:-1] if len(avg(g))>=6 else avg(g))
        elif kind=='plus':ans.append(avg(g+[r,r,r]))
        else:raise ValueError(kind)
    return ans,idx

def trial(part,kind):
    layers=(18,24)
    q,idx=bank_query(part,kind)
    b=background();t=read(part,'inputs')
    maps=project(q,b,layers)
    bank,s,w=run(maps,layers,idx,cuts(q),b,t)
    f=HERE/(part+'.bridge_'+kind)
    np.savez(str(f)+'.bank.npz',**bank)
    np.save(str(f)+'.npy',s)
    np.save(str(f)+'.loc.npy',w)
    if part=='dev':
        from dev import score,truth
        y=truth()
        other=np.load(HERE/'dev.alt.npy')
        print('[METRIC]',kind,score(y,s),score(y,(s+other)/2))
    return s
if __name__=='__main__':
    start=time.time()
    for kind in sys.argv[2:]:
        trial(sys.argv[1],kind)
        print('[PROGRESS]',kind,round(time.time()-start,1))
    print('[DONE]')
