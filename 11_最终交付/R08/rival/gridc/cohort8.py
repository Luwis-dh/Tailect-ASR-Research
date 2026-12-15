"""Can nearby training sounds expose false alarms? Historical-only diagnostic.
Labels and spelling are never consulted while choosing or comparing alternative sounds.
"""
from ceval8 import *
from listener8 import spanmask
from torch.nn.utils.rnn import pad_sequence
K=4
def select_cohort(net,panels):
    # All support tensors originated in the 55,801-row teaching plan. One search for both panels.
    h=load(out('hearB'),mmap=True)
    d=load(outpath('hearB',90000,817),mmap=True)
    assert h['checksum']==d['digest']==digest(D/'hearB.pt')
    checks=load(HERE/'confusers.pt')['spec']
    assert checks['support']==digest(outpath('hearB',90000,817)) and checks['dialogue']==digest(out('hearB'))
    vals=[d['refs'],h['values']]
    n=[len(z) for z in vals];keys=[];prob=[]
    query=torch.cat([p[0] for p in panels.values()])
    u=torch.nn.functional.normalize(query.flatten(1),dim=-1)
    parts=[]
    for v in vals:
        for r in v.split(384):
            c,e=net.key(r.float())
            s=u@torch.nn.functional.normalize(c.flatten(1),dim=-1).T
            parts.append(s)
    scores=torch.cat(parts,dim=1)
    scores[scores>.90]=-1
    rng=np.random.default_rng(908449)
    start=0;res={}
    for part,raw in panels.items():
        stop=start+len(raw[0])
        s=scores[start:stop];start=stop
        near=s.topk(24,dim=1).indices
        # Require genuinely different support rows, not adjacent variants from the same source.
        # Only source IDs enter this rule, never the target spelling.
        sources=[v[0] for v in d['plan']]+h['supports']
        chosen=[]
        for row in near.tolist():
            used=set();items=[]
            for j in row:
                if sources[j] in used:continue
                used.add(sources[j]);items.append(j)
                if len(items)==K:break
            assert len(items)==K
            rnd=[]
            for j in items:
                left,right=(0,n[0]) if j<n[0] else (n[0],sum(n))
                for _ in range(40):
                    k=int(rng.integers(left,right))
                    if sources[k] not in used:break
                assert sources[k] not in used
                used.add(sources[k]);rnd.append(k)
            chosen.append(items+rnd)
        ids=torch.tensor(chosen,dtype=torch.long)
        sim=s.gather(1,ids)
        def get(i):
            return vals[0][i] if i<n[0] else vals[1][i-n[0]]
        rr=torch.stack([get(i) for i in ids.flatten().tolist()])
        c,e=net.key(rr.float())
        size=len(raw[0])
        bank=(torch.cat([raw[0][:,None],c.view(size,2*K,*c.shape[1:])],1),
              torch.cat([raw[1][:,None],e.view(size,2*K,*e.shape[1:])],1))
        audit=dict(query=size,bank=sum(n),min=float(sim[:,:K].min().item()),near=float(sim[:,:K].mean().item()),
            random=float(sim[:,K:].mean().item()),index=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
        assert audit['min']>0
        res[part]=bank,audit
        note('[COHORT]',part,audit)
    return res

def soundtracks(net,xs):
    hs=[];gs=[]
    for i in range(0,len(xs),32):
        rows=xs[i:i+32]
        u=pad_sequence(rows,batch_first=True).float()
        m=spanmask(torch.tensor(list(map(len,rows))),u.size(1))
        q,e=net.search(u,m)
        hs.append(q[m]);gs.append(e[m])
    return torch.cat(hs),torch.cat(gs)
def alternatives(net,bank,xs,a,t):
    # Only original top five candidates and additional nonnegative peaks are challenged.
    ranked=(-a).argsort(1).argsort(1)
    rows,cols=np.where((ranked<5)|(a>=0))
    n=2*K+1
    track,level=soundtracks(net,xs)
    off=np.cumsum([0]+list(map(len,xs)))
    values=[]
    # Exact receptive field of the three dilated convolutions. The query was encoded first.
    for j in range(0,len(rows),192):
        i=rows[j:j+192];k=cols[j:j+192]
        point=torch.tensor(off[i]+t[i,k])
        frame=point[:,None]+torch.arange(-7,8)[None,:]
        valid=(frame>=torch.tensor(off[i])[:,None])&(frame<torch.tensor(off[i+1])[:,None])
        frame=frame.clamp(0,len(track)-1)
        comp=torch.einsum('bthd,bwphd->bwthp',track[frame],bank[0][k])
        q=level[frame][:,None,:].expand(len(i),n,15).reshape(-1,15)
        s=bank[1][k].mean(2).reshape(-1)
        mask=valid[:,None,:].expand(len(i),n,15).reshape(-1,15)
        val=net.decide(comp.flatten(0,1),q,s,mask).reshape(len(i),n,15)[:,:,7]
        values.append(val)
    score=torch.cat(values)
    diff=float(np.max(np.abs(score[:,0].numpy()-a[rows,cols])))
    assert diff<.005,diff
    revised={}
    for tag,c in [('near',score[:,1:K+1]),('random',score[:,K+1:])]:
        adjust=.5*c.topk(2,dim=1).values.mean(1).clamp(0.,4.).numpy()
        v=a.copy();v[rows,cols]-=adjust
        revised[tag]=v
    return dict(raw=a,**revised),dict(challenged=len(rows),cells=a.size,exact_delta=diff,
        moved_near=int((revised['near']!=a).sum()),moved_random=int((revised['random']!=a).sum()))
@torch.inference_mode()
def main(name):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tic=time.monotonic()
    net=restore(name)
    bg=checkbg()
    data={p:material('hearB',p) for p in ('proxy','cold')}
    keys={p:net.key(torch.stack([resample(x,16) for x in items[1]]).float()) for p,items in data.items()}
    library=select_cohort(net,keys)
    note('[READY]',round(time.monotonic()-tic,1))
    out=dict(name=name,method='subtract .50 of mean two highest clipped [0,4] at same peak; screen top5 or logit>=0',
        script=digest(Path(__file__)),scoring=digest(HERE/'ceval8.py'),design=DESIGN,results={})
    for part,(w,rt,xs,v,y) in data.items():
        bank,audit=library[part]
        a,t,b,sig=cache(name,part,net,keys[part],xs,bg,w,v,y)
        check,j=score(net,keys[part],bg)
        assert np.max(np.abs(b-check))<.005
        bgv,bginfo=alternatives(net,bank,bg,b,j)
        query,info=alternatives(net,bank,xs,a,t)
        record=dict(audit=audit,source=sig,bg=bginfo,eval=info,versions={})
        for version,q in query.items():
            u=bgv[version]
            z=stats(q,u,t,v,y,w,np.array(list(map(len,xs))),np.array(list(map(len,bg))),
                    np.array(list(map(len,rt))),part)
            record['versions'][version]=z
            note('[COMPARE]',part,version,z['all'],z['time']['all'],round(time.monotonic()-tic,1))
        out['results'][part]=record
    note('[RSS MiB]',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    write('cohort.'+name+'.json',out)
if __name__=='__main__':main(sys.argv[1])
