"""Fixed diagnostics and sound-only fusion. No text score is consumed."""
from gridscore8 import *
from collections import defaultdict
from numba import njit
@njit(cache=False)
def sequence_ap(target,groups,mult):
    out=np.zeros(len(mult),dtype='f8')
    for n in range(len(mult)):
        item=0;hit=0;s=0.
        for j in range(len(target)):
            w=mult[n,groups[j]]
            if w==0:continue
            if target[j]:
                for k in range(1,w+1):s+=(hit+k)/(item+k)
                hit+=w
            item+=w
        out[n]=s/max(1.,hit)
    return out

def boot(methods,y,groups):
    names=list(methods)
    levels,idx=np.unique(groups,return_inverse=True)
    count=len(levels)
    rg=np.random.default_rng(815196+count)
    resample=rg.multinomial(count,[1/count]*count,999).astype('i')
    weights=np.vstack([np.ones(count,dtype='i'),resample])
    out={}
    for name,s in methods.items():
        z=(-s.ravel()).argsort(kind='stable')
        target=y.ravel()[z];gi=idx[z]
        ap=sequence_ap(target,gi,weights)
        r=(-s).argsort(1).argsort(1).ravel()[z]
        h=np.bincount(gi[(r==0)&target],minlength=count)
        pos=np.bincount(gi[target],minlength=count)
        rate=(weights@h)/np.maximum(1,weights@pos)
        if name==names[0]:start=ap;start_hit=rate
        def q(v):return [round(float(x),6) for x in (v[0],*np.quantile(v[1:],[.025,.975]))]
        out[name]=dict(ap=q(ap),ap_vs_reference=q(ap-start),hit=q(rate),hit_vs_reference=q(rate-start_hit))
    return dict(groups=count,comparison=out)
def spread(q):return float(np.diff(np.quantile(q,[.5,.985]))[0])
def fixedblend(a,ba,b,bb):
    return .50*normalize(a,ba)/spread(ba)+.50*normalize(b,bb)/spread(bb)
def evidence(name,part,ref='patchA'):
    w,rt,xs,v,y=material('hearB',part)
    base,bg,btime=paired(part,v,w,y,ref)
    path=HERE/f'scores.{name}.{part}.npz'
    with np.load(path) as z:
        assert z['ids'].tolist()==[r['id'] for r in v] and z['words'].tolist()==w and np.array_equal(y,z['y'])
        a,t,b=z['raw'],z['t'],z['bg']
    allmethods={ref:normalize(base,bg),'grid':normalize(a,b),'mean':fixedblend(a,b,base,bg)}
    data=dict(name=name,part=part,reference=ref,reference_file=digest(C/f'meta8.{ref}.{part}.npz'),
              candidate=digest(path),code=digest(Path(__file__)),bg_scale=[spread(bg),spread(b)],metrics={})
    for k,s in allmethods.items():
        score1=details(v,w,y,s,part)
        rr=(-s).argsort(1).argsort(1)
        fixed=allmethods[ref]
        r0=(-fixed).argsort(1).argsort(1)
        score1['first_gain']=int((y&(rr==0)&(r0>0)).sum())
        score1['first_harm']=int((y&(rr>0)&(r0==0)).sum())
        data['metrics'][k]=score1
        print('[SCORE]',part,k,score1['all'],score1['first_gain'],score1['first_harm'])
    if part=='proxy':
        from proxy8 import targets
        s=targets()[0]
        data['proxy_support']=dict(words=len(w),original=sum(r['form']==0 for r in s),
            unique_group=len({r['group'] for r in s}),unique_query=len({r['group'] for r in v}),
            positive_pairs=int(y.sum()),distinct_positive_utterances=int(y.any(1).sum()),
            group_cross=int(sum(s[j]['group']!=v[i]['group'] for i,j in zip(*np.where(y)))),
            text_cross=int(sum(s[j]['ref']!=v[i]['ref'] for i,j in zip(*np.where(y)))))
        groups=np.repeat(np.array([r['group'] for r in v]),len(w))
        for key,g in [('query',groups),('word',np.tile(np.arange(len(w)),len(v))),
                      ('source',np.tile(np.array([r['group'] for r in s]),len(v)))]:
            data[key]=boot(allmethods,y,g)
            print('[AP]',key,[v['ap_vs_reference'] for v in data[key]['comparison'].values()])
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('parts',nargs='+');p.add_argument('--ref',default='patchA')
    h=p.parse_args()
    torch.set_num_threads(2)
    for part in h.parts:
        assert part in ('proxy','dev','old','cold')
        out=evidence(h.name,part,h.ref)
        print('[DONE]',part,write(f'jury.{h.name}.{h.ref}.{part}.json',out))
