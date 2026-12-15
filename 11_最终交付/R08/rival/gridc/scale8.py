"""Training-background calibration and vocabulary-growth stress test.

No new evaluation set, labels or weights. Only historical proxy and cold scores.
Audits literal occurrences; accidental aliases and unlabeled readings remain possible.
"""
from ceval8 import *
from collections import OrderedDict
SEED=85368
RINGS=4
SIZES=(1,4,8,16,32,64)
def signature(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def partitions():
    # Existing calibration rows and disjoint members of the *training* pool, not test data.
    _,g,ix=getfit('hearB')
    assert len(g)==55801 and [k for k,v in ix]==['learn','augment']
    original=getpart('learn')
    choice=lambda r:r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK
    indices=[i for i,r in enumerate(original) if choice(r)]
    random.Random(845).shuffle(indices)
    byid={z['id']:i for i,z in enumerate(g)}
    take=[byid[original[i]['id']] for i in indices[:1024]]
    learn=len(ix[0][1])
    assert len(set(take))==1024 and max(take)<learn
    assert all(choice(g[t]) for t in take)
    gp={g[i]['group'] for i in take if g[i]['group']}
    active=set(take)
    seen={k:{g[t][k] for t in take} for k in ('sha','ref')}
    rng=random.Random(SEED)
    seq=[i for i,r in enumerate(g) if choice(r) and i not in active]
    rng.shuffle(seq)
    pre=OrderedDict(original=take,other_group=[],unmapped=[],same_learn=[],same_augment=[])
    for i in seq:
        r=g[i]
        if any(r[k] in seen[k] for k in seen):continue
        label=('unmapped' if not r['group'] else 'other_group' if r['group'] not in gp else
               'same_learn' if i<learn else 'same_augment')
        if len(pre[label])>=1024:continue
        pre[label].append(i)
        for k in seen:seen[k].add(r[k])
    assert all(len(z)>=40 for z in pre.values())
    assert len(pre['same_learn'])==len(pre['same_augment'])==1024
    indices=sum(pre.values(),[])
    assert len(set(indices))==len(indices)
    assert len({g[i]['sha'] for i in indices})==len(indices)
    details=OrderedDict()
    for k,ids in pre.items():
        eg=[g[i] for i in ids]
        details[k]=dict(rows=len(ids),groups=len({r['group'] for r in eg if r['group']}),
            unknown=sum(not r['group'] for r in eg),origin=dict(Counter(r['src'] for r in eg)),
            texts=len({r['ref'] for r in eg}),anchor=signature([r['id'] for r in eg]))
    return g,pre,details,indices

def rings(n):
    rng=random.Random(SEED+19*n)
    for _ in range(RINGS):
        seq=list(range(n));rng.shuffle(seq)
        for i in range(n):yield seq[i:]+seq[:i]
def ratio(a,b):
    return round(float(a/b),6) if b else None
def basic(s):
    return [round(float(v),5) for v in (np.mean(s),*np.quantile(s,[.05,.95]))]
def sweep(a,y,b):
    # Include each candidate exactly k*RINGS times. Positive and negative rates
    # use fixed denominators across permutations. Empty rows always use the full bank.
    empty=~y.any(1)
    n=a.shape[1];steps=SIZES+(n,)
    assert a.shape==y.shape and b.shape==(1024,n) and empty.any()
    plans=list(rings(n))
    records={k:[] for k in steps}
    for perm in plans:
        # Sweep in increasing k. Ties go to earliest insertion.
        zz=a[:,perm]
        actual=y[:,perm]
        idx=zz[:,:1].copy().ravel()
        active=actual[:,0].copy()
        maxima=np.maximum.accumulate(b[:,perm],axis=1)
        levels={k:cutoff(maxima[:,k-1:k]) for k in steps}
        assert all(levels[i]<=levels[j] for i,j in zip(steps,steps[1:]))
        for j in range(n):
            if j:
                better=zz[:,j]>idx
                idx[better]=zz[better,j]
                active[better]=actual[better,j]
            k=j+1
            if k not in steps:continue
            mask=actual[:,:k]
            pos=zz[:,:k][mask]
            row=[len(pos),int(active.sum()),levels[k]]
            for target in (levels[k],levels[16]):
                row.extend([int((pos>target).sum()),int((idx[empty]>target).sum()),
                           int(((idx>target)&active).sum())])
            records[k].append(row)
    summary={}
    for k in steps:
        exposure=np.bincount(np.array(plans)[:,:k].ravel(),minlength=n)
        assert np.all(exposure==k*RINGS)
        z=np.array(records[k],float)
        pos=z[:,0].sum()
        assert pos==k*RINGS*y.sum()
        r=dict(exposures=int(pos),first=ratio(z[:,1].sum(),pos),threshold=basic(z[:,2]))
        for name,j in [('rebuild',3),('keep16',6)]:
            r[name]=dict(all_hits=ratio(z[:,j].sum(),pos),
               empty_rows=ratio(z[:,j+1].sum(),empty.sum()*len(plans)),
               first_hits=ratio(z[:,j+2].sum(),pos),empty_count=basic(z[:,j+1]))
        summary[str(k)]=r
    assert summary['16']['keep16']==summary['16']['rebuild']
    assert abs(summary[str(n)]['rebuild']['all_hits']-((a>cutoff(b))&y).sum()/y.sum())<1e-6
    return dict(empty=int(empty.sum()),queries=len(y),targets=int(y.sum()),dicts=len(plans),
         permutations=signature(plans),rings=RINGS,steps=summary)

def levels(a,y,train,sizes):
    # Independent controls calibrate on other training rows with the same threshold rule.
    result={}
    for key in ('original','same_learn','same_augment'):
        val=cutoff(train[key])
        z=a>val;empty=~y.any(1)
        row=dict(threshold=round(val,6),hit=int((z&y).sum()),fp=int((z&~y).sum()),
            empty=int((z.any(1)&empty).sum()),background={})
        for name,data in train.items():
            mask=data.max(1)>val
            lens=sizes[name]
            def report(flag):return [int(flag.sum()),int(mask[flag].sum())]
            row['background'][name]=dict(n=len(data),count=int(mask.sum()),short=report(lens<=39),
                  mid=report((lens>39)&(lens<=91)),long=report(lens>91))
        result[key]=row
    return result

def check():
    a=np.zeros((3,74));y=np.zeros_like(a,dtype=bool)
    a[0,0]=6;a[0,15]=7;a[1,3]=8;a[2,4]=9;y[0,0]=True;y[1,3]=True
    b=np.zeros((1024,74));b[:15,:]=5
    demo=sweep(a,y,b)
    assert demo['steps']['1']['first']==1
    assert demo['steps']['74']['first']==.5
    assert demo['steps']['74']['rebuild']==dict(all_hits=1.,empty_rows=1.,first_hits=.5,empty_count=[1.,1.,1.])
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tic=time.monotonic();check()
    g,cells,info,ids=partitions()
    print('[COLLECTION]',info,flush=True)
    allrows,xs=fitdata('hearB');assert all(r['id']==s['id'] for r,s in zip(g,allrows,strict=True))
    sizes={k:np.asarray([len(xs[i]) for i in ids]) for k,ids in cells.items()}
    for key,s in sizes.items():info[key]['frames']=basic(s)
    fixed=checkbg()
    assert all(torch.equal(xs[i],f) for i,f in zip(cells['original'],fixed,strict=True))
    remaining=[xs[i] for i in ids[1024:]]
    cuts=np.cumsum([len(z) for z in cells.values()])[1:-1]-1024
    out=dict(code=digest(Path(__file__)),calibration=digest(HERE/'ceval8.py'),seed=SEED,groups=info,sets={})
    for part in ('proxy','cold'):
        w,r,q,v,y=material('hearB',part)
        assert len(w)==(112 if part=='proxy' else 74)
        for i in ids:assert not any(z in g[i]['ref'] for z in w)
        eligible=[i for i,x in enumerate(g) if x['kind']!='phone']
        literals=sum(any(z in g[i]['ref'] for z in w) for i in eligible)
        out['sets'][part]=dict(words=len(w),controlled_rows=len(eligible),literal_rows=literals)
        for name in ('gridB','gridC'):
            net=restore(name)
            path=MODELHOME[name]/f'scores.{name}.{part}.npz'
            with np.load(path) as z:
                assert z['words'].tolist()==w and z['ids'].tolist()==[f['id'] for f in v]
                assert np.array_equal(z['y'],y)
                a,b=z['raw'],z['bg']
            key=net.key(torch.stack([resample(t,16) for t in r]).float())
            rerun,_=score(net,key,remaining)
            train=dict(zip(cells,[b]+list(np.split(rerun,cuts)),strict=True))
            assert all(len(s)==len(cells[k]) for k,s in train.items())
            threshold=levels(a,y,train,sizes);expand=sweep(a,y,b)
            out['sets'][part][name]=dict(prediction=digest(path),recalibration=threshold,growth=expand)
            print('[CALIBRATE]',part,name,threshold['original'],flush=True)
            print('[GROWTH]',part,name,expand['steps'][str(len(w))],round(time.monotonic()-tic,1),flush=True)
    write('scale8.json',out)
if __name__=='__main__':main()
