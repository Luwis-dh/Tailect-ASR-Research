"""Rotate independent historical supports without changing the 82-entry search size.
Replicate an independently encoded manual crop, never use its source in the same test set.
Existing 79 reference speakers are unverified. All measurements are CPU-only diagnostics.
"""
from probe import *
from assay import test_kind
from itertools import product
from collections import Counter
WORDS=('妻子','爷爷','爸爸')
def group(t):return t[2]['overlap']['speaker']
def status(t):return t[2]['overlap']['speaker_seen']
def script(t):return t[2]['overlap']['script']
def term(t):return t[0]['word']
def prior(t):
    return hashlib.sha256(('R08-contact-single-support-v1/'+t[0]['tag']).encode('utf8')).hexdigest()
def sources(tests):
    pos=[i for i,r in enumerate(tests) if test_kind(r[0])=='positive' and term(r) in WORDS]
    assert Counter(term(tests[i]) for i in pos)=={'妻子':30,'爷爷':2,'爸爸':2}
    for i in pos:
        z=tests[i][2]['overlap']
        assert not any(z[k] for k in ('id_seen','pcm_seen','script_seen','similar','embedded','same_pcm_here','same_script_here'))
    cohorts=[sorted([i for i in pos if term(tests[i])==w and group(tests[i]) and status(tests[i]) is False],key=lambda i:prior(tests[i])) for w in WORDS]
    all_donors=list(sum(cohorts,[]))
    assert list(map(len,cohorts))==[3,2,2]
    assert len({group(tests[i]) for i in all_donors})==7 and len({script(tests[i]) for i in all_donors})==7
    selections=list(product(*cohorts))
    assert len(selections)==12
    return pos,selections
def allowed(q,donors,tests):
    z=tests[q]
    return all(q!=i and script(z)!=script(tests[i]) and group(z)!=group(tests[i]) and z[2]['pcm']!=tests[i][2]['pcm'] for i in donors)
def refkey(net,x):
    y=net.frames(x)
    power=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,1))
    idx=np.flatnonzero(power>max(power.max()*.07,.0005));assert len(idx)
    a=max(0,idx[0]*320-640);b=min(len(x),idx[-1]*320+960)
    l=min(len(y)-1,int(a*13/16000));h=max(l+1,round(b*13/16000));v=y[l:h]
    return v[torch.linspace(0,len(v)-1,16).round().long()]
def cropkey(net,t,margin):
    c,path,g,_=t
    x=sound(path,g)
    a,b=[int(round(sec*16000)) for sec in c['span']]
    n=int(round(margin*16000))
    clip=x[max(0,a-n):min(len(x),b+n)]
    assert 3200<=len(clip)<=160000
    return refkey(net,clip)
def metrics(v,index,t):
    score=v.max(0);target=score[index];at=v[:,index].argmax()/13.
    a,b=t[0]['span'];rank=int((score>=target).sum())
    inside=int(a<=at<=b);first=int(rank==1)
    return np.asarray([first,int(rank<=5),inside,first*inside,rank],dtype='int32')
def summarize(data):
    if not data:return None
    out={'n':len(data)}
    for name,items in data[0][1].items():
        v=np.stack([y[name] for k,y in data])
        out[name]=v[:,:4].sum(0).tolist()+[float(np.median(v[:,4]))]
    return out
def summary(rows,tests):
    partitions={name:[] for name in ('known','strict','already','unknown',*WORDS)}
    for i,x in rows:
        t=tests[i]
        if group(t):
            partitions['known'].append((i,x));partitions[term(t)].append((i,x))
            partitions['strict' if status(t) is False else 'already'].append((i,x))
        else:partitions['unknown'].append((i,x))
    return {k:summarize(v) for k,v in partitions.items()}
@torch.inference_mode()
def run():
    tic=time.monotonic();ref,tests=fixed()
    sig=setup()
    assert sig=='96af8e567e66375324455c9441f079f3dc890fad81db2bed75282e7c24f1b61e'
    pos,banks=sources(tests)
    print('[SOURCE]',len(pos),len(banks),len(set(sum(banks,()))))
    labels=[e['word'] for e in ref];cols=[labels.index(w) for w in WORDS]
    def encode(i):return net.frames(sound(tests[i][1],tests[i][2]))
    net=Detector()
    base=torch.stack([refkey(net,sound(v['path'],v)) for v in ref])
    donors=set(sum(banks,()))
    query={i:encode(i) for i in pos}
    samples={n:{i:cropkey(net,tests[i],pad) for i in sorted(donors)} for n,pad in [('cut',0.),('pad',.08)]}
    net.grid.register(base)
    prior_scores={}
    for i,v in query.items():
        y=net.grid(v).numpy()
        with np.load(FOLDER/('%03d.npz'%i)) as z:
            assert str(z['identity'])==sig and np.allclose(y,z['grid'][0],atol=1e-6)
        prior_scores[i]=y
    results=[]
    print('[AUDIO CHECK]',len(query),round(time.monotonic()-tic,2))
    for j,ids in enumerate(banks):
        questions=[i for i in pos if allowed(i,ids,tests)]
        matrices={i:{'original':prior_scores[i]} for i in questions}
        for name in ['cut','pad','wrong','wrong2']:
            seed=base.clone()
            key=torch.stack([samples['pad' if name=='pad' else 'cut'][i] for i in ids])
            if name=='wrong':key=key.roll(1,0)
            if name=='wrong2':key=key.roll(2,0)
            seed[cols]=key
            net.grid.register(seed)
            for i in questions:
                matrices[i][name]=net.grid(query[i]).numpy()
                keep=[c for c in range(82) if c not in cols]
                assert np.allclose(matrices[i][name][:,keep],prior_scores[i][:,keep],atol=1e-6)
        records=[]
        for i in questions:
            t=tests[i];k=labels.index(term(t))
            records.append((i,{n:metrics(v,k,t) for n,v in matrices[i].items()}))
        report=summary(records,tests)
        assert report['strict']['n']==4
        row=dict(donors=[tests[i][0]['tag'] for i in ids],scores=report)
        if j==0:
            row['strict_terms']=[dict(word=term(tests[i]),label=tests[i][0]['tag'],**{n:s.tolist() for n,s in x.items()}) for i,x in records if status(tests[i]) is False]
        results.append(row)
    # Test a conflicting role when given just the first legitimate matching sense.
    role=[i for i,r in enumerate(tests) if test_kind(r[0])=='positive' and term(r)=='婆婆']
    assert len(role)==1
    teach=role[0];idx=labels.index('婆婆')
    examples=[i for i,r in enumerate(tests) if test_kind(r[0])=='foil']
    print('[ROTATIONS]',len(results),round(time.monotonic()-tic,2))
    comparisons=[]
    conflict={i:encode(i) for i in examples}
    changed=base.clone();changed[idx]=cropkey(net,tests[teach],0.)
    for i in examples:
        t=tests[i];k=labels.index(term(t))
        vals=dict(tag=t[0]['tag'],label=term(t),same_group=None if not group(t) or not group(tests[teach]) else bool(group(t)==group(tests[teach])))
        assert script(t)!=script(tests[teach])
        for n,b in [('original',base),('cut',changed)]:
            net.grid.register(b)
            vals[n]=metrics(net.grid(conflict[i]).numpy(),k,t).tolist()
        comparisons.append(vals)
    r=dict(schema='contact8-exchange.1',parent=sig,script=sha(Path(__file__)),roles=comparisons,
           fields=['first','first_five','inside','first_inside','median_rank_or_rank'],
           order=list(WORDS),banks=results)
    write_once(HERE/'exchange.json',r)
    print('[EXCHANGE]',sha(HERE/'exchange.json'),round(time.monotonic()-tic,2))
if __name__=='__main__':run()
