"""Ablate support edges and recording context, using identical dictionaries for every query.
No candidate chosen from query performance. Reads no additional waveforms beyond the old diagnostic.
"""
from exchange import *
def voice(x):
    power=np.sqrt(np.mean(np.pad(x,(0,-len(x)%320)).reshape(-1,320)**2,1))
    idx=np.flatnonzero(power>max(power.max()*.07,.0005));assert len(idx)
    return max(0,idx[0]*320-640),min(len(x),idx[-1]*320+960)
def sample(h,a,b):
    l=min(len(h)-1,int(a*13/16000));u=max(l+1,round(b*13/16000))
    v=h[l:u]
    return v[torch.linspace(0,len(v)-1,16).round().long()]
def variants(net,x):
    return {n:refkey(net,np.pad(x,length)) for n,length in [('tight',0),('half',8000),('second',16000)]}
def marked(net,t,full):
    c,path,g,_=t
    x=sound(path,g)
    a,b=[round(y*16000) for y in c['span']]
    clip=x[a:b];assert len(clip)>=3200
    y=variants(net,clip)
    isolated=np.zeros_like(x);isolated[a:b]=clip
    u,v=voice(clip)
    y['placed']=sample(net.frames(isolated),a+u,a+v)
    y['whole']=sample(full,a+u,a+v)
    return y
def compute(net,x,entries):
    keys=torch.stack([e for module in entries for e in module.values()])
    net.grid.register(keys)
    parts=np.cumsum([0]+[len(k) for k in entries])
    scores={}
    for i,v in x.items():
        z=net.grid(v).numpy()
        scores[i]=[{name:z[:,j] for j,name in enumerate(entry,start=int(parts[t]))} for t,entry in enumerate(entries)]
    return scores
def stats(results):
    if not results:return None
    vals=np.stack(results)
    return [int(n) for n in vals[:,:4].sum(0)]+[float(np.median(vals[:,4]))]
def fields(entry,extras=()):
    core=[entry[k] for k in ('tight','half','second')]
    mixed={'tight':core[0],'half':core[1],'second':core[2],
           'mean':np.mean(core,axis=0),'median':np.median(core,axis=0)}
    return {**mixed,**{k:entry[k] for k in extras}}
def collect(net,q,query,donors):
    score=compute(net,query,q)
    fixed={}
    for i,v in score.items():
        old=[fields(obj,('original',)) for obj in v[:82]]
        retained={name:np.stack([k[name] for k in old],1) for name in old[0]}
        with np.load(FOLDER/('%03d.npz'%i)) as z:assert np.allclose(retained['original'],z['grid'][0],atol=1e-5)
        new={k:fields(v[82+j],('placed','whole')) for j,k in enumerate(donors)}
        fixed[i]=retained,new
    return fixed
def replace(base,v,cols):
    y=base.copy();y[:,cols]=np.stack(v,axis=1)
    return y
def lookup(old,new,cols,group):
    yield 'original',old['original']
    for kind in old:
        if kind=='original':continue
        yield 'old_all_'+kind,old[kind]
        yield 'old_three_'+kind,replace(old['original'],[old[kind][:,k] for k in cols],cols)
        vals=[new[i][kind] for i in group]
        yield 'new_all_'+kind,replace(old[kind],vals,cols)
    for kind in ('tight','half','second','mean','median','whole','placed'):
        vals=[new[i][kind] for i in group]
        yield 'new_three_'+kind,replace(old['original'],vals,cols)
def totals(vals):
    if not vals:return None
    return {k:stats([r[k] for r in vals]) for k in vals[0]}
def aggregate(bank,selected,fixed,terms,tests):
    cols=[terms.index(w) for w in WORDS]
    items=[]
    for i in selected:
        if not allowed(i,bank,tests):continue
        old,new=fixed[i]
        target=tests[i]
        z={name:metrics(x,terms.index(term(target)),target) for name,x in lookup(old,new,cols,bank)}
        items.append((i,z))
    groups=dict(known=[r for i,r in items if group(tests[i])],strict=[r for i,r in items if status(tests[i]) is False],
                unknown=[r for i,r in items if not group(tests[i])])
    return {k:{'n':len(v),'scores':totals(v)} for k,v in groups.items()}
def summarize_lens(terms,old,demos,tests):
    def stats(v):return [round(float(k),4) for k in (np.min(v),np.median(v),np.max(v))]
    return dict(original=stats([len(x)/16000 for x in old]),
                active=stats([(voice(x)[1]-voice(x)[0])/16000 for x in old]),
                matched_original=[round(len(old[terms.index(w)])/16000,4) for w in WORDS],
                matched_active=[round((voice(old[k])[1]-voice(old[k])[0])/16000,4) for k in [terms.index(w) for w in WORDS]],
                cropped=stats([np.diff(tests[i][0]['span'])[0] for i in demos]))
@torch.inference_mode()
def run():
    tic=time.monotonic();ref,tests=fixed();sig=setup()
    assert sig=='96af8e567e66375324455c9441f079f3dc890fad81db2bed75282e7c24f1b61e'
    assert sha(HERE/'exchange.json')=='bb7b03dfc20477b193a120ae54b28420f4becbfa8a7ebd9ab387f93f2e4c90d2'
    check=read(HERE/'exchange.json')
    pos,banks=sources(tests)
    demos=sorted(set(sum(banks,())))
    targets=[i for i,t in enumerate(tests) if test_kind(t[0]) in ('positive','foil')]
    net=Detector();print('[REFRAME]',len(targets),len(demos),round(time.monotonic()-tic,2))
    xs=[sound(v['path'],v) for v in ref]
    terms=[v['word'] for v in ref]
    entries=[]
    for i,x in enumerate(xs):
        a,b=voice(x)
        obj=variants(net,x[a:b])
        obj.update(original=refkey(net,x));entries.append(obj)
        if (i+1)%16==0:print('[TEACH]',i+1,round(time.monotonic()-tic,2))
    q={i:net.frames(sound(tests[i][1],tests[i][2])) for i in targets}
    for i in demos:entries.append(marked(net,tests[i],q[i]))
    print('[REFERENCE]',len(entries),round(time.monotonic()-tic,2))
    result=collect(net,entries,q,demos)
    old_list=[(i,{n:metrics(v,terms.index(term(tests[i])),tests[i]) for n,v in result[i][0].items()}) for i in targets]
    trial={lab:totals([r for i,r in old_list if test_kind(tests[i][0])==lab]) for lab in ['positive','foil']}
    outputs=[]
    for j,bank in enumerate(banks):
        s=aggregate(bank,pos,result,terms,tests)
        assert check['banks'][j]['donors']==[tests[i][0]['tag'] for i in bank]
        for title in ['known','strict','unknown']:
            vals=check['banks'][j]['scores'][title]
            assert s[title]['n']==vals['n'] and s[title]['scores']['original']==vals['original']
            assert s[title]['scores']['new_three_tight']==vals['cut']
        outputs.append(s)
    r=dict(script=sha(Path(__file__)),parent=sha(HERE/'exchange.json'),
           schema='contact8-reframe.1',order=list(WORDS),lengths=summarize_lens(terms,xs,demos,tests),
           modes=['first','first_five','inside','first_inside','median_rank'],baseline=trial,banks=outputs)
    write_once(HERE/'reframe.json',r)
    print('[REFRAME READY]',sha(HERE/'reframe.json'),round(time.monotonic()-tic,2))
if __name__=='__main__':run()
