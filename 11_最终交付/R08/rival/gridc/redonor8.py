"""Evaluate sealed registration rotation on previously opened R07 cold only.
All scoring inputs for every full dictionary are computed before consulting target labels.
"""
from revoice8 import *
from sklearn.metrics import average_precision_score
SEALED='98b3c89a4bdcc17199cfe33dc5e4145473723cfea61cc3c9fc48d9a790f5579a'
def stack(inds,clips,q):
    # Result is speaker -> source utterance -> individual occurrences.
    d=defaultdict(lambda:defaultdict(list))
    for k in inds:
        i=clips[k][1]
        d[q[i]['group']][i].append(k)
    return d
def average(a,hierarchy):
    return np.mean([np.mean([np.mean(a[c],0) for c in u.values()],0) for u in hierarchy.values()],0)
def one_vector(scores,t,limit,j,windows,q):
    col=64+j
    value=scores[:,col]
    rank=1+np.sum(scores>value[:,None],1)+np.sum(scores[:,:col]==value[:,None],1)
    close=np.zeros(len(q),bool)
    for w,i,l,r,source,_ in windows:
        if w!=j or source!='automatic':continue
        close[i]|=abs(t[i,col]-(l+r)*6.5/16000.)<=2
    metrics=np.stack([rank==1,rank<=5,close,(rank==1)&close,value>limit,(value>limit)&close],-1)
    return metrics.astype(float)
def rate(z):
    return {k:round(float(x),6) for k,x in zip(('first','five','weak_center','first_and_center','accepted','accepted_and_center'),z)}
def substitute(a,t,b,u,at,v,cols):
    s=a.copy();pos=t.copy();bg=b.copy()
    for j,k in cols.items():
        s[:,64+j]=u[:,k];pos[:,64+j]=at[:,k];bg[:,64+j]=v[:,k]
    return s,pos,cutoff(bg)
def single(a,t,b,u,at,v,clips,q,labels,terms,permitted):
    out={}
    for j,w in enumerate(terms):
        stock=[k for k,clip in enumerate(clips) if clip[0]==j and clip[4]=='automatic']
        orig=one_vector(a,t,cutoff(b),j,clips,q)
        trial=np.zeros((len(clips),len(q),orig.shape[-1]))
        for k in stock:
            z,p,alpha=substitute(a,t,b,u,at,v,{j:k})
            trial[k]=one_vector(z,p,alpha,j,clips,q)
        model={}
        for subset,mask in [('positive',labels['P'][:,j]),('miss',labels['P'][:,j]&~labels['H'][:,j]),
                             ('negative',labels['N'][:,j])]:
            initial=[];after=[];opportunities=[];pairings=0
            for i in np.flatnonzero(mask):
                choices=[k for k in stock if permitted[k,i]]
                if not choices:continue
                weights=stack(choices,clips,q)
                initial.append(orig[i]);after.append(average(trial[:,i],weights));pairings+=len(choices)
                opportunities.append([len(weights),len(choices)])
            metrics=dict(n=len(initial),full=int(mask.sum()),pairs=pairings)
            if initial:
                before=np.stack(initial);updated=np.stack(after)
                metrics.update(reference=rate(before.mean(0)),substitution=rate(updated.mean(0)),
                    change=rate((updated-before).mean(0)),
                    opportunity_median=np.median(opportunities,0).tolist(),
                    lost_first=round(float(((1-updated[:,0])*before[:,0]).sum()),5),
                    added_first=round(float((updated[:,0]*(1-before[:,0])).sum()),5))
            model[subset]=metrics
        out[w]=model
    return out
def joint(a,t,b,u,at,v,clips,q,d,w,allowed):
    valid=np.array([z['known'] for z in q],bool)
    auto=list(range(54))
    choose={}
    for j in range(len(w)):
        pool=[k for k in auto if clips[k][0]==j]
        tree=stack(pool,clips,q)
        if len(tree)>1:choose[j]=tree
    assert len(choose)==4
    rng=random.Random(19891)
    def draw(tree):
        rows=rng.choice(list(tree.values()))
        return rng.choice(rng.choice(list(rows.values())))
    def metrics(scores,limit,hold):
        order=(-scores).argsort(1,kind='stable').argsort(1,kind='stable')[:,64:]
        ranked=scores[:,64:]
        yes=d['P']&hold[:,None];no=d['N']&hold[:,None]
        entered=(ranked>limit)
        m=yes|no
        ap=average_precision_score(yes[m],ranked[m])
        return np.array([float(hold.sum()),float(yes.sum()),float((yes&(order==0)).sum()),
            float((yes&(order<5)).sum()),float((yes&entered).sum()),float((no&entered).sum()),
            float((no&entered).any(1).sum()),float((yes&(order==0)).sum()/yes.sum()),float(ap)])
    result=[];codes=[]
    for _ in range(128):
        sel={j:draw(tree) for j,tree in choose.items()}
        ok=valid&allowed[list(sel.values())].all(0)
        assert (d['P']&ok[:,None]).any()
        s,_,limit=substitute(a,t,b,u,at,v,sel)
        orig=metrics(a,cutoff(b),ok);fresh=metrics(s,limit,ok)
        result.append(np.stack([orig,fresh,fresh-orig]))
        codes.append(list(sel.values()))
    values=np.stack(result)
    def describe(v):
        return dict(mean=round(float(v.mean()),6),range95=np.quantile(v,[.025,.975]).round(6).tolist())
    out=dict(words=[w[j] for j in choose],draws=len(result),schedule=plan_sha(codes))
    for i,key in enumerate(('reference','substitution','change')):
        out[key]={k:describe(values[:,i,l]) for l,k in enumerate(('rows','events','first','five','hit','fp','fp_rows','rate','ap'))}
    return out
def pomelo(a,t,b,u,at,v,clips,q,w,allowed):
    j=w.index('柚子');col=64+j
    targets=[next(k for k,z in enumerate(q) if z['id']==uid) for uid in IDS]
    reports={}
    for k in [None]+[i for i,e in enumerate(clips) if e[0]==j]:
        if k is None:z,p,cut=a,t,cutoff(b);tag='W10'
        else:
            z,p,cut=substitute(a,t,b,u,at,v,{j:k})
            row=clips[k]
            tag=row[4] if row[4]!='automatic' else 'auto'+str(targets.index(row[1])+1)
        cases={}
        for i,key in zip(targets,FILES):
            sec=p[i,col]/13.;lo,hi=WINS[key[:-4]]
            cases[key[:-4]]=dict(rank=int(1+(z[i]>z[i,col]).sum()),logit=round(float(z[i,col]),4),
                peak=round(float(sec),3),at_target=bool(lo-.12<=sec<=hi+.12),above=bool(z[i,col]>cut),
                relation='unknown' if k is None else 'self' if clips[k][1]==i else 'transfer' if allowed[k,i] else 'overlap')
        record=dict(cases=cases,threshold=round(cut,5))
        if k is not None:
            lo,hi=clips[k][2:4]
            record['interval']=[round(lo/16000.,4),round(hi/16000.,4)]
        reports[tag]=record
    return reports
@torch.inference_mode()
def main(name):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert digest(planpath())==SEALED
    plan=json.loads(planpath().read_text())
    assert digest(HERE/'revoice8.py')==plan['code']
    state=load(HERE/'donors.pt');clips=state['windows']
    assert plan_sha(clips)==plan['all'] and state['plan']==SEALED
    net=restore(name)
    q,w=roster()
    assert w==plan['word_order']
    bg=checkbg();xs=geth('hearB','cold')
    key=net.key(state['features'].float())
    u,at=score(net,key,xs);v,_=score(net,key,bg)
    base=MODELHOME[name]/f'scores.{name}.cold.npz'
    with np.load(base) as z:
        vocab=sorted(detail8.prev.SOLO)+w
        order=[z['words'].tolist().index(k) for k in vocab]
        a,t,b=[z[k][:,order] for k in ('raw','t','bg')]
        assert z['ids'].tolist()==[r['id'] for r in q]
    assert len(vocab)==74 and len(a)==250
    d=detail8.parsed('cold',vocab)
    assert np.array_equal(d['idx'],np.arange(64,74)) and d['P'].sum()==50
    allowed=np.stack([eligible(q,i) for j,i,l,r,_,_ in clips])
    same=np.array([[z['known'] and z['group']==q[i]['group'] and not conflict(dict(q[i],group='.'),z) for z in q] for j,i,l,r,_,_ in clips])
    assert not (same&allowed).any()
    primary=single(a,t,b,u,at,v,clips,q,d,w,allowed)
    repeat=single(a,t,b,u,at,v,clips,q,d,w,same)
    for x,vv in primary.items():assert vv['positive']['n']==plan['source'][x]['cross_available']
    diff=[z['positive']['change']['first'] for x,z in primary.items() if len(x)==2 and z['positive']['n']]
    assert len(diff)==2
    jointset=joint(a,t,b,u,at,v,clips,q,d,w,allowed)
    witness=pomelo(a,t,b,u,at,v,clips,q,w,allowed)
    _,_,chars=getctc('hearB','cpu')
    unknown={x:[c for c in x if c not in set(chars)] for x in w}
    report=dict(code=digest(Path(__file__)),registered=SEALED,input=digest(HERE/'donors.pt'),base=digest(base),name=name,
        old=digest(HERE.parent/'detail8.py'),model=digest(MODELHOME[name]/(name+'.pt')),unknown=unknown,
        primary=primary,same_person=repeat,pomelo=witness,joint=jointset,mean_double=round(float(np.mean(diff)),6),
        passed=bool(min(diff)>0 and np.mean(diff)>.10))
    for x,r in primary.items():
        if r['positive']['n']:note('[SWAP]',name,x,r['positive']['n'],r['positive']['reference'],r['positive']['substitution'])
    note('[RULE]',diff,report['passed'],jointset['change'])
    write('donor.'+name+'.json',report)
if __name__=='__main__':main(sys.argv[1])
