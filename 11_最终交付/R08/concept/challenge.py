"""Post-unlock challenges on the old diagnostics. No training or model calls.
Reuses only cached first-step scores. No private records, transcripts or paths are exported.
"""
from pathlib import Path
import collections,itertools,math,json,sys,os
import numpy as np
from panel import P,HERE,fixed,sha,read
from probe import frozen,ORDER,inputs,ARMS,TEACH
from judge import analyze,score
EXPECTED='40e4efd8be33094bcca603ac886a0a4aef183824042668a5bf19aae49cfa0e1a'
LOCK='559a9c2122f71c96965849168bd5db793be97f6e618b02b582fdb21e518e8dbb'
def inv(raw):
    # Separate implementation of letter to answer conversion.
    out=np.zeros_like(raw,dtype=np.float64)
    assert raw.shape[1:]==(6,3)
    for j,perm in enumerate(ORDER):
        for k,target in enumerate(perm):out[:,j,target]=raw[:,j,k]
    return out
def align(a):
    y=a.argmax(-1);u=np.sort(a,axis=-1)
    return np.where(u[...,-1]-u[...,-2]<1e-7,2,y)
def av(items):
    return round(float(np.mean(items)),6) if len(items) else None
def bal(names,labels,hits):
    # Mean over families of the unweighted mean within each represented class.
    items=[]
    for k in sorted(set(names.tolist())):
        t=names==k
        items.append(np.mean([hits[t&(labels==v)].mean() for v in np.unique(labels[t])]))
    return av(items)
def unique(x):return len(set(x.tolist()))
def permute(names,y,ans,reps=20000):
    # Permute entire answer vectors across already scored recordings of the SAME question.
    # This is a sensitivity analysis, not an independent replication. Only for non-overlapping
    # 211 positive old pair queries with no ASR, so the prompts differ only by the acoustic hint.
    rng=np.random.default_rng(812291)
    res=np.zeros(reps);counts=np.zeros(reps,np.int64)
    fams=sorted(set(names.tolist()))
    expected=0.
    for k in fams:
        i=names==k
        t=y[i];v=ans[i]
        assert set(t)=={0,1}
        perm=v[np.argsort(rng.random((reps,len(v))),axis=1)]
        counts+=(perm==t[None,:]).sum(1)
        res+=.5*((perm[:,t==0]==0).mean(1)+(perm[:,t==1]==1).mean(1))
        expected+=sum(int((v==w).sum())*int((t==w).sum())/len(t) for w in set(t))
    res/=len(fams)
    effect=bal(names,y,ans==y)
    return dict(n=len(y),reps=reps,hit=int((ans==y).sum()),expected_hit=round(expected,4),expected_macro=av(res),
            macro=effect,interval=np.quantile(res,[.025,.975]).round(6).tolist(),
            count_interval=np.quantile(counts,[.025,.975]).round(2).tolist(),
            ge=round((1+int((res>=effect-1e-6).sum()))/(reps+1),6))
def describe(e,keys,s):
    p=np.array([q['target'] for q in e])
    names=np.array([q['grp'] for q in e])
    result={}
    for a in keys:
        matrix=s[a]
        table={}
        for name,z in [('ord',matrix),('cal',matrix-s['empty']),('bin',matrix[:,:,:2])]:
            y=align(z.mean(1))
            votes=align(z)
            t=p<2
            agree=(votes==votes[:,:1]).all(1)
            for j,r in enumerate(e):
                if name=='ord':assert int(y[j])==r['ans'][a]['ans']
                if name=='bin':assert int(y[j])==r['ans'][a]['pair']
            score=dict(total=len(e),positive=int(t.sum()),n_null=int((~t).sum()),
                positive_hit=int(((y==p)&t).sum()),positive_abstain=int(((y==2)&t).sum()),
                true_null=int((y[~t]==2).sum()),all_macro=bal(names,p,y==p) if name!='bin' else None,
                positive_macro=bal(names[t],p[t],y[t]==p[t]),
                consistent=int((agree&t).sum()),stable_hit=int(((y==p)&t&agree).sum()))
            if name!='cal':
                first=align(z[:,:3].mean(1))
                second=align(z[:,3:].mean(1))
                score['forms']=[int((m[t]==p[t]).sum()) for m in [first,second]]
                score['forms_disagree']=int((first[t]!=second[t]).sum())
                score['within_form_flip']=[int((np.any(votes[:,j:j+3]!=votes[:,j:j+1],1)&t).sum()) for j in (0,3)]
                score['by_order']=[int(((votes[:,j]==p)&t).sum()) for j in range(6)]
                score['abst_by_order']=[int(((votes[:,j]==2)&t).sum()) for j in range(6)]
                score['same_letter_guess']=[int(((p==w)&t).sum()) for w in [0,1]]
            table[name]=score
        result[a]=table
    return result
def transfer(e,m):
    rank=np.array([z['top1'] for z in e],bool)
    labels=np.array([z['target'] for z in e])
    key=np.array([z['grp'] for z in e])
    legal=np.array([z['tier']=='pre' and z['form']=='near' and z['seen'] is False and z['prompt_seen'] is False for z in e])
    same=np.array([z['form']=='near' for z in e])
    old=np.array([z['said'] for z in e])
    heard=np.array([z['time_at'] is True for z in e])
    source=np.array([z['time_at'] is not None for z in e])
    assert len(e)==len({x['id'] for x in e})==211 and rank.sum()==57
    assert (m['hear'][rank]==m['oracle'][rank]).all()
    assert (m['cross'][rank]==m['oracleCross'][rank]).all()
    out={}
    for name,obs in [('ord',m),('bin',{k:x[:,:,:2] for k,x in m.items()}),
                     ('cal',{k:x-m['empty'] for k,x in m.items()})]:
        a={k:align(v.mean(1)) for k,v in obs.items()}
        changes={}
        for u,v in [('hear','cross'),('oracle','oracleCross'),('mixed','mixedCross'),('joint','jointCross')]:
            hit=a[u]==labels;flip=a[v]==1-labels
            both=hit&flip
            strict=(align(obs[u])==labels[:,None]).all(1)&(align(obs[v])==1-labels[:,None]).all(1)
            rows={}
            for title,q in [('all',np.ones(len(e),bool)),('top1',rank),('pre_near_held',legal),
                    ('no_name',~old),('near',same),('timed',source),('wrong_hint',~rank)]:
                rows[title]=dict(n=int(q.sum()),correct=int((q&hit).sum()),opposite=int((q&flip).sum()),
                            changed_as_taught=int((q&both).sum()),strict=int((q&strict).sum()),
                            grounded=int((q&rank&both).sum()),stable_grounded=int((q&rank&strict).sum()),
                            correct_without_literal=int((q&both&rank&~old).sum()),
                            needs_audio_vs_plain=int((q&both&rank&(a['plain']!=labels)).sum()),
                            localized_top=int((q&rank&heard).sum()),timed_grounded=int((q&both&rank&heard).sum()),
                            grounded_groups=unique(key[q&rank&both]),grounded_titles=len({z['title'] for z,b in zip(e,q&rank&both) if b}))
            changes[u]=rows
        sums={}
        for k in ['oracle','oracleCross','hear','shuffle','empty','plain','reference','joint','readKey']:
            present=a[k]==labels
            sums[k]=dict(hit=int(present.sum()),macro=bal(key,labels,present),
                    any_correct=unique(key[present]),both_sides=sum(all(np.any((key==f)&(labels==v)&present) for v in (0,1)) for f in set(key)))
        out[name]=dict(change=changes,stats=sums)
        if name!='cal':
            out[name]['permuted']=permute(key,labels,a['hear'])
    return out
def shared(e,s):
    label=np.array([z['target'] for z in e])
    key=np.array([z['grp'] for z in e])
    rank=np.array([z['top1'] for z in e])
    named=np.array([z['named'] for z in e])
    a={k:align(v.mean(1)) for k,v in s.items()}
    ans=(a['joint']==label)
    plain=(a['plain']==label);mixed=(a['mixed']==label);veil=(a['veil']==label)
    wrong=(a['jointCross']==label);fake=(a['mixedCross']==label)
    x={}
    variants={'all':label<2,'yes':label==0,'foil':label==1,'sharedname':named&(label<2),'empty':label==2}
    for n,filter_ in variants.items():
        change={}
        for k,t,p,w in [('joint',ans,plain,wrong),('mixed',mixed,veil,fake)]:
            extra=filter_&t&~p
            change[k]=dict(n=int(filter_.sum()),help=int(extra.sum()),hurt=int((filter_&~t&p).sum()),
                wrong_also_help=int((extra&w).sum()),not_wrong_help=int((extra&~w).sum()),
                top_exact=int((extra&~w&rank).sum()),
                right_even_when_wrong=int((filter_&w&t).sum()),wrong_only=int((filter_&w&~t).sum()))
        x[n]=change
    match={}
    for k,y in a.items():
        score=(y==label)&(label<2)
        match[k]=dict(n=int(score.sum()),both=sum(all(np.any(score&(key==f)&(label==v)) for v in (0,1)) for f in set(key)),
            first=int((score&(label==0)).sum()),second=int((score&(label==1)).sum()))
    return dict(change=x,balanced=match)
def main():
    os.umask(0o077)
    frozen(LOCK)
    assert sha(HERE/'report.json')==EXPECTED
    base=read(HERE/'report.json')
    z,_=analyze()
    groups,ev,jobs,links=inputs()
    assert all(e['grp']==q['grp'] and e['id']==q['id'] for e,q in zip(z,ev,strict=True))
    raw=inv(np.load(P/'logits.npy',allow_pickle=False))
    package=dict(hash=EXPECTED,scope='old development only; sensitivity checks defined after inspection',suites={})
    for kind in ['pair','context','oracle']:
        ri=[i for i,a in enumerate(z) if a['suite']==kind or kind=='oracle' and a['suite']=='pair' and a['target']!=2]
        chosen=[z[i] for i in ri]
        methods=ARMS if kind=='oracle' else ARMS[:13]
        matrix={k:raw[[links[j][k] for j in ri]] for k in methods}
        stats=describe(chosen,methods,matrix)
        if kind!='oracle':
            for k,x in stats.items():
                assert x['ord']['all_macro']==base[kind]['scores'][k]['macro']
                assert x['ord']['positive_hit']==base[kind]['scores'][k]['poshit']
                assert x['bin']['positive_hit']==base[kind]['scores'][k]['forced']
        if kind=='oracle':package['transfer']=transfer(chosen,matrix)
        else:
            package[kind+'_gain']=shared(chosen,matrix)
            if kind=='context':
                package['context_forced']=shared(chosen,{k:y[:,:,:2] for k,y in matrix.items()})
        package['suites'][kind]=stats
        package[kind+'_unique']={k:len({links[j][k] for j in ri}) for k in methods}
    # Only project-defined, non-call listening codes from the previously selected, published review list.
    # No event IDs, private content, transcript, input filenames or feature values leave the current host.
    keys={(d['tag'],d['group']) for d in base['old']}
    windows=[]
    for j,e in enumerate(z):
        if (e['tag'],e['grp']) not in keys:continue
        out={}
        for k in ['plain','joint','jointCross','veil','mixed','reference','hear']:
            s=raw[links[j][k]]
            out[k]=dict(six=align(s).tolist(),two=align(s[:,:2].mean(0)).item(),
                        forms=align(s.reshape(2,3,3).mean(1)).tolist(),decision=align(s.mean(0)).item())
        windows.append(dict(tag=e['tag'],group=e['grp'],out=out))
    assert len(windows)==len(keys)
    package['windows']=sorted(windows,key=lambda x:(x['group'],x['tag']))
    fixed(HERE/'challenge.json',package)
    print('[OK]',sha(HERE/'challenge.json'),len(windows),sha(HERE/'challenge.py'))
if __name__=='__main__':main()
