"""After-unlock falsification. Show how far an explicit codebook gets without any text model.
No predictor is selected here. The pair-narrowed and identity-to-class arms receive question metadata.
"""
import os,itertools,collections
from panel import fixed,read,HERE,sha
from probe import SOUND,inputs,maps
from judge import analyze
from challenge import EXPECTED,LOCK,frozen,inv,P,np,align,bal
def scale(x,y,k):
    ok=x==y
    t=y!=2
    return {'hit':int((ok&t).sum()),'blanks_ok':int((ok&~t).sum()),'real_n':int(t.sum()),'blank_n':int((~t).sum()),
        'declined':int(((x==2)&t).sum()),'positive_macro':bal(k[t],y[t],ok[t]),'macro':bal(k,y,ok)}
def outcomes(x,y):
    return np.where(x==y,0,np.where(x==2,1,2))
def comparison(a,b,y):
    x=outcomes(a,y);z=outcomes(b,y)
    return [[int(((x==u)&(z==v)).sum()) for v in range(3)] for u in range(3)]
def main():
    os.umask(0o077)
    assert sha(HERE/'report.json')==EXPECTED
    frozen(LOCK)
    rows,_=analyze()
    groups,ev,jobs,links=inputs()
    opposite,salt=maps(groups)
    f=np.load(SOUND,allow_pickle=False)
    ids=f['qid'].tolist();titles=f['rid'].tolist();score=f['score']
    assert all(np.isfinite(s).all() for s in score)
    normalized=inv(np.load(P/'logits.npy',allow_pickle=False))
    result={'source':EXPECTED,'scope':'post-review sensitivity only, no new models or user speech'}
    for suite in ['pair','context']:
        take=np.asarray([i for i,e in enumerate(ev) if e['suite']==suite],dtype=int)
        k=np.array([ev[i]['grp'] for i in take])
        y=np.array([ev[i]['target'] for i in take])
        top=np.array([rows[i]['top1'] for i in take],dtype=bool)
        t=y!=2
        m={a:np.stack([normalized[links[i][a]] for i in take]) for a in ['hear','cross','joint','jointCross','plain','veil','mixed','mixedCross','reference','empty']}
        output={}
        for n,key in [('ordinary',3),('binary',2)]:
            d={x:align(a[:,:,:key].mean(1)) for x,a in m.items()}
            joint=d['joint'];plain=d['plain']
            examples={}
            for a in ['joint','plain','hear','reference','mixed']:
                z=m[a]
                pred=align(z[:,:,:key])
                correct=(pred==y[:,None])&t[:,None]
                voted=correct.sum(1)
                counts=[int(((voted==j)&t).sum()) for j in range(7)]
                x=d[a]==y
                examples[a]=dict(histogram=counts,corr_votes0=int((x&t&(voted==0)).sum()),
                    corr_votes12=int((x&t&(voted<3)).sum()),corr_votes34=int((x&t&(voted>=3)&(voted<=4)).sum()),
                    corr_votes56=int((x&t&(voted>4)).sum()))
            gain=t&(joint==y)&(plain!=y)
            output[n]=dict(plain_joint=comparison(plain[t],joint[t],y[t]),veil_mixed=comparison(d['veil'][t],d['mixed'][t],y[t]),
                            manual_letters=examples,
                            gain=int(gain.sum()),gain_missed_demo=int((gain&~top).sum()),
                            gain_wrong_same=int((gain&(d['jointCross']==y)).sum()),
                            gains_where_both_top_and_wrong_same=int((gain&top&(d['jointCross']==y)).sum()),
                            ordinary_correct_if_top=int(((d['hear']==y)&top&t).sum()),
                            ordinary_correct_if_not_top=int(((d['hear']==y)&~top&t).sum()),
                            no_evidence_also_right=int(((d['hear']==y)&(d['empty']==y)&t).sum()))
        if suite=='pair':
            # Read out a prewritten mapping of 46 known old labels. The system gets the intended question pair.
            # This is explicitly an oracle over classification labels, not learning the world meaning of the label.
            arm_names=['direct','direct_cross','direct_salt','upper_two','narrow_cross','narrow_salt']
            all_pred={a:[] for a in arm_names};missed=[]
            for i in take:
                r=ev[i];g=groups[r['grp']]
                x=score[ids.index(r['id'])]
                idx=int(np.argmax(x))
                assert 1==int((x==x[idx]).sum())
                know={q:val for val,l in enumerate(g['words']) for q in l}
                for a,b,trans in [('direct','upper_two',{q:q for q in titles}),('direct_cross','narrow_cross',opposite),('direct_salt','narrow_salt',salt)]:
                    win=trans[titles[idx]]
                    all_pred[a].append(know.get(win,2))
                    z=[max(float(x[j]) for j,u in enumerate(titles) if trans[u] in v) for v in g['words']]
                    all_pred[b].append(0 if z[0]>z[1] else 1 if z[1]>z[0] else 2)
            d={a:np.array(v) for a,v in all_pred.items()}
            assert ((d['direct']==y)&(d['direct_cross']==1-y)&t&top).sum()==top[t].sum()
            output['shortcut']={a:scale(v,y,k) for a,v in d.items()}
            output['shortcut']['grounded_count']=int((top&t).sum())
            output['shortcut']['class_flip_count']=int(((d['direct']==y)&(d['direct_cross']==1-y)&t).sum())
            output['shortcut']['narrow_help']=int(((d['direct']!=y)&(d['upper_two']==y)&t).sum())
            output['shortcut']['family_hits']=int(len(set(k[(d['direct']==y)&t])))
            output['shortcut']['narrow_family_hits']=int(len(set(k[(d['upper_two']==y)&t])))
        result[suite]=output
    fixed(HERE/'shortcut.json',result)
    print('[OK]',sha(HERE/'shortcut.json'))
if __name__=='__main__':main()
