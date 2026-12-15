"""Pretrained alignment is a diagnostic cue, never an inference input or human truth."""
from gridscore8 import *
from tapes8 import getctc
from crop8 import charpath,bounds8
from proxy8 import targets

@torch.inference_mode()
def positions(w,xs,v,y):
    _,clf,chars=getctc('hearB','cpu')
    idx={c:i for i,c in enumerate(chars)}
    spans={};missing=Counter()
    for i in np.flatnonzero(y.any(1)):
        row=v[i]
        pos=charpath(xs[i],clf,row['ref'],idx)
        if pos is None:missing['failed_path']+=1;continue
        for j in np.flatnonzero(y[i]):
            term=w[j];s=row['ref']
            if any(a not in idx for a in term):missing['oov_term']+=1
            occ=[]
            for k in range(len(s)+1-len(term)):
                if s[k:k+len(term)]!=term:continue
                occ.append(((pos[k]+pos[k+len(term)-1])/2.,*bounds8(pos,k,k+len(term),len(xs[i]))))
            if len(occ)>1:missing['repeat']+=1
            spans[(i,j)]=occ
    return spans,dict(missing)
def at_position(y,time,spans):
    center=np.zeros_like(y);inside=np.zeros_like(y)
    for (i,j),candidates in spans.items():
        center[i,j]=any(abs(time[i,j]-c)<=2 for c,l,r in candidates)
        inside[i,j]=any(l<=time[i,j]<r for c,l,r in candidates)
    return center,inside

def rating(z,b,y,spans,t,near,flags):
    r=(-z).argsort(1).argsort(1)+1
    center,inside=at_position(y,t,spans)
    top=(r==1)
    rates={}
    for k,sel in flags.items():
        rr=r[y][sel];mid=center[y][sel]
        rates[k]=dict(n=int(sel.sum()),hit1=int((rr==1).sum()),hit5=int((rr<=5).sum()),center=int(mid.sum()),
                both=int(((rr==1)&mid).sum()),near=int(inside[y][sel].sum()))
    # Derive thresholds from training negative *utterances*. At most 10, 51, 102 of 1024
    # may outrank them. Show the transfer gap and the number of accidental lexical collisions.
    operation={}
    for budget in (.01,.05,.10):
        m=b.max(1)
        k=int(np.floor(len(m)*budget))
        cut=np.partition(-m,k)[k]*(-1)
        pred=z>cut
        u=pred&y;fp=pred&~y
        neg=~y.any(1)
        operation[int(budget*100)]=dict(cut=round(float(cut),5),n_train_bg=len(m),
             accepted_train_bg=int((m>cut).sum()),hit=int(u.sum()),located=int((u&center).sum()),
             fp=int(fp.sum()),fp_overlap=int((fp&near).sum()),fp_on_empty=int((fp[neg].any(1)).sum()),
             n_empty=int(neg.sum()),fp_rows=int(fp.any(1).sum()),fp_near_rows=int((fp&near).any(1).sum()))
    # False time peaks remain false even if a candidate word was mentioned elsewhere in the recording.
    order=(-z.ravel()).argsort(kind='stable')
    q=center.ravel()[order]
    locap=float((q.cumsum()/np.arange(1,len(q)+1))[q].sum()/y.sum())
    return dict(strata=rates,operating=operation,ap_with_weak_center=round(locap,6))

def main(name):
    torch.set_num_threads(2)
    w,rt,xs,v,y=material('hearB','proxy')
    spans,missing=positions(w,xs,v,y)
    refs=targets()[0]
    flags=dict(all=np.ones(int(y.sum()),bool),independent=np.array([r['form']==0 for r in refs])[np.where(y)[1]])
    with np.load(HERE/'strata8.npz') as z:
        assert np.array_equal(y,z['y'])
        flags.update({k:z[k] for k in z.files if k!='y'})
    chance=sum(sum(any(abs(t-c)<=2 for c,l,r in intervals) for t in range(len(xs[i])))/len(xs[i])
               for (i,j),intervals in spans.items())
    near=np.array([[(w0[1:] in q['ref'] or w0[:-1] in q['ref']) and w0 not in q['ref'] for w0 in w] for q in v])
    stats=dict(code=digest(Path(__file__)),score=digest(HERE/f'scores.{name}.proxy.npz'),
               weak_positions=len(spans),center_chance=round(chance,3),n_almost=int(near.sum()),missing=missing,
               methods={})
    with np.load(HERE/f'scores.{name}.proxy.npz') as z:
        grid=[z[k] for k in ('raw','bg','t')]
    print('[META]',stats)
    for key in ('patchA','manyA',name):
        a,b,t=grid if key==name else paired('proxy',v,w,y,key)
        for mode in ('raw','ad'):
            q=a if mode=='raw' else normalize(a,b)
            d=b if mode=='raw' else normalize(b,b)
            report=rating(q,d,y,spans,t,near,flags)
            stats['methods'][key+'_'+mode]=report
            print('[RESULT]',key,mode,report['strata']['all'],report['strata']['query_new'],report['strata']['both_new'],report['ap_with_weak_center'])
            print('[CUT]',report['operating'][5])
    print('[DONE]',write('local.'+name+'.json',stats))
if __name__=='__main__':main(sys.argv[1])
