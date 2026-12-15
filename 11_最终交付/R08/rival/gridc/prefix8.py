"""Probe a polarity-bearing substring in historical recorded utterances.
Frames are edited after encoding, not treated as real counterfactual speech.
"""
from expand8 import *
from gridapi8 import GridScorer
from crop8 import charpath
from tapes8 import getctc
NEG='不认识';AFF='认识'
def loss_account(bank,d,y,flags,a):
    ii=np.arange(len(y))
    best=a.argmax(1)
    shortened=a[:,64:].argmax(1)+64
    loss=(best<64)&y[ii,shortened]
    fg=d['P']&~d['H']
    return dict(count=int(loss.sum()),wins_also_literal=int((loss&y[ii,best]).sum()),
           v51miss=int((loss&fg.any(1)).sum()),loss_by_polarity=int((loss&(best==bank.index(AFF))&(shortened==bank.index(NEG))).sum()))
def parts(bank,d,y,flags,h):
    ja=bank.index(AFF);jn=bank.index(NEG)
    all_y=np.where(y[:,jn])[0]
    assert len(all_y)==29 and np.array_equal(y[:,ja],y[:,jn])
    nested=flags['within'][:,ja]
    assert nested.sum()==27 and flags['partial'][:,ja].sum()==2
    _,clf,chars=getctc('hearB','cpu')
    idx={x:j for j,x in enumerate(chars)}
    eligible=[];failures=Counter();widths=[];masks=[];cutpoints=[]
    for i in np.flatnonzero(nested):
        row=d['entries'][i];u=row['ref']
        assert row['id'] is not None
        if u.count(NEG)!=1:failures['repeat']+=1;continue
        start=u.find(NEG);x=h[i]
        path=charpath(x,clf,u,idx)
        if not path:failures['alignment']+=1;continue
        mid=list(map(int,path[start:start+3]))
        if not (len(set(mid))==3 and mid[0]>=1 and mid[-1]<len(x)-1):failures['boundary']+=1;continue
        options=[p for p in path if 1<=p<len(x)-1 and (p<=mid[0]-5 or p>=mid[-1]+5)]
        if not options:failures['control']+=1;continue
        prob=clf(x.float()).softmax(-1).amax(-1)
        control=min(options,key=lambda p:(abs(float(prob[p]-prob[mid[0]])),p))
        # Alter the same number of frames at each of four matched locations.
        radius=int(mid[1]-mid[0]>=3 and mid[2]-mid[1]>=3 and min(*mid,control)>=2 and max(*mid,control)<len(x)-2)
        width=2*radius+1
        widths.append(width)
        points=mid+[int(control)]
        arcs=[(p-radius,p+radius+1) for p in points]
        assert len(set(v for l,r in arcs for v in range(l,r)))==4*width
        eligible.append(int(i));masks.append(arcs)
        cutpoints.append((mid[0],mid[-1]))
    assert len(eligible)>=1
    origins=dict(rows=len(eligible),rejected=dict(failures),widths=dict(Counter(widths)),character_oov=[c for c in NEG if c not in idx])
    return all_y,np.flatnonzero(nested),ja,jn,eligible,masks,cutpoints,origins

def erase(x,range_,mode):
    a,b=range_;x=x.float()
    if mode=='remove':return torch.cat([x[:a],x[b:]])
    assert mode=='smooth'
    y=x.clone()
    alpha=(torch.arange(1,b-a+1,dtype=torch.float32)/(b-a+1))[:,None]
    y[a:b]=torch.lerp(x[a-1],x[b],alpha)
    return y
def stats(x):
    return dict(mean=round(float(x.mean()),5),median=round(float(np.median(x)),5),positive=int((x>0).sum()),n=int(x.size))
def summarize(z):
    # columns original, altered prefix, altered first root character, last, other.
    minus=z[:,1:]-z[:,:1]
    d={}
    for key,h in [('prefix',minus[:,0]),('second',minus[:,1]),('third',minus[:,2]),('control',minus[:,3])]:
        d[key]=dict(shift=stats(h[:,0]-h[:,1]),negative=stats(h[:,0]),affirmative=stats(h[:,1]))
    margin=z[:,:,0]-z[:,:,1]
    changes=margin[:,0,None]-margin[:,1:]
    d['negative_wins']=(margin>0).sum(0).tolist()
    d['vs_control']=stats(changes[:,0]-changes[:,3])
    d['vs_suffix']=stats(changes[:,0]-.5*(changes[:,1]+changes[:,2]))
    return d
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    bank,d,y,flags=literal_words()
    w,r,h,v,yy=material('hearB','cold')
    assert [x['id'] for x in v]==[x['id'] for x in d['entries']]
    all_y,nest,ja,jn,rows,masks,cuts,origins=parts(bank,d,y,flags,h)
    from native8 import old_gold
    truth=old_gold('cold')
    assert all(t['id']==v[i]['id'] for i,t in enumerate(truth))
    origins['people']=len({truth[i]['group'] for i in rows if truth[i]['known']})
    origins['unmapped']=sum(not truth[i]['known'] for i in rows)
    out=dict(code=digest(Path(__file__)),source=digest(HERE/'expand8.py'),method='remove or interpolate exactly 1 or 3 encoded frames; no waveform re-encoding',
              alignment=digest(CORE/'crop8.py'),origins=origins,systems={})
    note('[PLAN]',origins)
    reg=torch.stack([resample(r[w.index(t)],16) for t in (NEG,AFF)]).float()
    for name in ('gridB','gridC'):
        home=MODELHOME[name]
        path=home/f'scores.{name}.cold.npz'
        with np.load(path) as z:
            ix=[z['words'].tolist().index(t) for t in bank]
            assert np.array_equal(z['y'][:,ix],y)
            a,b=z['raw'][:,ix],z['bg'][:,ix]
        cut=cutoff(b)
        report=dict(scores=digest(path),collision=loss_account(bank,d,y,flags,a))
        for k,sel in [('all',all_y),('nested',nest),('matched',rows)]:
            neg=a[sel,jn];aff=a[sel,ja]
            top=a[sel].argmax(1)
            report[k]=dict(n=len(sel),negative_first=int((top==jn).sum()),affirmative_first=int((top==ja).sum()),
                negative_over=int((neg>cut).sum()),affirmative_over=int((aff>cut).sum()),margin=stats(neg-aff))
        detector=GridScorer(home/(name+'.pt'),device='cpu',hear_sha=digest(D/'hearB.pt')).register(reg)
        for kind in ('remove','smooth'):
            values=[]
            for i,spec,span in zip(rows,masks,cuts,strict=True):
                x=h[i]
                local=[detector(x).max(0).values.numpy()]
                assert np.max(np.abs(local[0]-a[i,[jn,ja]]))<.01
                for interval in spec:
                    local.append(detector(erase(x,interval,kind)).max(0).values.numpy())
                values.append(local)
            report[kind]=summarize(np.array(values))
        out['systems'][name]=report
        note('[PAIR]',name,report['nested'],report['collision'])
        for k in ('remove','smooth'):
            note('[SHIFT]',name,k,report[k]['negative_wins'],report[k]['vs_control'],report[k]['vs_suffix'])
    write('prefix8.json',out)
if __name__=='__main__':main()
