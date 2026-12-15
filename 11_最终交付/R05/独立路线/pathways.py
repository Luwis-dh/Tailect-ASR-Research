"""Static speaker suppression and calibration by corpus without queries' transcripts."""
from alignment import *
def center(a,c,amount=.75):
    for i,j in zip(c[:-1],c[1:]):a[i:j]-=a[i:j].mean(0)*amount
    return unit(a)
def sg(a,c):
    # Embed temporal derivative via symmetric context.
    l=np.r_[a[:1],a[:-1]];r=np.r_[a[1:],a[-1:]]
    l[c[:-1]]=a[c[:-1]];r[c[1:]-1]=a[c[1:]-1]
    return unit(np.c_[a,.55*(r-l)])

def prepare(q,b,t,layers,mode='split',style=''):
    mats=[]
    for i in layers:
        data=transform(q,b,t,i,mode)
        if style=='center':
            data=tuple(center(a,cuts(x)) for a,x in zip(data,[q,b,t]))
        elif style=='local':
            data=tuple(sg(a,cuts(x)) for a,x in zip(data,[q,b,t]))
        mats.append(data)
    return mats

def summed(mats,left,right,cal=False):
    x=[q@(b if cal else t[left:right]).T for q,b,t in mats]
    return np.mean(x,axis=0)
def gating(a,cal):
    # background max distributions for each sound fragment,
    # favor structured, contrastive paths over generic silence or single prominent peaks
    mid=np.quantile(cal,.97,axis=1,keepdims=True).astype(np.float32)
    soft=.045
    val=a-mid
    return [a, val,np.tanh((val-.02)/.13)*.13,
            .1*np.logaddexp((val-.04)/.1,0),
            a-.6*(np.quantile(a,.98,axis=0,keepdims=True).astype(np.float32)-mid.mean())]
def multi(q,b,t,layers=(18,),mode='split',style='',full=False):
    qs,ts=cuts(q),cuts(t)
    mats=prepare(q,b,t,layers,mode,style)
    cal=summed(mats,0,0,True)
    if full:
        seq=gating(cal,cal);C=[aligned(x,qs,cuts(b)) for x in seq]
    else:C=[aligned(cal,qs,cuts(b))]
    zs=[[] for x in C]
    for i in range(0,len(t),128):
        j=min(len(t),i+128);tt=ts[i:j+1]-ts[i]
        raw=summed(mats,ts[i],ts[j])
        blocks=gating(raw,cal) if full else [raw]
        for out,a in zip(zs,blocks):out.append(aligned(a,qs,tt))
    return [(c,np.concatenate(z)) for c,z in zip(C,zs)]
def grid():
    return [
        ((18,),'split','',True),
        ((18,),'split','center',False),
        ((18,),'split','local',False),
        ((18,),'pca0.14','',False),
        ((18,24),'split','',True),
        ((12,18,24),'split','',False),
        ((24,),'pca0.15','',False),
        ((18,24),'pca0.15','',False),
    ]
def run():
    from dev import score,truth
    x=read('dev','inputs');b=background()
    q,idx=segments(read('dev','queries'),'dev',0,True)
    y=truth()
    folder=HERE/'path';folder.mkdir(exist_ok=True)
    print('[START]',len(q),len(x),len(b))
    for i,params in enumerate(grid()):
        begin=time.time()
        if (folder/f'{i}.json').exists():continue
        out=multi(q,b,x,*params)
        result=[]
        for j,(a,z) in enumerate(out):
            s=scores(a,z,idx,b,x)
            metrics=score(y,s['path'])
            result.append(metrics)
            print('[METRIC]',i,j,round(time.time()-begin,2),metrics)
            np.savez(folder/f'{i}.{j}.npz',raw=z,cal=a,index=idx,**s)
        (folder/f'{i}.json').write_text(json.dumps(dict(params=params,metrics=result)))
    print('[DONE]')
if __name__=='__main__':run()
