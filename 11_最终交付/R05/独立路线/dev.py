"""Development-only scoring; do not use this file to select targets or scores for another split."""
from alignment import *
from sklearn.metrics import average_precision_score
def truth():
    qs=[json.loads(l)['word'] for l in open(PANEL/'dev.queries.jsonl')]
    gold=[json.loads(l)['words'] for l in open(PANEL/'dev.gold.jsonl')]
    return np.array([[q in g for q in qs] for g in gold],bool)

def score(y,s):
    n=y.any(1)
    hit=np.take_along_axis(y,(-s).argsort(axis=1)[:,:5],axis=1)
    order=(-s).argsort(axis=0)
    rank=np.take_along_axis(y,order,axis=0)
    wp=rank.cumsum(axis=0)/np.arange(1,len(y)+1)[:,None]
    top=np.argsort(-s.ravel())[:100]
    def pct(x):return round(100*float(x),2)
    return dict(Top1=pct(hit[n,0].mean()),Top5=pct(hit[n].any(1).mean()),MAP=pct(((wp*rank).sum(0)/rank.sum(0)).mean()),mAP=pct(average_precision_score(y.ravel(),s.ravel())),P100=int(y.ravel()[top].sum()),p1=pct(rank[0].mean()))

def grid():
    quick=[
        ((6,),'split',0,0,False),
        ((12,),'split',0,0,False),
        ((18,),'split',0,0,False),
        ((21,),'split',0,0,False),
        ((24,),'split',0,0,False),
        ((12,18,21),'split',0,0,False),
        ((18,),'global',0,0,False),
        ((18,),'none',0,0,False),
        ((18,),'split',.5,0,False),
        ((18,),'pca0.25',0,0,False),
        ((18,),'split',0,-1,False),
        ((18,),'split',0,0,True),
    ]
    return quick
def evaluate(grid,folder):
    q0=read('dev','queries');x=read('dev','inputs');b=background()
    y=truth();print('[DATA]',len(q0),len(x),len(b),y.sum(),y.any(1).sum(),flush=True)
    assert y.shape==(len(x),len(q0))
    dest=HERE/folder;dest.mkdir(exist_ok=True)
    for i,(layers,mode,bias,margin,parts) in enumerate(grid):
        f=dest/f'{i}.npz'
        if f.exists():continue
        start=time.time()
        q,idx=segments(q0,'dev',margin,parts)
        a,z=engine(q,b,x,layers,mode,bias)
        ss=scores(a,z,idx,b,x)
        metrics={k:score(y,s) for k,s in ss.items()}
        desc=dict(layers=layers,mode=mode,bias=bias,margin=margin,parts=parts)
        total=round(time.time()-start,2)
        print('[METRIC]',i,total,desc,metrics['mix'],{k:d['mAP'] for k,d in metrics.items()},flush=True)
        np.savez(f,**ss,raw=z,cal=a,index=idx)
        f.with_suffix('.json').write_text(json.dumps(dict(seconds=total,config=desc,metrics=metrics)))
    print('[DONE]')
if __name__=='__main__':evaluate(grid(),'sweep')
