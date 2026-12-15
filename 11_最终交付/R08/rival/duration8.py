"""Post-hoc check for a duration confound in swap8. The backup on 5 singletons is mandatory."""
from scan8 import *
from cases8 import FILES

def evaluate():
    blob=torch.load(HERE/'isolates8.pt',map_location='cpu',weights_only=True)
    data=blob['data'];w=blob['windows']
    names=[f[:-4] for f in FILES]
    source=['W10','Oil1','Pomelo1']
    dest=['Pomelo1','Pomelo2','Pomelo3','Pomelo4']
    nframes=5
    ids=[r['id'] for r in inputs('cold')]
    gi=[ids.index(k) for k in CASES]
    absent=np.ones(len(ids),bool)
    absent[gi]=False  # discard donor Oil1 as well as all true occurrences
    assert absent.sum()==245
    bounds=dict(zip(names,gi))
    has_batch=(C/'cold0.pt').exists() and (C/'cold_ctc.npz').exists()
    out=dict(script=sha(Path(__file__)),isolates=sha(HERE/'isolates8.pt'),batch=has_batch,
             nframes=nframes,layers={})
    def stretch(x):
        idx=(np.arange(nframes)+.5)*len(x)/nframes-.5
        i=np.floor(idx).astype(int);r=(idx-i)[:,None]
        return unit(x[i.clip(0,len(x)-1)]*(1-r)+x[(i+1).clip(0,len(x)-1)]*r)
    for lay in ('out','L22','L16','L12','L8','ctc'):
        a,b=((6144,6528) if lay=='ctc' else LAYS[lay])
        proj=maker(lay,'cca')
        tapes=readcache('cold',lay) if has_batch else []
        solo=[data[n][t][:,a:b] for n in names for t in ('single','muted')]
        trials={}
        for mode,off in [('trim',.12),('left',.14),('pad',1.68),('offset',1.72)]:
            def crop(k):
                sub=data[k][mode][:,a:b]
                start=int(off*13)
                stop=max(start+1,round((off+w[k][1]-w[k][0])*13))
                return proj(sub[start:stop])
            q=[crop(k) for k in source]
            orig=list(map(len,q))
            plans={'stretch':[stretch(x) for x in q]}
            if mode=='trim' and min(orig)>=nframes:
                for label,f in [('head',lambda x:x[:nframes]),('tail',lambda x:x[-nframes:]),
                    ('middle',lambda x:x[(len(x)-nframes)//2:][:nframes])]:
                    plans[label]=[f(x) for x in q]
            for task,qs in plans.items():
                scores,_=match(qs,proj,solo+tapes,reverse=False)
                row={}
                for i,k in enumerate(source):
                    r={}
                    for j,u in enumerate(dest):
                        if k==u:continue
                        lo,hi=w[u]
                        center=lambda x:bool(lo-.12<=(x[1]+x[2])/26<=hi+.12)
                        item=scores[2*j,i]
                        mute=scores[2*j+1,i]
                        rec=dict(matched=center(item),mute_drop=round(float(item[0]-mute[0]),5),
                                 score=round(float(item[0]),5),peak=[round(float(x)/13,3) for x in item[1:]])
                        if has_batch:
                            v=scores[len(solo):,i];t=v[bounds[u]]
                            rec.update(batch_matched=center(t),negative_higher=int((v[absent,0]>=t[0]).sum()))
                        r[u]=rec
                    row[k]=dict(dest=r,orig=orig[i])
                trials[mode+'_'+task]=row
        out['layers'][lay]=trials
        print(lay,'frames',orig,'hits/16',[sum(x['matched'] for key,v in trials.items() if key.endswith('stretch') for x in v[t]['dest'].values()) for t in source[:2]])
    print('[DONE]',write('duration8.json',out),bool(has_batch))
if __name__=='__main__':evaluate()
