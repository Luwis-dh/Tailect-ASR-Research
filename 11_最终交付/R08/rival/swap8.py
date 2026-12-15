"""Do same-meaning excerpts or a false friend identify the supervised reading better?

The five positions were located by listening after seeing the R07 case IDs, NOT by an automatic localizer.
They are only counterfactual demonstrations. Isolated recordings are re-encoded without surrounding audio.
"""
from scan8 import *
from cases8 import FILES
from torch.nn import functional as F
sys.path.insert(0,str(S/'rival'))
from memory import Memory

def evaluate():
    item=torch.load(HERE/'isolates8.pt',weights_only=True,map_location='cpu')
    assert item['source']==sha(HERE/'isolate8.py')
    data=item['data']
    w=item['windows']
    names=[f[:-4] for f in FILES]
    ids=[r['id'] for r in inputs('cold')]
    gi=[ids.index(k) for k in CASES]
    excluded=np.ones(len(ids),bool);excluded[gi[:4]]=False
    assert excluded.sum()==246
    actual=dict(zip(names,gi))
    def slice8(x,l,p):
        a,b=((6144,6528) if l=='ctc' else LAYS[l])
        return x[p][:,a:b]
    supports=['W10']+names
    def spans(key,t):
        if t=='single':
            a,b=w[key]
        else:
            a={'trim':.12,'left':.14,'pad':1.68,'offset':1.72}[t]
            b=a+w[key][1]-w[key][0]
        return slice(int(a*13),max(1+int(a*13),round(b*13)))
    def summarize(cur,mutes,chosen):
        info={}
        for j,src in enumerate(supports):
            cases={}
            for n,dst in enumerate(names):
                i=actual[dst]
                a,b=w[dst];v,start,stop=cur[i,j]
                mid=(start+stop)/26
                mono=mutes[2*n,j]
                mute=mutes[2*n+1,j]
                cases[dst]=dict(negative_higher=int(np.sum(excluded&(cur[:,j,0]>=v))),
                        peak=[round(float(start)/13,3),round(float(stop)/13,3)],
                        score=round(float(v),6),mono_peak=[round(float(x)/13,3) for x in mono[1:]],
                        mono_score=round(float(mono[0]),6),muted_score=round(float(mute[0]),6),
                        hit_120ms=bool(a-.12<=mid<=b+.12),support_is_test=src==dst)
            info[src]=dict(cases=cases,support_frames=len(chosen[j]))
        return info
    modes=['single','trim','left','pad','offset']
    gold={n:dict(start=a,end=b) for n,(a,b) in w.items()}
    out={'code':sha(Path(__file__)),'cache':sha(HERE/'isolates8.pt'),'windows_sec':gold,'layers':{}}
    for lay in LAYS:
        tapes=readcache('cold',lay)
        proj=maker(lay,'cca')
        singles=[slice8(data[key],lay,part) for key in names for part in ('single','muted')]
        z=[]
        for t in modes:
            chosen=[slice8(data[key],lay,t)[spans(key,t)] for key in supports]
            z.extend(chosen)
        q=[proj(x) for x in z]
        cur,_=match(q,proj,tapes,reverse=False)
        mute,_=match(q,proj,singles,reverse=False)
        out['layers'][lay]={}
        for ix,t in enumerate(modes):
            sl=slice(ix*len(supports),(ix+1)*len(supports))
            out['layers'][lay][t]=summarize(cur[:,sl],mute[:,sl],q[sl])
        print('[LAYER]',lay,'negatives at least as high, excluding only true pomelo',
          [[r['negative_higher'] for r in out['layers'][lay]['trim'][src]['cases'].values()] for src in ('W10','Pomelo1','Oil1')])
        del tapes
    m=Memory()
    def pool(v):
        return m.project(F.avg_pool1d(v.float().T[None],7,stride=1,padding=3,count_include_pad=False)[0].T)
    def old(supports,tapes):
        keys=m.project(torch.stack([q.float().mean(0) for q in supports]))
        dist=[]
        for tape in tapes:
            sim=pool(tape)@keys.T
            loc=sim.argmax(0)
            dist.append(np.stack([sim.max(0),np.maximum(0,loc-3),np.minimum(len(sim),loc+4)],axis=-1))
        return np.stack(dist)
    tapes=readcache('cold','ctc')
    singles=[slice8(data[key],'ctc',part) for key in names for part in ('single','muted')]
    out['layers']['r07_metric']={}
    for ix,t in enumerate(modes):
        sl=slice(ix*len(supports),(ix+1)*len(supports))
        chosen=z[sl]
        out['layers']['r07_metric'][t]=summarize(old(chosen,tapes),old(chosen,singles),chosen)
    chars,W,b=m.matcher.clf
    out['proxies']={}
    for k in supports+['Fruit','F04']:
        def proxy(t):
            logits=slice8(data[k],'ctc',t).float().numpy()@W.T+b
            pred=np.argmax(logits,axis=1)
            return ''.join(chars[int(ix)] for j,ix in enumerate(pred) if ix and (j==0 or ix!=pred[j-1]))
        out['proxies'][k]={t:proxy(t) for t in modes[1:]}
    print('[PROXIES]',out['proxies'])
    print('[DONE]',write('swap8.json',out))
if __name__=='__main__':evaluate()
