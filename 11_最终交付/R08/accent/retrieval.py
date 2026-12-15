"""CPU-only paired whole-bank comparison on old proxy / cold, using fixed stored templates."""
from assets import *

MODES=['unchanged','erase8','equal0','erase32']

def model(name):
    checked('rival/grid8/gridnet8.py')
    sys.path.insert(0,str(R/'rival/grid8'))
    from gridnet8 import Grid
    assert name in ('gridB','unitjoined')
    n=384 if name=='gridB' else 1024
    z=tensor(checked('rival/grid8/gridB.pt' if n==384 else 'models/unitjoined.pt'))
    if n==1024:
        assert z['spec']['pca']==SOURCES['models/acoustics8.pt'] and z['spec']['mode']=='joined'
    net=Grid(dim=n)
    net.load_state_dict(z['net'])
    return net.eval().requires_grad_(False)

def entry(e,db):
    w=e['word']
    s=e['sound8']
    assert e['fmt8']=='R08-Q-'+SOURCES['models/hearB.pt'][:20]+'-L16'
    assert len(s)==16384 and digest(e['fmt8'],w,s).hex()==e['digest8']
    h=np.frombuffer(base64.b64decode(s,validate=True),dtype='<f2').copy().reshape(16,384)
    assert np.isfinite(h).all() and np.max(np.abs(h))<=100
    side=db['data'][e['digest8']]
    assert db['digest']==SOURCES['models/acoustics8.pt']
    assert side['checksum']==digest(db['digest'],e['digest8'],side['unit']).hex()
    u=np.frombuffer(base64.b64decode(side['unit'],validate=True),dtype='i1').copy().reshape(16,640)
    return np.concatenate([u.astype('float32')/24.,h.astype('float32')],axis=1)

def corpus(label):
    assert label in ('proxy','cold')
    cold=label=='cold'
    group='cold' if cold else 'practice'
    g=rows('../R07/panel/cold.gold.jsonl' if cold else 'sets/practice.jsonl')
    cfg=document('banks/'+label+'.json')['config']
    assert bool(cfg['factory'])==cold and not cfg['disabled']
    db=document('banks/unit.'+label+'.json')
    assert db['origin']==SOURCES['banks/'+label+'.json']
    terms=cfg['entries']
    templates={e['word']:entry(e,db) for e in terms}
    assert len(templates)==len(terms)==(10 if cold else 112)
    extra=[x['word'] for x in rows('../R07/panel/cold.refs.jsonl' if cold else 'sets/mine.jsonl')]
    assert set(extra)==set(templates)
    if cold:
        stock=document('banks/unit.factory.json')
        templates.update({e['word']:entry(e,stock) for e in document('models/factory8.json')})
    w=sorted(templates) if cold else extra
    refs=torch.from_numpy(np.stack([templates[t] for t in w]))
    h,offsets=ctc(group,g)
    p=projector()
    us=[]
    for i in range(0,len(g),512):
        x,l=native(group,g,i)
        assert l==np.diff(offsets[i:i+513]).tolist()
        us.extend(p(y) for y in x.split(4096))
    query=torch.cat([torch.cat(us),h.float()],-1)
    lengths=np.diff(offsets)
    assert query.shape==(int(sum(lengths)),1024)
    y=np.array([[t in z['ref'] for t in w] for z in g],bool)
    group_ids=np.unique([r['group'] for r in g],return_inverse=True)[1]
    return w,refs,query,lengths,y,group_ids,np.isin(w,extra)

def adjust(x,p,mode,model_name):
    assert mode in MODES
    def fix(name):
        lo,hi=LAYERS[name]
        a=x[...,lo:hi]
        if mode=='unchanged':
            return a
        mu=torch.from_numpy(p[name+'_mean'])
        u=torch.from_numpy(p[name+'_'+mode])
        return a-((a-mu)@u)@u.T
    return fix('CTC') if model_name=='gridB' else torch.cat([fix(k) for k in LAYERS],-1)

@torch.inference_mode()
def score(net,refs,q,lengths):
    key=net.key(refs)
    answers=torch.empty((len(lengths),len(refs)))
    seq=q.split(lengths.tolist())
    order=np.argsort(lengths,kind='stable')
    for batch in range(0,len(order),10):
        take=order[batch:batch+10]
        x=torch.nn.utils.rnn.pad_sequence([seq[i] for i in take],batch_first=True)
        mask=torch.arange(x.shape[1])[None,:]<torch.from_numpy(lengths[take])[:,None]
        search=net.search(x,mask)
        for start in range(0,len(refs),24):
            k=[z[start:start+24] for z in key]
            ans=net.score(search,k,mask).amax(-1)
            answers[take,start:start+len(k[0])]=ans
    assert torch.isfinite(answers).all()
    return answers.numpy()

def ap(a,y):
    s=np.argsort(-a.ravel(),kind='stable')
    hit=y.ravel()[s]
    return float((np.cumsum(hit)/np.arange(1,len(hit)+1))[hit].mean())

def summary(a,y,terms,w):
    ok=y[:,terms].sum(0)>0
    b=a[:,terms]
    c=y[:,terms]
    rank=1+np.argsort(np.argsort(-a,axis=1,kind='stable'),axis=1)
    r=rank[:,terms][c]
    i=np.where(terms)[0]
    values=[ap(b[:,j],c[:,j]) for j in np.where(ok)[0]]
    return dict(events=int(len(r)),terms=int(len(i)),active=int(ok.sum()),ap=ap(b,c),macro=float(np.mean(values)),
                hit1=int((r==1).sum()),hit5=int((r<=5).sum()),median_rank=float(np.median(r)),
                pomelo=rank[y[:,w.index('柚子')],w.index('柚子')].tolist() if '柚子' in w and terms[w.index('柚子')] else [])

def resampled_ap(a,y,groups):
    # Group-cluster bootstrap, hold the word bank fixed. Only evaluate prefixes ending in positives.
    labels=np.argsort(-a.ravel(),kind='stable')
    gold=y.ravel()[labels]
    gi=groups[labels//y.shape[1]]
    n=int(groups.max())+1
    counts=np.zeros((int(gold.sum()),n),np.int64)
    hits=np.flatnonzero(gold)
    cuts=np.r_[0,hits+1]
    for i in range(len(hits)):
        counts[i]=np.bincount(gi[cuts[i]:cuts[i+1]],minlength=n)
    rng=np.random.default_rng(SEED)
    w=rng.multinomial(n,np.full(n,1/n),size=2000)
    t=w[:,gi[gold]]
    all_count=np.cumsum(w@counts.T,axis=1)
    pos=np.cumsum(t,axis=1)
    # For ties induced by a resampled group, count all copies at the same threshold.
    return ((pos/np.maximum(all_count,1)*t).sum(1)/np.maximum(pos[:,-1],1))

def run():
    log('[START] old bank comparison')
    checked('accent/design.md')
    p=dict(np.load(D/'private_projection.npz',allow_pickle=False))
    result={}
    for label in ('proxy','cold'):
        w,refs,q,lens,y,groups,extra=corpus(label)
        log('[SAMPLE]',label,len(refs),len(y),int(y.sum()),int(y[:,extra].sum()))
        result[label]=dict(n=len(y),groups=len(np.unique(groups)),bank=len(w))
        for name in ('gridB','unitjoined'):
            model_scores={}
            net=model(name)
            for mode in MODES:
                tic=time.monotonic()
                a=score(net,adjust(refs,p,mode,name),adjust(q,p,mode,name),lens)
                model_scores[mode]=a
                log('[SCORE]',label,name,mode,round(ap(a,y),5),round(time.monotonic()-tic,2))
            result[label][name]={}
            for key,terms in [('all',np.ones(len(w),bool))]+([('extra',extra)] if label=='cold' else []):
                cluster={k:resampled_ap(a[:,terms],y[:,terms],groups) for k,a in model_scores.items()}
                r={mode:summary(a,y,terms,w) for mode,a in model_scores.items()}
                for a,b in [('erase8','unchanged'),('erase8','equal0'),('erase32','unchanged')]:
                    ci=np.quantile(cluster[a]-cluster[b],[.025,.975]).tolist()
                    r[a+'_vs_'+b]=[r[a]['ap']-r[b]['ap']]+ci
                result[label][name][key]=r
                log('[METRIC]',label,name,key,[r[m]['hit1'] for m in MODES])
    commit('retrieval.json',result)
    log('[DONE] legacy checks')
if __name__=='__main__':
    run()
