"""Frozen R08 gridC historical checks only. New evaluation sets are intentionally unavailable here."""
from cpre8 import *
from gridscore8 import material,resample,score,normalize as bg_adjust,background,summary,details
from localproof8 import positions,rating
from proxy8 import targets
from tapes8 import getfit,getpart,geth
from native8 import MASK
import random
sys.path.insert(0,str(HERE.parent))
import detail8
MODELHOME={'gridB':B,'gridC':HERE}
PANELS=('proxy','cold','old','dev')
DESIGN='ef849e365adede67aefca7dfc6da5b2cd9eb3044352e6e274198730f50f6a919'
def validate():
    p=HERE/'design8.json'
    assert digest(p)==DESIGN
    plan=json.loads(p.read_text())
    for k,v in plan['files'].items():
        u=(B/k if k in ('gridB.pt','gridnet8.py','dialoggrid8.py') else D/k if k=='hearB.pt' else HERE/k)
        assert digest(u)==v
    return plan
def restore(name):
    plan=validate()
    state=load(MODELHOME[name]/(name+'.pt'))
    assert state['spec']['source']==digest(B/'gridnet8.py') and state['spec']['encoder']==digest(D/'hearB.pt')
    if name=='gridC':
        assert state['j']==plan['step']
        assert state['spec']['warm']==digest(B/'gridB.pt')
        assert state['spec']['script']==digest(HERE/'ctrain8.py')
    model=Grid().eval()
    model.load_state_dict(state['net'])
    return model
def write(filename,data):
    p=HERE/filename
    raw=(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n').encode()
    if p.exists():assert p.read_bytes()==raw
    else:
        with p.open('xb') as f:f.write(raw)
    note('[WROTE]',filename,digest(p))
def checkbg():
    rows=getpart('learn')
    ids=[i for i,r in enumerate(rows) if r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK]
    random.Random(845).shuffle(ids);ids=ids[:1024]
    _,g,_=getfit('hearB')
    assert len(g)==55801 and set(rows[i]['id'] for i in ids)<=set(r['id'] for r in g)
    out=background('hearB')
    assert len(out)==1024
    return out
def cutoff(b,p=.01):
    v=b.max(1);k=int(np.floor(len(v)*p))
    return float(-np.partition(-v,k)[k])
def corrected(a,b,ns,nb,mode):
    if mode=='raw':return a,b
    if mode=='adjusted':return bg_adjust(a,b),bg_adjust(b,b)
    if mode!='fixed':raise ValueError(mode)
    q=np.quantile(b,.985,axis=0)
    bias=.30*(q-np.median(q))
    def transform(h,n):
        return h-bias-np.clip(.60*np.log(np.maximum(1,n)/np.median(nb)),-1.,1.)[:,None]
    return transform(a,ns),transform(b,nb)
def performance(a,d,t,v,p,w):
    stats=detail8.stat(a,d)
    for alpha in (.01,.05,.10):
        threshold=cutoff(t,alpha)
        test=a[:,d['idx']]>threshold
        y=d['P'];ok=d['H'];neg=d['N']
        hit=y&test;gain=hit&~ok;fp=neg&test&~ok
        stats[f'cut{round(100*alpha)}']=dict(threshold=round(threshold,5),hit=int(hit.sum()),
                gain=int(gain.sum()),new_fp=int(fp.sum()),fp_rows=int(fp.any(1).sum()))
    rank=1+(-a).argsort(1,kind='stable').argsort(1,kind='stable')[:,d['idx']]
    stats['miss_ranks']=rank[d['P']&~d['H']].tolist() if p=='cold' else None
    return stats
def legacy(a,t,b,part,w,ids):
    assert part in ('cold','old')
    label='cold' if part=='cold' else 'fresh'
    vocab=sorted(detail8.prev.SOLO)+[z['word'] for z in getpart('coldref')] if part=='cold' else w
    ix=[w.index(u) for u in vocab]
    d=detail8.parsed(label,vocab)
    n=len(d['entries'])
    assert ids[:n]==[r['id'] for r in d['entries']]
    z=a[:n,ix]
    if part=='cold':
        pieces={'all':d}
        for tag,mask in [('one',lambda w:len(w)==1),('double',lambda w:len(w)==2),('long',lambda w:len(w)>2)]:
            piece=detail8.subset(d,mask)
            if piece['P'].any():pieces[tag]=piece
        out={tag:performance(z,sub,b,d['entries'],part,vocab) for tag,sub in pieces.items()}
        c=vocab.index('柚子');ok=d['P'][:,d['words'].index('柚子')]
        out['pomelo']=dict(rank=((-z).argsort(1).argsort(1)[ok,c]+1).tolist(),
                  scores=z[ok,c].round(4).tolist(),center=(t[:n,ix[c]][ok].astype(float)/13.).round(3).tolist())
        assert out['double']['positive']==15 and out['double']['miss']==3
    else:
        out={'all':performance(z,d,b,d['entries'],part,vocab)}
        row=ids.index(detail8.F04);col=vocab.index('水果')
        out['f04']=dict(logit=round(float(z[row,col]),5),rank=int((z[row]>z[row,col]).sum()+1),
                        second=round(float(t[row,ix[col]])/13.,3),above1=bool(z[row,col]>cutoff(b)))
    return out
def proxyflags(y):
    refs=targets()[0]
    flags=dict(all=np.ones(int(y.sum()),bool),independent=np.array([r['form']==0 for r in refs])[np.where(y)[1]])
    with np.load(B/'strata8.npz') as z:
        assert np.array_equal(y,z['y'])
        flags.update({k:z[k] for k in z.files if k!='y'})
    return flags
def stats(a,b,t,v,y,w,ns,nb,nr,part,spans=None):
    out=details(v,w,y,a,part)
    if part in ('cold','old'):
        out['legacy']=legacy(a,t,b,part,w,[q['id'] for q in v])
    def overlap(z,s):
        return len(z)>1 and (z[1:] in s or z[:-1] in s) and z not in s
    near=np.array([[overlap(z,q['ref']) for z in w] for q in v])
    if spans is not None:out['localized']=rating(a,b,y,spans,t,near,proxyflags(y))
    alpha=cutoff(b);pred=a>alpha
    rk=1+(-a).argsort(1,kind='stable').argsort(1,kind='stable')
    qgroups=dict(short=ns<=39,mid=(ns>39)&(ns<=91),long=ns>91)
    rgroup=dict(brief=nr<=8,ordinary=(nr>8)&(nr<=15),slow=nr>15)
    def count(sel):
        active=sel&y
        f=pred&~y&sel
        return dict(pairs=int(np.broadcast_to(sel,y.shape).sum()),true=int(active.sum()),
            first=int(((rk==1)&active).sum()),hit=int((pred&active).sum()),fp=int(f.sum()),
            fp_rows=int(f.any(1).sum()),fp_near=int((f&near).sum()),
            empty_rows=int((np.broadcast_to(sel,y.shape).any(1)&~y.any(1)).sum()),
            fp_empty=int((f.any(1)&~y.any(1)).sum()))
    out['time']=dict(query={k:count(v[:,None]) for k,v in qgroups.items()},
        teacher={k:count(v[None,:]) for k,v in rgroup.items()},all=count(np.ones_like(y)))
    out['at_cut']=dict(threshold=round(alpha,6),n=int((b.max(1)>alpha).sum()))
    return out
def cache(name,part,model,k,xs,bg,w,v,y):
    path=MODELHOME[name]/f'scores.{name}.{part}.npz'
    fingerprint=digest(MODELHOME[name]/(name+'.pt'))
    if not path.exists():
        assert name=='gridC'
        a,t=score(model,k,xs);b,_=score(model,k,bg)
        with path.open('xb') as f:
            np.savez_compressed(f,raw=a,t=t,bg=b,y=y,words=w,ids=[r['id'] for r in v],model=fingerprint)
    with np.load(path) as z:
        assert z['words'].tolist()==w and z['ids'].tolist()==[r['id'] for r in v]
        assert str(z['model'])==fingerprint and np.array_equal(z['y'],y)
        a,t,b=[z[k] for k in ('raw','t','bg')]
    assert len(b)==len(bg) and a.shape==y.shape
    return a,t,b,digest(path)
@torch.inference_mode()
def evaluate(name,parts):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tic=time.monotonic()
    net=restore(name)
    bg=checkbg();nb=np.asarray(list(map(len,bg)))
    for part in parts:
        assert part in PANELS
        w,rt,xs,v,y=material('hearB',part)
        k=net.key(torch.stack([resample(z,16) for z in rt]).float())
        a,t,b,sig=cache(name,part,net,k,xs,bg,w,v,y)
        ns=np.asarray(list(map(len,xs)));nr=np.asarray(list(map(len,rt)))
        spans=positions(w,xs,v,y)[0] if part=='proxy' else None
        out=dict(design=DESIGN,model=digest(MODELHOME[name]/(name+'.pt')),script=digest(Path(__file__)),
                 scores=sig,part=part,background=len(nb),median_frames=float(np.median(nb)),methods={})
        for mode in ('raw','adjusted','fixed'):
            aa,bb=corrected(a,b,ns,nb,mode)
            res=stats(aa,bb,t,v,y,w,ns,nb,nr,part,spans)
            out['methods'][mode]=res
            note('[METRIC]',name,part,mode,res['all'],res['time']['all'])
            if part=='cold':note('[COLD]',res['legacy']['double'],res['legacy']['pomelo'])
            if part=='old':note('[F04]',res['legacy']['f04'])
        write(f'checks.{name}.{part}.json',out)
        note('[TIME]',part,round(time.monotonic()-tic,2),'s',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2:] or PANELS)
