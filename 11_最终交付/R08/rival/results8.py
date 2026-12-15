"""Score independently of scanning. These panels were previously revealed, including R07 cold."""
from joint8 import *
sys.path.insert(0,str(S/'panel'))
import score7 as prev
from sklearn.metrics import average_precision_score

def labels(part,vocab):
    p=S if part in ('cold','fresh') else D
    g=rows(p/f'panel/{part}.gold.jsonl')
    assert [r['id'] for r in g]==[r['id'] for r in inputs(part)]
    hyp={r['id']:prev.norm(r['text']) for r in rows(p/f'{part}.V51.jsonl')}
    assert set(hyp)=={r['id'] for r in g}
    if part=='cold':
        idx=np.arange(64,74)
        words=vocab[64:74]
        def possible(t):
            return {w for w in words if w in t or (w=='不认识' and ('不认得' in t or '不相识' in t))}
        pos=[set(z['positive']) for z in g];neg=[set(words)-possible(z['ref']) for z in g]
        asr=[possible(hyp[z['id']]) for z in g]
    else:
        idx=np.arange(64)
        words=vocab[:64]
        plan=prev.mk(g)
        pos=[z['eligible'] for z in plan]
        neg=[set(words)-z['allowed'] for z in plan]
        asr=[prev.assign(hyp[z['id']],set(words),True) for z in g]
    todata=lambda a:np.asarray([[w in t for w in words] for t in a])
    P,N,H=map(todata,(pos,neg,asr))
    assert not (P&N).any()
    return dict(P=P,N=N,H=H,idx=idx,words=words,entries=g)
def calibration(bg,s):
    # Simple location-scale normalization trained only on background examples WITHOUT the queries.
    return (s-bg.mean(0))/np.maximum(.005,bg.std(0))
def aps(p,n,s):
    good=p|n
    return round(float(average_precision_score(p[good],s[good])),6) if p.any() else None
def stat(raw,d,with_words=False):
    P,N,H,idx,words=[d[k] for k in ('P','N','H','idx','words')]
    scores=raw[:,idx]
    rank=1+(-raw).argsort(axis=1,kind='stable').argsort(axis=1,kind='stable')[:,idx]
    P1=P&~H
    N1=N&~H
    macro={w:aps(P[:,j],N[:,j],scores[:,j]) for j,w in enumerate(words) if P[:,j].any()}
    q=dict(positive=int(P.sum()),miss=int(P1.sum()),negative=int(N.sum()),
        AP=aps(P,N,scores),macroAP=round(float(np.mean(list(macro.values()))),6),AP_miss=aps(P1,N1,scores),
        first=int((P&(rank==1)).sum()),five=int((P&(rank<=5)).sum()),miss_first=int((P1&(rank==1)).sum()),
        miss5=int((P1&(rank<=5)).sum()))
    # Retrospective budget, never treated as a deployment threshold.
    for h in (0,5,20):
        cutoff=-np.partition(-scores[N1],h)[h]
        q['miss_before_fp'+str(h+1)]=int((P1&(scores>cutoff)).sum())
    if with_words:q['by_word']=macro
    return q
def combine(d1,d2):
    return d1|{k:np.concatenate([d1[k],d2[k]]) for k in ('P','N','H')}
def build():
    manifest=json.loads((HERE/'scan8.json').read_text())
    raw={}
    for name,expected in manifest['outputs'].items():
        f=HERE/name
        assert sha(f)==expected
        raw[name[4:-4]]=dict(np.load(f))
    vocab=next(iter(raw.values()))['words'].tolist()
    assert all(v['words'].tolist()==vocab for v in raw.values())
    return vocab,raw
def represented(data,part,reverse=False):
    out={}
    def take(m,p):return m[p+'_rev'] if reverse else m[p][:,:,0]
    for k,z in data.items():
        a=take(z,'bg')
        v=take(z,part) if part!='devlock' else np.concatenate([take(z,'dev'),take(z,'lock')])
        out[k]=calibration(a,v)
    for family in ('cca','pca'):
        out['mean_'+family]=np.mean([out[l+'_'+family] for l in LAYS],0)
    return out
def focus(k,a,words,pc,pf):
    c=a['cold'][:,:,:];b=a['bg'][:,:,0];f=a['fresh'][:,:,:]
    y=words.index('柚子');u=words.index('水果')
    ix=[next(i for i,z in enumerate(pc['entries']) if z['id']==name) for name in CASES]
    n=next(i for i,z in enumerate(pf['entries']) if z['id']==F04)
    cp=pc['P'][:,y-64]
    assert np.where(cp)[0].tolist()==ix[:4]
    true=pf['P'][:,u]
    cs=calibration(b,c[:,:,0]);fs=calibration(b,f[:,:,0])
    fr=fs[:,u];vs=fs[:,74:].max(1)
    other=fr-vs
    def window(z):return [round(float(t)/13,3) for t in z]
    def pom(i):
        return dict(rank=int(1+np.sum(cs[i,:74]>cs[i,y])),negative_higher=int(np.sum(~cp&(cs[:,y]>=cs[i,y]))),
                    stronger_oil=bool(cs[ix[-1],y]>=cs[i,y]),window=window(c[i,y,1:]),z=round(float(cs[i,y]),4))
    def fruit(i):
        w=74+np.argmax(fs[i,74:])
        return dict(rank=int(1+np.sum(fs[i,:64]>fs[i,u])),positive_higher=int((true&(fr>=fr[i])).sum()),
          unsupported_higher=int((pf['N'][:,u]&(fr>=fr[i])).sum()),window=window(f[i,u,1:]),
          strongest_rival_window=window(f[i,w,1:]),fruit_z=round(float(fr[i]),4),rival_z=round(float(vs[i]),4),
          positive_beating_rival=int((true&(other>0)).sum()),positive_total=int(true.sum()),
          fruit_true_above_f04_after_rival=int((true&(other>other[i])).sum()))
    return dict(pomelo=[pom(i) for i in ix[:4]],oil=pom(ix[-1]),f04=fruit(n))
def main():
    words,data=build()
    P=combine(labels('dev',words),labels('lock',words))
    dev={k:stat(x[:,:64],P) for k,x in represented(data,'devlock').items()}
    selected=max(sorted(dev),key=lambda k:dev[k]['macroAP'])
    sel={'chosen':selected,'method':'highest word-macro AP on dev+lock','dev':dev,'score_code':sha(Path(__file__)),
         'score7':sha(S/'panel/score7.py'),'scan':sha(HERE/'scan8.json')}
    print('[SELECT]',selected,write('select8.json',sel))
    out={'select':sha(HERE/'select8.json')}
    cold=labels('cold',words);fresh=labels('fresh',words)
    out['diagnostic']={k:focus(k,a,words,cold,fresh) for k,a in data.items()}
    for part,t in [('cold',cold),('fresh',fresh)]:
        vals=represented(data,part);reverse=represented(data,part,True)
        out[part]={}
        for k,a in vals.items():
            width=74 if part=='cold' else 64
            direct=stat(a[:,:width],t,k==selected)
            rev=stat(reverse[k][:,:width],t)
            out[part][k]=dict(direct=direct,reverse=rev)
            print('[METRIC]',part,k,*[direct[v] for v in ('positive','first','AP','macroAP','miss','miss_first','AP_miss','miss_before_fp6')],rev['AP'])
        ctl=np.roll(vals[selected][:,:width],1,axis=1)
        out[part+'_roll']=stat(ctl,t)
    print('[DONE]',write('metrics8.json',out))
if __name__=='__main__':main()
