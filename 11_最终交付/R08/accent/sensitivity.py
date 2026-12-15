"""Concentration and word-length checks on opened diagnoses only, preserving original bank ranks."""
from assets import *
from retrieval import model,corpus,score,adjust,ap,summary,resampled_ap
from heads import Cosine,MODELS
SPEC='323a4376ca3ff375df3a66cb83e77bb4ed41c5ba9a7e8d7a72ef541f9a99489e'

def stats(s,base,y,terms,w):
    if not terms.any() or not y[:,terms].any():
        return dict(terms=int(terms.sum()),events=0)
    r=summary(s,y,terms,w)
    r.pop('pomelo')
    def ranks(v):
        return np.argsort(np.argsort(-v,axis=1,kind='stable'),axis=1)+1
    t,u=ranks(s),ranks(base)
    yy=y&terms[None,:]
    r['gain1']=int((yy&(t==1)&(u>1)).sum())
    r['loss1']=int((yy&(t>1)&(u==1)).sum())
    counts=((t==1)*yy).sum(0)-((u==1)*yy).sum(0)
    r['terms_gain1']=int((counts>0).sum())
    r['terms_loss1']=int((counts<0).sum())
    return r

@torch.inference_mode()
def run():
    assert sha(D/'sensitivity.md')==SPEC
    old=json.loads((D/'retrieval.json').read_text())
    post=json.loads((D/'heads_retrieval.json').read_text())
    p=dict(np.load(D/'private_projection.npz',allow_pickle=False))
    ph=dict(np.load(D/'private_heads.npz',allow_pickle=False))
    result={}
    for label in ('cold','proxy'):
        w,refs,q,lens,y,groups,extra=corpus(label)
        double=np.array([len(v)==2 for v in w])
        result[label]={}
        if label=='cold':
            counts=y.sum(0)
            dominant=np.arange(len(w))==int(np.argmax(extra*counts))
            assert int(counts[dominant][0])==29
            strata={'dominant':dominant,'rest9':extra&~dominant,'double':extra&double,
                    'double_nondominant':extra&double&~dominant,'all_except_dominant':~dominant}
            result[label]['freq']=sorted(counts[extra].tolist())
        else:
            mapping={e['word']:e['group'] for e in rows('sets/mine.jsonl')}
            probe=rows('sets/practice.jsonl')
            same=np.array([[mapping[t]==r['group'] for t in w] for r in probe])
            result[label]['same_source_count']=int((same&y).sum())
            strata={'double':double,'other':~double}
        for name in MODELS:
            net=model(name)
            lo=640 if name=='gridB' else 0
            a0=score(net,refs[...,lo:],q[...,lo:],lens)
            assert abs(ap(a0,y)-old[label][name]['all']['unchanged']['ap'])<1.e-9
            result[label][name]={k:{} for k in strata}
            previous={k:resampled_ap(a0[:,terms],y[:,terms],groups) for k,terms in strata.items() if (y[:,terms]).any()}
            for mode in ('unchanged','erase8','erase32','head2','head8'):
                if mode.startswith('head'):
                    a=score(Cosine(net,ph,name,'erase'+mode[-1]),refs[...,lo:],q[...,lo:],lens)
                    refap=post[label][name]['all']['erase'+mode[-1]]['ap']
                else:
                    a=a0 if mode=='unchanged' else score(net,adjust(refs,p,mode,name),adjust(q,p,mode,name),lens)
                    refap=old[label][name]['all'][mode]['ap']
                assert abs(ap(a,y)-refap)<1.e-9
                for k,terms in strata.items():
                    z=stats(a,a0,y,terms,w)
                    if k in previous:
                        ci=resampled_ap(a[:,terms],y[:,terms],groups)-previous[k]
                        z['paired_ap_interval_vs_base']=np.quantile(ci,[.025,.975]).tolist()
                    result[label][name][k][mode]=z
                log('[SENS]',label,name,mode,[result[label][name][k][mode].get('hit1') for k in strata])
    commit('sensitivity.json',result)
    log('[DONE] sensitivity')
if __name__=='__main__':
    run()
