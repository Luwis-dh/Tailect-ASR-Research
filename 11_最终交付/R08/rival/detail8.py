"""Correct inclusion rules for expanded-match ASR misses and stratify retrieval-only results."""
from results8 import *

def parsed(part,vocab):
    d=labels(part,vocab)
    if part=='cold':return d
    p=S if part=='fresh' else D
    hyp={r['id']:prev.norm(r['text']) for r in rows(p/f'{part}.V51.jsonl')}
    p=prev.mk(d['entries'])
    for j,(z,r) in enumerate(zip(d['entries'],p)):
        # Do not let aliases of ineligible words consume eligible positions.
        accepted=prev.assign(hyp[z['id']],r['eligible'],True)
        for k,w in enumerate(d['words']):
            if d['P'][j,k]:d['H'][j,k]=w in accepted
    return d
def subset(d,keep):
    ix=np.array([j for j,w in enumerate(d['words']) if keep(w)])
    return {k:d[k][:,ix] for k in ('P','N','H')}|dict(idx=d['idx'][ix],words=[d['words'][j] for j in ix])
def operating(scores,learn,d,out):
    v=learn['N']&~learn['H']
    fp_per_thousand={}
    for budget in [2,10,50]:
        k=int(np.floor(len(v)*budget/1000))
        t=-np.partition(-scores[v],k)[k]
        test=out[:,d['idx']]>t
        miss=d['P']&~d['H'];absent=d['N']&~d['H']
        fp_per_thousand[budget]=dict(threshold=round(float(t),5),max_development_fp=k,
              total=int(test.sum()),positive=int((d['P']&test).sum()),new=int((miss&test).sum()),
              fp=int((absent&test).sum()),seen_ms=int((miss&test).any(1).sum()))
    return fp_per_thousand
def rival(a,words,fresh):
    n=next(i for i,z in enumerate(fresh['entries']) if z['id']==F04)
    u=words.index('水果')
    true=fresh['P'][:,u]
    foil=np.array(['暑假' in z['ref'] for z in fresh['entries']])
    fr=a[:,u];vs=a[:,74:]
    def criterion(opp):
        return dict(f04_opp_higher=bool(opp[n]>fr[n]),
              blocked_positive=int(np.sum((opp>fr)&true)),blocked_summer=int(np.sum((opp>fr)&foil)),
              margin_f04=round(float(fr[n]-opp[n]),4),
              positive_above_f04=int(np.sum(true&((fr-opp)>(fr[n]-opp[n])))))
    return dict(pos=int(true.sum()),foil=int(foil.sum()),ten=[criterion(o) for o in vs.T],
               maximum=criterion(vs.max(1)),average=criterion(vs.mean(1)),median=criterion(np.median(vs,1)))
def run():
    words,raw=build()
    dev=combine(parsed('dev',words),parsed('lock',words))
    d=parsed('fresh',words);c=parsed('cold',words)
    assert int((d['P']&~d['H']).sum())==260
    sets=dict(all=c,double=subset(c,lambda w:len(w)==2),one=subset(c,lambda w:len(w)==1),composite=subset(c,lambda w:len(w)>2))
    lock=json.loads((HERE/'select8.json').read_text())['chosen']
    sd=represented(raw,'devlock');sf=represented(raw,'fresh');sc=represented(raw,'cold')
    out={'code':sha(Path(__file__)),'source':sha(HERE/'metrics8.json'),'preselected':lock,'methods':{}}
    for k in sf:
        def get_top10():
            small={**c,'idx':np.arange(10)}
            return stat(sc[k][:,64:74],small)
        z={'fresh':stat(sf[k][:,:64],d),'fresh_74':stat(sf[k][:,:74],d),
           'cold':{tag:stat(sc[k][:,:74],piece) for tag,piece in sets.items()},
           'cold_10':get_top10(),'rival':rival(sf[k],words,d),
           'operating':{'fresh':operating(sd[k][:,:64],dev,d,sf[k]),'cold':operating(sd[k][:,:64],dev,c,sc[k]),
                        'double':operating(sd[k][:,:64],dev,sets['double'],sc[k])}}
        out['methods'][k]=z
        if k in {lock,'L16_cca','mean_cca'}:
            print('[METRIC]',k,z['fresh'],z['cold']['double'],z['operating'])
            print('[RIVAL]',z['rival'])
    print('[DONE]',write('detail8.json',out))
if __name__=='__main__':run()
