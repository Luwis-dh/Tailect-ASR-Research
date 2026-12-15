"""Secondary inventory. Recover previously used row IDs via metadata fields only.
No scored data, new answer keys, phone content or audio loaded. No text or IDs printed.
"""
from recheck8 import *
import scipy.stats
from collections import defaultdict,Counter
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from functools import lru_cache

def idfields(f,key='id'):
    # The audit here only needs numeric references for train rows. Unknown formats
    # and validation rows never become candidates because of the sealed eligibility allowlist.
    rx=re.compile(rb'"'+key.encode()+rb'"\s*:\s*"?(?:train-|E)?(\d+)"?(?=\s*[,}])')
    with f.open('rb') as fh:
        return {int(m[1]) for line in fh for m in rx.finditer(line)}
def audio_refs(p,idx):
    present=set()
    for b in p.open('rb'):
        x=AUDIO.search(b)
        if x:
            key=json.loads(x[1])
            if key in idx:present.add(idx[key])
    return present
def exposure(p):
    idx={a:i for i,a in p.items()}
    allow=set(p)
    def keys(base,pat):
        return set().union(*(idfields(f) for f in Path(base).glob(pat)))&allow
    early=ids(Path('R05/train.ids'))&allow
    for f in ['R04/second.jsonl','R04/natural/inputs.jsonl','R05/mine/m0.jsonl',
              'R05/mine/strata.jsonl','R05/mine/extra.jsonl','R05/cashcheck.json']:
        early|=idfields(Path(f))&allow
    for kind in ('cash','alias'):early|=idfields(Path('R05/mine')/(kind+'.jsonl'),'i')&allow
    early|=idfields(Path('R05/mine/gold.jsonl'),'record')&allow
    for kind in ('*.inputs.jsonl','*.alternate.jsonl'):early|=keys('R05/panel',kind)
    early|=keys('R06','census_*.wav.json')
    early|=keys('R06','learn.jsonl')
    early|=keys('R06/panel','*.inputs.jsonl')
    for folder,pattern in [('R07/panel','*.inputs.jsonl'),('R07/panel','*.refs.jsonl'),('R07/field','*.inputs.jsonl')]:
        for f in Path(folder).glob(pattern):early|=audio_refs(f,idx)
    extra=set()
    for name in ('R08/meaning/meaning.inputs.jsonl','R08/sets/source.jsonl','R08/panel/before_signal_audit/cut.inputs.jsonl'):
        extra|=audio_refs(Path(name),idx)
    return early,extra
def grams(t,n):return {t[j:j+n] for j in range(len(t)-n+1)}
def stats(rows,m):
    s,cold=old()
    events=[(i,w) for i in rows for w in s if w in m[i][4]]
    return dict(n=len(rows),sec=round(sum(m[i][2] for i in sorted(rows)),3),
                factory=len(events),factory_n=len({i for i,w in events}),terms=len({w for i,w in events}),
                gt4=sum(m[i][2]>=4 for i in rows),gt8=sum(m[i][2]>=8 for i in rows),
                chars=sum(len(m[i][4]) for i in rows),tiny=sum(len(m[i][4])<=3 for i in rows))
def serial(path):
    return int(re.search('[0-9]+$',Path(path).stem)[0])
def adjacency(allrows,m,p):
    ordered=sorted(allrows,key=lambda i:serial(p[i]))
    assert len({serial(p[i]) for i in ordered})==len(ordered)
    rank=scipy.stats.spearmanr([serial(p[i]) for i in ordered],[m[i][4] for i in ordered])
    near=[(i,j) for i,j in zip(ordered,ordered[1:]) if serial(p[i])+1==serial(p[j])]
    def ratio(pairs):
        return round(sum(m[i][4][:1]==m[j][4][:1] for i,j in pairs)/len(pairs),5)
    # Conditional probability of a matching first character under independent permutation.
    n=len(ordered)
    random=sum(z*(z-1) for z in Counter(m[i][4][:1] for i in ordered).values())/(n*(n-1))
    return dict(pairs=len(near),adjacent_same_initial=ratio(near),permuted_mean=round(random,5),
                spearman_unicode_vs_index=round(float(rank.statistic),5))
def screen(pool,m,other):
    counts=Counter([m[i][4] for i in m]+[z[4] for z in other])
    pcms=Counter([m[i][3] for i in m]+[z[3] for z in other])
    text=set(counts);script=sorted(text)
    # Count shared n-grams across *all* authorized scripts including in-sample pairs.
    gram={n:Counter() for n in (3,4,5,6)}
    for n in gram:
        want=set().union(*(grams(m[i][4],n) for i in pool))
        for t in script:gram[n].update(grams(t,n)&want)
    flags={}
    for i in sorted(pool):
        t=m[i][4];z=set();n=len(t)
        if counts[t]>1 or pcms[m[i][3]]>1:z.add('copy')
        # Extract closest OTHER script. Identical scripts were handled using counts.
        two=process.extract(t,script,scorer=Levenshtein.normalized_similarity,score_cutoff=.70,limit=2)
        assert two and two[0][0]==t
        if len(two)>1:
            for cut in (70,75,80):
                if two[1][1]>=cut/100:z.add('sim'+str(cut))
        for k in gram:
            if any(gram[k][q]>1 for q in grams(t,k)):z.add('share'+str(k))
        if n<=5 and n>=3 and gram[n][t]>1:z.add('short_embedded')
        if any(t[a:a+5] in text for a in range(n-4)) and n>5:z.add('other_embedded')
        flags[i]=z
    return flags
def classes(pool,flags):
    reject={'copy','sim80','share6','other_embedded'}
    keep=lambda off:{i for i in pool if not flags[i]&off}
    return dict(candidate=set(pool),safe=keep(reject),strict5=keep(reject|{'share5','sim75'}),
                strict4=keep(reject|{'share4','short_embedded','sim75'}),
                strict3=keep(reject|{'share3','short_embedded','sim70'}))
def analyze():
    m0,p,st,tr,used,flg=setup()
    all_st={i for i in st if m0[i][1] in MEDIA}
    p0,_=filter8(m0,p,st,tr,used,flg)
    assert len(p0&all_st)==478
    flags=json.load((SELF/'wave_exclude.private.json').open())
    audit=json.load((SELF/'signal.json').open())
    assert audit['flag_sha']==sha(SELF/'wave_exclude.private.json')
    assert audit['sample_sha']==h(' '.join(map(str,sorted(p0&all_st))))
    m=metadata(A/'train_private.json',ids(A/'train.ids'),None,SOURCES)
    other=[z for name in ('validation','long_train') for z in extra(name)[0].values()]
    hist,extras=exposure(p)
    media={i for i in m if m[i][1] in MEDIA}
    suspect=p0&media&(hist|extras)
    pool=(p0&media)-set(flags)-suspect
    unknown=media-hist-extras-used-st-tr-flg
    possible={i for i in unknown if not SAFETY.search(m[i][4]) and len(m[i][4])>=2 and m[i][2]>=.5}
    unexplained={i for i in possible if .75<=len(m[i][4])/m[i][2]<=8}
    out=dict(history_replayed=dict(earlier_noncall=len(hist),extra_noncall=len(extras),intersection=len(suspect)),
             missed=dict(all=stats(unknown,m),surface=stats(possible,m),permissive_rate=stats(unexplained,m),
                         long_over_8_sec=stats({i for i in unknown if m[i][2]>=8},m)),
             overall=dict(media=stats(media,m),eligible=stats(media&st,m),survived=stats(pool,m),wave_flag=len(flags)))
    auditflag=screen(pool|possible,m,other)
    groups=classes(pool,auditflag)
    out['text_only']={k:stats(v,m) for k,v in classes(possible,auditflag).items()}
    out['sensitivity']={k:stats(v,m) for k,v in groups.items()}
    out['risk']=Counter(k for i in pool for k in auditflag[i])
    for s in sorted(MEDIA):
        r={i for i in media if m[i][1]==s};active=groups['safe']&r
        reuse={serial(p[i]) for i in r&((hist|used|extras|tr)-pool)}
        distance={i:min(abs(serial(p[i])-v) for v in reuse) for i in active}
        out[s]=dict(all=stats(r,m),elig=stats(st&r,m),safe=stats(active,m),
                    adjacent=adjacency(r,m,p),
                    next_to_previous=stats({i for i in active if distance[i]<=1},m),
                    more_than_three_away=stats({i for i in active if distance[i]>=4},m))
    return out,groups,auditflag,m,p
if __name__=='__main__':
    try:
        out,*_=analyze()
        print(json.dumps(out,sort_keys=True,allow_nan=False))
    except Exception as exc:
        print('ERROR',type(exc).__name__,[x.lineno for x in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)

