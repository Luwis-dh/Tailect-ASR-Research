"""Count true uncut teaching examples, without allocating known speakers to both sides of a word."""
from survey8 import *
from group8 import *
def exposures(x):
    m,g,sp,learn,four,short,old,r05,r03=setup()
    locked={offset+int(i) for i in open('runs/R03_partition/lock.ids')}
    reserve={key(z['id']) for z in rows(P/'reserve.inputs.jsonl')}
    census={z['id'] for p in Path('R06').glob('census_*.wav.json') for z in json.load(open(p))}
    entries={key(z['id']) for z in rows(P/'entries.inputs.jsonl')}
    bypath={v:k for k,v in x['audio'].items()}
    r07={bypath[z['audio']] for f in list(D.glob('*.inputs.jsonl'))+list(D.glob('*.refs.jsonl'))+list(Path('R07/field').glob('*.inputs.jsonl')) for z in rows(f) if z['audio'] in bypath}
    prior=locked|four|short|old|r03|reserve|census|entries|r07
    prior|={z['id'] for z in rows(P.parent/'learn.jsonl') if z['id'] not in learn}
    assert prior|learn|r05==x['block']
    return prior
def complete(x,mode='strict',minimum=6,old=False):
    m,g,sp,audio,learn,voice,strict=map(x.get,('m','g','sp','audio','learn','voice','strict'))
    train_text={m[i][4] for i in learn};l=lookup()
    known={t for t in train_text if len(t)<=5}
    seen={t for t in known if len(t)>=2}
    seeds=defaultdict(list)
    for i in (strict if not old else x['seedpool']):
        _,s,d,p,t,*_=m[i]
        if s not in SOURCES or (i not in sp and mode!='all') or (i in sp and g[i] not in voice and mode=='strict'):continue
        if not 2<=len(t)<=5 or t in seen or not CJK.fullmatch(t) or not .2<=d<=10 or SENSITIVE.search(t):continue
        seeds[t].append(i)
    cands={w for w in seeds if not any(w in t for t in train_text)}
    qs=defaultdict(list);nat=defaultdict(list)
    for i in strict:
        t=m[i][4]
        if len(t)<minimum or g[i] in voice:continue
        for k in range(2,min(6,len(t)-1)):
            for w in ngrams(t,k):
                if w in cands and any(g[i]!=g[j] for j in seeds[w]):
                    (qs if i in sp else nat)[w].append(i)
    words=set(qs)|set(nat)
    return words,seeds,qs,nat
def main():
    x=prep(True)
    m,g,sp,audio,learn,voice,strict=map(x.get,('m','g','sp','audio','learn','voice','strict'))
    prior=exposures(x)
    traintext={m[i][4] for i in learn}
    trainpcm={m[i][3] for i in learn}
    avoid=prior|learn
    x['seedpool']=[i for i in m if i<offset and i not in avoid and m[i][3] not in trainpcm and m[i][4] not in traintext]
    lex=lookup()
    print('[EXPOSURE]',len(prior),len(x['seedpool']),'magic train known',sum(i in sp and g[i] in voice for i in x['seedpool']))
    prev=set()
    for old in (False,True):
        for mode in ('strict','known','all'):
            ww,seeds,q,n=complete(x,mode,4,old)
            kw=sorted(w for w in ww if lex(w))
            print('[ALT]',old,mode,len(ww),len(kw),sum(len(q[w]) for w in ww),sum(len(q[w]) for w in kw),sum(len(n[w]) for w in kw),'QC',Counter(valid_seed(audio[i]) for w in ww for i in seeds[w]))
            print('[DELTA]',old,mode,' '.join(w+':'+str(len(q[w]))+'+'+str(len(n[w])) for w in kw if w not in prev))
            prev|=set(kw)
    print('[DONE]')
if __name__=='__main__':main()
