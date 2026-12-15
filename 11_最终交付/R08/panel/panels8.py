"""Build the independent core, general, cut and still-sealed reserve panels.
Each row contains only an opaque id and the path for the transcriber. Gold stays separate."""
from seeds8 import *
from rules8 import *
from general import DIG, NEG
from acoustic7 import feature,search
import time
def prelim(p):
    future={i for i in p.strict if p.g[i] not in p.voice}
    pool=[i for i in sorted(future-p.used) if len(p.t(i))>=5 and p.m[i][2]>=1]
    # The general panel is drawn from remaining eligible scripts before deliberate foils.
    # Keep occurrence-dependent strata visible and distinct from the residual random strata.
    def choose(part,candidates,n,cohort,order=None):
        count=0
        for i in sorted(candidates,key=order if order else lambda i:ranksha('general'+cohort,i)):
            if not p.keep(i):continue
            p.add(part,i,cohort)
            count+=1
            if count>=n:break
        return count
    u=[i for i in pool if i in p.sp]
    v=[i for i in pool if i not in p.sp]
    choose('general',u,156,'random')
    for s in sorted(NATIVE):
        a=[i for i in v if p.m[i][1]==s]
        choose('general',a,48,'source')
    choose('general',v,40,'longest',lambda i:(-p.m[i][2],ranksha('long',i)))
    choose('general',[i for i in u if subset(p.t(i),DIG)],64,'number')
    choose('general',[i for i in u if subset(p.t(i),NEG)],64,'negation')
    print('[GENERAL]',Counter(z['cohort'] for z in p.qs['general'].values()),Counter(p.m[i][1] for i in p.qs['general']),flush=True)
    return [i for i in pool if i not in p.used]
def negatives(p,pool):
    # No known new title or one of its predeclared alternatives. Old factory words have separate accounting.
    new=set().union(*(set(words) for words in p.seeds.values()))
    def has_new(t):
        if any(w in t for w in new):return True
        return any(re.search(regex,t) for w in ALIASES8 if w in new for regex in ALIASES8[w])
    pool=[i for i in pool if i not in p.used and not has_new(p.t(i))]
    opts=defaultdict(list)
    # For factory contrasts, the target must actually be enabled on the corresponding panel.
    for w in sorted(PRIOR8):
        if w not in SOLO:continue
        for i in pool:
            t=p.t(i);lure=next((u for u in PRIOR8[w].split() if u in t),None)
            if lure and w not in t and w not in old_possible(t):opts[w].append((i,lure))
    oldcounts=Counter()
    for kind,steps in [('core',10),('cut',6)]:
        for w in sorted(opts,key=lambda w:(len(opts[w]),w)):
            n=0
            for i,lure in sorted(opts[w],key=lambda z:(PRIOR8[w].split().index(z[1]),ranksha(kind+'lure'+w,z[0]))):
                if not p.keep(i):continue
                p.add(kind,i,'factory_contrast',w,lure);oldcounts[kind]+=1;n+=1
                if n>=steps:break
    print('[FACTORY]',oldcounts,flush=True)
    lookup=defaultdict(list)
    for i in pool:
        if i in p.used:continue
        for c in set(p.t(i)):lookup[c].append(i)
    for part,limit in [('core',4),('cut',3),('reserve',2)]:
        contrasts=defaultdict(list);ranks={}
        for w in sorted(p.seeds[part]):
            hints=RISK8.get(w,'').split()
            # Full word absent. Candidate may contain a phonetic/context lure or a shared transcript character.
            cand={i for c in w+''.join(hints) for i in lookup[c] if i not in p.used}
            for i in cand:
                t=p.t(i);r=next(((k,u) for k,u in enumerate(hints) if u in t),None)
                if r:rank,lure=r
                else:
                    chars=set(t)&set(w)
                    if not chars:continue
                    rank=50-len(chars);lure=next(c for c in w if c in chars)
                contrasts[w].append((rank,ranksha('char'+part+w,i),i,lure))
        hist=Counter();counts=Counter();available=Counter()
        for k in range(limit):
            for w in sorted(contrasts,key=lambda w:(len(contrasts[w]),w)):
                for rank,tag,i,lure in sorted(contrasts[w]):
                    if i in p.used or (k and hist[w,p.g[i]]):continue
                    if not p.keep(i):continue
                    p.add(part,i,'competitor' if rank<50-len(w) else 'shared_character',w,lure)
                    hist[w,p.g[i]]+=1;counts[w]+=1;break
        print('[CONTRAST]',part,sum(counts.values()),len(counts),flush=True)
    background=[i for i in pool if i not in p.used and not any(w in p.t(i) for w in SOLO) and not old_possible(p.t(i))]
    return background
def acoustic(p,bg):
    # Use a recognizer-independent MFCC scan of the original isolated reference.
    # No learned score is used for sampling. These distractors are not proven homophones.
    w=sorted(p.seeds['core'])
    q=[feature(p.audio[p.seeds['core'][k]['i']],True) for k in w];Q=np.vstack(q)
    ptr=np.cumsum([0]+[len(a) for a in q])
    ids=sorted([i for i in bg if p.m[i][2]<=15],key=lambda i:ranksha('mfcc',i))[:2100]
    tic=time.monotonic();raw=[]
    for j,i in enumerate(ids):
        x=feature(p.audio[i])
        raw.append(search(Q@x.T,ptr))
        if j%500==0:print('[SPECTRAL]',j,len(ids),round(time.monotonic()-tic,2),flush=True)
    score=np.stack(raw)
    assert np.isfinite(score).all()
    matches={}
    for k in range(3):
        for j in sorted(range(len(w)),key=lambda z:ranksha('mixmfcc'+str(k),z)):
            for order,row in enumerate(np.argsort(-score[:,j,0],kind='stable'),1):
                i=ids[row]
                if not p.keep(i):continue
                v,a,b=score[row,j]
                p.add('core',i,'spectral',w[j])
                matches[i]=dict(rank=order,score=round(float(v),5),a=round(float(a)*.02,3),b=round(float(b)*.02+.03,3))
                break
    print('[SPECTRAL] selected',len(matches),'max rank',max(v['rank'] for v in matches.values()),flush=True)
    return matches,dict(n=len(ids),pool_digest=h(ids),matched=len(matches))
def controls(p,bg):
    for part,n in [('core',120),('cut',130),('reserve',70)]:
        for mode in ('native','magic'):
            need=n//2
            for i in sorted(bg,key=lambda i:ranksha(part+mode,i)):
                if (i in p.sp)!=(mode=='magic') or not p.keep(i):continue
                p.add(part,i,'control')
                need-=1
                if not need:break
            print('[CTRL]',part,mode,n//2-need,flush=True)
def teachkey(part):
    return 'core' if part in ('general','playback') else part
def write8(p,matches,info):
    out={};allwords=set().union(*(set(z) for z in p.seeds.values()))
    for part,z in p.qs.items():
        teach=teachkey(part);vocab=p.seeds[teach]
        refs={w:v['i'] for w,v in vocab.items()}
        gold=[];inputs=[];cross=Counter()
        for i,r in sorted(z.items(),key=lambda v:ranksha('mix'+part,v[0])):
            idx=aid(part,i);t=p.t(i)
            source=p.m[i][1];sec=p.m[i][2];pcm=p.m[i][3]
            x=sound(p.audio[i],pcm);assert abs(len(x)/16000-sec)<.003
            positive=sorted(w for w in vocab if w in t)
            context={w:dict(relation=p.relation(i,refs[w]),seed_group=gid(p.g,refs[w]),seed_type=vocab[w]['cohort'],seed_exposure=p.origin(refs[w])) for w in positive}
            others=sorted(w for w in allwords-set(vocab) if w in t)
            for w in others:cross[next(a for a in p.seeds if w in p.seeds[a])]+=1
            factory=sorted(w for w in SOLO if w in t)
            if r.get('target'):assert r['target'] not in allowed8(t,set(vocab)|SOLO)
            if r.get('lure'):assert r['lure'] in t
            gold.append(dict(id=idx,part=part,origin=i,ref=t,pcm=pcm,sec=len(x)/16000,source=source,split='train',f1_schedule=True,group=gid(p.g,i),known=i in p.sp,seen_learn=p.g[i] in p.voice,
                      novel_voice=i in p.sp and p.g[i] not in p.voice,positive=positive,factory=factory,relations=context,other_panel_words=others,acoustic=matches.get(i),**r))
            inputs.append(dict(id=idx,audio=p.audio[i]))
        assert len(inputs)==len({z['id'] for z in inputs})
        files={}
        for suffix,data in [('inputs',inputs),('gold',gold)]:
            name=f'{part}.{suffix}.jsonl';files[name]=lines8(name,data)
        minutes=sum(z['sec'] for z in gold)/60
        tt=Counter(w for z in gold for w in z['positive'])
        assert set(tt)==set(vocab) or part=='general'
        st=dict(part=part,refbank=teach,words=len(vocab),n=len(gold),chars=sum(len(r['ref']) for r in gold),minutes=round(minutes,4),max_seconds=max(z['sec'] for z in gold),sources=Counter(z['source'] for z in gold),cohorts=Counter(z['cohort'] for z in gold),signals=Counter('known' if z['known'] else 'block' for z in gold),groups=len(set(z['group'] for z in gold if z['known'])),blocks=len(set(z['group'] for z in gold if not z['known'])),seen=sum(z['seen_learn'] for z in gold),novel=sum(z['novel_voice'] for z in gold),events=sum(tt.values()),types=len(tt),factory_events=sum(len(z['factory']) for z in gold),targetN=sum(bool(z['target']) for z in gold),cross_panel=cross,files=files,relations=Counter(v['relation'] for z in gold for v in z['relations'].values()),positive_row_count=sum(bool(z['positive']) for z in gold))
        if part=='core':st['acoustic_scan']=info
        print('[PANEL]',st,flush=True)
        out[part]=st
        json8(part+'.json',st)
    assert out['core']['n']+out['general']['n']<=1400 and out['cut']['n']<=800
    json8('panels.json',out)
def build():
    p=prepare()
    share(p)
    pool=prelim(p)
    bg=negatives(p,pool)
    print('[POOL] blank',len(bg),flush=True)
    matches,info=acoustic(p,bg)
    controls(p,bg)
    write8(p,matches,info)
    print('[DONE] audit separately before opening predictions')
if __name__=='__main__':build()
