"""Non-overlapping two-fold plan, before waveform collision checks and GPU cutting."""
from widepool8 import *
from plan8 import rawid
def body8(x,pool,roles):
    m,g=x['m'],x['g'];body=lambda i:m[i][4]
    vocab=lookup(True)
    adapted=set(map(int,open('R08/sets/cleantrain.ids')))
    chars=set(''.join(m[i][4] for i in x['learn']&adapted))
    term={w:[(i,j) for i,j in a if roles[g[i]]!=roles[g[j]]] for w,a in pool.items()}
    term={w:a for w,a in term.items() if a}
    used=set();pcms=set();scripts=[];qc={};fail=Counter()
    forms=[set() for _ in x['maps']];prior=[set() for _ in x['maps']]
    def good(i):
        if i not in qc:qc[i]=signal(x,i)
        return qc[i]
    def grams(t):
        return set.union(*(ngrams(t,n) for n in range(2,9)))
    def compatible(i,w=None):
        if i in used or m[i][3] in pcms:return False
        t=body(i)
        for tab,d in zip(x['maps'],forms):
            if grams(t.translate(tab))&d-({w.translate(tab)} if w else set()):return False
        if any(collide(t,u) for u in scripts):return False
        return good(i)
    def saveid(i):
        used.add(i);pcms.add(m[i][3]);scripts.append(body(i))
        for tab,d in zip(x['maps'],prior):d.update(grams(body(i).translate(tab)))
    def classify(w,i,j):
        t,u=body(i),body(j)
        k=roles[g[i]]
        return dict(part=k,origin=i,word=w,cohort='whole' if t==w else 'crop',simplified_label=bool(vocab(w)),
                    adjacent=adjacent(t,u,w),support_oov=sum(c not in chars for c in t),target_oov=sum(c not in chars for c in w),
                    positive=[j],negative=[])
    bypart=Counter();bysp=Counter();selected=[]
    def order(w):
        pairs={tuple(sorted(t)) for t in term[w]}
        return (bool(set(w)-chars),not vocab(w),len(pairs),len(w),h('acquire-w8|'+w))
    for w in sorted(term,key=order):
        if any(w.translate(t) in d for t,d in zip(x['maps'],prior)):fail['earlier_script']+=1;continue
        def priority(ab):
            i,j=ab;t,u=body(i),body(j);role=roles[g[i]]
            return (bypart[role]//4,adjacent(t,u,w),t!=w,not set(t)<=chars,
                    not (t.startswith(w) or t.endswith(w)),m[i][2]>10,
                    len(u)<6,bysp[g[i]]+bysp[g[j]],abs(len(t)-10),h('pair-w8|'+str((i,j))))
        for i,j in sorted(term[w],key=priority):
            if bypart[roles[g[i]]]>=324:continue
            if m[i][3]==m[j][3] or not compatible(i) or not compatible(j):continue
            saveid(i);saveid(j)
            for tab,d in zip(x['maps'],forms):d.add(w.translate(tab))
            z=classify(w,i,j);selected.append(z)
            bypart[z['part']]+=1;bysp[g[i]]+=1;bysp[g[j]]+=1
            break
        else:fail['row_conflict']+=1
    print('[WIDE] eligible types',len(term),'unique confirmed types',bypart,'rejections',dict(fail),flush=True)
    # Extra positives reuse only their own demonstration and require another query person and script.
    for repeat in range(2):
        for z in selected:
            i=z['origin'];w=z['word'];seen={g[j] for j in z['positive']}
            for _,j in sorted(term[w],key=lambda a:h('extra-w8|'+str(a))):
                if _!=i or g[j] in seen or not compatible(j,w):continue
                z['positive'].append(j);saveid(j);break
    poolby=defaultdict(list)
    for k in sorted(x['allowed']-used):
        if len(body(k))<4:continue
        if any(grams(body(k).translate(tab))&d for tab,d in zip(x['maps'],forms)):continue
        poolby[g[k]].append(k)
    # Match a negative from the same speaker component, favoring a similar duration, transcript rate and original ID.
    def distance(j,k):
        dur=math.log(m[j][2]/m[k][2]);n=math.log(len(body(j))/len(body(k)))
        return abs(dur)+.45*abs(n-dur)+.15*abs(n)+.09*(rawid(x['audio'][j])!=rawid(x['audio'][k]))
    asks=[(z,j) for z in selected for j in z['positive']]
    for z,j in sorted(asks,key=lambda t:(len(poolby[g[t[1]]]),-m[t[1]][2],h('background-w8|'+str(t[1])))):
        for k in sorted(poolby[g[j]],key=lambda k:(distance(j,k),h('neg-w8|'+str(k)))):
            if k in used or not compatible(k):continue
            z['negative'].append([j,k]);saveid(k);break
        else:fail['unmatched_negative']+=1
    for part in FOLDS:
        zz=[z for z in selected if z['part']==part]
        pairs=[(z['origin'],j) for z in zz for j in z['positive']]
        pairs2=[v for z in zz for v in z['negative']]
        print('[WIDE]',part,'terms',len(zz),'positive',len(pairs),'negative',len(pairs2),'whole',sum(z['cohort']=='whole' for z in zz),
              'dictionary',sum(z['simplified_label'] for z in zz),'oov',sum(z['target_oov']>0 for z in zz),'lengths',Counter(len(z['word']) for z in zz),
              'groups',len({g[i] for i,j in pairs}),len({g[j] for i,j in pairs}),'adjacent',sum(z['adjacent']>0 for z in zz),flush=True)
    print('[SIGNAL] checked',len(qc),'failed',sum(not v for v in qc.values()),'unique',len(used),'unmatched',fail['unmatched_negative'],flush=True)
    assert len(pcms)==len(used)==len(scripts)
    assert all(len(set(z['positive']))==len(z['positive']) for z in selected)
    assert len(selected)==len({z['word'] for z in selected})
    return dict(terms=selected,counts=fail,quality_checked=len(qc),invalid_signal=sum(not v for v in qc.values()),
                roles={gid(g,i):roles[g[i]] for i in sorted(x['allowed'])},eligible=len(x['allowed']),crossing=len(term))
def build():
    x=eligible8();pr=proposals(x);split=partition(x,pr)
    pending=body8(x,pr,split)
    print('[PENDING]',json8('wideplan.private.json',pending))
if __name__=='__main__':
    try:build()
    except Exception as ex:failed8(ex);raise SystemExit(1)
