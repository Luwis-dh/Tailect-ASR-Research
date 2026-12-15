"""Separate two-fold acoustic-only transfer trial. No audio prediction, no earlier output, no test split."""
from group8 import *
from plan8 import collide,oldwords
from variants8 import chars8
from strata8 import lookup8
from lex8 import lookup
from qc8 import sound,audit
import traceback,math,random
FOLDS=('wideA','wideB')
SKIP8=re.compile(r'身份证|社保号|户口|银行卡|警察|公安|报警|报案|住址|号码|联系|地址|密码|受害人|案情|机密|账户|\d{5,}')
def failed8(ex):
    print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)],flush=True)
def eligible8():
    x=prep(True);m,g,sp,voice=x['m'],x['g'],x['sp'],x['voice']
    held=set(sp.values())-voice
    other=[];pcms=set();earlier_people=set();used=set()
    for part in ['core','general','cut','reserve','phone']:
        for z in rows(ROOT8/(part+'.gold.jsonl')):
            other.append(z['ref']);pcms.add(z['pcm'])
            if part!='phone':
                i=z['origin'];used.add(i)
                if i in sp:earlier_people.add(g[i])
        if part in ('core','cut','reserve'):
            for z in rows(ROOT8/(part+'.evidence.jsonl')):
                i=z['origin'];used.add(i);other.append(m[i][4]);pcms.add(m[i][3])
                if i in sp:earlier_people.add(g[i])
    for z in rows(ROOT8/'wave8.private.jsonl'):
        i=z['a'];used.add(i);other.append(m[i][4]);pcms.add(m[i][3])
    ids=set(map(int,open('R08/sets/cleantrain.ids')))
    assert len(held)==30 and held<=earlier_people and not {i for i in ids if g[i] in held}
    assert len(ids)==55801 and not ids&used
    scripts={m[i][4] for i in ids}|set(other)
    occupied=x['past']|scripts
    noaudio=x['pcms']|pcms|{m[i][3] for i in ids}
    near=near_check(scripts)
    titles=oldwords()|{r['word'] for p in ('core','cut','reserve') for r in rows(ROOT8/(p+'.evidence.jsonl'))}
    assert len(titles)==275
    maps=[{}]+[v for k,v in chars8().items() if '-' in k]
    assert len(maps)==3
    banned=[re.compile('|'.join(map(re.escape,sorted({w.translate(t) for w in titles})))) for t in maps]
    candidates=[];why=Counter()
    for i in sorted(set(x['strict'])-ids-used):
        if i not in sp or g[i] not in held:continue
        _,s,d,p,t,*_=m[i]
        assert s=='magic' and i<offset and i not in x['block']
        if p in noaudio or t in occupied:why['same']+=1;continue
        if SKIP8.search(t) or any(rx.search(t.translate(table)) for rx,table in zip(banned,maps)):why['prior_title_or_sensitive']+=1;continue
        if len(t)>=4 and near(t):why['near']+=1;continue
        candidates.append(i)
    eligible=set(candidates);raw={}
    for i,line in enumerate(open('../tiantai_ready_1214/train.jsonl'),1):
        if i not in eligible:continue
        r=json.loads(line);t=r['text'].split('<asr_text>')[-1].strip()
        if norm(t)==m[i][4] and not SKIP8.search(t):raw[i]=t
        else:why['raw_normalization']+=1
    print('[POOL-WIDE] allowed',len(raw),'candidate groups',len(held),'earlier groups',len(held&earlier_people),'removed',why,flush=True)
    x.update(raw=raw,allowed=set(raw),held=held,occupied=occupied,noaudio=noaudio,used=used,maps=maps,titles=titles)
    return x
def adjacent(t,u,w):
    a=t.index(w);b=u.index(w);n=len(w)
    left=bool(a and b and t[a-1]==u[b-1])
    right=bool(a+n<len(t) and b+n<len(u) and t[a+n]==u[b+n])
    strong=left and right or a>=2 and b>=2 and t[a-2:a]==u[b-2:b] or len(t)>=a+n+2 and len(u)>=b+n+2 and t[a+n:a+n+2]==u[b+n:b+n+2]
    if strong:return 2
    return int(left or right)
def proposals(x):
    raw,m,g=x['raw'],x['m'],x['g']
    inventory=defaultdict(list)
    for i,body in raw.items():
        t=m[i][4]
        for n in range(2,9):
            for w in ngrams(t,n):
                if not CJK.fullmatch(w) or w not in body or t.count(w)!=1:continue
                inventory[w].append(i)
    available={w for w,ii in inventory.items() if len(ii)>1 and len({g[i] for i in ii})>=2}
    # Reject any sequence visible in the primary or historical corpus, including two character-wise ICU conversions.
    for table in x['maps']:
        known={w.translate(table) for w in available}
        found=set()
        for t in x['occupied']|x['titles']:
            u=t.translate(table)
            for n in range(2,9):
                found.update(ngrams(u,n)&known)
        available={w for w in available if w.translate(table) not in found}
    aliases=lookup8()
    old='\n'.join(x['occupied'])
    available={w for w in available if not any(re.search(rx,old) for rx in aliases[w])}
    proposals=defaultdict(list)
    for w in sorted(available):
        for i in inventory[w]:
            t=m[i][4]
            for j in inventory[w]:
                u=m[j][4]
                if g[i]==g[j] or len(u)<max(4,len(w)+2) or collide(t,u):continue
                if adjacent(t,u,w)>1:continue
                if ngrams(t,6)&ngrams(u,6)-ngrams(w,6):continue
                proposals[w].append((i,j))
    print('[WIDE-OPTIONS] strings',len(proposals),'pairs',sum(map(len,proposals.values())),'groups',len({g[i] for a in proposals.values() for i,j in a}),flush=True)
    return dict(proposals)
def partition(x,options):
    g=x['g'];people=sorted(x['held']);assert len(people)==30
    idx={a:i for i,a in enumerate(people)}
    # Optimize the amount of distinct source coverage with a balanced split. Never inspect predictions.
    edges={tuple(sorted((i,j))) for rows in options.values() for i,j in rows}
    degree=Counter(i for t in edges for i in t)
    weight=np.zeros((30,30),float)
    for i,j in sorted(edges):
        a,b=idx[g[i]],idx[g[j]]
        weight[a,b]+=1/max(degree[i],degree[j]);weight[b,a]=weight[a,b]
    rng=np.random.default_rng(814347)
    trial=np.argsort(np.argsort(rng.random((8192,30)),axis=1),axis=1)<15
    cuts=((trial@weight)*(~trial)).sum(1)
    best=-1;choice=None
    for index in np.argsort(-cuts,kind='stable')[:64]:
        z=trial[index].copy()
        while True:
            old=(z@weight)@(~z)
            a=np.flatnonzero(z);b=np.flatnonzero(~z)
            choices=np.repeat(z[None,:],225,axis=0)
            choices[np.arange(225),np.repeat(a,15)]=False
            choices[np.arange(225),np.tile(b,15)]=True
            val=((choices@weight)*(~choices)).sum(1)
            if val.max()<=old+1.e-7:break
            z=choices[val.argmax()]
        if old>best+1.e-7:choice=z.copy();best=old
    half={a for i,a in enumerate(people) if choice[i]}
    assert len(half)==15
    print('[WIDE-SPLIT] graph',len(edges),'cross',sum((g[i] in half)!=(g[j] in half) for i,j in edges),'weight',round(best,2),'random median',round(float(np.median(cuts)),2),flush=True)
    return {a:'wideA' if a in half else 'wideB' for a in people}
def signal(x,i):
    y=sound(x['audio'][i],x['m'][i][3]);q=audit(y)
    # Full *source sentences* can exceed ten seconds. Cropped demonstration length is checked separately.
    return bool(.5<=q['seconds']<=30 and q['peak']>=.01 and np.std(y)>=.001 and not q['stationary'] and q['clip']<=.01 and q['active_frames']>=6 and q['span']>=.08)
if __name__=='__main__':
    try:
        x=eligible8();pr=proposals(x);partition(x,pr)
    except Exception as ex:failed8(ex);raise SystemExit(1)
