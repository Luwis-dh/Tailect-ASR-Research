"""EP plan. All joined members are complete approved training waveforms."""
from collections import Counter,defaultdict
import hashlib
import random
import re
import unicodedata

SEED=43617
STEPS=320
ELIGIBLE=("magic","yubao_sentence","scene")
END=re.compile(r'[？！。.!?…][“”’」）"\s]*$')
SEP="。？?!！…，,；;：:、"
EOS=151645


def check(ok,tag):
    if not ok:
        raise ValueError(tag)


def norm(t):
    return "".join(x for x in unicodedata.normalize("NFKC",t.casefold()) if x.isalnum())


def hidden(text):
    h=hashlib.sha256(("R03-EP|"+norm(text)).encode()).digest()
    return int.from_bytes(h[:4],"big")%8==0


def censored(row):
    t=row[3].strip()
    return row[1]=="luyin" and len(t)==20 and not END.search(t)


def assemble(item,byid):
    kind,ids=item[:2]
    if len(ids)==1:
        return byid[ids[0]][3]
    return "".join(byid[i][3] for i in ids)


def duration(item,meta):
    return sum(meta[i-1][2] for i in item[1])+sum(item[2])/1000


def bucket(item,meta):
    return int(duration(item,meta)*100/100*1.6)


def pair_pool(rows,meta,ids,rng,counts):
    """At least half of spoken replacements are matched on a known reader."""
    groups=defaultdict(list)
    reads=defaultdict(list)
    leader=[]
    short=[]
    body=[]
    keys={}
    who={}
    for i in ids:
        r=rows[i]
        if r[1] not in ELIGIBLE or censored(r):
            continue
        sec=float(meta[i-1][2])
        text=r[3]
        k=norm(text)
        if not (.55<=sec<=4.35 and 1<=len(k)<=30 and text==text.strip()
                and text and text[0].isalnum()):
            continue
        keys[i]=k
        groups[r[1]].append(i)
        if len(k)<=5:
            short.append(i)
        else:
            body.append(i)
        v=str(meta[i-1][5] or "").strip()
        if r[1]=="magic" and v and "unknown" not in v.lower() and v.lower() not in ("none","null","unk","-","未知"):
            who[i]=v
            reads[v].append(i)
        if 1.1<=sec<=3.45 and len(k)>=5 and r[1]=="magic":
            leader.append(i)
    check(len(short)>=4 and len(body)>=4 and len(leader)>=8,"pool_too_small")
    terminal=[i for i in leader if rows[i][3][-1] in SEP]
    if len(terminal)<8:
        terminal=leader
    short_by_source=[k for k in ELIGIBLE if any(len(keys[i])<=5 for i in groups[k])]
    small={k:[i for i in groups[k] if len(keys[i])<=5] for k in short_by_source}
    def sec(i):
        return float(meta[i-1][2])
    def choose(kind,same,is_short):
        for attempt in range(3000):
            if is_short and not same:
                m=rng.choice(small[rng.choice(short_by_source)])
            else:
                m=rng.choice(short if is_short else body)
            if same and m not in who:
                continue
            if kind=="repeat" and rows[m][3][-1] not in SEP and terminal is not leader and attempt<100:
                continue
            source=rows[m][1]
            gap=rng.choice((80,160,300,490))
            second=rng.choice((80,160,300,490))
            left=rng.choice(terminal)
            right=rng.choice(leader)
            if len({keys[m],keys[left],keys[right]})!=3:
                continue
            noise_seed=rng.randrange(2**30)
            # Gap entries after the final member are trailing silence.
            def item(side,members,gaps):
                return [kind+side,members,gaps,100,0,noise_seed]
            pad=round(1000*sec(m),5)
            if kind=="voice":
                a=item("A",[left,m,right],[gap,second])
                candidates=reads[who[m]] if same else groups[source]
                if len(candidates)<2:
                    continue
                b=None
                for _ in range(48):
                    n=rng.choice(candidates)
                    if (keys[n] in (keys[m],keys[left],keys[right]) or keys[n][0]==keys[m][0]
                            or not .85<=sec(n)/sec(m)<=1.18 or (len(keys[n])<=5)!=is_short):
                        continue
                    alt=item("B",[left,n,right],[gap,second])
                    if bucket(alt,meta)==bucket(a,meta):
                        b=alt
                        break
                if b is None:
                    continue
            elif kind=="mid":
                if keys[m][0]==keys[right][0]:
                    continue
                a=item("A",[left,m,right],[gap,second])
                b=item("B",[left,right],[gap+pad+second])
            elif kind=="end":
                a=item("A",[left,m],[gap])
                b=item("B",[left],[gap+pad])
            else:
                check(kind=="repeat","kind")
                a=item("A",[left,m,m],[gap,second])
                b=item("B",[left,m],[gap,second+pad])
            if max(duration(a,meta),duration(b,meta))>12 or bucket(a,meta)!=bucket(b,meta):
                continue
            return (a,b)
        raise ValueError("pair_pool_exhausted_"+kind+("_short" if is_short else "_long"))
    pairs=[]
    for kind,amount in counts.items():
        for j in range(amount):
            # Long and short M are crossed with the same-reader condition.
            same=kind=="voice" and (j%2==0)
            pairs.append(choose(kind,same,j%8 in (0,1)))
    return pairs


def make(rows,meta,steps=STEPS,seed=SEED):
    check(steps>=5 and steps%5==0,"schedule_steps")
    rng=random.Random(seed)
    tr=[]
    diagnostics=[]
    for i in sorted(rows):
        check(meta[i-1][0]==i and meta[i-1][1]==rows[i][1],"metadata")
        (diagnostics if hidden(rows[i][3]) else tr).append(i)
    count=dict(voice=steps*16//5,mid=steps*2,end=steps*2,repeat=steps*4//5)
    held=pair_pool(rows,meta,diagnostics,random.Random(seed+37),dict(voice=256,mid=96,end=96,repeat=64))
    pairs=pair_pool(rows,meta,tr,rng,count)
    pools=[defaultdict(list),defaultdict(list)]
    for i in tr:
        k=int(meta[i-1][2]*1.6)
        pools[0][k].append(i)
        if rows[i][1] in ELIGIBLE and 1<=len(norm(rows[i][3]))<=5:
            pools[1][k].append(i)
    def draw(pool,limit):
        available=[]
        for group in pool.values():
            rng.shuffle(group)
            for j in range(1,len(group),2):
                available.append(group[j-1:j+1])
        rng.shuffle(available)
        check(len(available)>=limit,"too_few_singles")
        return available[:limit]
    diags={i for a,b in held for item in (a,b) for i in item[1]}
    extra=steps*6//5
    for idx,limit in ((1,extra),(0,steps*8-extra)):
        for p,q in draw(pools[idx],limit):
            kind="word" if idx else "single"
            pairs.append(([kind,[p],[],100,0,0],[kind,[q],[],100,0,0]))
    rng.shuffle(pairs)
    order=list(range(steps*32))
    random.Random(seed).shuffle(order)
    check(len(pairs)*2==len(order),"pair_total")
    plan=[None]*len(order)
    peer={}
    for j,(u,v) in enumerate(pairs):
        check(bucket(u,meta)==bucket(v,meta),"bin")
        i,k=order[2*j:2*j+2]
        plan[i],plan[k]=u,v
        if u[0].endswith("A"):
            peer[i]=k
            peer[k]=i
    actual={i for unit in plan for i in unit[1]}
    check(not actual&diags and all(not hidden(rows[i][3]) for i in actual),"diagnostic_overlap")
    summary=dict(pairs=count,forced_short_singles=2*extra,diagnostic_pairs=len(held),
                 pair_short=sum(1 for u in plan if u[0].endswith("A") and len(norm(rows[u[1][1]][3]))<=5),
                 held_unique=len(diags),observations=len(plan))
    return plan,peer,held,summary


def annotations(tok,byid,plan,peer):
    """Construct only causal prefix anchors. Never give future tokens to the auxiliary head."""
    enc={}
    def encode(t):
        if t not in enc:
            enc[t]=tok.encode(t,add_special_tokens=False)
        return enc[t]
    def content(t):
        if t>=151643:
            return False
        raw=tok.decode([t],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        return "\ufffd" not in raw and any(c.isalnum() for c in raw)
    def slots(body,pos,stop):
        if not 0<=pos<stop:
            return []
        return [(j,t) for j,t in enumerate(body[pos:min(pos+3,stop)]) if content(t)]
    expected=[encode(assemble(unit,byid))+[EOS] for unit in plan]
    info=[dict(pos=0,competitor=None,targets=[]) for _ in plan]
    count=Counter()
    for i,item in enumerate(plan):
        body=expected[i][:-1]
        if i not in peer:
            info[i]["targets"]=slots(body,0,len(body))
            continue
        if item[0].endswith("B"):
            continue
        j=peer[i]
        kind=item[0][:-1]
        other=plan[j]
        check(other[0]==kind+"B" and peer[j]==i,"pair_index")
        pre=2 if kind=="repeat" else 1
        check(item[1][:pre]==other[1][:pre],"prefix_mismatch")
        p=encode("".join(byid[t][3] for t in item[1][:pre]))
        at=len(p)
        v=expected[j]
        u=expected[i]
        count[kind+"_total"]+=1
        if not at or u[:at]!=p or v[:at]!=p or at>=len(body) or at>=len(v):
            count["bpe_skip"]+=1
            continue
        if u[at]==v[at] or not content(u[at]) or not (v[at]==EOS or content(v[at])):
            count["nonlexical_skip"]+=1
            continue
        count[kind+"_valid"]+=1
        for k,t,alt in ((i,u,v),(j,v,u)):
            spec=info[k]
            spec.update(pos=at,competitor=alt[at])
            if t[at]==EOS:
                continue
            ids=plan[k][1][:pre+1]
            bound=encode("".join(byid[r][3] for r in ids))
            # A boundary merged by BPE cannot give reliable future targets.
            if bound==t[:len(bound)]:
                spec["targets"]=slots(t[:-1],at,len(bound))
    count["horizon_slots"]=sum(len(x["targets"]) for x in info)
    count["horizon_rows"]=sum(bool(x["targets"]) for x in info)
    return expected,info,dict(count)
