"""Potential new trials only. Consult approved metadata without writing candidate lists, words or waveform paths."""
from pathlib import Path
import sys,traceback
sys.path.insert(0,'R08/panel')
from group8 import *
from plan8 import collide,oldwords
def capacity():
    x=prep(True);m,g,sp,voice=x['m'],x['g'],x['sp'],x['voice']
    held=set(sp.values())-voice
    older=x['block']
    aug=rows(ROOT8/'augment.jsonl')
    former=set();pcm=set();trial_groups=set();ids=set()
    for key in ['core','general','cut','reserve','phone']:
        for z in rows(ROOT8/(key+'.gold.jsonl')):
            former.add(z['ref']);pcm.add(z['pcm'])
            if key!='phone':
                i=z['origin'];ids.add(i)
                if i in sp:trial_groups.add(g[i])
        if key in ('core','cut','reserve'):
            for z in rows(ROOT8/(key+'.evidence.jsonl')):
                i=z['origin'];ids.add(i);former.add(m[i][4]);pcm.add(m[i][3])
                if i in sp:trial_groups.add(g[i])
    for z in rows(ROOT8/'wave8.private.jsonl'):
        ids.add(z['a']);former.add(m[z['a']][4]);pcm.add(m[z['a']][3])
    more={r['id'] for r in aug}
    finalfit=set(map(int,open('R08/sets/cleantrain.ids')))
    scores={m[i][4] for i in finalfit}
    occupied=x['past']|scores|former
    frozen=scores|former
    noaudio=x['pcms']|pcm|{r['sha'] for r in aug}
    extra=near_check(former|scores)
    titles=oldwords()|{r['word'] for p in ('core','cut','reserve') for r in rows(ROOT8/(p+'.evidence.jsonl'))}
    assert len(titles)==275
    banned=re.compile('|'.join(map(re.escape,titles)))
    avoid={w for t in titles for n in range(2,6) for w in ngrams(t,n)}
    kind=lambda i:'unknown' if i not in sp else 'held' if g[i] in held else 'seen'
    available=[];states=Counter()
    for i in sorted(set(x['strict'])-ids-more):
        _,s,d,p,t,*_=m[i]
        if p in noaudio or t in occupied or banned.search(t):continue
        if len(t)>=4 and extra(t):continue
        available.append(i);states[kind(i)]+=1
    print('[PAC] available',len(available),dict(states),'held groups',len(held),'not used by existing panels',len(held-trial_groups),flush=True)
    side=set(sorted(held,key=lambda z:h('split8|'+z))[:15])
    print('[PAC] fixed teaching/query halves',sum(i in sp and g[i] in side for i in available),sum(i in sp and g[i] in held-side for i in available),flush=True)
    inventory=defaultdict(list)
    for i in available:
        t=m[i][4]
        for n in range(2,6):
            for w in ngrams(t,n):
                if CJK.fullmatch(w) and w not in avoid and t.count(w)==1:inventory[w].append(i)
    candidates={w for w,ii in inventory.items() if len(ii)>1 and any(i in sp and g[i] in held and len(m[i][4])>=6 for i in ii)}
    excluded=set();ex0=set()
    for alltexts,dst in [(frozen,ex0),(occupied,excluded)]:
        for t in alltexts:
            for n in range(2,6):dst.update(ngrams(t,n)&candidates)
    print('[PAC] proposed words',len(candidates),'strict',len(candidates-excluded),'no_fit_R08',len(candidates-ex0),flush=True)
    contacts=defaultdict(list)
    for w in sorted(candidates-ex0):
        for i in inventory[w]:
            t=m[i][4]
            if m[i][2]>10:continue
            a=t.index(w)
            for j in inventory[w]:
                u=m[j][4]
                if j not in sp or g[j] not in held or g[i]==g[j] or len(u)<6 or len(u)<len(w)+2 or collide(t,u):continue
                b=u.index(w)
                if (a and b and t[a-1]==u[b-1]) or (a+len(w)<len(t) and b+len(w)<len(u) and t[a+len(w)]==u[b+len(w)]):continue
                contacts[w].append((i,j))
    def run(label,cond,strict=True):
        q={w:[(i,j) for i,j in xx if cond(i,j)] for w,xx in contacts.items() if not strict or w not in excluded}
        q={w:xs for w,xs in q.items() if xs}
        allq={j for v in q.values() for i,j in v};alls={i for v in q.values() for i,j in v}
        done=set();freq=Counter();seen=[];seenpcm=set();abc=Counter();source=set();target=set()
        for w in sorted(q,key=lambda w:(len(q[w]),len(w),h('order8|'+w))):
            if any(w in t or t in w for t in done):continue
            for i,j in sorted(q[w],key=lambda t:(m[t[0]][4]!=w,h(str(t)))):
                if i in source|target or j in source|target:continue
                if m[i][3]==m[j][3] or {m[i][3],m[j][3]}&seenpcm:continue
                if any(collide(m[i][4],t) or collide(m[j][4],t) for t in seen):continue
                seen.extend([m[i][4],m[j][4]]);seenpcm|={m[i][3],m[j][3]};source.add(i);target.add(j)
                done.add(w);freq[len(w)]+=1;abc['whole']+=m[i][4]==w
                break
        print('[PAC]',label,'strict',strict,'eligible terms',len(q),'source',len(alls),'query',len(allq),'nonoverlap upper',min(len(q),len(allq),len(alls),len(allq|alls)//2),'terms matched',len(done),'length',dict(freq),'whole',abc['whole'],'source_groups',len({g[i] for i in source}),'query_groups',len({g[i] for i in target}),flush=True)
    for strict in (True,False):
        run('held_different',lambda i,j:i in sp and g[i] in held,strict)
        run('held_split',lambda i,j:i in sp and g[i] in side and g[j] not in side,strict)
        run('seen_held',lambda i,j:i in sp and g[i] in voice,strict)
        run('known_held',lambda i,j:i in sp,strict)
if __name__=='__main__':
    try:capacity()
    except Exception as e:print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
