"""Pre-outcome exposure audit on controlled, non-telephone training metadata only.
No formal queries, outputs, R08 label manifests, recording paths or waveform features are loaded.
"""
from lineage8 import *
from itertools import combinations
def run():
    g=materials()
    deny=protected();blocked={k:Counter() for k in ['text','ref']}
    auth=set(map(int,Path('runs/R02_audit/train.ids').read_text().split()))
    assert all(z['id'] in auth for z in g if z)
    checked_rows=0
    for z in g:
        if not z:continue
        checked_rows+=1
        for k in blocked:
            found=check8(z[k],deny)
            if found:blocked[k][found]+=1
    print('[CONTROLLED]',checked_rows,blocked,flush=True)
    initial=traincache('support.hearB.90000.817.pt',['plan'])['plan']
    dialogs=traincache('dialogue8.hearB.pt',['tasks'])['tasks']
    ticket=traincache('tickets8.16384.pt',['rows','context'])
    ambient=traincache('natural8.pt',['records'])['records']
    extra=traincache('additional8.pt',['ordinary','banks'])
    init_terms={w for i,j,k,t,w,x in initial}
    init_side={a for i,j,k,t,w,x in initial for a in (i,k)}
    ticket_side={r['q'] for r in ticket['rows']}|{i for ctx in ticket['context'] for w,i,j in ctx}
    ticket_terms={w for ctx in ticket['context'] for w,i,j in ctx}
    ambient_terms={w for r in ambient for w in r['words']}
    ambient_side={i for r in ambient for i in r['refs']}|{k for r in ambient for k in r['rows']}
    fresh={w for i,j,k,t,w,x in extra['ordinary']}
    assert len(fresh)==len(extra['ordinary'])==4977
    current=Counter();unique_groups=defaultdict(set)
    body=Counter();rows=Counter();gram=Counter()
    def match(s):
        return {s[j:j+n] for j in range(len(s)) for n in range(2,min(5,len(s)-j)+1) if s[j:j+n] in fresh}
    for i,r in enumerate(g):
        if not r:continue
        for w in match(r['ref']):
            rows[w]+=1
            if r['group']:unique_groups[w].add(r['group'])
        for w in match(norm8(r['text'])):body[w]+=1
    for w in init_terms|set(dialogs):
        for z in match(w):gram[z]+=1
    assert min(rows[w] for w in fresh)>=2 and min(len(unique_groups[w]) for w in fresh)>=2
    def sources(rows,i,k,term):
        return Counter({term+'/support':int(i in rows),term+'/query':int(k in rows),
                        term+'/either':int(i in rows or k in rows),term+'/both':int(i in rows and k in rows)})
    def event(w,i,k):
        a,b=g[i],g[k]
        near=L.normalized_similarity(a['ref'],b['ref'])>=.8
        inc=min(len(a['ref']),len(b['ref']))>=6 and (a['ref'] in b['ref'] or b['ref'] in a['ref'])
        moved=bool(a['group'] and b['group'] and a['group']!=b['group'])
        return Counter(n=1,different=moved,near=near,contained=inc,known_strict=moved and not (near or inc))
    agg={'all':Counter(),'fit':Counter(),'hold':Counter()}
    fit_rows=set();fit_text=set();fit_words=set();hold_words=set()
    for j,d in enumerate(extra['banks']):
        if j%7==1:continue
        fit_rows.update(d['rows'])
        for i,(kind,k) in d['items']:
            fit_rows.add(i)
            fit_words.add(extra['ordinary'][k][4] if kind=='crop' else g[i]['ref'])
    fit_text={g[i]['ref'] for i in fit_rows}
    active=set();nested=Counter();nested_by=defaultdict(Counter)
    for j,d in enumerate(extra['banks']):
        side='hold' if j%7==1 else 'fit'
        words=[extra['ordinary'][k][4] if kind=='crop' else g[i]['ref'] for i,(kind,k) in d['items']]
        n=len(words)
        nested_labels={(a,b) if len(a)>len(b) else (b,a) for a,b in combinations(words,2) if a in b or b in a}
        total=Counter(banks=1,slots=n,within_pairs=n*(n-1)//2,nested_pairs=len(nested_labels),nested_banks=bool(nested_labels))
        for q,matches,loc in zip(d['rows'],d['positive'],d['loc'],strict=True):
            present={words[k] for k in matches}
            child={b for a,b in nested_labels if a in present}
            assert child<=present
            total.update(queries=1,positive_rows=bool(present),event_pairs=len(present),nested_rows=bool(child),nested_smaller=len(child),
                         designated_subword=int(bool(loc and words[loc[0]] in child)))
            if loc is None:continue
            i,(kind,k)=d['items'][loc[0]]
            if kind!='crop':continue
            a,j1,b,t,w,_=extra['ordinary'][k];assert i==a and q==b and w in present
            assert w==g[i]['ref'][j1:j1+len(w)]==g[q]['ref'][t:t+len(w)]
            assert w not in active;active.add(w)
            ct=event(w,i,q)
            ct.update(initial_target=w in init_terms,dynamic_target=w in dialogs,ticket_target=w in ticket_terms,ambient_target=w in ambient_terms,
                      prior_subword=w in gram,in_body=w in body,twice=rows[w]==2,three_to_five=3<=rows[w]<=5,
                      six_plus=rows[w]>=6,ten_plus=rows[w]>=10,distinct_groups_two=len(unique_groups[w])==2,
                      distinct_groups_ten_plus=len(unique_groups[w])>=10)
            for role,links in [('initial',init_side),('ticket',ticket_side),('ambient',ambient_side)]:
                ct.update(sources(links,i,q,role))
            if side=='hold':
                hold_words.add(w)
                ct.update(sources(fit_rows,i,q,'fit'))
                ct.update(fit_exact_label=w in fit_words,fit_collision_query_text=g[q]['ref'] in fit_text,
                          fit_collision_support_text=g[i]['ref'] in fit_text,
                          neither_script_seen=g[q]['ref'] not in fit_text and g[i]['ref'] not in fit_text,
                          neither_prior_rows=not ({i,q}&(init_side|ticket_side|ambient_side|fit_rows)))
            agg[side].update(ct);agg['all'].update(ct)
        nested.update(total);nested_by[side].update(total)
    assert active==fresh and len(hold_words)==719
    assert not (fresh&init_terms or fresh&set(dialogs))
    out=dict(edges=agg,nested=nested,nested_by_side=nested_by,eligible=checked_rows,forbidden_rows=blocked,
             omissions=len(g)-checked_rows,scope='nonphone_controlled_training',script=sha(__file__),dependency=sha(ROOT/'lineage8.py'))
    print('[EDGES]',agg['hold'],flush=True)
    print('[SUBSTRINGS]',nested,flush=True)
    commit('crosscheck8.json',out)
if __name__=='__main__':
    try:run()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
