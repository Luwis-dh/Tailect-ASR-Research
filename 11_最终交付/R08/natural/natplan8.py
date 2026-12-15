"""Deterministic paired plan. Text joins on the approved host only; no predictions or call audio.
No target label comes from a call. A pre-minted non-call dictionary may be conditionally sampled by membership.
"""
from natbase8 import *
import ast,subprocess
from rapidfuzz import process
PINS2={P/'variants8.py':'8b1702d61f13d237af717194009e866d0bbe72711bff08dd2a91761d9017d8ad',
 P/'lex8.py':'477aeae94eff09eaae4f891713104da812e7ecb7eeeb1fb02c8ab2e3aba25e57',
 Path('R06/learn.jsonl'):'d6f0bce1ff33b940e5cbbe639523e9ad914a48056ba84e6aa367efde17ed6387',
 P/'augment.jsonl':'0bd34b38b7a22a9724d43f3279a258cfa0ba6730aec6b96ec2032b04e174577a',
 Path('R06/solo.json'):'8168f1b5193a276ffd0b008c5feae0c37c60be6fb9f73f3d9f82e4fcef8dd049',
 Path('R07/panel/cold.refs.jsonl'):'ca6c0f8abfb7858b866aba973c30106c4399c6ba9663012ce9c4c67977e7ee69',
 Path('R07/panel/coldold.refs.jsonl'):'1a6da96f5bd928cc5f4980a92048c2e6473c77c3cb5fb3a08012e96a10b8db14',
 N/'natbase8.py':'37035975d013d68d453b7ecb3764c3699835bc8b20ee824b3df370d3b0777682',
 N/'capacity8.py':'d7ea9eb17cd3801586a78b057461f4d780078c317fd6da875decf056868d9839',
 N/'capacity8.json':'80fbbbb01aa15c31b3fe70bbf6901d29ba790ea2ec0af89000e0290198de525e'}
BANKS={'natural':(60,'donor.jsonl'),'scarce':(64,'scarce.jsonl')}
def charts():
    body=ast.parse((P/'variants8.py').read_bytes()).body
    txt=next(ast.literal_eval(v.value) for v in body if isinstance(v,ast.Assign) and v.targets[0].id=='ICU_PROGRAM')
    fn=next(v for v in body if isinstance(v,ast.FunctionDef) and v.name=='chars8')
    env=dict(ICU_PROGRAM=txt,sys=sys,os=os,json=json,unicodedata=unicodedata,subprocess=subprocess)
    exec(compile(ast.Module([fn],type_ignores=[]),'variants8','exec'),env)
    return [v for k,v in env['chars8']().items() if '-' in k]
def collision(x,y):
    return x==y or (min(len(x),len(y))>=6 and (x in y or y in x)) or L.normalized_similarity(x,y)>=.8
def pairfree(z,w):
    return not any(a in w or w in a for a in z)
def key(*s):return h('nat-paired-xfer-v1|'+'|'.join(map(str,s)))
def beside(t,w):
    return t.startswith(w) or t.endswith(w)
def main():
    for p,d in PINS2.items():assert sha(p)==d
    S.mkdir(mode=0o700,exist_ok=True)
    assert not S.is_symlink() and S.stat().st_mode&0o777==0o700
    choices,opts,grade,train=eligible()
    from qc8 import audit,sound
    tables=charts()
    assert len(tables)==2
    active=set(map(int,Path('R08/sets/cleantrain.ids').read_text().split()))
    _,trained=controlled(active)
    tested_pcm={x[3] for x in json.loads((V/'train_private.json').read_bytes()) if x[0] in active}
    seen_by_len=defaultdict(set)
    for t in trained:seen_by_len[len(t)].add(t)
    seen_list={k:sorted(v) for k,v in seen_by_len.items()}
    @lru_cache(None)
    def near_train(t):
        if any(t[j:j+l] in seen_by_len[l] for l in range(6,len(t)+1) for j in range(len(t)-l+1)):return True
        for length,candidates in seen_list.items():
            if min(len(t),length)*5<4*max(len(t),length):continue
            if process.extractOne(t,candidates,scorer=L.normalized_similarity,score_cutoff=.8) is not None:return True
        if len(t)>=6 and any(t in s for s in trained if len(s)>len(t)):return True
        return False
    folds=[{w.translate(tab) for w in train} for tab in tables]
    def altseen(w):return any(w.translate(d) in old for d,old in zip(tables,folds))
    eligible_forms={}
    # Never take a surface name from a phone annotation. Materialize both inventories before reading queries.
    for arm in BANKS:
        pool={}
        for w in opts:
            if arm=='natural':
                if train[w] or altseen(w):continue
            elif not grade[w] or not 1<=train[w]<=5:continue
            for i in opts[w]:
                q=choices[i];t=q['ref'];density=q['sec']*len(w)/len(t)
                if len(t)<=len(w) or not .36<=density<=3.8:continue
                if q['pcm'] in tested_pcm:continue
                pool.setdefault(w,[]).append(i)
        eligible_forms[arm]=pool
    g=panel();regions=slices(g)
    known_pcm={r['pcm'] for r in g};queries=[r['ref'] for r in g]
    blocked={w for r in g for w in grams(r['ref'])}
    negative_folds=[{w.translate(tab) for w in blocked} for tab in tables]
    @lru_cache(None)
    def audited(i):
        z=choices[i]
        if z['pcm'] in known_pcm or any(collision(z['ref'],t) for t in queries) or near_train(z['ref']):return False
        return audit(sound(z['audio'],z['pcm']))['eligible']
    def rank(w,i):
        z=choices[i];t=z['ref']
        return (not beside(t,w),abs(len(t)-9),abs(z['sec']*len(w)/len(t)-.68),key('source',w,i))
    def spans(w):
        return [(j,m.start(),m.end()) for j,t in enumerate(queries) for m in re.finditer(re.escape(w),t)]
    def no_overlap(used,w):
        return all(b+2<=l or r+2<=a for j,a,b in spans(w) for l,r in used.get(j,[]))
    used=set();past=[];taken=set();plans={};stats={}
    for arm,(goal,filename) in BANKS.items():
        pool=eligible_forms[arm]
        match=linked(g,pool)
        def order(w):
            hits=match[w]
            return (-int(grade[w]>0),-grade[w],-int(bool(hits&set(regions['clear']))),
                    -int(bool(hits&set(regions['strict']))),-int(bool(hits&set(regions['long']))),
                    -int(any(beside(choices[i]['ref'],w) for i in pool[w])),
                    -int(len(pool[w])>1),key('positive',arm,w))
        # Exclude sparse/near-only enrollment decisions. Every query is retained for scoring.
        positive=sorted((w for w in pool if w in match and match[w]&set(regions['dense'])),key=order)
        inverse=defaultdict(list)
        for w in pool:
            if w in match or any(w.translate(d) in b for d,b in zip(tables,negative_folds)):continue
            inverse[len(w),grade[w]].append(w)
        for values in inverse.values():values.sort(key=lambda w:key('negative',arm,w))
        pairs=[];used_spans=defaultdict(list)
        def supply(w,others=()):
            if not pairfree(taken,w):return None
            for i in sorted(pool[w],key=lambda i:rank(w,i)):
                x=choices[i]
                if x['pcm'] in used or any(x['pcm']==q['pcm'] for q in others):continue
                if any(collision(x['ref'],z['ref']) or w in z['ref'] for z in others):continue
                if any(collision(x['ref'],q) or w in q for q in past):continue
                if any(v in x['ref'] for v in taken):continue
                if audited(i):return i
        for limit in (1,2,4):
            for w in positive:
                if len(pairs)>=goal:break
                if w in taken or not no_overlap(used_spans,w):continue
                if any(len(used_spans[j])>=limit for j in match[w]):continue
                i=supply(w)
                if i is None:continue
                z=choices[i]
                candidates=inverse[len(w),grade[w]]
                # Same length and dictionary class, then train frequency, source abundance and edge status.
                def close(v):
                    return (abs(train[w]-train[v]),abs(min(5,len(pool[w]))-min(5,len(pool[v]))),
                            int(beside(z['ref'],w)!=any(beside(choices[b]['ref'],v) for b in pool[v])))
                for v in sorted(candidates,key=close):
                    if v in taken or v==w or v in z['ref']:continue
                    j=supply(v,[z])
                    if j is None or w in choices[j]['ref']:continue
                    pairs.append(((w,i),(v,j)))
                    for a,k in pairs[-1]:
                        used.add(choices[k]['pcm']);past.append(choices[k]['ref']);taken.add(a)
                    for a,l,r in spans(w):used_spans[a].append((l,r))
                    break
        assert len(pairs)>=12
        batch=[];labels=[];all_terms=set()
        for pairid,both in enumerate(pairs):
            assert len(both[0][0])==len(both[1][0]) and grade[both[0][0]]==grade[both[1][0]]
            for role,(w,i) in enumerate(both):
                z=choices[i];t=z['ref'];a=t.index(w)
                assert (w not in blocked)==bool(role)
                assert t[a:a+len(w)]==w and w in z['raw'] and audited(i)
                name='nd'+key('id',arm,i)[:24]
                all_terms.add(w)
                batch.append(dict(id=name,word=w,ref=t,a=a,b=a+len(w),audio=z['audio']))
                labels.append(dict(id=name,word=w,grade=grade[w],freq=train[w],pos=not role,matched=pairid,
                                   edge=beside(t,w),sources=len(pool[w]),pcm=z['pcm'],raw_digest=h(z['raw'])))
        assert len(batch)==len(all_terms)==2*len(pairs) and len({z['id'] for z in batch})==len(batch)
        assert not any(x in y for x in all_terms for y in all_terms if x!=y)
        source=sorted(batch,key=lambda z:key('perm',arm,z['id']))
        tags=sorted(labels,key=lambda z:h('labels|'+z['id']))
        plans[arm]=(source,tags)
        split={k:v for k,v in dict(all=all_terms,lexicon={w for w in all_terms if grade[w]},
                strong={w for w in all_terms if grade[w]==2},weak={w for w in all_terms if not grade[w]},
                edge={z['word'] for z in tags if z['edge']},repeated={w for w in all_terms if len(pool[w])>1},
                pairs2={w for w in all_terms if len(w)==2},longer={w for w in all_terms if len(w)>2}).items()}
        stats[arm]=dict(forms=len(source),pairs=len(pairs),match_frequency_equal=sum(train[a]==train[b] for (a,_),(b,_) in pairs),
                        inventory=len(pool),coverage={k:summarize(g,match,v) for k,v in split.items()})
        print('[PLAN]',arm,len(pairs),stats[arm]['coverage']['all'],flush=True)
    for arm,(_,file) in BANKS.items():
        source,tags=plans[arm]
        stats[arm].update(donor_digest=writepriv(S/file,source),annotation_digest=writepriv(S/(arm+'.tags.jsonl'),tags))
    public(N/'plan8.json',dict(summary=stats,script=sha(__file__),base=sha(N/'natbase8.py'),n=len(g),regions={k:len(v) for k,v in regions.items()}))
if __name__=='__main__':
    try:main()
    except Exception as e:fail(e)
