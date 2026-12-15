"""Verify enrollment/query isolation, sample metadata, lexical boundaries and upper bounds. No model scores."""
from widepublish8 import *
from wideseg8 import segmenter,boundaries
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def matching(graph,roles,g):
    edges=set()
    for choices in graph.values():
        for i,j in choices:
            if roles[g[i]]==roles[g[j]]:continue
            if roles[g[i]]=='wideB':i,j=j,i
            edges.add((i,j))
    left={v:j for j,v in enumerate(sorted({i for i,k in edges}))}
    right={v:j for j,v in enumerate(sorted({k for i,k in edges}))}
    ii,jj=zip(*[(left[i],right[k]) for i,k in sorted(edges)])
    matrix=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(left),len(right))).tocsr()
    match=maximum_bipartite_matching(matrix,perm_type='column')
    return dict(edges=len(edges),left=len(left),right=len(right),matching_upper=int((match>=0).sum()))
def unique_text(records,archive):
    gram=defaultdict(list)
    for t in archive:
        for unit in ngrams(t,6):gram[unit].append(t)
    history=sorted(archive);scanned=[]
    for t in records:
        assert t not in archive
        assert not process.extractOne(t,history,scorer=L.normalized_similarity,score_cutoff=.8)
        if len(t)>=6:
            assert not any(t in u for u in gram[t[:6]])
            assert not any(t[i:j] in archive for i in range(len(t)-5) for j in range(i+6,len(t)+1))
        assert not any(collide(t,u) for u in scanned)
        scanned.append(t)
def wideaudit():
    x=eligible8();m,g,held,raw=x['m'],x['g'],x['held'],x['raw']
    proposed=proposals(x);roles=partition(x,proposed)
    limit=matching(proposed,roles,g)
    print('[UPPER]',limit,flush=True)
    main=json.load(open(ROOT8/'wide8.json'))
    code=private8();bad=set(json.load(open(ROOT8/'wideflags.private.json')))
    assert sha(ROOT8/'widelex8.bin')=='d0af486d34a4172d9e6dcabcd9d155e7bd7223ed2ab08d8e36c6e0b05302bc5c'
    split=segmenter();ids=set();uids=set();titles=set()
    info={};labels={};records=[]
    stamp={}
    for p in FOLDS:
        for name,fingerprint in main[p]['digests'].items():assert sha(ROOT8/name)==fingerprint
        d=rows(ROOT8/(p+'.source.jsonl'));e=rows(ROOT8/(p+'.evidence.private.jsonl'))
        q=rows(ROOT8/(p+'.inputs.jsonl'));z=rows(ROOT8/(p+'.gold.private.jsonl'))
        loc={a['id']:a for a in e};ev={a['id']:a for a in z}
        for key,a,b in [('demo',d,e),('query',q,z)]:
            for left,right in zip(a,b,strict=True):
                i=right['origin'];idx=left['id']
                assert code(p+'|'+key,i)==idx==right['id'] and re.fullmatch('[a-f0-9]{24}',idx)
                assert i not in ids and idx not in uids and i not in bad and i in x['allowed'] and g[i] in held
                assert i not in x['used'] and i not in x['block'] and i<offset and m[i][1]=='magic'
                assert m[i][3]==right['pcm'] and m[i][3] not in x['noaudio'] and gid(g,i)==right['group']
                assert (roles[g[i]]==p)==(key=='demo')
                assert Path(left['audio'])==(ROOT8/'wideAudio'/(idx+'.wav')).absolute()
                assert not Path(left['audio']).is_symlink()
                sound(left['audio'],right['pcm'])
                if key=='demo':
                    t=left['ref'];w=left['word']
                    assert t==m[i][4] and left['a']==t.index(w) and left['b']==t.index(w)+len(w)
                    assert w==right['word'] and t.count(w)==1 and w in raw[i] and w not in titles
                    titles.add(w);stamp[idx]=w
                else:
                    assert set(left)=={'audio','id'} and right['sec']==m[i][2] and right['chars']==len(m[i][4])
                uids.add(idx);ids.add(i)
                records.append((i,right['id'] if key=='demo' else right['target']))
        counters=Counter();tags={};duration=[];length=[];unique=Counter();known=Counter();ranks=Counter()
        for z0 in z:
            rid=z0['target'];j=z0['origin'];other=ev[z0['pair']]
            assert z0['pair']!=z0['id'] and other['pair']==z0['id'] and z0['group']==other['group'] and bool(rid)!=bool(other['target'])
            if not rid:continue
            src=loc[rid];i=src['origin'];w=src['word'];k=other['origin'];u=m[j][4]
            assert (i,j) in proposed[w] and m[i][3]!=m[j][3] and g[i]!=g[j]==g[k]
            assert u.count(w)==1 and w in raw[j]
            duration.append(m[k][2]/m[j][2]);length.append(len(m[k][4])/len(u))
            sa=boundaries(raw[i],w,split);qa=boundaries(raw[j],w,split)
            token=sa==qa=='one';whole=sa!='partial' and qa!='partial'
            match=adjacent(m[i][4],u,w)
            assert match==z0['adjacent'] and match<2
            unique[rid]+=1
            flags=dict(terms_single=token,terms_ordinary=token and src['broad'],terms_bounded=whole,dictionary=src['broad'],
                       boundary_unknown=not whole,original=src['cohort']=='whole',cut=src['cohort']!='whole',
                       contextual_change=not match,shared_one=bool(match),first=z0['first'],more=not z0['first'],
                       length2=len(w)==2,length3=len(w)==3,length4plus=len(w)>=4,
                       new_sent6=len(u)>=6,query_under6=len(u)<6,matched_id=rawid(x['audio'][j])==rawid(x['audio'][k]))
            tags[z0['id']]=[k for k,v in flags.items() if v]
            counters.update(flags)
            ranks[(sa,qa)]+=1
            if z0['first']:known.update(flags)
        assert set(unique)==set(loc) and all(v==loc[k]['positive_count'] for k,v in unique.items())
        samples=lambda a:np.round(np.percentile(a,[0,10,50,90,100]),4).tolist()
        info[p]=dict(pairs=len(tags),terms=len(unique),episodes=counters,first=known,
                     duration_ratio=samples(duration),length_ratio=samples(length),
                     tokens={a+'_'+b:n for (a,b),n in ranks.items()})
        labels[p]=tags
        print('[TEXT-BOUNDARIES]',p,info[p],flush=True)
    assert len({m[i][3] for i in ids})==len(ids)==len(records)
    assert len(stamp)==len(titles)
    for table in x['maps']:
        vocab={w.translate(table) for w in titles}
        assert len(vocab)==len(titles)
        for i,rid in records:
            t=m[i][4].translate(table)
            assert {w for w in vocab if w in t}==({stamp[rid].translate(table)} if rid else set())
    unique_text([m[i][4] for i in sorted(ids)],x['occupied'])
    checks=dict(crossed=0,near80=0,contain6=0,panel_collisions=0,records=len(ids),archive_texts=len(x['occupied']),f1_history=len(ids))
    out=dict(parts=info,checks=checks,matching=limit,strata=json8('widelabels.private.json',labels))
    print('[DONE]',json8('wideaudit8.json',out),checks,flush=True)
if __name__=='__main__':
    try:wideaudit()
    except Exception as ex:failed8(ex);raise SystemExit(1)
