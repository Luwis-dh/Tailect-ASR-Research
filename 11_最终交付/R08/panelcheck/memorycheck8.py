"""Replay strict/ambient curricula from actual metadata. No acoustic scores, labels from panels or weights."""
from lineage8 import *
PINS={'strictmem8.py':'31f3a5d7f345e03c8af91a62d59ccf1fdc0e89fe0d9660b937644f69fbcfc4f4',
      'quietmem8.py':'efb41e37a8bbc1dddf687e1d2a94c1a1a4e44c802de3ac7580de83cdf4d55769',
      'filter8.py':'d5055f3f9f377967aa91e5f4f42e24af4b7f43facecc1962d5cdf9409732aed2',
      'background8.py':'f21df4e311c44841acbb9efa7de15c394d4c5930d0666a6cba15bb1d761e9f2c'}
def original():
    g=dict(random=random,EOS=151645,hashlib=hashlib,unicodedata=unicodedata)
    for source,cl,methods in [('filter8.py',None,['key','safe']),('strictmem8.py','Lessons',['orders','single']),('quietmem8.py','Balanced',['mixed'])]:
        path=R/'core'/source;assert sha(path)==PINS[source]
        t=ast.parse(path.read_bytes()).body
        if cl:t=next(z for z in t if isinstance(z,ast.ClassDef) and z.name==cl).body
        v=[z for z in t if isinstance(z,ast.FunctionDef) and z.name in methods]
        assert len(v)==len(methods)
        exec(compile(ast.Module(body=v,type_ignores=[]),source,'exec'),g)
    class Mock:
        def encode(self,s,add_special_tokens=False):return list(s)
    klass=type('Shadow',(),{k:g[k] for k in ('mixed','single','orders')})
    obj=klass()
    obj.tok=Mock();obj.blocked=set(protected());obj.blocked_swaps=0
    return obj,g['safe']
def positions(v,expected):
    sections=[]
    for k in ('','a'):
        choices=v[k+'pick'].tolist();places=v[k+'pos'].tolist()
        assert len(choices)==len(places)==128
        bank=v['words']
        sections.append([[(int(f),bank[j],None) for f,j in zip(ss,ii,strict=True)] for ss,ii in zip(places,choices,strict=True)])
    return list(zip(*sections))
def generate(g):
    plan=traincache('tickets8.16384.pt',['rows','context'])
    data=traincache('natural8.pt',['records','spec'])
    assert data['spec']['program']==PINS['background8.py']
    assert data['spec']['source']==sha(C/'tickets8.16384.pt')
    ds,safe=original()
    ds.skip=set();ds.rows=plan['rows'];ds.prefer=[];ds.extra=[];ds.records=[];ds.tapes=[];ds.sources=[]
    prior=set();extra=set()
    keys=['ids','words','frames','pos','pick','apos','apick']
    for b in range(128):
        p=128*b;batch=ds.rows[p:p+128];ctx=plan['context'][b]
        raw=traincache('lesson8.16384.'+str(p)+'.pt',keys)
        assert raw['ids']==[r['id'] for r in batch] and raw['words']==[w for w,i,t in ctx]
        alt=data['records'][b]
        assert alt['rows']==[r['q'] for r in batch]
        a={w:i for w,i,t in ctx}
        other=dict(zip(alt['words'],alt['refs'],strict=True))
        dig={g[i]['sha'] for i in a.values()};texts={g[i]['ref'] for i in a.values()}
        digits={g[i]['sha'] for i in other.values()};sentences={g[i]['ref'] for i in other.values()}
        prior.update(a);extra.update(other)
        ds.sources.append((a,other))
        ds.tapes.extend(range(s) for s in raw['frames'])
        for j,(row,first,second) in enumerate(zip(batch,positions(raw,a),positions(alt,other),strict=True)):
            z=g[row['q']]
            assert z['id']==row['id'] and z['kind']!='phone'
            assert z['sha'] not in digits and z['ref'] not in sentences
            assert z['text'][row['l']:row['r']]==row['label']
            if z['sha'] in dig or z['ref'] in texts:
                ds.skip.add(j+p);first=([],[])
            ds.records.append((*first,z['text']))
            ds.extra.append((*second,not any(w in z['ref'] for w in other)))
            ds.prefer.append(random.Random((j+p)*98761+80817).random()<.5)
    assert len(ds.rows)==len(ds.records)==len(ds.extra)==len(ds.tapes)==N
    ds.names=sorted(w for w in prior if 2<=len(w)<=4)
    ds.char={w:list(w) for w in prior|extra}
    assert all(safe(w,ds.blocked) for w in ds.char)
    ds.real=[list(x[2]) for x in ds.records]
    return ds
def simulate(ds,g,ambient,steps,seed,alias,drop=.055,size=10):
    protection=protected()
    @lru_cache(maxsize=60000)
    def bad(w):return bool(check8(w,protection))
    ds.blocked_swaps=0
    seq=[];seen=[];sources=[];counts=Counter();snap={};words=[];old=-1
    checks=hashlib.sha256()
    for j in range(steps):
        ep,ii=divmod(j,(N+size-1)//size)
        if ep!=old:order=ds.orders(ep,size,seed);old=ep
        rng=random.Random(j+17*seed)
        for i in order[ii]:
            ambient_row=ambient and ds.prefer[i]!=bool(ep%2)
            z=ds.rows[i];q=z['q'];query=g[q]
            if ambient:
                vals=ds.mixed(i,rng,alias,drop,ep)
            else:vals=ds.single(i,rng,alias,drop)
            _,items,tail,weights,actual,weighted,clear,renamed=vals
            assert tail[-1]==151645 and len(weights)==len(tail)
            expected=''.join(tail[:-1]);cues=[''.join(v) for t,v,k in items]
            if not actual:assert expected==query['text']
            if not ambient_row and i in ds.skip:assert clear and not cues and not actual
            bank=ds.sources[i//128][int(ambient_row)]
            original=(ds.extra[i] if ambient_row else ds.records[i])[int(renamed)][:len(items)]
            assert len(original)==len(items)
            indices=[bank[w] for t,w,b in original]
            assert all(g[k]['kind']!='phone' for k in indices)
            true=[bank[w] for t,w,b in original if w in query['ref']]
            same=[k for k in true if g[k]['group']==query['group']]
            md=any(g[k]['sha']==query['sha'] for k in indices)
            identical=any(g[k]['ref']==query['ref'] for k in indices)
            counts.update(rows=1,cues=len(items),ambient=ambient_row,empty_cues=not cues,
                shadow_skipped=(not ambient_row and i in ds.skip),renamed=renamed,actual=actual,weighted=weighted,
                same_audio=md,same_script=identical,
                same_group_any=any(g[k]['group']==query['group'] for k in indices),
                unknown_group_any=any(g[k]['group'] is None for k in indices),
                matched_same_group=len(same),matched_unknown_group=sum(g[k]['group'] is None for k in true),
                matched_before_rename=len(true),matched_after_rename=sum(w in norm8(expected) for w in cues),
                forbidden_cue=sum(bad(w) for w in cues),forbidden_sentence=bad(expected))
            if actual:
                assert weighted and not ambient_row and z['guided']
                k=bank[z['label']]
                assert query['group']!=g[k]['group']
                counts['substitution_unknown']+=int(g[k]['group'] is None)
                counts['substitution_near']+=int(L.normalized_similarity(g[k]['ref'],query['ref'])>=.8)
                words.append(z['label'])
            checks.update(json.dumps([i,expected,cues],ensure_ascii=False,separators=(',',':')).encode())
            seq.append(i);seen.extend(cues);sources.extend(indices)
        if j+1 in {100,200,400,800,1200,1600,2000,2400,2800,3200,steps}:
            z=dict(counts);z.update(target_types=len(set(words)),distinct_cues=len(set(seen)),distinct_queries=len(set(seq)),
                distinct_supports=len(set(sources)),guard_retries=ds.blocked_swaps,stream=checks.hexdigest())
            snap[str(j+1)]=z
            if j+1 in {400,1600,steps}:print('[CHECK]',ambient,j+1,{k:z[k] for k in ('rows','cues','actual','ambient','shadow_skipped','same_audio','same_script','matched_same_group','matched_before_rename','forbidden_cue','forbidden_sentence')},flush=True)
    return dict(steps=steps,seed=seed,alias=alias,drop=drop,size=size,snapshots=snap)
def main():
    g=materials();ds=generate(g)
    assert len(ds.skip)==34
    out=dict(sources=PINS,omitted=len(ds.skip),role='label_replay_not_progress',
        strict=simulate(ds,g,False,1600,88311,.37),quiet=simulate(ds,g,True,3200,88781,.27),mentorReal=simulate(ds,g,False,1600,88311,0.))
    commit('memorycheck8.json',out)
if __name__=='__main__':
    try:main()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
