"""Independent label and cue audit for the inline ASR lesson branch.
Never access neural values, waveforms, ASR outputs, challenge answers or model weights.
Only input row IDs, source words, support/query indexes, frame counts, cue positions and cue indexes are inspected.
"""
from group8 import *
from plan8 import oldwords
from aliases8 import raw_norm
import ast,random,traceback,unicodedata,os,torch
from types import SimpleNamespace
N=16384
CACHE=Path('/dev/shm/r08')
LEARN='be31397980ea27bcb83160a3930037a17a69efa9fb0e58396bf0e2d8f1270232'
PROG={'trainmem8.py':'98290555b61a16bddae01a8e6b91c3960327432c0a4a193bae944295171029ec',
      'filter8.py':'d5055f3f9f377967aa91e5f4f42e24af4b7f43facecc1962d5cdf9409732aed2',
      'pack8.py':'3a7b801dc3bc08c5b82f2dc9dddf2fb445641b088a4403fbf9ee25be137d5e53',
      'ticket8.py':'8f432aa1fab1878fd856777280573ec98ad840ecd1ee42de43f2582564c0587f',
      'cache8.py':'7cfb7a55f1acb3ee4c776ffd7a9c53eaa7f57e569f03dc9a4c302beabf6628b8',
      'native8.py':'3e93394463699b69484d6898931b258f6d16798138f4255b704bb4e2726b885b'}
def checked_methods():
    root=Path('R08/core')
    assert all(sha(root/f)==d for f,d in PROG.items())
    env=dict(hashlib=hashlib,unicodedata=unicodedata,random=random,EOS=151645)
    def readfn(f,cls,methods):
        items=ast.parse((root/f).read_bytes()).body
        if cls:items=next(z for z in items if isinstance(z,ast.ClassDef) and z.name==cls).body
        funcs=[z for z in items if isinstance(z,ast.FunctionDef) and z.name in methods]
        assert len(funcs)==len(methods)
        exec(compile(ast.Module(body=funcs,type_ignores=[]),f,'exec'),env)
    readfn('filter8.py',None,['key','safe','fingerprint'])
    readfn('trainmem8.py','Lessons',['single','orders'])
    return SimpleNamespace(**{k:env[k] for k in ('key','safe','fingerprint','single','orders','EOS')})
def getcache(p,fields):
    assert p.parent==CACHE and re.fullmatch('tickets8[.]16384[.]pt|lesson8[.]16384[.][0-9]+[.]pt',p.name)
    store=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    return {k:store[k] for k in fields}
def records():
    groups=json.loads((ROOT8/'learn_groups.json').read_text())
    legacy=[r for r in rows(Path('R06/learn.jsonl')) if r['id'] not in (93063,98279,82597)]
    assert len(legacy)==15195
    old=oldwords()
    data=[dict(r,group=r.get('group',groups.get(str(r['id'])))) for r in legacy+rows(ROOT8/'augment.jsonl') if r['ref'] and not any(w in r['ref'] for w in old)]
    assert len(data)==55801 and h(''.join(str(z['id'])+'\n' for z in data))==LEARN
    assert set(r['id'] for r in data)==set(map(int,open('R08/sets/cleantrain.ids')))
    return data
def inventory():
    first={z['word'] for p in ('core.refs','cut.source','reserve.source') for z in rows(ROOT8/(p+'.jsonl'))}
    wide={z['word'] for p in ('wideA','wideB') for z in rows(ROOT8/(p+'.source.jsonl'))}
    old=oldwords()
    assert len(old)==78 and len(first)==197 and len(wide)==361
    blocked=old|first|wide
    assert len(blocked)==636 and all(raw_norm(w)==w and 1<=len(w)<=8 for w in blocked)
    assert set((ROOT8/'block197.sha256').read_text().split())=={h(w) for w in first}
    assert set((ROOT8/'blockwide361.sha256').read_text().split())=={h(w) for w in wide}
    return blocked
def planned(plan,data,blocked):
    ctx=plan['context'];seq=plan['rows'];meta=Counter();observed=[];words=[];speakers=[];guided=[]
    assert len(ctx)==128 and len(seq)==N
    for c,bank in enumerate(ctx):
        ws=[w for w,i,r in bank];assert len(ws)==len(set(ws))==128
        for w,i,r in bank:
            z=data[i]
            assert w in z['ref']
            meta.update(entries=1,full=r<0,unknown_support=z['group'] is None)
            words.append(w)
        for q in seq[128*c:128*c+128]:
            assert q['bank']==c
            k=q['q'];z=data[k]
            assert z['id']==q['id'] and z['text'][q['l']:q['r']]==q['label']
            assert z['kind']!='phone' and z['group'] is not None
            observed.append(k);speakers.append(z['group'])
            matches=[ix for ix,(w,i,r) in enumerate(bank) if w in z['ref']]
            assert matches==q['found']
            pair=[i for w,i,r in bank if w==q['label']]
            same=[ix for ix in matches if bank[ix][1]==k]
            same_group=[ix for ix in matches if data[bank[ix][1]]['group']==z['group']]
            repeated=[ix for ix in matches if data[bank[ix][1]]['ref']==z['ref']]
            meta.update(records=1,no_true_match=not matches,multiple=len(matches)>1,
                contains_own_clip=bool(same),contains_own_script=bool(repeated),same_group_incidental=bool(same_group),
                guided=q['guided'],hidden_label_present=bool(pair) and not q['guided'])
            if q['guided']:
                assert len(pair)==1 and pair[0]!=k and data[pair[0]]['group']!=z['group']
                a=data[pair[0]]
                meta.update(guided_unknown=a['group'] is None,guided_same_script=a['ref']==z['ref'],
                            guided_near=L.normalized_similarity(a['ref'],z['ref'])>=.8)
                guided.append(q['label'])
    counts=Counter(guided)
    meta.update(unique_queries=len(set(observed)),unique_scripts=len(set(data[k]['ref'] for k in observed)),
                unique_speakers=len(set(speakers)),unique_guided=len(counts),max_guided=max(counts.values()),
                unique_candidates=len(set(words)),candidate_violations=sum(bool(blocked.search(raw_norm(w))) for w in words))
    assert meta['unique_queries']==N
    return meta
class Dummy:
    def encode(self,s,add_special_tokens=False):return list(s)
def build(plan,d,blocked):
    ds=SimpleNamespace(rows=plan['rows'],tapes=[],records=[],blocked=blocked,blocked_swaps=0)
    v=set();finger=hashlib.sha256()
    for j in range(0,N,128):
        z=getcache(CACHE/f'lesson8.{N}.{j}.pt',('ids','words','frames','pos','pick','apos','apick'))
        assert z['ids']==[r['id'] for r in ds.rows[j:j+128]]
        words=z['words'];assert words==[w for w,i,r in plan['context'][j//128]]
        v.update(words)
        ds.tapes.extend(range(t) for t in z['frames'])
        charts=[]
        for p in ('','a'):
            chosen=z[p+'pick'].tolist()
            positions=z[p+'pos'].tolist()
            assert all(len(p)==len(k)==6 and len(set(k))==6 for k,p in zip(chosen,positions,strict=True))
            charts.append([[(int(t),words[r],None) for t,r in zip(pt,px,strict=True)] for pt,px in zip(positions,chosen,strict=True)])
        b=json.dumps([z['ids'],words,z['frames'],charts],ensure_ascii=False,separators=(',',':')).encode('utf8')
        finger.update(b)
        for k,(real,alt) in enumerate(zip(*charts,strict=True)):
            row=ds.rows[j+k];text=d[row['q']]['text']
            ds.records.append((real,alt,text))
    assert len(ds.records)==len(ds.tapes)==N
    ds.names=sorted(t for t in v if 2<=len(t)<=4)
    ds.tok=Dummy();ds.char={w:list(w) for w in v}
    ds.real=[list(r[-1]) for r in ds.records]
    return ds,finger.hexdigest()
def simulate(functions,ds,plan,data,regex):
    seed=88311;batch=10
    order=functions.orders(ds,0,batch,seed)
    assert len(order)==(N+batch-1)//batch and len(set(i for b in order for i in b))==N
    table=Counter();words=[];alts=[];arr=[];snapshots={};finger=hashlib.sha256()
    for j in range(1600):
        rng=random.Random(j+17*seed)
        for i in order[j]:
            arr.append(i)
            r=ds.rows[i];record=ds.records[i]
            _,items,tail,weight,actual,span,clear,replace=functions.single(ds,i,rng,.37,.055)
            assert tail[-1]==functions.EOS
            target=''.join(tail[:-1]);lexical=raw_norm(target)
            cues=[''.join(b) for t,b,f in items]
            before=record[2]
            bank=plan['context'][r['bank']];sources={w:k for w,k,_ in bank}
            original=record[int(replace)][:len(items)]
            assert len(original)==len(items)
            same_id=any(sources[w]==r['q'] for t,w,f in original)
            same_group=any(data[sources[w]]['group']==data[r['q']]['group'] for t,w,f in original)
            incidental=any(data[sources[w]]['group']==data[r['q']]['group'] and w in data[r['q']]['ref'] for t,w,f in original)
            table.update(n=1,alias_selected=replace,alias_realized=actual,guided=r['guided'],weighted=span,
                         cleared=clear,cues=len(cues),cue_matches=sum(w in lexical for w in cues),
                         same_id_cue_context=same_id,same_group_cue_context=same_group,same_group_present=incidental,
                         cue_violations=sum(bool(regex.search(raw_norm(w))) for w in cues),
                         target_violations=bool(regex.search(lexical)),raw_violations=bool(regex.search(target)),
                         raw_before_violations=bool(regex.search(raw_norm(before))))
            if actual:
                assert span and replace and not clear and r['guided'] and target!=before
                width=len(target)-(len(before)-r['r']+r['l'])
                alias=target[r['l']:r['l']+width]
                assert alias in cues and alias not in before
                table.update(replaced_unverified=data[sources[r['label']]]['group'] is None,
                             alias_multiple_in_output=lexical.count(alias)>1,alias_duplicate_cues=cues.count(alias)>1,
                             alias_equal_length=len(alias)==len(r['label']))
                words.append(r['label']);alts.append(alias)
            else:assert target==before
            finger.update(json.dumps([i,cues,target],ensure_ascii=False,separators=(',',':')).encode('utf8'))
        if j+1 in (400,1600):
            snapshots[str(j+1)]=dict(**table,unique_records=len(set(arr)),unique_renamed_types=len(set(words)),
                unique_names=len(set(alts)),resampled=ds.blocked_swaps,lexical_stream=finger.hexdigest())
    return snapshots
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    fn=checked_methods()
    data=records();targets=inventory()
    regex=re.compile('|'.join(map(re.escape,sorted(targets,key=lambda w:(-len(w),w)))))
    blocked={fn.key(w) for w in targets}
    assert all(not fn.safe(w,blocked) for w in targets)
    rowcount=sum(bool(regex.search(raw_norm(z['text']))) for z in data)
    path=CACHE/f'tickets8.{N}.pt'
    plan=getcache(path,('rows','context'))
    prepared=planned(plan,data,regex)
    print('[PLAN]',prepared,'forbidden training sentences',rowcount,flush=True)
    if sys.argv[1:]==['--plan']:return
    assert not sys.argv[1:]
    ds,fingerprint=build(plan,data,blocked)
    checked=Counter();rejected=Counter()
    def guard(s,b):
        lexical=''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
        valid=fn.safe(s,b)
        assert valid==(regex.search(lexical) is None)
        checked.update(examined=1,accepted=valid,rejected=not valid)
        if not valid:
            for w in targets:
                if w in lexical:rejected[w]+=1
        return valid
    fn.single.__globals__['safe']=guard
    sim=simulate(fn,ds,plan,data,regex)
    result=dict(sources=PROG,ids=LEARN,training_rows=len(data),training_violations=rowcount,
        words=len(targets),guard=fn.fingerprint(blocked),metadata=fingerprint,plan_file=sha(path),
        config=dict(n=N,seed=88311,batch=10,alias=.37,drop=.055),plan=prepared,replay=sim)
    print('[REPLAY]',sim,flush=True)
    print('[DONE]',json8('replay8.json',result))
    first=set((ROOT8/'block197.sha256').read_text().split())
    wide=set((ROOT8/'blockwide361.sha256').read_text().split())
    categories=Counter()
    for w,n in rejected.items():categories['primary' if h(w) in first else 'wide' if h(w) in wide else 'legacy']+=n
    assert checked['accepted']==sim['1600']['alias_realized']
    other=sim['1600']['resampled']-checked['rejected']
    audit=dict(**checked,other_retries=other,distinct_types=len(rejected),blocked_groups=categories)
    print('[GUARD]',audit,flush=True)
    print('[DONE]',json8('replay8.guard.json',audit))
if __name__=='__main__':
    try:main()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)],flush=True)
        raise SystemExit(1)
