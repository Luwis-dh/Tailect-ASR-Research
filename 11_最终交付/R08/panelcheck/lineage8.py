"""Read only approved training metadata. Report anonymous aggregate checks, never predictions.
Raw calls are not opened. In a mixed training manifest, non-eligible record types are skipped
by matching only the type field on bytes before decoding any eligible reference text.
"""
from pathlib import Path
from collections import Counter,defaultdict
from rapidfuzz.distance import Levenshtein as L
import hashlib,os,json,sys,traceback,re,unicodedata,random,ast
import torch
from types import SimpleNamespace
from functools import lru_cache
R=Path('R08')
C=Path('/dev/shm/r08')
ROOT=R/'panelcheck'
N=16384
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def commit(name,obj):
    path=ROOT/name
    body=json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    assert not re.search(r'[\u4e00-\u9fff]|\.wav|/root/|"(audio|word|name|text|ref|pcm|qid|rid|group|id)"\s*:\s*"',body)
    if path.exists():assert path.read_text()==body
    else:
        with path.open('x') as f:f.write(body)
    print('[DONE]',name,sha(path),flush=True)
def traincache(file,keys):
    assert re.fullmatch(r'(tickets8\.16384|lesson8\.16384\.[0-9]+|natural8|additional8|additional8-examples|support\.hearB\.90000\.817|dialogue8\.hearB|h8\.hearB\.(learn|augment))\.pt',file)
    t=torch.load(C/file,weights_only=True,mmap=True,map_location='cpu')
    return {k:t[k] for k in keys}
def protected():
    d={}
    for name,count,digest in [('block197.sha256',197,'2b422361730c379078e82f290e0befc5d629826fb8cde47daa2c31af252d624b'),
                              ('blockwide361.sha256',361,'dc92c653d2f9ff4b75ca08a421e1ddf21d42417a304c09b45cae1f677c991712')]:
        p=R/'panel'/name;assert sha(p)==digest
        objs=set(p.read_text().split());assert len(objs)==count
        d.update({k:str(count) for k in objs})
    older=set(json.loads(Path('R06/solo.json').read_text()))
    assert len(older)==64 and not any(w in v for w in older for v in older if w!=v)
    for part in ('cold','coldold'):
        older.update(json.loads(t)['word'] for t in open(Path('R07/panel')/(part+'.refs.jsonl')))
    assert len(older)==78
    d.update({h(k):'78' for k in older})
    assert len(d)==636
    return d
def norm8(s):return ''.join(a for a in unicodedata.normalize('NFKC',s).casefold() if a.isalnum())
def check8(s,b):
    txt=norm8(s)
    for j in range(len(txt)):
        for k in range(1,min(len(txt)-j,8)+1):
            cat=b.get(h(txt[j:j+k]))
            if cat:return cat
    return None
def materials():
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(R/'sets/cleantrain.ids')=='d5cb5dbee1204031820384d6e2e6d7abd492f47ff713a86513d5bacc31b436ea'
    ids=set(map(int,(R/'sets/cleantrain.ids').read_text().split()))
    groups=json.loads((R/'panel/learn_groups.json').read_text())
    selected={};ordered=[]
    for part,path in [('learn',Path('R06/learn.jsonl')),('augment',R/'panel/augment.jsonl')]:
        sequence=traincache('h8.hearB.'+part+'.pt',['ids'])['ids']
        assert len(sequence)==(15195 if part=='learn' else 40670)
        allowed=set(sequence)&ids
        ordered.extend(i for i in sequence if i in allowed)
        for line in path.open('rb'):
            kind=re.search(rb'"kind"\s*:\s*"([a-zA-Z0-9_]+)"',line)
            assert kind
            if kind[1].lower()==b'phone':continue
            row=json.loads(line)
            i=row['id']
            if i not in allowed:continue
            assert i not in selected and row['kind']!='phone'
            selected[i]=dict(id=i,kind=row['kind'],sha=row['sha'],ref=row['ref'],text=row['text'],group=row.get('group',groups.get(str(i))))
    assert len(ordered)==len(set(ordered))==len(ids)==55801 and set(ordered)==ids
    assert h(''.join(str(i)+'\n' for i in ordered))=='be31397980ea27bcb83160a3930037a17a69efa9fb0e58396bf0e2d8f1270232'
    g=[selected.get(i) for i in ordered]
    assert len({x['group'] for x in g if x and x['group']})==93
    assert len({r['sha'] for r in g if r})==len(selected)
    return g
def sets():
    return {k:set() for k in ('q','s','qt','st','qg','sg','w','positive_w','fresh','true_q','true_s','true_pairs','fresh_q')}
def overlap(fit,dev):
    r={}
    for k in fit:
        a,b=fit[k],dev[k]
        r[k]=dict(fit=len(a),dev=len(b),shared=len(a&b),dev_only=len(b-a))
    for tag,k,other in [('dev_query_to_support','q','s'),('dev_support_to_query','s','q'),('dev_query_group_to_support','qg','sg')]:
        r[tag]=len(dev[k]&fit[other])
    q=fit['q']|fit['s'];s=fit['qt']|fit['st']
    r.update(dev_q_seen_any=len(dev['q']&q),dev_s_seen_any=len(dev['s']&q),
             dev_fresh_query_seen_any=len(dev['fresh_q']&q),dev_query_scripts_seen_any=len(dev['qt']&s))
    return r
def edges(g,data,queries,items,positive,designated,tag_counts,ban,seen,safe=False):
    assert len(queries)==128
    words=[w for w,i,kind in items];src=[i for w,i,kind in items]
    assert len(set(words))==len(items)
    assert all(g[i] is not None for i in queries+src)
    assert all(w in g[i]['ref'] for w,i,kind in items)
    bytext={g[i]['ref'] for i in src};byid=set(src);bysha={g[i]['sha'] for i in src}
    bygroup=Counter(g[i]['group'] for i in src if g[i]['group'])
    unknown=sum(g[i]['group'] is None for i in src)
    for w,i,kind in items:
        if w not in seen:seen[w]=check8(w,ban)
        data['s'].add(i);data['st'].add(g[i]['ref']);data['w'].add(w)
        if g[i]['group']:data['sg'].add(g[i]['group'])
        if kind=='fresh':data['fresh'].add(w)
        tag_counts.update(entries=1,forbidden_labels=bool(seen[w]),support_unknown=g[i]['group'] is None)
    dropped=[]
    for j,q in enumerate(queries):
        a=g[q];t=a['ref'];gid=a['group']
        in_id=q in byid;in_text=t in bytext;in_sha=a['sha'] in bysha
        assert in_id==in_sha
        if in_id or in_text:dropped.append(j)
        if safe and (in_id or in_text):continue
        data['q'].add(q);data['qt'].add(t)
        if gid:data['qg'].add(gid)
        yes=[k for k,w in enumerate(words) if w in t]
        if positive is not None:assert set(yes)==set(positive[j]) and len(yes)==len(positive[j])
        main=designated[j]
        assert main is None or main in yes
        tag_counts.update(rows=1,empty=not yes,events=len(yes),query_unknown=not gid,
          same_id_rows=in_id,identical_text_rows=in_text,marked=main is not None,
          pairs=len(words),same_group_pairs=bygroup.get(gid,0),unresolved_pairs=unknown if gid else len(words),
          repeat_positive_rows=len(yes)>1,own_group_in_bank=bool(bygroup.get(gid)))
        for k in yes:
            w,i,kind=items[k];b=g[i]
            data['positive_w'].add(w);data['true_q'].add(q);data['true_s'].add(i);data['true_pairs'].add((q,i,w))
            if kind=='fresh':data['fresh_q'].add(q)
            place='main' if k==main else 'incidental'
            reliable=bool(gid and b['group'])
            same=bool(reliable and gid==b['group'])
            near=L.normalized_similarity(t,b['ref'])>=.8
            contained=min(len(t),len(b['ref']))>=6 and (t in b['ref'] or b['ref'] in t)
            flags=dict(total=1,same_record=i==q,same_script=t==b['ref'],same_group=same,unknown=not reliable,
                known_transfer=reliable and not same,near=near,contains_long=contained,
                independent=reliable and not same and not near and not contained)
            tag_counts.update({place+'_'+k:v for k,v in flags.items()})
    return set(dropped)
def plancheck(g):
    safe=protected();seen={}
    plan=traincache('tickets8.16384.pt',['rows','context'])
    ambient=traincache('natural8.pt',['records'])['records']
    extra=traincache('additional8.pt',['banks','ordinary'])
    more=traincache('additional8-examples.pt',['n','short','plan'])
    assert len(extra['ordinary'])==more['n'] and more['plan']==sha(C/'additional8.pt')
    short=set(more['short'])
    initial=traincache('support.hearB.90000.817.pt',['plan'])['plan']
    dialogue=traincache('dialogue8.hearB.pt',['supports'])['supports']
    assert len(plan['rows'])==N and len(ambient)==len(plan['context'])==128
    assert len(extra['banks'])==216
    assert len(initial)==90000
    orig_counts=Counter()
    for i,j,k,t,w,rep in initial:
        assert g[i] and g[k]
        a,b=g[i],g[k]
        assert w==a['ref'][j:j+len(w)]==b['ref'][t:t+len(w)]
        orig_counts.update(n=1,same_record=i==k,same_script=a['ref']==b['ref'],
            same_group=a['group']==b['group'],unknown=not a['group'] or not b['group'],
            near=L.normalized_similarity(a['ref'],b['ref'])>=.8,
            contains=min(len(a['ref']),len(b['ref']))>=6 and (a['ref'] in b['ref'] or b['ref'] in a['ref']))
    print('[CROPS]',orig_counts,flush=True)
    out=dict(controlled=len(g),eligible=sum(bool(z) for z in g),ordinary=orig_counts)
    assays={k:dict(fit=sets(),dev=sets(),fit_n=Counter(),dev_n=Counter()) for k in ('ticket','strict','ambient','transfer')}
    def process(label,b,rows,items,truth,point,strict=False):
        box=assays[label];key='dev' if b%7==1 else 'fit'
        box[key+'_n']['dictionaries']+=1
        return edges(g,box[key],rows,items,truth,point,box[key+'_n'],safe,seen,strict)
    for b,ctx in enumerate(plan['context']):
        seq=plan['rows'][128*b:128*b+128]
        rows=[z['q'] for z in seq]
        assert all(r['id']==g[q]['id'] for r,q in zip(seq,rows))
        items=[]
        for w,i,j in ctx:
            if j<0:assert dialogue[-1-j]==i and g[i]['ref']==w
            else:assert initial[j][0]==i and initial[j][4]==w
            items.append((w,i,'whole' if j<0 else 'clip'))
        words=[x[0] for x in items]
        wanted=[words.index(r['label']) if r['guided'] else None for r in seq]
        truth=[r['found'] for r in seq]
        process('ticket',b,rows,items,truth,wanted)
        process('strict',b,rows,items,truth,wanted,True)
        natural=ambient[b];assert natural['rows']==rows
        refs=[(w,i,'any') for w,i in zip(natural['words'],natural['refs'],strict=True)]
        assert not process('ambient',b,rows,refs,None,[None]*128)
    for b,pack in enumerate(extra['banks']):
        refs=[]
        for i,(kind,j) in pack['items']:
            if kind=='crop':
                r=extra['ordinary'][j];assert r[0]==i
                w=r[4]
            else:
                if kind=='whole':assert dialogue[j]==i
                else:assert kind=='isolated' and j==i and i in short
                w=g[i]['ref']
            refs.append((w,i,'fresh' if kind=='crop' else 'other'))
        assert not process('transfer',b,pack['rows'],refs,pack['positive'],[None if not hit else hit[0] for hit in pack['loc']])
    for key,o in assays.items():
        c=o['fit_n'].copy();c.update(o['dev_n'])
        tmp=overlap(o['fit'],o['dev'])
        out[key]=dict(all=c,fit=o['fit_n'],dev=o['dev_n'],fold=tmp,
                    unique={k:len(o['fit'][k]|o['dev'][k]) for k in o['fit']})
        print('[SUMMARY]',key,{k:v for k,v in c.items() if v},flush=True)
        if key in ('strict','transfer'):
            print('[FOLDS]',key, {k:tmp[k] for k in ('q','s','qg','w','true_pairs','fresh','dev_q_seen_any','dev_s_seen_any','dev_fresh_query_seen_any')},flush=True)
    out.update(distinct_checked_terms=len(seen),flagged_terms=sum(bool(v) for v in seen.values()))
    commit('lineage8.json',out)
if __name__=='__main__':
    try:plancheck(materials())
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
