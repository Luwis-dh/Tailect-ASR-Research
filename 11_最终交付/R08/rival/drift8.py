"""Rebuild R07 physical batches from row order and clip lengths. Opened historical diagnostics only."""
from pathlib import Path
import numpy as np,torch,soundfile as sf,hashlib,sys,json,re,time
from collections import Counter
HERE=Path(__file__).resolve().parent
S=HERE.parents[1]/'R07'
A=S/'auto'
def rows(f):return [json.loads(x) for x in f.read_text('utf8').splitlines() if x.strip()]
def h(x):return hashlib.sha256(x).hexdigest()
def norm(s):return ''.join(c for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',s) if c.isalnum())
def count(mels):return (mels%100+7)//8+mels//100*13
def write8(name,record):
    p=HERE/name
    b=(json.dumps(record,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
    return h(b)
def rebuild(part):
    assert part in {'fresh','foil','cold'}
    g=rows(S/f'panel/{part}.inputs.jsonl')
    lengths={z['id']:sf.info(z['audio']).frames for z in g}
    g=sorted(g,key=lambda z:lengths[z['id']])
    batches=[]
    for j in range(0,len(g),16):
        groups=g[j:j+16]
        if max(lengths[z['id']] for z in groups)>30*16000:
            batches.extend([[z] for z in groups])
        else:batches.append(groups)
    return lengths,batches

def used():
    active=json.loads((S/'active.json').read_text())['records']
    selected={}
    for v,w in zip(active['V51'],active['R07'],strict=True):
        assert v['id']==w['id'] and v['sec']==w['sec']
        selected[v['id']]=(v,w)
    assert len(selected)==131
    return selected

def select():
    # All R07 historical active cases under 8s with any mismatch, plus eight stable controls.
    # Selection never inspects reference content or whether changes were improvements.
    old=used()
    one={name:{r['id']:r for r in rows(S/f'one.{name}.jsonl')} for name in ('V51','R07')}
    chosen=[]
    for part in ('fresh','foil'):
        n,batches=rebuild(part)
        orig={name:{r['id']:r for r in rows(S/f'{part}.{name}.jsonl')} for name in one}
        for j,g in enumerate(batches):
            for i,z in enumerate(g):
                k=z['id']
                if k not in old or n[k]>=8*16000:continue
                v,w=old[k]
                for name,row in zip(one,(v,w)):
                    assert h(norm(one[name][k]['text']).encode())==row['hash']
                    assert (norm(one[name][k]['text'])==norm(orig[name][k]['text']))==row['same']
                assert all('/magic/' in r['audio'] or '110_audio' not in r['audio'] for r in g)
                changed=not (v['same'] and w['same'])
                chosen.append(dict(id=k,part=part,group=j,ix=i,ls=g,changed=changed,
                       old_s={name:one[name][k]['text'] for name in one},old_b={name:orig[name][k]['text'] for name in one}))
    cases=[x for x in chosen if x['changed']]
    controls=sorted([x for x in chosen if not x['changed']],key=lambda x:h(('rival8'+x['id']).encode()))[:8]
    return cases+controls
def feat(z,xs):
    a=z(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
    n=a.attention_mask.sum(-1).tolist()
    return [f[:,:l].contiguous() for f,l in zip(a.input_features,n)]
def details(single,mixed):
    l=min(single.size(-1),mixed.size(-1))
    f=(single[:,:l]-mixed[:,:l]).abs()
    q=(single[:,:l].bfloat16()!=mixed[:,:l].bfloat16())
    t=torch.nonzero(q.any(0)).flatten().tolist()
    return dict(mel_s=single.shape[-1],mel_b=mixed.shape[-1],dlen=mixed.shape[-1]-single.shape[-1],
       tokens_s=count(single.shape[-1]),tokens_b=count(mixed.shape[-1]),elements_bf16=int(q.sum()),
       cols_bf16=len(t),first_from_end=l-t[0] if t else 0,peak=round(float(f.max()),8))
def summarize():
    torch.set_num_threads(2)
    from transformers import WhisperFeatureExtractor
    from isolate8 import waves
    p=WhisperFeatureExtractor.from_pretrained(A/'model',local_files_only=True)
    chosen=select()
    print('[START]',len(chosen))
    a=dict(items={},panels={},code=h(Path(__file__).read_bytes()),metadata=h((A/'model/preprocessor_config.json').read_bytes()))
    old=used()
    for part in ('fresh','foil','cold'):
        n,batches=rebuild(part)
        q=Counter()
        for g in batches:
            longest=max(n[z['id']] for z in g)
            for z in g:
                k=z['id']
                if longest>30*16000:q['long_or_single_path']+=1;continue
                l=n[k];m=l//160
                mixed=min((l+159)//160,longest//160)
                q['rows']+=1;q['shorter']+=l<longest;q['extra_mel']+=mixed!=m
                q['extra_token']+=count(mixed)!=count(m)
                if k in old:
                    q['active']+=1;q['active_extra_mel']+=mixed!=m
                    if not all(x['same'] for x in old[k]):
                        q['change']+=1;q['change_extra_mel']+=mixed!=m
        a['panels'][part]=dict(q)
    for e in chosen:
        xs=[sf.read(z['audio'],dtype='float32')[0] for z in e['ls']]
        i=e['ix'];s=feat(p,[xs[i]])[0];b=feat(p,xs)[i]
        a['items'][e['id']]=dict(part=e['part'],changed=e['changed'],**details(s,b))
    clips=dict(waves());xs=list(clips.values());b=feat(p,xs)
    a['demo']={k:details(feat(p,[xs[i]])[0],b[i]) for i,k in enumerate(clips)}
    print('[METRIC]',a['panels'],a['demo'])
    print('[DONE]',write8('frontend8.json',a))
if __name__=='__main__':summarize()
