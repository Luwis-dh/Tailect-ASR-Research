"""Deterministic review of exported aggregates. Python standard library only."""
from pathlib import Path
from collections import Counter
import json,hashlib,argparse
BASE=Path(__file__).resolve().parent
def load(name):
    return json.loads((BASE/name).read_text(encoding='utf8'))
def sha(name):
    return hashlib.sha256((BASE/name).read_bytes()).hexdigest()
def emit(name,obj):
    b=(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode('utf8')
    p=BASE/name
    if p.exists():assert p.read_bytes()==b,name
    else:
        with p.open('xb') as f:f.write(b)
    print(name,len(b),sha(name))
def cpu():
    c=load('cohort.json');f=load('frontend.json')
    e=load('edges.json');r=load('real_edges.json');end=load('endpoint.json')
    assert c['script']==sha('cohort8.py') and f['program']==sha('frontend8.py')
    assert e['code']==r['utility']==sha('edges8.py') and r['digest']==sha('real_edges8.py')
    assert end['digest']==sha('endpoint8.py') and end['source']==f['panel']==r['source']==sha('cohort.json')
    assert e['right_padded']['before']['local']['events']==120
    assert e['right_padded']['after']['local']['maximum']<1e-5
    assert e['max_length']['before']['local']['events']==0
    assert c['totals']=={'kept':27,'both':5,'neither':3}
    assert c['table']['split1']==dict(any=1,V51=1,R07=1,n=1)
    assert c['table']['mel0']==c['table']['encoder0']==dict(any=32,V51=21,R07=26,n=103)
    assert sum(v[-1] for v in f['cells'])==103
    assert sum(v[-1] for v in f['cells'] if v[2] or v[3])==32
    assert f['table']['mel16latest_only']==f['table']['mel32latest_only']==dict(n=67,any=19,v51=14,r07=16)
    assert all(f['table'][k+'1']['n']==103 for k in ['same_reflection','same_reverse_order','same_zero_neighbor'])
    cases={v['code']:v for v in c['cases']}
    assert len(cases)==16 and set(cases)==set(r['cases'])==set(f['cases'])
    for k,v in cases.items():
        elem=f['cases'][k]
        assert elem['copy16']['rows']==0 and elem['copies_all_same'] and elem['peer_content_invariant']
        assert v['early']['padded']==(r['cases'][k]['right_padding']>0)
        assert all(elem[x]==v['early'][x] for x in ['V51','R07'])
        assert not v['early']['split'] and v['batch_n']==16
    agg={}
    for condition in ['actual_width','equal_width','longer_peer']:
        t={}
        for status in ['before','after']:
            rows=[v[condition][status] for v in r['cases'].values()]
            t[status]={k:dict(n_above_1e_5=sum(v[k]>1e-5 for v in rows),max=max(v[k] for v in rows))
                       for k in ('local','local_target','frames','earlier','audio','audio_target','at','at_target','ct','ct_target','loc')}
            for name in ['audio_words','at_words','ct_words']:
                t[status][name]=sum(v[name] for v in rows)
        assert t['before']['earlier']['max']<1e-5
        assert all(t['after'][k]['max']<1e-5 for k in ('local','ct','loc','at','audio'))
        agg[condition]=t
    assert agg['actual_width']['before']['local']['n_above_1e_5']==8
    assert agg['equal_width']['before']['local']['n_above_1e_5']==0
    assert agg['longer_peer']['before']['local']['n_above_1e_5']==16
    assert all(not any(v['after'].values()) for v in end['panels'].values())
    assert end['panels']['real']['before']['mel_bf16']==10
    return cases,dict(real_edges=agg,processor=end['panels'],cohort=c['table'],front=f['table'])
def classify(d):
    if d['same_tokens']:
        assert 'first' not in d
        return 'same'
    first=d['first']
    routes=[x['route'] for x in first['traces']]
    if not routes[0]:
        assert not first['before_same']
        return 'base'
    take=[x['take'] for x in routes]
    if first['before_same']:
        assert any(take)
        return 'switch_gate' if take[0]!=take[1] else 'switch_choice'
    return 'base_and_route' if any(take) else 'base'
def state(score):
    if score['matches_single']:return '=' if score['matches_batch'] else 'S'
    if score['matches_batch']:return 'B'
    return 'X'
def position(d):
    if not d['mel']['same']:return 'mel'
    if not d['voice']['same']:return 'audio'
    if not d['decoder_input']['same']:return 'input'
    if not d['position']:return 'positions'
    for k,l in zip(['1','8','16','last'],d['prefill_layers']):
        if not l['same']:return 'decoder_'+k
    if not d['same_first_hidden']:return 'later_hidden'
    if not d['same_all_logits']:return 'head'
    return 'none'
def gpu(cases):
    f=load('frontend.json')['cases']
    report=load('mechanism.json')
    assert report['cohort']==sha('cohort.json') and report['digest']==sha('mechanism8.py')
    assert len(report['cases'])==16 and {z['code'] for z in report['cases']}==set(cases)
    record={};calls=0
    variants={};summary={}
    for z in report['cases']:
        code=z['code'];set_name=code[0];old=cases[code]
        assert z['sha']==report['digest']
        assert old['result']==z['result'] and old['word']==z['word']
        p=z['primary'];assert p==('R07' if code[1] in '578' else 'V51')
        assert z['R07']['batch']['term'] and not z['V51']['batch']['term']
        assert z['V51']['single']['term']==(z['result']=='both')
        assert z['R07']['single']['term']==(z['result']!='neither')
        result=dict(primary=p,word=z['word'],result=z['result'])
        for mode in ['R07','V51']:
            row=z[mode];d=row['diff'];calls+=2
            assert row['matched_previous']==[True,True]
            assert d['mel']['frames']==f[code]['mel16']['rows']
            assert d['same_text']!=old['early'][mode]
            assert d['padding'][0]==0
            assert d['padding'][1]>0 if old['early']['padded'] else d['padding'][1]==0
            result[mode]=dict(first_token=d.get('first',{}).get('step'),kind=classify(d),
                              same_text=d['same_text'],first_observed_difference=position(d))
        def variant(name,score,d):
            nonlocal calls
            first=d.get('first',{})
            trac=first.get('traces',[])
            v=dict(term=score['term'],term_flip=score['term']!=z[p]['single']['term'],text=state(score),
                position_same=d['position'],mel_same=d['mel']['same'],audio_same=d['voice']['same'],
                decoder_input_same=d['decoder_input']['same'],prefill_1_same=d['prefill_layers'][0]['same'],
                hidden_same=d['same_first_hidden'],logits_same=d['same_all_logits'],
                kind=classify(d),first_difference=position(d),step=first.get('step'),
                raw_top_gap=[q['top_gap'] for q in trac],pair_bf16=[q['pair_bf16'] for q in trac],
                pair_linear64=[q['pair_linear64'] for q in trac],take_steps=score['take_steps'],target_steps=score['target_steps'])
            if 'side' in d:
                v.update(local_delta=d['side']['local']['maximum'],earlier_delta=d['side']['earlier']['maximum'],
                         ct_delta=d['side']['ct']['maximum'],speech_same=d['side']['speech']['same'])
            key=set_name+'_'+name
            variants.setdefault(key,[]).append(v)
            return v
        result['batch']=variant('batch',z[p]['batch'],z[p]['diff'])
        for name,b in z[p]['variants'].items():
            calls+=1
            result[name]=variant(name,b['score'],b['diff'])
        assert all(k in result for k in ['repeat','copies','copies_fixed'])
        if set_name=='D':
            assert all(k in result for k in ['same_shapes_new_peers','batch_fixed_mel','batch_fixed_encoder','single_batch_encoder'])
            if p=='R07':assert all(k in result for k in ['batch_fixed_both','single_batch_both'])
        record[code]=result
    for key,vs in variants.items():
        a=dict(n=len(vs),kind=Counter(r['kind'] for r in vs),text=Counter(r['text'] for r in vs),
             first_difference=Counter(r['first_difference'] for r in vs))
        for k in ['position_same','mel_same','audio_same','decoder_input_same','prefill_1_same','hidden_same','logits_same','term_flip']:
            a[k]=sum(r[k] for r in vs)
        summary[key]=a
    return dict(trace=record,summary=summary,calls=calls,hash=sha('mechanism.json'),env=report['env'])
def main():
    a=argparse.ArgumentParser();a.add_argument('--cpu-only',action='store_true');args=a.parse_args()
    if not __debug__:raise RuntimeError('Run Python without -O')
    c,agg=cpu()
    emit('cpu_summary.json',agg)
    if not args.cpu_only:emit('gpu_summary.json',gpu(c))
if __name__=='__main__':main()
