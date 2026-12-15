"""Audit R08 training data at the actual adapt.read_data interface. CPU only, aggregate output.
Run in tt_asr_R01 with env.sh active, CUDA_VISIBLE_DEVICES="" and python -uB.
No checkpoints, model predictions or raw private content are logged."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path('R08/panel').resolve()))
sys.path.insert(0,str(Path('.').resolve()))
from group8 import *
from aliases8 import raw_norm
import argparse,traceback,unicodedata
from collections import Counter,defaultdict
import adapt
def parse8():
    files={'adapt.py':'582eb99ce38ac53941bc7b3ed71a0274381f94f18f32bb3408498dc83af59e9a',
           'R08/core/native8.py':'3e93394463699b69484d6898931b258f6d16798138f4255b704bb4e2726b885b',
           'R08/core/cleantrain8.py':'00f4903317e7375aaae32169a94b7189ab74a47bb804177ea44f133ed6ae0080',
           'R08/sets/cleantrain.ids':'d5cb5dbee1204031820384d6e2e6d7abd492f47ff713a86513d5bacc31b436ea',
           'R08/sets/cleandev.ids':'f0bf14245180525618b8d150716e5b8cf71f7f8d8ee849ba8519f4bff9dd5556',
           'R08/panel/seal8.sha256':'55c25bbf584e8268876d0b409f34c012946f88a68e90399342330a7e86e3da02'}
    assert all(sha(Path(p))==v for p,v in files.items())
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    args=argparse.Namespace(train_ids='R08/sets/cleantrain.ids',val_ids='R08/sets/cleandev.ids',allow_110=True,sources=None,text_cap=0,seed=8812)
    sets,raw=adapt.read_data(args)
    words={'factory':SOLO}
    for p in ('cold','coldold'):words[p]={z['word'] for z in rows(Path('R07/panel')/(p+'.refs.jsonl'))}
    mask=set.union(*words.values())
    for p in ('core','cut','reserve'):words[p]={z['word'] for z in rows(ROOT8/(p+'.evidence.jsonl'))}
    assert list(map(len,words.values()))==[64,10,4,53,96,48] and len(set.union(*words.values()))==275
    learned=[z for z in rows(Path('R06/learn.jsonl')) if z['id'] not in (93063,98279,82597)]
    aug=rows(ROOT8/'augment.jsonl')
    retained=[z for z in learned+aug if z['ref'] and not any(w in z['ref'] for w in mask)]
    expected={z['id']:z for z in retained}
    assert len(expected)==len(retained)==55801
    assert h(''.join(str(z['id'])+'\n' for z in retained))=='be31397980ea27bcb83160a3930037a17a69efa9fb0e58396bf0e2d8f1270232'
    assert set(expected)=={z[0] for z in sets['train']}
    assert list(sorted(expected))==[z[0] for z in sets['train']]
    assert set(expected)<={int(z) for z in open('runs/R02_audit/train.ids')}
    dev={int(z['id'][1:]):z for z in rows(Path('R08/sets/practice.jsonl'))}
    assert set(dev)=={z[0] for z in sets['validation']} and len(dev)==615
    act=sets['train'];val=sets['validation']
    assert not {r[2] for r in act}&{r[2] for r in val}
    return expected,learned,aug,dev,act,val,raw,words
def tally(seq,words):
    seq=list(seq);txt='\n'.join(seq)
    return {k:dict(terms=sum(w in txt for w in v),times=sum(txt.count(w) for w in v)) for k,v in words.items()}
def review():
    expected,learned,aug,dev,act,val,raw,words=parse8()
    legacy={z['id'] for z in learned}
    result={'reread':raw,'sizes':dict(learn=len(learned),extended=len(aug),validation=len(val),training=len(act))}
    result['omit']={'legacy':len(legacy-set(expected)),'extended':sum(z['id'] not in expected for z in aug),
                    'factory_only':sum(z['ref'] in SOLO and z['id'] not in expected for z in learned),
                    'all_records':len(rows(Path('R06/learn.jsonl')))}
    compare=defaultdict(Counter)
    for i,k,path,txt in act:
        z=expected[i]
        a=z['text'];b=a.split('<asr_text>')[-1]
        stats=dict(n=1,raw_chars=len(txt),ref_chars=len(z['ref']),path_mismatch=int(path!=z['audio']),
                   source_mismatch=int(k!=z['src']),body_mismatch=int(txt!=a),trimmed_mismatch=int(txt.strip()!=a.strip()),
                   posttag_mismatch=int(txt.strip()!=b.strip()),normalized_mismatch=int(norm(txt)!=z['ref']),
                   aggressive_mismatch=int(raw_norm(txt)!=z['ref']),adapt_norm_mismatch=int(adapt.norm(txt)!=z['ref']),
                   has_outer_space=int(txt.strip()!=txt),has_markup=int(bool(re.search(r'\[[^\]]*\]|<[^>]*>',txt))),
                   nfkc_changed=int(unicodedata.normalize('NFKC',txt)!=txt),body_ref_mismatch=int(txt!=z['ref']))
        for name in ('all','legacy' if i in legacy else 'augment'):compare[name].update(stats)
    result['compare']=compare
    result['dev']=dict(n=len(val),path_mismatch=sum(path!=dev[i]['audio'] for i,k,path,txt in val),
                       ref_mismatch=sum(norm(txt)!=dev[i]['ref'] for i,k,path,txt in val))
    result['exposure']={
        'body':tally((txt for i,k,path,txt in act),words),
        'ref':tally((z['ref'] for z in expected.values()),words),
        'score_norm':tally((norm(txt) for i,k,path,txt in act),words),
        'adapt_norm':tally((adapt.norm(txt) for i,k,path,txt in act),words),
        'nfkc_punctuation':tally((raw_norm(txt) for i,k,path,txt in act),words),
        'rawlearn':tally((raw_norm(z['text']) for z in learned),words),
        'rawaugment':tally((raw_norm(z['text']) for z in aug),words),
        'dev':tally((raw_norm(txt) for i,k,path,txt in val),words),
        'R06_dev':tally((z['ref'] for z in rows(Path('R06/panel/dev.gold.jsonl'))),words),
        'R08_practice_source':tally((z['ref'] for z in rows(Path('R08/sets/source.jsonl'))),words)}
    content=Counter(norm(txt) for i,k,path,txt in act)
    pcm=Counter(z['sha'] for z in expected.values())
    result['reuse']={'text_unique':len(content),'max_text':max(content.values()),'pcm_unique':len(pcm),'max_pcm':max(pcm.values()),
                     'ge2':sum(n>=2 for n in content.values()),'ge5':sum(n>=5 for n in content.values()),'ge10':sum(n>=10 for n in content.values()),
                     'isolated':sum(len(z['ref'])<=3 for z in expected.values()),'isolated_kind_word':sum(z['kind']=='word' for z in expected.values())}
    adapt.DUR={r[0]:r[2] for r in adapt.read_obj(Path('runs/R02_audit/train_private.json'))}
    adapt.FIXED_SIZE=32
    result['schedule']={}
    for step in [550,1100,1650,1744,2200,2750,3300]:
        batch=adapt.sample_at(act,0,step*32,8812,{})
        c=Counter(r[0] for r in batch)
        assert set(c)<=set(expected)
        result['schedule'][step]=dict(samples=len(batch),unique=len(c),unseen=len(expected)-len(c),once=sum(v==1 for v in c.values()),
                                     twice=sum(v==2 for v in c.values()),max=max(c.values()),ids_digest=h(''.join(str(r[0])+'\n' for r in batch)))
    print('[ADAPT8]',json.dumps(result,sort_keys=True,ensure_ascii=False),flush=True)
    return act,expected
def wave(act,expected):
    stats=Counter()
    for j,row in enumerate(act,1):
        x=adapt.read_audio(row)
        z=expected[row[0]]
        fp=hashlib.sha256(str((16000,(len(x),1))).encode()+x.tobytes()).hexdigest()
        stats.update(records=1,frames=len(x),sha_difference=fp!=z['sha'],duration_diff=abs(len(x)/16000-z['sec'])>.003)
        if j%20000==0:print('[CHECK]',j,flush=True)
    print('[WAVE8]',json.dumps(stats,sort_keys=True))
if __name__=='__main__':
    try:
        a,e=review()
        if '--wave' in sys.argv:wave(a,e)
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
