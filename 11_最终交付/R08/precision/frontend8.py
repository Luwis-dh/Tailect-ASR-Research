"""CPU-only counterfactuals on the R07 fresh intervention subset.
Keep each target unchanged and alter the padding and/or the neighbours in its batch.
The STFT windows use the same packaged model settings as in the release.
"""
from cohort8 import ROOT,OLD,sha,save,read
from collections import Counter
import json,sys,time
sys.path.insert(0,str(OLD/'auto'))
import engine, torch, numpy as np, soundfile as sf
from transformers import WhisperFeatureExtractor
def comp(a,b):
    assert a.shape==b.shape
    u=(a!=b).any(0)
    return dict(rows=int(u.sum()),earlier=int(u[:-1].sum()),latest=bool(u[-1]),
             maximum=round(float((a.float()-b.float()).abs().max()),8))
def summary(part):
    return dict(n=len(part),v51=sum(p['V51'] for p in part),r07=sum(p['R07'] for p in part),
        any=sum(p['V51'] or p['R07'] for p in part))
def run():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2);tic=time.perf_counter()
    obs=read(OLD/'panel/fresh.inputs.jsonl')
    gold=read(OLD/'panel/fresh.gold.jsonl')
    assert len(obs)==len(gold)==1982 and all(r['source'] in {'magic','scene','douyin','luyin','ttrjs'} for r in gold)
    plan=json.load(open(ROOT/'detail.private.json'))
    for p,h in plan['files'].items():assert sha(p)==h
    active=json.load(open(OLD/'active.json'))['records']
    ix={g['id']:i for i,g in enumerate(gold)}
    changed={m:{ix[r['id']]:not r['same'] for r in active[m] if r['id'] in ix} for m in ('V51','R07')}
    assert len(changed['V51'])==103 and set(changed['V51'])==set(changed['R07'])
    order=plan['groups'];sel={z['idx']:z['code'] for z in plan['cases']}
    ff=WhisperFeatureExtractor.from_pretrained(OLD/'auto/model',local_files_only=True)
    assert ff.n_fft==400 and ff.hop_length==160 and ff.dither==0.
    def mel(x):
        z=ff(x,sampling_rate=16000,padding=True,return_attention_mask=True,truncation=False,return_tensors='pt')
        return [y[:,m.bool()] for y,m in zip(z.input_features,z.attention_mask)]
    groups=0;answers=[]
    for j in range(0,len(order),16):
        nums=order[j:j+16]
        if not set(nums)&set(changed['V51']):continue
        groups+=1
        full=[engine.read_audio(obs[i]['audio']) for i in nums]
        ok=[(k,x) for k,x in zip(nums,full) if not engine.silence_or_noise(x)]
        group=[x for k,x in ok]
        values=mel(group)
        rev=mel(list(reversed(group)))[::-1]
        for slot,(i,x) in enumerate(ok):
            if i not in changed['V51']:continue
            assert len(x)%160==0
            one=mel([x])[0]
            mixed=values[slot]
            assert mixed.shape==one.shape and len(x)//160==one.shape[1]
            zeros=np.zeros(max(map(len,group)),dtype='float32')
            alone=mel([x,zeros])[0]
            # Use the same total length as the batch, with only the final reflection of 
            # the single utterance restored. Only the first 200 reflected samples matter.
            n=len(x);ext=len(zeros)-n
            tail=np.pad(x,(0,ext),mode='reflect')
            if ext>201:tail[n+201:]=0
            reflected=mel([tail])[0][:,:one.size(1)]
            def comp16(a,b):return comp(a.bfloat16(),b.bfloat16())
            def masktest(a,b):return bool(torch.equal(a.bfloat16(),b.bfloat16()))
            r=dict(code=sel.get(i),V51=changed['V51'][i],R07=changed['R07'][i],
                   frames=len(x)//160,extended=ext>0,split=n>25*16000,
                   mel32=comp(one,mixed),mel16=comp16(one,mixed),
                   same_zero_neighbor=masktest(alone,mixed),same_reverse_order=masktest(rev[slot],mixed),
                   same_reflection=masktest(one,reflected))
            if i in sel:
                rep=mel([x]*len(group));r['copy16']=comp16(one,rep[slot]);r['copies_all_same']=all(masktest(rep[0],t) for t in rep)
                # Replace all other slots by a reversed version of themselves, never the target.
                changed_group=mel([t if a==slot else t[::-1].copy() for a,t in enumerate(group)])
                r['peer_content_invariant']=masktest(mixed,changed_group[slot])
            answers.append(r)
        if groups%16==0:print('[PROGRESS]',groups,len(answers),round(time.perf_counter()-tic,1))
    assert len(answers)==103 and sum(bool(q['code']) for q in answers)==16
    table={}
    for a in ['extended','same_zero_neighbor','same_reverse_order','same_reflection','mel16','mel32','split']:
        for v in [False,True]:
            rows=[r for r in answers if bool(r[a]['rows'] if a.startswith('mel') else r[a])==v]
            table[a+str(int(v))]=summary(rows)
    for key in ['mel32','mel16']:
        table[key+'earlier']=summary([r for r in answers if r[key]['earlier']])
        table[key+'latest']=summary([r for r in answers if r[key]['latest']])
        table[key+'latest_only']=summary([r for r in answers if r[key]['latest'] and not r[key]['earlier']])
        table[key+'maximum']=round(max(r[key]['maximum'] for r in answers),8)
    isolated={r['code']:r for r in answers if r['code']}
    matrix=Counter((int(r['extended']),int(bool(r['mel16']['rows'])),int(r['V51']),int(r['R07'])) for r in answers)
    stats=dict(table=table,cases=isolated,groups=groups,cell_legend=['extended','different_mel16','V51_changed','R07_changed'],
               cells=[[*k,v] for k,v in sorted(matrix.items())],program=sha(__file__),
               active=sha(OLD/'active.json'),panel=sha(ROOT/'cohort.json'),
               extractor=sha(sys.modules[WhisperFeatureExtractor.__module__].__file__),
               py=str(sys.version_info[:3]),torch=str(torch.__version__))
    print('[TABLE]',table)
    print('[CASES]',[(k,v['mel16']['rows'],v['same_reflection'],v['copy16']['rows']) for k,v in sorted(isolated.items())])
    save(ROOT/'frontend.json',stats)
    print('[DONE]',round(time.perf_counter()-tic,2))
if __name__=='__main__':run()
