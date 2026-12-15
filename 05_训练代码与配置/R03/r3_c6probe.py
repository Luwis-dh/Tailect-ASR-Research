"""C6 training-only signal gate and paired schedule primitives. No optimizer or decoding."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path as P
import random
import socket
import sys
import time
from collections import Counter
from types import SimpleNamespace
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
import torch.nn.functional as F
for folder in (P(__file__).resolve().parent.parent/'R02',
               P(__file__).resolve().parents[2]/'03_子Agent研究成果'):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))
import r3_train as e
import r3_censor_audit as ca
a,rp=e.a,e.rp

SEED=37061
STEPS,N,BS=512,512,32
EOS=151645
ROOT=a.ROOT/'tt_asr_R01'
OUT=P('runs/R03_C6check')
PARENT='R03_E3'
SIGNATURE='89f0f5606df650d849dd1d9b38051d61d3dd1eb319aaaa567c9d65d52c2a8486'
PARENT_SHA='15227c5094105b10f36acb3f2f99965661c4cd7ecaed115858f8dd4c0f7c7bfb'
META_SHA='92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8'
ALLOW_SHA='0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188'
MODES=('identical','jitter','equal_total','different_audio')
GROUPS=('body','body_without_stop','first','end','masked_end')


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def stamp(obj):
    return hashlib.sha256(a.encode(obj).encode('utf8')).hexdigest()


def bind(parent):
    """Pin the actual E3 step, even if a validation pointer changes later."""
    f=a.read_obj(parent.parent/'latest.json')
    ck=parent.parent/f['path']
    need(parent.name==PARENT and f['step']==1280 and f['verified_reload'] and
         f['signature']==SIGNATURE==stamp(parent.cfg) and
         ck.resolve().parent==(parent.parent/'checkpoints').resolve() and
         a.read_obj(ck/'checksums.json')==f['hashes'],'parent_config')
    file=ck/'adapter.safetensors'
    need(a.sha(file)==PARENT_SHA==f['hashes'][file.name] and
         parent.cfg['data']['root_adapter']==e.C1 and parent.cfg['data']['parent']=='R02_C1',
         'parent_file')
    with a.safe_open(str(file),framework='pt',device='cpu') as weights:
        info=weights.metadata()
        need(info['signature']==SIGNATURE and info['step']=='1280' and len(weights.keys())==336 and
             info['format']=='R03-expanded-scale2' and info['base_sha256']==stamp(parent.cfg['base']),
             'parent_weights')
    parent.pointer=f
    parent.ckpt=file


def training_only():
    audit=P('runs/R02_audit')
    for p,h in [(audit/'train.ids',ALLOW_SHA),(audit/'train_private.json',META_SHA),
                (a.DATA/'train.jsonl',e.TRAIN_SHA)]:
        need(p.resolve(strict=True)==p.absolute() and a.sha(p)==h,'training_binding')
    ids=a.read_ids(audit/'train.ids')
    md=a.read_obj(audit/'train_private.json')
    need(len(ids)==125609 and len(md)==129270,'train_counts')
    rows={}
    with (a.DATA/'train.jsonl').open('rb') as handle:
        for i,line in enumerate(handle,1):
            if i not in ids:
                continue
            d=json.loads(line)
            source=a.source(d['audio'])
            text=d['text']
            need(d.get('split','train')=='train' and text.startswith(a.TAG) and
                 text.count('<asr_text>')==1 and '<|' not in text and text[len(a.TAG):].strip() and
                 md[i-1][0]==i and md[i-1][1]==source,'row_binding')
            rows[i]=(i,source,d['audio'],text[len(a.TAG):])
    need(i==len(md) and set(rows)==ids,'authorized_rows')
    return rows,md


def censored(rows):
    return {i for i,r in rows.items() if r[1]=='luyin' and len(r[3].strip())==20 and
            not ca.end(r[3].strip())}


def pads(i):
    rng=random.Random(SEED+int(i)*4919)
    k=rng.randrange(4)
    return (0 if k==1 else rng.randint(1,6400),0 if k==0 else rng.randint(1,4096))


def padded(x,left,right):
    y=np.pad(x,(left,right))
    need(y.dtype==x.dtype and 0<len(x)<=len(y)<=480000 and np.isfinite(y).all() and
         np.array_equal(x,y[left:left+len(x)]) and not y[:left].any() and
         not y[left+len(x):].any(),'complete_wave')
    return y


def partition(rows,md):
    elig=[i for i in sorted(rows) if 0<md[i-1][2]<=29.25]
    random.Random(SEED+1).shuffle(elig)
    probe,updates=elig[:N],elig[N:N+STEPS*(BS//2)]
    need(len(probe)==N and len(updates)==STEPS*16 and not set(probe)&set(updates),'partition')
    return probe,updates


def schedule(ids):
    n=2*len(ids)
    need(n%BS==0 and len(set(ids))==len(ids),'schedule_size')
    order=list(range(n))
    random.Random(SEED).shuffle(order)
    plan=[None]*n
    for j,i in enumerate(ids):
        for view,kind in enumerate(('original','jitter')):
            plan[order[2*j+view]]=[kind,[i],[],100,0,0]
    return plan


def replay(plan,rows,md):
    data=[(-j-1,rows[u[1][0]][1],u,rp.assemble(u,rows)) for j,u in enumerate(plan)]
    previous=getattr(a,'DUR',None),getattr(a,'FIXED_SIZE',None)
    try:
        a.DUR={r[0]:rp.duration(r[2],md) for r in data}
        a.FIXED_SIZE=BS
        actual=a.sample_at(data,0,len(data),SEED,{})
        need(len({r[0] for r in actual})==len(data),'permutation')
        for j in range(0,len(actual),2):
            left,right=actual[j:j+2]
            need(left[2][0]=='original' and right[2][0]=='jitter' and
                 left[2][1:]==right[2][1:] and left[3]==right[3],'paired_replay')
        for j in (0,2*BS,len(data)//2,len(data)-BS):
            need(a.sample_at(data,j,BS,SEED,{})==actual[j:j+BS],'seek')
    finally:
        a.DUR,a.FIXED_SIZE=previous
    return actual


def wrong_ids(probe,md):
    # One directional mismatch per probe, nearest original duration, different normalized draft.
    def sec(i):return md[i-1][2]
    def key(i):return md[i-1][4]
    return {i:min((j for j in probe if i!=j and key(i)!=key(j)),
                  key=lambda j:(abs(sec(i)-sec(j)),j)) for i in probe}


def design(rows,md):
    probe,updates=partition(rows,md)
    bad=censored(rows)
    wrong=wrong_ids(probe,md)
    train=schedule(updates)
    diagnostic=schedule(probe)
    t=replay(train,rows,md)
    d=replay(diagnostic,rows,md)
    text={md[i-1][4] for i in updates}
    cfg=dict(seed=SEED,steps=STEPS,training_rows=len(rows),probe_pairs=len(probe),
        planned_update_pairs=len(updates),diagnostic_ids_also_in_updates=len(set(probe)&set(updates)),
        diagnostic_text_also_in_updates=sum(md[i-1][4] in text for i in probe),
        withheld_stops=dict(all=len(bad),probe=len(bad&set(probe)),updates=len(bad&set(updates))),
        different_audio_duration_mae=sum(abs(md[i-1][2]-md[wrong[i]-1][2]) for i in probe)/len(probe),
        different_audio_distinct=len(set(wrong.values())),
        schedule_sha=hashlib.sha256(json.dumps(train,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
        order_sha=stamp([r[0] for r in t]),diagnostic_sha=stamp(diagnostic),
        probe_order_sha=stamp([r[0] for r in d]),different_audio_sha=stamp(sorted(wrong.items())),
        pads_sha=stamp([pads(i) for i in probe+updates]))
    return cfg,d,wrong,bad


def readout(model,batch,labels,eos=EOS):
    # The head hook reads the *preceding* hidden state for each target. Rows remain interleaved.
    need(len(labels)%2==0 and torch.equal(labels[::2],labels[1::2]),'target_pairs')
    active=labels[:,1:]!=-100
    counts=active.sum(1).tolist()
    need(min(counts)>=2 and (labels[:,-1]==eos).all().item(),'targets')
    left=[]
    cursor=0
    for n in counts[::2]:
        left.extend(range(cursor,cursor+n))
        cursor+=2*n
    il=torch.tensor(left,device=labels.device,dtype=torch.long)
    ir=il+torch.repeat_interleave(torch.tensor(counts[::2],device=labels.device),
                                  torch.tensor(counts[::2],device=labels.device),output_size=len(left))
    target=labels[:,1:][active]
    need(torch.equal(target[il],target[ir]) and len(target)==cursor,'coordinates')
    hook=model.lm_head.register_forward_pre_hook(lambda layer,args:(args[0][:,:-1][active],))
    try:
        logits=model(**batch,use_cache=False).logits
    finally:
        hook.remove()
    need(logits.ndim==2 and len(logits)==len(target),'head')
    return logits,il,ir,target[il],counts[::2]


def js_pair(l,r):
    # l and r are normalized log probabilities, with finite entries.
    m=torch.logaddexp(l,r)-math.log(2.)
    return ((l.exp()*(l-m)).sum(-1)+(r.exp()*(r-m)).sum(-1))*.5


def js_logits(x,y):
    """Reusable exact full-vocabulary JS, gradients for both branches."""
    return js_pair(F.log_softmax(x.float(),dim=-1),F.log_softmax(y.float(),dim=-1))


def decode_stats(logits,il,ir,target,lengths,mask,eos=EOS,chunk=16):
    need(len(lengths)==len(mask) and sum(lengths)==len(il)==len(ir)==len(target),'metric_size')
    values=[]
    for s in range(0,len(target),chunk):
        ix=slice(s,s+chunk)
        x=logits[il[ix]].float()
        y=logits[ir[ix]].float()
        tgt=target[ix]
        def summarize(x,y):
            u=F.log_softmax(x,dim=-1)
            v=F.log_softmax(y,dim=-1)
            a1=u.argmax(-1)
            a2=v.argmax(-1)
            return torch.stack([js_pair(u,v), (a1!=a2).float(),
                 -u.gather(1,tgt[:,None])[:,0],-v.gather(1,tgt[:,None])[:,0],
                 (a1==tgt).float(),(a2==tgt).float(),
                 ((a1==eos)!=(a2==eos)).float()],dim=-1)
        raw=summarize(x,y)
        # This second pass measures non-EOS alternatives only. Discard true EOS rows below.
        x[:,eos]=-1e9
        y[:,eos]=-1e9
        values.append(torch.stack([raw,summarize(x,y)],dim=1))
    z=torch.cat(values).cpu().double().numpy()
    need(np.isfinite(z).all() and z[:,:,0].min()>-2e-5 and z[:,:,0].max()<=math.log(2)+2e-5,
         'js_bound')
    z[:,:,0]=np.clip(z[:,:,0],0,math.log(2.))
    ends=np.cumsum(lengths)-1
    begin=np.r_[0,ends[:-1]+1]
    body=np.ones(len(z),dtype=bool)
    body[ends]=False
    mask=np.asarray(mask,dtype=bool)
    need(np.array_equal(target.cpu().numpy()!=eos,body),'unexpected_eos')
    result={}
    for key,ix,plane in [('body',body,0),('body_without_stop',body,1),('first',begin,0),
                         ('end',ends[~mask],0),('masked_end',ends[mask],0)]:
        q=z[ix,plane]
        any_flip=int(np.count_nonzero(q[:,1]))
        if key in ('body','body_without_stop'):
            any_flip=sum(int(z[i:j,plane,1].any()) for i,j in zip(begin,ends))
        result[key]=[len(q),any_flip,*q.sum(0).tolist()]
    return result


def empty():
    return {mode:{k:[0.]*9 for k in GROUPS} for mode in MODES}


def add(dst,values):
    for k in GROUPS:
        dst[k]=[u+v for u,v in zip(dst[k],values[k],strict=True)]


def report(totals):
    out={}
    for mode,d in totals.items():
        result={}
        for k,(n,flips,js,top,nll0,nll1,ok0,ok1,stop) in d.items():
            result[k]=dict(n=int(n),pairs_any_flip=int(flips),changed_tokens=int(top))
            if n:
                result[k].update(js=js/n,top_changed=top/n,nll_left=nll0/n,nll_right=nll1/n,
                        nll_delta=(nll1-nll0)/n,accuracy_left=ok0/n,accuracy_right=ok1/n,
                        stop_flip=int(stop))
        out[mode]=result
    return out


def gate(s):
    checks={}
    for k in ('body','body_without_stop'):
        repeated=s['identical'][k]
        jitter=s['jitter'][k]
        need(repeated['n']==jitter['n']>0,'comparison')
        for measure,floor in [('js',.003),('top_changed',.005)]:
            checks[k+'_'+measure]=jitter[measure]>=floor and jitter[measure]>=3*repeated[measure]
    return checks


def waves(mode,group,store):
    values={}
    for left,right in zip(group[::2],group[1::2],strict=True):
        i=left[2][1][0]
        need(left[2][0]=='original' and right[2][0]=='jitter' and right[2][1]==[i] and
             left[3]==right[3],'split')
        x,other=store[i]
        h,t=pads(i)
        if mode=='identical':
            u,v=x,x.copy()
        elif mode=='jitter':
            u,v=x,padded(x,h,t)
        elif mode=='equal_total':
            u,v=padded(x,0,h+t),padded(x,h+t,0)
        else:
            need(mode=='different_audio','unknown_view')
            u,v=x,other
        values[left[0]],values[right[0]]=u,v
    return values


@torch.no_grad()
def observe(w,mode,group,store,bad):
    wave=waves(mode,group,store)
    original=a.read_audio
    a.read_audio=lambda r:wave[r[0]]
    try:
        batch,labels,_=a.collate(w,group,'Tiantai','cuda',torch.bfloat16)
    finally:
        a.read_audio=original
    z=readout(w.model.thinker,batch,labels)
    return decode_stats(*z,[r[2][1][0] in bad for r in group[::2]])


def trial(w,chunk,store,bad):
    # Rerun every view at the same smaller microbatch if any one ran out of memory.
    try:
        return {m:observe(w,m,chunk,store,bad) for m in MODES},len(chunk)
    except torch.cuda.OutOfMemoryError:
        if len(chunk)==2:
            raise
    torch.cuda.empty_cache()
    mid=len(chunk)//2
    need(mid%2==0,'paired_oom')
    x,n=trial(w,chunk[:mid],store,bad)
    y,q=trial(w,chunk[mid:],store,bad)
    for mode in MODES:
        add(x[mode],y[mode])
    return x,min(n,q)


def load_model(study):
    from qwen_asr import Qwen3ASRModel
    files={p.name for p in a.BASE.iterdir() if p.suffix in ('.safetensors','.json','.txt')}
    need(files==set(study.cfg['base']) and all(a.sha(a.BASE/name)==h for name,h in study.cfg['base'].items()),
         'raw_weights')
    w=Qwen3ASRModel.from_pretrained(str(a.BASE),dtype=torch.bfloat16,device_map='cuda:0',
          local_files_only=True,attn_implementation='flash_attention_2')
    a.fast_audio(w)
    params=study.attach(w,16,28)
    need(len(params)==336,'capacity')
    w.model.requires_grad_(False).eval()
    return w


def run():
    import fcntl
    need(P.cwd().resolve()==ROOT and OUT.absolute()==OUT.resolve() and
         socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c','target')
    need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'gpu')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,mode=0o700)
    lock=(OUT/'.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    study=e.Study('ce',PARENT,SEED)
    bind(study)
    rows,md=training_only()
    cfg,diagnostic,wrong,bad=design(rows,md)
    need(len(bad)==281 and len(diagnostic)==N*2,'population')
    signature=dict(schema='C6-probe-1',probe=a.sha(__file__),study=a.sha(e.__file__),
         adapt=a.sha(a.__file__),planner=a.sha(rp.__file__),predicate=a.sha(ca.__file__),
         allow=ALLOW_SHA,train=e.TRAIN_SHA,metadata=META_SHA,parent=PARENT_SHA,
         parent_signature=SIGNATURE,design=cfg,torch=str(torch.__version__),
         gpu=torch.cuda.get_device_name(0),micro_pairs=4)
    fp=OUT/'binding.json'
    if fp.exists():
        need(a.read_obj(fp)==signature,'binding')
    else:
        a.atomic(fp,signature)
    progress=OUT/'progress.json'
    result=OUT/'summary.json'
    if result.exists():
        z=a.read_obj(result)
        need(z['binding']==signature and z['completed_pairs']==N and z['checks']==gate(z['metrics']),
             'prior_summary')
        print('[C6 cached]',a.encode(z['checks']),flush=True)
        return
    step=0
    previous=0.
    totals=empty()
    smallest=8
    if progress.exists():
        p=a.read_obj(progress)
        need(p['binding']==stamp(signature) and p['checksum']==stamp(p['totals']),'recovery')
        totals,step,previous,smallest=p['totals'],p['completed_pairs'],p['seconds'],p['smallest_rows']
        need(0<=step<=N and step%16==0 and all(totals[m]['first'][0]==step for m in MODES),
             'cursor')
    print('[C6 design]',a.encode(cfg),'resume',step,flush=True)
    w=load_model(study) if step<N else None
    for k in range(step,N,BS//2):
        block=diagnostic[2*k:2*k+BS]
        for j in range(0,len(block),8):
            group=block[j:j+8]
            store={}
            for row in group[::2]:
                i=row[2][1][0]
                store[i]=(a.read_audio(rows[i]),a.read_audio(rows[wrong[i]]))
            partial,n=trial(w,group,store,bad)
            smallest=min(smallest,n)
            for m in MODES:
                add(totals[m],partial[m])
        done=k+BS//2
        seconds=previous+time.monotonic()-start
        a.atomic(progress,dict(binding=stamp(signature),completed_pairs=done,checksum=stamp(totals),
                  seconds=seconds,totals=totals,smallest_rows=smallest))
        if done%64==0:
            print('[C6]',done,N,round(seconds,2),'seconds',flush=True)
    metrics=report(totals)
    for mode in MODES:
        d=metrics[mode]
        need(d['first']['n']==N and d['end']['n']+d['masked_end']['n']==N and
             d['body']['n']==d['body_without_stop']['n']==metrics['identical']['body']['n'],
             'counts')
    checks=gate(metrics)
    z=dict(binding=signature,metrics=metrics,checks=checks,training_signal_pass=all(checks.values()),
       completed_pairs=N,seconds=previous+time.monotonic()-start,smallest_rows=smallest,
       peak_allocated_mib_last_session=round(torch.cuda.max_memory_allocated()/2**20),
       note='Training-only teacher forcing. Requires separate E3 stability and quality checks. No optimization.')
    a.atomic(result,z)
    print('[C6 gate]',a.encode(checks),a.encode(metrics['jitter']['body']),flush=True)


def selftest():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rows={}
    md=[]
    for i in range(1,10123):
        sentence='示例'+str(i%2025)
        rows[i]=(i,'magic',None,sentence)
        md.append([i,'magic',.3+(i%41)*.66,None,sentence])
    cfg,d,wrong,bad=design(rows,md)
    need(cfg==json.loads(a.encode(design(rows,md)[0])) and not bad and len(wrong)==512 and
         all(md[i-1][4]!=md[j-1][4] for i,j in wrong.items()),'replay')
    group=d[:8]
    store={r[2][1][0]:(np.arange(33,dtype=np.float32),np.arange(32,dtype=np.float32)) for r in group[::2]}
    for mode in MODES:
        wave=waves(mode,group,store)
        for l,r in zip(group[::2],group[1::2]):
            x=wave[l[0]]
            y=wave[r[0]]
            need(len(x)==len(y) if mode in ('identical','equal_total') else len(x)!=len(y),'length')
            need(np.array_equal(x,y)==(mode=='identical'),'duplicate')
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head=torch.nn.Linear(7,19,bias=False)
            self.source=torch.nn.Parameter(torch.randn(4,7,7))
        def forward(self,use_cache):
            return SimpleNamespace(logits=self.lm_head(self.source))
    m=Model()
    labels=torch.tensor([[-100]*4+[1,9,18]]*2+[[-100]*5+[3,18]]*2)
    z,il,ir,target,lens=readout(m,{},labels,eos=18)
    expected=torch.cat([m.source[:2,3:6,:].reshape(-1,7),m.source[2:,4:6,:].reshape(-1,7)])
    need(torch.allclose(z,m.lm_head(expected)) and il.tolist()==[0,1,2,6,7] and
         ir.tolist()==[3,4,5,8,9] and lens==[3,2] and target.tolist()==[1,9,18,3,18] and
         not m.lm_head._forward_pre_hooks,'alignment')
    left=z[il]
    right=z[ir]
    js=js_logits(left,right)
    p=left.double().softmax(-1)
    q=right.double().softmax(-1)
    mix=.5*(p+q)
    ref=.5*((p*(p/mix).log()).sum(-1)+(q*(q/mix).log()).sum(-1))
    need(torch.allclose(ref.float(),js,atol=2e-6) and torch.allclose(js,js_logits(right,left),atol=2e-6),
         'js_value')
    gx=torch.autograd.grad(js.sum(),z,retain_graph=True)[0]
    gy=torch.autograd.grad(ref.sum(),z)[0]
    need(torch.allclose(gx,gy,atol=1e-6) and gx[il].abs().sum()>0 and gx[ir].abs().sum()>0,'gradient')
    with torch.no_grad():
        for mode in ('identical','different','stop_only'):
            output=z.clone()
            if mode!='different':
                output[ir]=output[il]
            if mode=='stop_only':
                output[ir,18]+=100.
            r=decode_stats(output,il,ir,target,lens,[True,False],eos=18,chunk=2)
            totals=empty()
            for k in MODES:
                add(totals[k],r)
            v=report(totals)['jitter']
            need(v['body']['n']==3 and v['first']['n']==2 and
                 v['end']['n']==v['masked_end']['n']==1,'denominator')
            if mode=='identical':
                need(v['body']['js']<1e-6 and v['body']['changed_tokens']==0,'exact')
                control=r
            if mode=='stop_only':
                need(v['body']['js']>.01 and v['body_without_stop']['js']<1e-6,'no_eos')
                totals['identical']=control
                yes=gate(report(totals))
                need(yes['body_js'] and not yes['body_without_stop_js'],'gate')
            need(totals==json.loads(a.encode(totals)),'serialization')
    bad_labels=labels.clone()
    bad_labels[0,-2]=2
    try:
        readout(m,{},bad_labels,eos=18)
    except ValueError as ex:
        need(str(ex)=='target_pairs','wrong_error')
    else:
        raise AssertionError('accepted_target_mismatch')
    print('[C6 PASS] full synthetic schedule, resume order, complete waves, causal labels, JS and gradients, no-EOS veto')


def main():
    ap=argparse.ArgumentParser()
    args=ap.add_mutually_exclusive_group(required=True)
    args.add_argument('--selftest',action='store_true')
    args.add_argument('--probe',action='store_true')
    cli=ap.parse_args()
    need(__debug__,'python_optimized')
    if cli.selftest:
        selftest()
    else:
        run()


if __name__=='__main__':
    raise SystemExit(main())
