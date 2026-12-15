"""E5. Same complete E4 input stream; transfer bounded CE coefficients within effective batches.
No DA01 development data, predictions, label edits, or extra waveform presentations.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path as P
import sys
import time

for folder in (P(__file__).resolve().parent.parent/'R02',
               P(__file__).resolve().parents[2]/'03_子Agent研究成果'):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))
import numpy as np
import torch
from torch.nn import functional as F
import r3_cover as cv

e, a, rp = cv.e, cv.a, cv.rp
A,B='110_audio','audio/110_audio'
ROOT=a.ROOT/'tt_asr_R01'
CHECK=P('runs/R03_E5check')
BASE=P('runs/R03_E4')
REFERENCE=P('runs/R03_E4check/summary.json')
ORDER_SHA='7fc6b6adc1afc67de776581135b9868421cc843c763364977c017275628a06e7'
META_SHA='92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8'
ALLOW_SHA='0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188'
SCORE_SHA='a10c10c5451fbcf712aa1a5171df6e1eecf12be473950c44eefe2a5607710982'
BS=32
STEPS=4000
SEED=37401
GROUPS=('A','B','other')


def need(ok,label):
    if not ok:
        raise ValueError(label)


def stamp(value):
    return hashlib.sha256(a.encode(value).encode('utf8')).hexdigest()


def bind(path, obj):
    clean=json.loads(a.encode(obj))
    if path.exists():
        need(not path.is_symlink() and a.read_obj(path)==clean,'binding_'+path.name)
    else:
        a.atomic(path,clean)


@dataclass(frozen=True,slots=True)
class Item:
    slot: int
    group: str
    raw_seconds: float
    duration: float
    padded: float
    chars: int
    tokens: int
    censored: bool=False


def eligible(u,v):
    # Identical duration bucket in the actual E4 sampler. Also match on time after padding.
    def close(x,y,floor,rate):
        return abs(x-y)<=max(floor,rate*min(x,y))
    return (int(u.duration*1.6)==int(v.duration*1.6) and
            close(u.padded,v.padded,.30,.22) and close(u.raw_seconds,v.raw_seconds,.30,.25)
            and close(u.chars,v.chars,3,.45) and close(u.tokens,v.tokens,2,.45))


def distance(u,v):
    return (abs(math.log(u.padded/v.padded)) + abs(math.log(u.raw_seconds/v.raw_seconds))
            + abs(math.log(u.tokens/v.tokens)) + abs(math.log(u.chars/v.chars)))


def flow(items):
    """Integer capacities in active target tokens, many-to-many only within the same step."""
    aa=[u for u in items if u.group=='A']
    bb=[v for v in items if v.group=='B']
    edges={v:sorted((distance(u,v),u.slot) for u in aa if eligible(u,v)) for v in bb}
    supply={u.slot:u.tokens for u in aa}
    transfers=[]
    for v in sorted(bb,key=lambda x:(len(edges[x]),x.slot)):
        available=v.tokens
        for _,i in edges[v]:
            n=min(supply[i],available)
            if n:
                transfers.append((i,v.slot,n))
                supply[i]-=n
                available-=n
            if not available:
                break
    return transfers


def weighted_stats(items,weight):
    def stats(seq):
        if not seq:
            return {}
        w=[weight[t.slot] for t in seq]
        q=math.fsum(w)
        cost=sum(t.tokens-int(t.censored) for t in seq)
        coef=math.fsum(r*(t.tokens-int(t.censored)) for r,t in zip(w,seq))
        result=dict(presentations=len(seq),effective_recordings=q,active_tokens=cost,coefficient=coef,
                    changed=sum(v!=1 for v in w),weight_min=min(w),weight_max=max(w),
                    effective_n=q*q/math.fsum(v*v for v in w))
        for name in ('raw_seconds','padded','chars','tokens'):
            total=math.fsum(getattr(t,name) for t in seq)
            wt=math.fsum(getattr(t,name)*v for v,t in zip(w,seq))
            result[name]=dict(unweighted=total,weighted=wt,mass_shift=wt/total-1,
                              mean_shift=wt*len(seq)/(total*q)-1)
        return result
    calls=[x for x in items if x.group!='other']
    bb=[x for x in calls if x.group=='B']
    z={k:stats([t for t in calls if t.group==k]) for k in ('A','B')}
    z['calls']=stats(calls)
    x=z['calls']
    y=z['B']
    z['b_share']=dict(actual=len(bb)/len(calls),effective=y['effective_recordings']/x['effective_recordings'],
                      token_before=y['active_tokens']/x['active_tokens'],token_after=y['coefficient']/x['coefficient'])
    z['all']=dict(presentations=len(items),physical_tokens=sum(t.tokens for t in items),
                  active_tokens=sum(t.tokens-int(t.censored) for t in items),
                  masked=sum(t.censored for t in items))
    return z


def design(items):
    need(len(items)%BS==0 and len({x.slot for x in items})==len(items),'ordered_units')
    totals=Counter(x.group for x in items)
    change=Counter()
    plan=[]
    for j in range(0,len(items),BS):
        block=items[j:j+BS]
        for u,v,n in flow(block):
            change[u]-=n
            change[v]+=n
            plan.append((u,v,n))
    # With w_B=1+lambda*d_B, w_A=1-lambda*d_A, solve 2*sum(w_B)=sum(w_A).
    # d_i=transferred_token_capacity_i / supervised_token_count_i.
    da=math.fsum(-change[t.slot]/t.tokens for t in items if t.group=='A')
    db=math.fsum(change[t.slot]/t.tokens for t in items if t.group=='B')
    desired=(totals['A']-2*totals['B'])/(da+2*db) if da+2*db else None
    rate=min(.60,max(0.,desired or 0.))
    weight={}
    for x in items:
        n=change[x.slot]
        need(abs(n)<=x.tokens and x.tokens>=2,'capacity')
        need(not n or (not x.censored and x.group==('A' if n<0 else 'B')), 'affected_source')
        # Store precisely the float32 factors used by F.cross_entropy(...).new_tensor.
        weight[x.slot]=float(np.float32(1+rate*n/x.tokens))
    summary=weighted_stats(items,weight)
    drift=[]
    checkpoints={}
    for j in range(0,len(items),BS):
        block=items[j:j+BS]
        need(sum(change[t.slot] for t in block)==0,'transfer_mass')
        residual=abs(math.fsum((weight[t.slot]-1)*t.tokens for t in block))
        drift.append(residual)
        if len(drift)%800==0:
            checkpoints[str(len(drift))]=weighted_stats(items[:j+BS],weight)
    z=summary['calls']
    checks=dict(reaches_target=(desired is not None and 0<desired<=.60 and
                                abs(summary['b_share']['effective']-1/3)<1e-7),
                b_contributors=summary['B']['changed']>=4000,
                total_weight_drift=abs(z['effective_recordings']/z['presentations']-1)<=.01,
                time_text_mass=all(abs(z[k]['mass_shift'])<=.02 for k in ('raw_seconds','padded','chars')),
                within_source_mean=all(abs(summary[g][k]['mean_shift'])<=.10
                    for g in ('A','B') for k in ('raw_seconds','padded','chars','tokens')),
                coefficient_mass=max(drift)<.0002)
    result=dict(summary=summary,steps=checkpoints,matched_edges=len(plan),rate_requested=desired,
                rate=rate,checks=checks,failed=[k for k,v in checks.items() if not v],
                float32_max_batch_drift=max(drift),transfer_sha=stamp(plan),
                weight_sha=stamp(sorted(weight.items())),order_sha=stamp([t.slot for t in items]))
    return weight,result


def verify_inputs():
    for f,h in [('runs/R02_audit/train.ids',ALLOW_SHA),('runs/R02_audit/train_private.json',META_SHA),
                (a.DATA/'train.jsonl',e.TRAIN_SHA),('runs/R03_signal/scores.jsonl',SCORE_SHA)]:
        q=P(f)
        need(q.resolve(strict=True)==q.absolute() and a.sha(q)==h,'train_binding')
    ref=a.read_obj(REFERENCE)
    need(ref['schedule']==ORDER_SHA and ref['units']==STEPS*BS and ref['unique']==125609 and
         ref['pointer']['step']==480 and ref['parent']=='R02_C1' and ref['root_adapter']==e.C1 and
         ref['scores']==SCORE_SHA and ref['untrusted_stop']==281 and ref['driver']==a.sha(e.__file__) and
         ref['extension']==a.sha(cv.__file__) and ref['schedule_code']==a.sha(rp.__file__) and
         all(a.sha(k)==v for k,v in ref['deps'].items()),'e4_reference')
    need(cv.SEED==SEED,'seed')
    return ref


def compile_plan(rows, meta, plan, censored, ref):
    from transformers import Qwen2TokenizerFast
    need(hashlib.sha256(json.dumps(plan,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
         ==ORDER_SHA,'schedule')
    need(len(rows)==STEPS*BS==len(plan) and len(censored)==281 and
         stamp(sorted(censored))==ref['mask_hash'],'unit_coverage')
    need(all(r[0]==-j-1 and r[2]==plan[j] for j,r in enumerate(rows)), 'index_binding')
    pads=[cv.edges(r[0],a.DUR[r[0]]) for r in rows]
    need(stamp(pads)==ref['pad_schedule'],'pads')
    need(sum(a.DUR[r[0]] for r in rows)/3600==ref['input_hours'],'planned_hours')
    tok=Qwen2TokenizerFast.from_pretrained(str(a.BASE),local_files_only=True)
    lengths={}
    for start in range(0,len(rows),512):
        group=rows[start:start+512]
        outputs=tok.backend_tokenizer.encode_batch([r[3] for r in group],add_special_tokens=False)
        for row,out in zip(group,outputs,strict=True):
            need(len(out.ids)>0 and max(out.ids)<151643,'target_special')
            lengths[row[0]]=len(out.ids)+1
    a.FIXED_SIZE=BS
    order=a.sample_at(rows,0,len(rows),SEED,{})
    need(len({r[0] for r in order})==len(rows),'permutation')
    for step in (0,1,2,800,1600,2400,3200,3999):
        replay=a.sample_at(rows,step*BS,BS,SEED,{})
        need([r[0] for r in replay]==[r[0] for r in order[step*BS:step*BS+BS]],'seek')
    events=[]
    for slot,kind,unit,text in order:
        j=-slot-1
        raw=meta[unit[1][0]-1]
        call=kind in (A,B)
        if call:
            need(unit[0]=='single' and len(unit[1])==1 and raw[1]==kind and
                 raw[0]==unit[1][0] and raw[4],'call_slot')
        else:
            need(all(meta[t-1][1] not in (A,B) for t in unit[1]),'untracked_call')
        dur=a.DUR[slot]
        events.append(Item(slot,'A' if kind==A else 'B' if kind==B else 'other',
                           raw[2] if call else dur,dur,dur+sum(pads[j])/16000,len(raw[4]) if call else 0,
                           lengths[slot],unit[1][-1] in censored))
    weight,result=design(events)
    for g,n,body in [('A',22721,218010),('B',7748,87816)]:
        stats=result['summary'][g]
        need(stats['presentations']==n and stats['active_tokens']==body+n,'call_population')
    need(result['summary']['all']['masked']==281,'eos_population')
    result.update(schema='E5-soft-1',schedule=ORDER_SHA,e4check=a.sha(REFERENCE),
                  script=a.sha(__file__),launcher=a.sha('r3_balance2.sh'),seed=SEED,
                  train=e.TRAIN_SHA,allow=ALLOW_SHA,meta=META_SHA,length_sha=stamp(sorted(lengths.items())))
    return weight,lengths,[z.slot for z in events],result


def read_authorized():
    ids=a.read_ids('runs/R02_audit/train.ids')
    need(len(ids)==125609,'ids')
    byid={}
    with (a.DATA/'train.jsonl').open('rb') as f:
        for i,line in enumerate(f,1):
            if i not in ids:
                continue
            z=json.loads(line)
            label=z['text']
            need(label.startswith(a.TAG) and label.count('<asr_text>')==1 and
                 '<|' not in label and label[len(a.TAG):].strip(),'text')
            byid[i]=(i,a.source(z['audio']),z['audio'],label[len(a.TAG):])
    need(i==129270 and set(byid)==ids,'train_rows')
    return byid


def pretest():
    import fcntl
    start=time.monotonic()
    need(CHECK.resolve()==CHECK.absolute(),'precheck_path')
    CHECK.mkdir(mode=0o700,exist_ok=True)
    lock=(CHECK/'.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    ref=verify_inputs()
    byid=read_authorized()
    meta=a.read_obj(P('runs/R02_audit/train_private.json'))
    plan,counts=cv.cover(byid,meta,STEPS*BS,SEED)
    need(counts==ref['counts'],'base_composition')
    rows=[]
    a.DUR={}
    for j,t in enumerate(plan):
        ids=t[1]
        kind=byid[ids[0]][1] if len(ids)==1 else t[0]
        rows.append((-j-1,kind,t,rp.assemble(t,byid)))
        a.DUR[-j-1]=rp.duration(t,meta)
    censor={i for i,r in byid.items() if r[1]=='luyin' and len(r[3].strip())==20 and not cv.end(r[3].strip())}
    print('[E5] training schema and base schedule replayed',flush=True)
    w,lengths,order,result=compile_plan(rows,meta,plan,censor,ref)
    obj=object.__new__(Balanced)
    obj.arm='ce'
    obj.censored=censor
    obj.weight=w
    obj.lengths=lengths
    # Check every factor and all 281 withheld EOS positions, not only a random sample.
    for j in range(0,len(order),BS):
        block=[rows[-s-1] for s in order[j:j+BS]]
        labs=[[-100, *([7]*(lengths[r[0]]-1)),151645] for r in block]
        old,_=cv.Full.factors(obj,block,labs)
        weights,_=obj.factors(block,labs)
        need(abs(math.fsum(weights)-math.fsum(old))<.0002,'batch_equivalence')
        ix=0
        for r in block:
            end=ix+lengths[r[0]]
            if r[1] not in (A,B):
                need(old[ix:end]==weights[ix:end],'changed_other')
            ix=end
    bind(CHECK/'summary.json',result)
    print('[E5 PRECHECK]',a.encode(dict(seconds=round(time.monotonic()-start,2),failed=result['failed'],
            share=result['summary']['b_share'],edges=result['matched_edges'],rate=result['rate'])),flush=True)
    # A support rejection is a completed audit. Actual training refuses a failed report.


def fresh():
    return dict(updates=0,groups={k:dict(rows=0,weighted_rows=0.,tokens=0,coef=0.,raw_nll=0.,
                weighted_nll=0.,normalized_coef=0.,normalized_nll=0.) for k in GROUPS})


def account(stats, records, tokens):
    seen=0
    for kind,n,w,raw_loss in records:
        d=stats['groups'][kind]
        d['rows']+=1
        d['weighted_rows']+=w
        d['tokens']+=n
        d['coef']+=n*w
        d['raw_nll']+=raw_loss
        d['weighted_nll']+=raw_loss*w
        d['normalized_coef']+=n*w/tokens
        d['normalized_nll']+=raw_loss*w/tokens
        seen+=n
    need(seen<=tokens and len(records)==BS,'loss_account')
    stats['updates']+=1


def realized(stats):
    g=stats['groups']
    shares={}
    for name in g['B']:
        den=g['A'][name]+g['B'][name]
        allmass=den+g['other'][name]
        shares[name]=dict(b_in_calls=g['B'][name]/den if den else None,
                          b_in_total=g['B'][name]/allmass if allmass else None)
    return dict(cumulative=stats,shares=shares)


class Balanced(cv.Full):
    def make_data(self,args):
        ref=verify_inputs()
        need(P(args.out)==P('runs/R03_E5') and args.steps==STEPS and
             args.batch*args.accum==BS and args.seed==SEED, 'arguments')
        pre=a.read_obj(CHECK/'summary.json')
        need(not pre['failed'] and all(pre['checks'].values()),'no_adjustment_authorized')
        config=a.read_obj(BASE/'config.json')
        given={k:v for k,v in vars(args).items() if k not in ('resume','pause_at')}
        expected=dict(config['args'],out='runs/R03_E5')
        need(given==expected and config['args']['out']=='runs/R03_E4','different_baseline_args')
        data,meta=super().make_data(args)
        need(meta==ref==config['data'] and a.sha(BASE/'schedule.json')==ORDER_SHA,'baseline_design')
        need(a.sha(self.out/'schedule.json')==ORDER_SHA,'replayed_design')
        rng=a.rng_state(False)
        try:
            self.weight,self.lengths,self.order,self.report=compile_plan(
                data['train'],self.meta,self.plan,self.censored,ref)
        finally:
            a.restore_rng(rng)
        need(self.report==pre,'preflight_changed')
        bind(self.out/'balance.json',self.report)
        meta.update(balance_sha=a.sha(__file__),balance_plan=stamp(pre),
                    e4_config=a.sha(BASE/'config.json'),balance_mode='matched_call_ce_v1')
        print('[E5 BALANCE]',a.encode(pre['summary']['b_share']),flush=True)
        return data,meta

    def attach(self,w,rank,layers):
        params=super().attach(w,rank,layers)
        ck=BASE/'checkpoints/step-00000000'
        file=ck/'adapter.safetensors'
        need(a.sha(file)==a.read_obj(ck/'checksums.json')[file.name], 'zero_hash')
        before=e.load_file(str(file),device='cpu')
        need(set(before)==set(params) and len(params)==336,'zero_schema')
        need(all(torch.equal(p.detach().cpu(),before[k]) for k,p in params.items()),'zero_mismatch')
        print('[E5 INITIAL] identical 336 adapter tensors',flush=True)
        return params

    def factors(self,rows,labels):
        w,b=super().factors(rows,labels)
        need(not b and len(rows)==len(labels),'ce_only')
        pos=0
        for r,y in zip(rows,labels):
            n=sum(t!=-100 for t in y)
            slot=r[0]
            need(self.lengths[slot]==n and y[-1]==151645,'actual_label_length')
            if r[1] in (A,B):
                need(w[pos:pos+n]==[1.]*n,'call_mask')
                w[pos:pos+n]=[self.weight[slot]]*n
            pos+=n
        need(pos==len(w),'total_tokens')
        return w,b

    def backward(self,w,rows,language,micro):
        # E4 CE path, plus detached loss accounting. A failed OOM retry leaves no partial totals.
        nll=0.
        tokens=0
        audio=0.
        records=[]
        for i in range(0,len(rows),micro):
            group=rows[i:i+micro]
            batch,labs,secs=a.collate(w,group,language,'cuda',torch.bfloat16)
            weights,_=self.factors(group,labs.tolist())
            active=labs[:,1:]!=-100
            y=labs[:,1:][active]
            model=w.model.thinker
            hook=model.lm_head.register_forward_pre_hook(lambda layer,inputs:(inputs[0][:,:-1][active],))
            try:
                logits=model(**batch,use_cache=False).logits
            finally:
                hook.remove()
            need(len(weights)==len(y)==logits.shape[0],'target_alignment')
            losses=F.cross_entropy(logits.float(),y,reduction='none')
            coef=losses.new_tensor(weights)
            loss=(losses*coef).sum()
            need(torch.isfinite(loss).item(),'loss')
            loss.backward()
            nll+=float(loss.detach())
            tokens+=len(y)
            audio+=secs
            values=losses.detach().tolist()
            offset=0
            for r in group:
                n=self.lengths[r[0]]
                count=n-int(r[2][1][-1] in self.censored)
                key='A' if r[1]==A else 'B' if r[1]==B else 'other'
                records.append((key,count,self.weight[r[0]],math.fsum(values[offset:offset+count])))
                offset+=n
            need(offset==len(values),'loss_offset')
            del batch,labs,y,logits,losses,loss,active,coef
        need(abs(math.fsum(n*(v-1) for _,n,v,_ in records))<.0002,'conservation')
        need(math.isclose(nll,math.fsum(v*x for _,_,v,x in records),rel_tol=1e-5,abs_tol=1e-4),'loss_sum')
        self.last=records
        return nll/tokens,tokens,audio

    def update(self,w,rows,args,params,opt,sched,progress,monitor):
        pos=progress['samples']
        need(pos==BS*progress['step'] and [r[0] for r in rows]==self.order[pos:pos+BS],'order')
        stats=progress['e5']
        need(stats['updates']==progress['step'],'resume_ledger')
        value=self.original_update(w,rows,args,params,opt,sched,progress,monitor)
        account(stats,self.last,value[3])
        need(stats['updates']==progress['step'],'update_ledger')
        return value

    def checkpoint(self,out,sig,meta,params,opt,sched,progress):
        step=progress['step']
        if not step:
            progress.setdefault('e5',fresh())
        stats=progress['e5']
        need(stats['updates']==step and sum(s['rows'] for s in stats['groups'].values())==BS*step,'ledger_checkpoint')
        if str(step) in self.report['steps']:
            planned=self.report['steps'][str(step)]
            for k in ('A','B'):
                x=stats['groups'][k]
                y=planned[k]
                need(x['rows']==y['presentations'] and x['tokens']==y['active_tokens'] and
                     abs(x['coef']-y['coefficient'])<1e-5 and
                     abs(x['weighted_rows']-y['effective_recordings'])<1e-5,'exposure_audit')
        saved=super().checkpoint(out,sig,meta,params,opt,sched,progress)
        result=realized(stats)
        bind(out/('shares_%08d.json'%step),result)
        a.atomic(out/'loss_shares.json',result)
        return saved

    def run(self):
        self.original_update=a.update
        a.update=self.update
        try:
            return super().run()
        finally:
            a.update=self.original_update


def selftest():
    items=[]
    for j in range(800):
        for i in range(32):
            group='A' if i<18 else 'B' if i<24 else 'other'
            slot=-len(items)-1
            items.append(Item(slot,group,2.0,2.0,2.,10,9,group=='other' and i==31))
    w,s=design(items)
    need(not s['failed'] and abs(s['summary']['b_share']['effective']-1/3)<1e-7,'soft_sum')
    need(s==design(items)[1],'deterministic')
    x=object.__new__(Balanced)
    x.arm='ce'
    x.weight=w
    x.lengths={r.slot:r.tokens for r in items}
    x.censored={31}
    rows=[(q.slot,A if q.group=='A' else B if q.group=='B' else 'luyin',['single',[i]],'')
          for i,q in enumerate(items[:32])]
    labs=[[-100]+[5]*8+[151645] for j in rows]
    weights=x.factors(rows,labs)[0]
    need(weights[-1]==0 and weights[-2]==1 and abs(sum(weights)-287)<.0002,'mask')
    for micro in (1,4,8,16,32):
        joined=[v for j in range(0,32,micro) for v in x.factors(rows[j:j+micro],labs[j:j+micro])[0]]
        need(joined==weights,'micro')
    rec=[(u.group,9-int(u.censored),w[u.slot],float(9-int(u.censored))) for u in items[:32]]
    ledger=fresh()
    account(ledger,rec,288)
    replay=json.loads(a.encode(ledger))
    account(replay,rec,288)
    account(ledger,rec,288)
    need(replay==ledger and ledger['updates']==2 and math.isclose(
         realized(ledger)['shares']['coef']['b_in_calls'],1/3,abs_tol=1e-7),'restore')
    from dataclasses import replace
    bad=[replace(t,duration=8.) if t.group=='B' else t for t in items[:32]]
    need(design(bad)[1]['failed'] and not flow(bad),'no_support')
    mismatch=[replace(t,tokens=100) if t.group=='B' else t for t in items[:32]]
    need(not flow(mismatch),'length_guard')
    print('[E5 PASS] conservation, replay, microbatch, censoring, insufficient support')


def main():
    need(__debug__,'optimized')
    os.umask(0o077)
    if sys.argv[1:]==['--selftest']:
        selftest()
        return
    need(P.cwd().resolve()==ROOT,'root')
    if sys.argv[1:]==['--pretest']:
        pretest()
        return
    need(a.read_obj(CHECK/'summary.json')['failed']==[],'blocked_preflight')
    return Balanced('ce','R02_C1',SEED).run()


if __name__=='__main__':
    raise SystemExit(main())
