"""L1 held dev diagnostics. Acoustic shortlists are frozen before any subgrouping."""
import math
import random
import time
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import r3_witness_run as base
import r3_witness as w
from r3_witness import check,sha
from r3_witness_run import read,dump,digest
from r3_witness_eval import load_candidates,mismatched
import r3_lexproto as lp


def controls():
    rng=np.random.default_rng(181)
    t=np.arange(32000)/16000
    clap=np.zeros(len(t))
    click=np.zeros(len(t));click[16000]=.6
    clap[8000:10300]=.33*rng.normal(size=2300)*np.exp(-np.arange(2300)/145)
    pulse=((t%.62)<.24).astype(float)
    tone=.1*pulse*np.sin(2*np.pi*320*t)
    signals={"silence":clap*0,"single_click":click,"clap_like":clap,
             "repeated_clicks":click+np.roll(click,4800)+np.roll(click,-4800),
             "repeated_tone":tone,"white_noise":rng.normal(size=len(t))*.03}
    return {k:v.astype("float32") for k,v in signals.items()}


def history(rows,old,dev_refs):
    """Same J2+C1 training membership as R03 lexical audit. Evaluation only."""
    tr={row[0]:w.norm(row[3]) for row in rows}
    duration={int(x[0]):x[2] for x in read(old/"runs/R02_audit/train_private.json") if x[0] in tr}
    order=sorted(tr)
    random.Random(1214).shuffle(order)
    blocks=[];tail=[];buckets=defaultdict(list)
    for i in order:buckets[int(duration[i]*1.6)].append(i)
    for b in buckets.values():
        n=len(b)//32*32
        blocks.extend(b[i:i+32] for i in range(0,n,32));tail+=b[n:]
    blocks.extend(tail[i:i+32] for i in range(0,len(tail),32))
    random.Random(1214+89).shuffle(blocks)
    j={i for block in blocks[:3600] for i in block}
    # The historical sampler takes exactly the first 115200 IDs, including any partial block.
    if len(j)!=115200:j=set([i for block in blocks for i in block][:115200])
    c={i for ids in read(old/"runs/R02_C1/lineage.json") for i in ids[:2]}
    check(len(j)==115200 and len(j|c)==116656 and (j|c)<=tr.keys(),"historical_training_membership")
    vocabulary=set(tr[i] for i in j|c)
    short=set(t for t in dev_refs if 0<len(t)<=5)
    hits=set()
    for t in vocabulary:
        for n in range(1,6):
            hits.update(t[x:x+n] for x in range(len(t)-n+1) if t[x:x+n] in short)
    return ["exact" if t in vocabulary else "part" if t in hits else "never" for t in dev_refs]


def transform(kind):
    # Only a stress probe. No clipped signal is paired with a transcript or fitted.
    def apply(x,valid,ids):
        n=valid.sum(1)[:,None]
        t=torch.arange(x.shape[1],device=x.device)[None,:]
        third=(n//3).clamp_min(1)
        if kind=="prefix":
            loc=t.expand_as(valid);keep=t<third
        elif kind=="drop_prefix":
            loc=t+third;keep=(loc<n)
        elif kind=="repeat_parts":
            # Duplicate adjacent 3-frame blocks. Not phonemic segmentation.
            loc=((t//6)*3+t%3).expand_as(valid);keep=valid
        elif kind=="shuffle":
            perms=[]
            for i,m in zip(ids,n.flatten().tolist(),strict=True):
                perms.append(np.r_[np.random.default_rng(918+i).permutation(m),np.zeros(x.shape[1]-m,dtype=int)])
            loc=torch.as_tensor(np.stack(perms),device=x.device);keep=valid
        else:raise ValueError("transform")
        return x.gather(1,loc.masked_fill(~keep,0)[:,:,None].expand_as(x)),keep
    return apply


def header_similarity(store,ids):
    values=defaultdict(list)
    for batch in base.batches(store.lens,ids,64):
        x,_=store.batch(batch)
        for h,i in zip(x,batch,strict=True):
            n=int(store.lens[i]);k=min(n,6);m=(n-k)//2
            for key,y in (("first",h[:k]),("center",h[m:m+k]),("last",h[n-k:n])):
                values[key].append(y.mean(0))
    out={}
    for key,hs in values.items():
        if len(hs)<2:continue
        y=F.normalize(torch.stack(hs),dim=-1)
        sims=y@y.T
        s=sims[torch.triu(torch.ones_like(sims,dtype=torch.bool),diagonal=1)]
        out[key]=dict(median=float(s.median()),p95=float(torch.quantile(s,.95)))
    return out


def ablation(obj,store,ids,full,ranked):
    if not ids:return {}
    out={"n":len(ids),"pairwise_frame_mean_cosine":header_similarity(store,ids)}
    for kind in ("prefix","drop_prefix","repeat_parts","shuffle"):
        changed=ranked(obj.head,obj.decoder,store,ids,transform(kind))
        p=lp.confidence(obj.cal,changed)
        out[kind]=dict(same_first=sum(full[i]["top"][0]==z["top"][0] for i,z in zip(ids,changed)),
                       shares_any=sum(bool(set(full[i]["top"])&set(z["top"])) for i,z in zip(ids,changed)),
                       above_threshold_before_wave_gate=int((p>=obj.cal["threshold"]).sum()),
                       median_score=float(np.median(p)))
    return out


def summary(records):
    c=Counter()
    for r in records:
        for k,v in r.items():c[k]+=int(v)
    return dict(c)


def regroup(obj,rows,preds,guards,old_hyp,historical,lens):
    lex=set(obj.decoder.words);chars=set(obj.decoder.chars[2:])
    common=[s for s,_ in sorted(obj.decoder.lex,key=lambda t:(-t[1],t[0]))[:3]]
    ids=sorted(preds)
    probs=lp.confidence(obj.cal,[preds[i] for i in ids])
    conf=dict(zip(ids,probs))
    perm=mismatched([rows[i][1] for i in ids],lens[ids])
    wrong={i:preds[ids[j]]["top"] for i,j in zip(ids,perm)}
    groups=defaultdict(list);diagnostics=Counter()
    for i,row in enumerate(rows):
        src=row[1];truth=w.norm(row[3]);short=0<len(truth)<=5
        text=w.norm(old_hyp[i][0])
        pr=preds.get(i,{});top=pr.get("top",[]);one=pr.get("one",[])
        show=bool(guards[i]=="ok" and conf.get(i,-1)>=obj.cal["threshold"])
        hit=bool(truth and truth in top);first=bool(top and top[0]==truth)
        old_exact=text==truth;old_includes=bool(truth and truth in text)
        r=dict(n=1,in_duration=i in preds,wave_ok=guards[i]=="ok",old_exact=old_exact,
               old_contains=old_includes,chars_covered=short and set(truth)<=chars,
               dictionary=truth in lex,free=pr.get("greedy")==truth,top1=first,top3=hit,
               one_top1=bool(one and one[0]==truth),one_top3=truth in one,
               repeat_preferred=pr.get("repeats",1)>1,gained_by_repeat=hit and truth not in one,
               lost_by_repeat=not hit and truth in one,frequency_top3=truth in common,
               wrong_audio_top3=truth in wrong.get(i,[]),
               new_top1_vs_old_exact=first and not old_exact,new_top3_vs_old_exact=hit and not old_exact,
               new_top3_not_in_old=hit and not old_includes,
               would_show=show,shown_correct=show and hit,shown_wrong=show and not hit,
               shown_new_not_in_old=show and hit and not old_includes,
               shown_new_vs_old_exact=show and hit and not old_exact,
               shown_wrong_when_old_correct=show and old_exact and not hit)
        if i in preds:
            diagnostics[guards[i]]+=1
        if short:
            keys=("short",src,src+"/"+historical[i],"short/"+historical[i])
        else:
            keys=("long",)+(("long_candidate_duration",) if i in preds else tuple())
        for k in keys:groups[k].append(r)
    return {k:summary(v) for k,v in groups.items()},dict(diagnostics)


def evaluate(args,ranked):
    dest=args.work;device=torch.device("cuda:0")
    check(1<=args.encoder_batch<=64,"encoder_batch")
    cfg=read(dest/"config.json")
    check(read(dest/"verified.json")["meta"]==sha(dest/"lex.json") and
          read(dest/"lex.json")["signature"]==digest(cfg) and cfg["scripts"]["model"]==sha(lp.__file__)
          and cfg["scripts"]["w1"]==sha(w.__file__),"artifact_identity")
    obj=lp.LexProto(dest,device=device)
    rows=base.read_approved(args.r02,"validation")
    check(len(rows)==487,"dev1_only")
    model=base.frozen()
    start=time.monotonic()
    block=base.pack(model,rows,args.encoder_batch)
    store=base.Store([block],len(block["q"]),block["q"].shape[1],device)
    eligible=[i for i,n in enumerate(store.lens) if n<=lp.MAX_FRAMES]
    t=time.monotonic()
    actual=ranked(obj.head,obj.decoder,store,eligible)
    end=time.monotonic()
    predictions=dict(zip(eligible,actual,strict=True))
    guards=["duration"]*len(rows)
    for i in eligible:guards[i]=lp.signal_gate(base.waveform(rows[i]))
    artificial=controls()
    frames=w.encode(model,list(artificial.values()))
    q,s=w.quantize(torch.cat(frames))
    cstore=base.Store([dict(q=q,s=s,lengths=torch.tensor(list(map(len,frames))))],len(q),q.shape[1],device)
    synthetic=ranked(obj.head,obj.decoder,cstore,list(range(len(artificial))))
    safety={}
    for name,p in zip(artificial,lp.confidence(obj.cal,synthetic),strict=True):
        reason=lp.signal_gate(artificial[name])
        safety[name]=dict(check=reason,score=round(float(p),5),
                          shown=bool(reason=="ok" and p>=obj.cal["threshold"]))
    del model
    # All predicted word lists were computed before inspecting candidate or reference membership.
    dev=args.r02/"runs/R02_lastdev/release.jsonl"
    old=load_candidates(dev,rows)
    hist=history(base.read_approved(args.r02,"train"),args.r02,[w.norm(r[3]) for r in rows])
    groups,reasons=regroup(obj,rows,predictions,guards,old,hist,store.lens)
    probe_ids=[i for i in eligible if rows[i][1]=="yubao_sentence" and 0<len(w.norm(rows[i][3]))<=5]
    stress=ablation(obj,store,probe_ids,predictions,ranked)
    part=groups.get("yubao_sentence/part",{})
    candidate_signal=part.get("new_top3_not_in_old",0)>=3 and part.get("top3",0)>max(
        part.get("wrong_audio_top3",0),part.get("frequency_top3",0))
    info=dict(n=len(rows),dev_ids=digest([r[0] for r in rows]),lex_sha=sha(dest/"lex.json"),
              eval_sha=sha(__file__),baseline_sha=sha(dev),gated=obj.cal["threshold"]<=1,
              acoustic_retrieval_signal=candidate_signal,groups=groups,guards=reasons,
              synthetic_nonspeech=safety,feature_stress_yubao=stress,
              frozen_tower_batch_seconds=t-start,head_search_batch_seconds=end-t,
              peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    dump(dest/"dev1_lex.json",info)
    print("[L1 DEV]",base.compact(dict(signal=candidate_signal,gated=info["gated"],part=part)),flush=True)
    print("[DONE]",flush=True)
