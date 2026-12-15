"""L1 train/holdout. W1 feature cache is read-only, no second training audio pass."""
import argparse
import hashlib
import json
import math
import os
import signal
import time
from collections import Counter
from pathlib import Path

import r3_witness_run as base
import r3_witness as w
import r3_lexproto as lp
from r3_witness import check,sha
from r3_witness_run import read,dump,digest
import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from safetensors.torch import load_file,save_file


def update(dest,stage,**kw):
    state=dict(ts=time.time(),stage=stage,peak_mib=round(torch.cuda.max_memory_allocated()/2**20),**kw)
    print("[L1]",base.compact(state),flush=True)
    dump(dest/"progress.json",state)


def cached(args,device):
    cfg=read(args.w1/"config.json");ids=read(args.w1/"selection.json")
    check(cfg["base"]==base.BASE_HASHES and cfg["selection"]==digest(ids),"W1_cache_identity")
    all_rows=base.read_approved(args.r02,"train")
    fit,hold=base.train_partition(all_rows,cfg["seed"],cfg["n_fit"],cfg["n_cal"])
    check([r[0] for r in fit]==ids["fit"] and [r[0] for r in hold]==ids["cal"],"W1_selected_ids")
    rows=fit+hold;parts=[];dims=set();total=0;hashes=[]
    for n in range(0,len(rows),1024):
        path=args.w1/"cache"/("block-%04d.safetensors"%(n//1024))
        m=read(path.with_suffix(".json"))
        check(path.is_file() and sha(path)==m["sha256"] and
              m["ids"]==digest([r[0] for r in rows[n:n+1024]]),"W1_block_checksum")
        parts.append(path);dims.add(m["dim"]);total+=m["frames"];hashes.append(m["sha256"])
    check(len(dims)==1,"inconsistent_dims")
    dim=dims.pop()
    store=base.Store((load_file(str(p)) for p in parts),total,dim,device)
    check(len(store.lens)==len(rows),"W1_cache_rows")
    return all_rows,rows,len(fit),store,dim,digest(hashes)


def group(t):
    # Short-script calibration and stress partitions, independent of candidate generation.
    return int.from_bytes(hashlib.sha256(("L1-518|"+t).encode()).digest()[:4],"big")%10


def setup(all_rows,rows,nfit,lens):
    texts=[lp.symbols(r[3]) for r in rows]
    fit=[];hold=[];short=[]
    for i,r in enumerate(rows):
        if r[1] not in lp.LONG_SOURCES:continue
        t=texts[i];n=len(t)
        if not n:continue
        if n<=5:
            if lens[i]<=lp.MAX_FRAMES:short.append(i)
            continue
        if i<nfit:
            if n<=96 and .85<=13*n/lens[i]<=7.0 and sum(bool(lp.HAN.fullmatch(c)) for c in t)>=.8*n:
                fit.append(i)
        else:
            hold.append(i)
    fit_scripts={texts[i] for i in fit}
    hold=[i for i in hold if texts[i] not in fit_scripts]
    held_scripts={texts[i] for i in hold}
    check(len(fit)>1000 and len(hold)>50 and len(short)>100,"insufficient_cache_support")
    chars=lp.make_chars([texts[i] for i in fit])
    idx={v:i for i,v in enumerate(chars)}
    encoded={i:[idx.get(c,1) for c in texts[i]] for i in fit}
    fit=[i for i in fit if (len(encoded[i])+sum(a==b for a,b in zip(encoded[i],encoded[i][1:])))<=lens[i]]
    # Do not harvest words from calibration, short scripts, calls or validation.
    context=[r[3] for r in all_rows if r[1] in lp.LONG_SOURCES and len(lp.symbols(r[3]))>5
             and lp.symbols(r[3]) not in held_scripts]
    lex=lp.build_lexicon(context,chars)
    cal_ids=short+[i for i in hold if lens[i]<=lp.MAX_FRAMES]
    check(all(len(texts[i])>5 for i in fit) and set(fit).isdisjoint(cal_ids),"supervision_overlap")
    return texts,fit,hold,cal_ids,encoded,chars,lex,len(context)


def positive_loss(logits,valid,ys):
    sizes=[len(y) for y in ys]
    lengths=valid.sum(1).cpu().tolist()
    target=torch.tensor([c for seq in ys for c in seq],dtype=torch.long,device=logits.device)
    full=logits.float().log_softmax(-1).transpose(0,1).contiguous()
    losses=F.ctc_loss(full,target,lengths,sizes,blank=0,reduction="none",zero_infinity=False)
    avg=losses/torch.tensor(sizes,device=logits.device)
    # Smoothly reduce gradients of extremely inconsistent script/audio pairs.
    return (4*torch.log1p(avg/4)).mean()


@torch.no_grad()
def held_cer(head,store,ids,texts,chars):
    head.eval()
    err=den=emitted=blank=0
    for b in base.batches(store.lens,ids,96):
        x,valid=store.batch(b)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw=head(x,valid).argmax(-1)
        for i,seq in zip(b,raw.tolist(),strict=True):
            prediction=lp.collapsed(seq[:store.lens[i]],chars)
            err+=Levenshtein.distance(texts[i],prediction);den+=len(texts[i])
            emitted+=len(prediction);blank+=int(not prediction)
    return dict(held_long_cer=err/den,emitted_ratio=emitted/den,empty=blank,n=len(ids))


@torch.no_grad()
def ranked(head,decoder,store,ids,transform=None):
    head.eval();result={}
    for b in base.batches(store.lens,ids,48):
        x,valid=store.batch(b)
        if transform is not None:
            x,valid=transform(x,valid,b)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=store.device.type=="cuda"):
            logits=head(x,valid)
        for i,row in zip(b,decoder.decode(logits,valid),strict=True):result[i]=row
    return [result[i] for i in ids]


def calibrate(results,truth):
    check(len(results)==len(truth),"scores")
    groups=np.array([group(s) for s in truth])
    train=(groups<5);tune=(groups>=5)&(groups<7);audit=groups>=7
    check(min(train.sum(),tune.sum(),audit.sum())>10,"calibration_sizes")
    target=np.array([s in item["top"] for s,item in zip(truth,results,strict=True)])
    long=np.array([len(s)>5 for s in truth])
    params=lp.fit_calibration([r for r,keep in zip(results,train) if keep],target[train])
    p=lp.confidence(params,results)
    t=lp.choose_gate(p[tune],target[tune],long[tune])
    pre=lp.gate_stats(p[tune],target[tune],long[tune],t)
    stress=lp.gate_stats(p[audit],target[audit],long[audit],t)
    approved=(t<=1 and stress["accepted"]>=15 and stress["lower95"]>=.65 and
              stress["long_n"]>=40 and stress["long_rate"]<=.03)
    params["threshold"]=t if approved else 2.
    stats=dict(fit=int(train.sum()),tune=int(tune.sum()),audit=int(audit.sum()),
               before_audit_threshold=t,after_audit_threshold=params["threshold"],
               tune_counts=pre,audit_counts=stress,enabled=approved)
    return params,stats,audit


def fit_model(args,store,dim,fit,hold,encoded,texts,chars,signature,device):
    dest=args.work
    torch.manual_seed(args.seed);torch.cuda.manual_seed(args.seed)
    head=lp.TemporalHead(dim,len(chars),args.width).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=.01,fused=True)
    rec=dict(signature=signature,epoch=0,next=0,step=0,best_epoch=0,best=None,best_cer=1e9,
             count=0,total_loss=0.,curves=[])
    if (dest/"checkpoint.pt").exists():
        check(args.resume,"require_resume")
        state=base.verified_resume(dest)
        rec=state["trainer"];check(rec["signature"]==signature,"resume_signature")
        head.load_state_dict(state["head"]);opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    per=len(base.batches(store.lens,fit,args.batch,args.seed));total=per*args.epochs
    for ep in range(rec["epoch"],args.epochs):
        plan=base.batches(store.lens,fit,args.batch,args.seed+ep)
        check(len(plan)==per and 0<=rec["next"]<=per,"plan")
        head.train()
        for j in range(rec["next"],per):
            if base.pause_requested(dest):
                base.checkpoint(dest,rec,head,opt);update(dest,"paused",step=rec["step"],total=total)
                return None
            ids=plan[j]
            x,mask=store.batch(ids)
            step=rec["step"]+1
            lr=args.lr*min(1.,step/min(110.,max(1.,total/10.)))*(.12+.88*(1+math.cos(math.pi*step/total))*.5)
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=head(x,mask)
            loss=positive_loss(logits,mask,[encoded[i] for i in ids])
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            rec.update(step=step,next=j+1,count=rec["count"]+len(ids),
                       total_loss=rec["total_loss"]+float(loss.detach())*len(ids))
            if step%100==0:
                update(dest,"fit",step=step,total=total,epoch=ep+1,loss=rec["total_loss"]/rec["count"])
            if step%300==0:base.checkpoint(dest,rec,head,opt)
        score=held_cer(head,store,hold,texts,chars)
        if score["held_long_cer"]<rec["best_cer"]:
            rec.update(best_epoch=ep+1,best_cer=score["held_long_cer"],
                       best={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
        item=dict(epoch=ep+1,train_loss=rec["total_loss"]/rec["count"],best_epoch=rec["best_epoch"],**score)
        rec["curves"].append(item)
        rec.update(epoch=ep+1,next=0,count=0,total_loss=0.)
        base.checkpoint(dest,rec,head,opt);dump(dest/"curves.json",rec["curves"])
        update(dest,"holdout",step=rec["step"],total=total,**item)
    head.load_state_dict(rec["best"]);head.eval()
    return head,rec


def train(args):
    dest=args.work;device=torch.device("cuda:0")
    check(args.resume or not any(p.name!=".lock" for p in dest.iterdir()),"use_new_dir_or_resume")
    update(dest,"verify_cache")
    all_rows,rows,nfit,store,dim,cachehash=cached(args,device)
    texts,fit,hold,cal_ids,encoded,chars,lex,nctx=setup(all_rows,rows,nfit,store.lens)
    config=dict(format=1,w1_cache=cachehash,w1_selection=sha(args.w1/"selection.json"),
                train_data=base.SPLITS["train"][1],allowlist=base.SPLITS["train"][2],
                n_fit=len(fit),n_hold=len(hold),n_cal=len(cal_ids),n_context=nctx,
                n_classes=len(chars),n_words=len(lex),dim=dim,width=args.width,epochs=args.epochs,
                batch=args.batch,lr=args.lr,seed=args.seed,scripts=dict(runner=sha(__file__),model=sha(lp.__file__),
                w1=sha(w.__file__),w1_runner=sha(base.__file__)),torch=str(torch.__version__),
                vocab=digest([chars,lex]),split=digest([fit,hold,cal_ids]),
                fit_sources=dict(Counter(rows[i][1] for i in fit)))
    sig=digest(config)
    if (dest/"config.json").exists():
        check(args.resume and sig==digest(read(dest/"config.json")),"configuration_changed")
    else:dump(dest/"config.json",config)
    if (dest/"verified.json").exists():
        check(read(dest/"verified.json")["meta"]==sha(dest/"lex.json"),"manifest_checksum")
        lp.LexProto(dest,device="cpu")
        print("[DONE] already trained");return
    update(dest,"prepared",context=nctx,fit=len(fit),hold=len(hold),calibration=len(cal_ids),
           labels=len(chars),lexicon=len(lex))
    pair=fit_model(args,store,dim,fit,hold,encoded,texts,chars,sig,device)
    if pair is None:return
    head,rec=pair
    update(dest,"calibrate",step=0,total=len(cal_ids))
    decoder=lp.Decoder(chars,lex,device)
    results=ranked(head,decoder,store,cal_ids)
    params,stats,audit=calibrate(results,[texts[i] for i in cal_ids])
    stats["stress_by_group"]={}
    for name in sorted({rows[i][1] for i in cal_ids}):
        selected=[j for j,i in enumerate(cal_ids) if rows[i][1]==name and audit[j]]
        if not selected:continue
        pred=[results[j] for j in selected];ref=[texts[cal_ids[j]] for j in selected]
        hit=np.array([t in s["top"] for t,s in zip(ref,pred)])
        long=np.array([len(t)>5 for t in ref])
        stats["stress_by_group"][name]=dict(n=len(pred),short_n=int((~long).sum()),top3=int(hit.sum()),
            **lp.gate_stats(lp.confidence(params,pred),hit,long,params["threshold"]))
    dump(dest/"calibration.json",stats)
    tmp=dest/"lex.safetensors.tmp"
    save_file(rec["best"],str(tmp));base.replace(tmp,dest/"lex.safetensors")
    dump(dest/"lex.json",dict(format=1,signature=sig,dim=dim,width=args.width,chars=chars,lex=lex,
         calibration=params,best_epoch=rec["best_epoch"],sha256=sha(dest/"lex.safetensors")))
    reloaded=lp.LexProto(dest,device=device)
    subset=cal_ids[:32]
    a=ranked(head,decoder,store,subset)
    b=ranked(reloaded.head,reloaded.decoder,store,subset)
    check([z["top"] for z in a]==[z["top"] for z in b],"reload_mismatch")
    dump(dest/"verified.json",dict(meta=sha(dest/"lex.json"),signature=sig))
    update(dest,"done",best_epoch=rec["best_epoch"],held_long_cer=rec["best_cer"],
           calibrated=stats["enabled"],threshold=params["threshold"])
    print("[DONE]",flush=True)


def selfcheck():
    torch.set_num_threads(1);torch.manual_seed(218)
    chars=["","�","甲","乙","丙","丁","戊"]
    lex=[(s,4) for s in ("甲","乙","丙","丁","戊","甲甲","甲乙","乙甲","乙丙","甲乙丙","甲乙丙丁","甲乙丙丁戊")]
    decoder=lp.Decoder(chars,lex,torch.device("cpu"))
    words=decoder.ids.unsqueeze(0).expand(2,-1,-1)
    sizes=(words!=0).sum(-1)
    logp=torch.randn(2,18,len(chars)).log_softmax(-1);lens=torch.tensor([13,18])
    values=lp.ctc_paths(logp,lens,words,sizes)
    for i in range(2):
        for j in range(len(lex)):
            for k in (1,2,3):
                target=words[i,j,:sizes[i,j]].repeat(k)
                exact=-F.ctc_loss(logp[i:i+1].transpose(0,1),target,[int(lens[i])],[len(target)],reduction="sum")
                check(torch.isclose(exact,values[i,j,k-1],atol=1e-4),"ctc_reference")
    path=torch.tensor([0,2,0,3,0,2,0,3,0])
    model_logits=F.one_hot(path,num_classes=len(chars)).float()[None]*14
    hyp=decoder.decode(model_logits,torch.ones(1,len(path),dtype=torch.bool))[0]
    check(hyp["top"][0]=="甲乙" and hyp["repeats"]==2,"cyclic_path")
    head=lp.TemporalHead(24,len(chars),32)
    x=torch.randn(2,18,24);mask=torch.arange(18)[None]<lens[:,None]
    logits=head(x,mask)
    loss=positive_loss(logits,mask,[[2,2,3],[4,5]])
    loss.backward()
    check(all(torch.isfinite(p.grad).all() for p in head.parameters()),"ctc_backward")
    texts=["甲乙丙丁戊甲","甲乙戊丁丙乙","乙丙丁戊甲丙","甲乙","丁丁"]
    vocab=dict(lp.build_lexicon(texts,chars))
    check("甲乙" in vocab and "丁丁" not in vocab,"short_dictionary_leak")
    check(lp.choose_gate(np.ones(200),np.zeros(200,dtype=bool),np.ones(200,dtype=bool))>1,
          "reject_all")
    y=np.zeros(16000,dtype=np.float32);y[5000]=1.
    check(lp.signal_gate(y)=="transient" and lp.signal_gate(0*y)=="silent","transient")
    from r3_lexproto_eval import controls
    check(all(lp.signal_gate(x)!="ok" for x in controls().values()),"nonspeech_control")
    print("[PASS] CPU synthetic CTC paths, repeats, gradients, lexicon, rejection and controls")


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("selfcheck");tr=sub.add_parser("train");ev=sub.add_parser("eval")
    for cmd in (tr,ev):
        cmd.add_argument("--r02",type=Path,default=base.ROOT/"tt_asr_R01")
        cmd.add_argument("--work",type=Path,default=Path("runs/R03_L1"))
    tr.add_argument("--w1",type=Path,default=Path("runs/R03_W1"))
    tr.add_argument("--epochs",type=int,default=7)
    tr.add_argument("--seed",type=int,default=518)
    tr.add_argument("--width",type=int,default=320)
    tr.add_argument("--batch",type=int,default=64)
    tr.add_argument("--lr",type=float,default=.002)
    tr.add_argument("--resume",action="store_true")
    ev.add_argument("--encoder-batch",type=int,default=32)
    args=p.parse_args()
    if args.mode=="selfcheck":return selfcheck()
    import fcntl
    os.umask(0o077)
    check(args.work.resolve().is_relative_to(base.ROOT) and args.work.name.startswith("R03_L")
          and not args.work.is_symlink(),"work_directory")
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"bf16_single_gpu")
    if args.mode=="train":
        check(1<=args.epochs<=20 and 1<=args.batch<=128 and 32<=args.width<=768 and 0<args.lr<=.01,"args")
        args.work.mkdir(parents=True,exist_ok=True)
        signal.signal(signal.SIGTERM,base.signal_pause);signal.signal(signal.SIGINT,base.signal_pause)
    with (args.work/".lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="train":train(args)
        else:
            from r3_lexproto_eval import evaluate
            evaluate(args,ranked)


if __name__=="__main__":main()
