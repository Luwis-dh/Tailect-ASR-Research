"""W2, a frozen-tower negation counter and timing probe. No text rewriting."""
from __future__ import annotations
import argparse, itertools, math, os, random, signal, sys, time
from collections import Counter, defaultdict
from pathlib import Path as P
import r3_witness_run as run
import r3_witness as w
from r3_witness import check, sha
from r3_witness_run import read, dump, digest, compact, replace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

if not __debug__:
    raise RuntimeError("checks_required")
W1=P("runs/R03_W1")
OUT=P("runs/R03_NegCTC")
RUNROOT=run.ROOT/"tt_asr_R01"
CONTROL={
    "v51":("R02_mid/v51.jsonl","cfa19b939cf837391dd1a8f5bda66ce8012669277ab17032488153a28c7393db"),
    "vcontrol":("R03_same_dev1_vcontrol_best/pred.jsonl","720bfb83d17e759d80b00e52c9bf9284ce97095d0c5838ca6b6eca7640fcf9c0"),
    "EC0":("R03_EC0_dev_512/new.jsonl","f711ee1c31e138cfd84d81325225f0b09b961bdb0bd200d8c8facc47d38fe4c6"),
    "F1":("R03_c_dev1_R03_F1_4000/pred.jsonl","764ed1c7c12a28df840cb21f9d08910a49933c8956c42f304822512d73a091ba"),
}
W1_HASHES={
    "r3_witness.py":"033098c1449ed3e90be56ac5b4d27c64c7c1579941041205c0c2babbd944b666",
    "r3_witness_run.py":"45116ad660d9fd9ee4eb5a6d277bfc3b8d9b41b88323bbe56bb99282d361251e",
    "r3_witness_eval.py":"2531501b93a4184681c304dbb97b938a7103ec7ac442f7e7962c9f19534dcc48"
}
ANCHORS="我你他是有要去来就的了说"
V=5+len(ANCHORS)
K=9  # right-censored bucket means >=9
OPT=dict(epochs=8,seed=21053,width=160,batch=128,lr=.0018,aux=.45,alert=.80,cap=K)
DEVICE=torch.device("cuda:0")

def seq(s):
    """One token per W1 negation match + sparse content-independent alignment anchors."""
    z=w.clean(s)
    neg={m.start():1 if m[0] in "不勿弗" else 2 if m[0]=="没" else
         3 if m[0] in "无未" else 4 for m in w.NEG.finditer(z)}
    return [neg[i] if i in neg else 5+ANCHORS.index(c)
            for i,c in enumerate(z) if i in neg or c in ANCHORS]

def negative(y):
    return [c for c in y if 0<c<5]

def required(y):
    return len(y)+sum(a==b for a,b in zip(y,y[1:]))

def checkscripts():
    for k,h in W1_HASHES.items():
        check(sha(P(__file__).with_name(k))==h,"W1_code_drift")
    return {**W1_HASHES,"r3_negctc.py":sha(__file__)}

def status(stage,**kw):
    obj=dict(stage=stage,ts=time.time(),peak_mib=int(torch.cuda.max_memory_allocated()/2**20),**kw)
    dump(OUT/"progress.json",obj)
    print("[W2]",compact(obj),flush=True)

def read_cache():
    cfg=read(W1/"config.json")
    check(cfg["base"]==run.BASE_HASHES and (cfg["n_fit"],cfg["n_cal"])==(40960,2048)
          and cfg["scripts"]=={"runner":sha(run.__file__),"witness":sha(w.__file__)},
          "W1_config")
    check(read(W1/"verified.json")==dict(signature=digest(cfg),meta=sha(W1/"witness.json"))
          and sha(W1/"witness.safetensors")=="b25c1d7bcd8a5fbd2845a42be080e5e8e3962bc3b5adb7b2a275cc72f8fb7e39",
          "W1_receipt")
    fit,cal=run.train_partition(run.read_approved(RUNROOT,"train"),cfg["seed"],40960,2048)
    ids=dict(fit=[r[0] for r in fit],cal=[r[0] for r in cal])
    check(ids==read(W1/"selection.json") and cfg["selection"]==digest(ids),"W1_selection")
    rows=fit+cal
    files=[]; proofs=[]; total=0; dim=read(W1/"witness.json")["dim"]
    for i in range(0,len(rows),1024):
        p=W1/"cache"/("block-%04d.safetensors"%(i//1024))
        m=p.with_suffix(".json"); entry=read(m)
        check(not p.is_symlink() and not m.is_symlink() and sha(p)==entry["sha256"]
              and entry["ids"]==digest([r[0] for r in rows[i:i+1024]]) and entry["dim"]==dim,
              "W1_block")
        total+=entry["frames"];files.append(p);proofs.append(entry)
    check(len(files)==42 and sum(p.stat().st_size for p in files)<=run.CAP,"W1_size")
    def blocks():
        for p,pr in zip(files,proofs):
            b=load_file(str(p))
            check(len(b["lengths"])==1024 and b["q"].shape==(pr["frames"],dim)
                  and b["s"].shape==(pr["frames"],1),"W1_shape")
            yield b
    store=run.Store(blocks(),total,dim,DEVICE)
    check(len(store.lens)==len(rows),"W1_count")
    seal=dict(config=digest(cfg),selection=digest(ids),cache=digest(proofs),frames=total,
              width=dim,fit=len(fit),cal=len(cal))
    return fit,cal,store,seal

class Polarity(nn.Module):
    """Local head only. Two neighbour frames on either side, no duration/source input."""
    def __init__(self,dim,width):
        super().__init__()
        self.proj=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,width),nn.LayerNorm(width),nn.GELU())
        self.ctx=nn.Sequential(nn.Linear(3*width,width),nn.GELU())
        self.out=nn.Sequential(nn.Dropout(.16),nn.Linear(width,V))
        with torch.no_grad():
            self.out[-1].bias.fill_(0.)
            self.out[-1].bias[0]=5.
            self.out[-1].bias[1:5]=-.4
    def forward(self,x,mask):
        h=self.proj(x).masked_fill(~mask[:,:,None],0.)
        f=F.pad(h,(0,0,2,2))
        l=.5*(f[:,:-4]+f[:,1:-3])
        r=.5*(f[:,4:]+f[:,3:-1])
        return self.out(h+self.ctx(torch.cat((l,h,r),-1))).float()

def project(logp):
    blank=torch.logsumexp(torch.cat((logp[:,:,:1],logp[:,:,5:]),-1),-1,keepdim=True)
    return torch.cat((blank,logp[:,:,1:5]),-1)

def objective(logits,y,lens):
    # Two views of one distribution. Marginalising all anchors to blank preserves
    # exactly the ordered CTC sequence of negations, including identical repeats.
    logp=logits.log_softmax(-1)
    lens=torch.as_tensor(lens,dtype=torch.long,device="cpu")
    def ctc(lp,targets):
        nt=torch.tensor(list(map(len,targets)),dtype=torch.long,device="cpu")
        tt=np.zeros((len(targets),max(1,int(nt.max()))),np.int64)
        for i,v in enumerate(targets):tt[i,:len(v)]=v
        t=torch.from_numpy(tt).to(lp.device)
        # Native torch supports mixed lengths, empty targets and repeated symbols.
        with torch.backends.cudnn.flags(enabled=False):
            nll=F.ctc_loss(lp.transpose(0,1).contiguous(),t,lens,nt,blank=0,reduction="none",zero_infinity=False)
        return nll/(nt.to(nll.device)+1.).sqrt()
    a=ctc(logp,y)
    b=ctc(project(logp),[negative(z) for z in y])
    return (a+OPT["aux"]*b).mean()

@torch.no_grad()
def infer(head,store,ids):
    head.eval()
    index={i:j for j,i in enumerate(ids)}
    out=[None]*len(ids)
    for part in run.batches(store.lens,ids,128):
        prob=project(head(*store.batch(part)).log_softmax(-1)).exp().cpu().numpy()
        for i,q in zip(part,prob):
            out[index[i]]=q[:store.lens[i]].astype(np.float64)
    return out

def posterior(probs):
    """Exact P(number of CTC negative emissions). Bucket K is all counts >= K."""
    n=len(probs);lengths=np.array(list(map(len,probs)))
    check(n>0 and min(lengths)>0,"empty_infer")
    lens=np.argsort(-lengths,kind="stable")
    batch=np.zeros((int(max(lengths)),n,5),np.float64)
    for j,i in enumerate(lens):
        batch[:lengths[i],j]=probs[i]
    check(np.isfinite(batch).all() and batch.min()>=0,"invalid_prob")
    batch/=batch.sum(-1,keepdims=True).clip(min=1.e-100)
    state=np.zeros((n,K+1,5),np.float64);state[:,0,0]=1
    count=np.bincount(lengths)
    m=n
    for t,b in enumerate(batch):
        m-=count[t]
        old=state[:m]
        any_prev=old.sum(-1)
        # Nonblanks start a new event unless the immediately previous state matches.
        added=any_prev[:,:,None]-old[:,:,1:]
        now=old.copy()
        now[:,:,0]=any_prev
        now[:,1:,1:]+=added[:,:-1,:]
        now[:,-1,1:]+=added[:,-1,:]
        state[:m]=now*b[:m,None,:]
    result=np.empty((n,K+1),np.float64)
    result[lens]=state.sum(-1)
    check(np.allclose(result.sum(-1),1.,atol=1.e-7),"count_mass")
    return result

def viterbi(prob,k):
    """Max probability projected path conditional on k emissions. No use of transcript."""
    if k==0 or k==K:return []
    dp=np.full((k+1,5),-np.inf); dp[0,0]=0.
    back=np.empty((len(prob),k+1,5),np.int8)
    cost=np.log(np.maximum(prob,1.e-100))
    for t,z in enumerate(cost):
        best=np.argmax(dp,axis=1)
        nxt=dp.copy()
        nxt[:,0]=dp[np.arange(k+1),best]
        back[t,:,0]=best
        back[t,:,1:]=np.arange(1,5)
        alt=np.broadcast_to(dp[:-1,:,None],(k,5,4)).copy()
        alt[:,np.arange(1,5),np.arange(4)]=-np.inf
        ix=np.argmax(alt,axis=1); val=alt.max(1)
        better=val>nxt[1:,1:]
        back[t,1:,1:][better]=ix[better]
        nxt[1:,1:]=np.maximum(nxt[1:,1:],val)
        dp=nxt+z
    st=int(dp[k].argmax())
    check(np.isfinite(dp[k,st]),"no_path")
    events=[];n=k
    for t in range(len(prob)-1,-1,-1):
        prev=int(back[t,n,st])
        if st and prev!=st:
            events.append([t,st]);n-=1
        st=prev
    check(n==0 and st==0 and len(events)==k,"backtrace")
    return events[::-1]

def decode(probs):
    q=posterior(probs)
    # The posterior median is optimal for absolute count error, not semantic polarity.
    med=np.sum(q.cumsum(1)<.5,axis=1).tolist()
    paths=[viterbi(p,k) for p,k in zip(probs,med)]
    return q,med,paths

def rate(x,y):
    return round(float(x)/y,6) if y else None

def tally(y,p):
    tp=sum(a and b for a,b in zip(y,p));fp=sum(p)-tp;fn=sum(y)-tp
    return dict(tp=tp,fp=fp,fn=fn,tn=len(p)-tp-fp-fn,precision=rate(tp,tp+fp),recall=rate(tp,tp+fn),
                f1=rate(2*tp,2*tp+fp+fn))

def groups(rows):
    sources=sorted({r[1] for r in rows})
    f={"all":list(range(len(rows)))}
    for k in sources:f[k]=[i for i,r in enumerate(rows) if r[1]==k]
    return f

def counts(ys,med,paths,ids):
    truth=[ys[i] for i in ids]; pred=[med[i] for i in ids]
    z=[len(x) for x in truth]
    classes=[[0]*3 for _ in range(3)]
    for a,b in zip(z,pred):classes[min(2,a)][min(2,b)]+=1
    seqs=[[s for _,s in paths[i]] for i in ids]
    exact=[a==b for a,b in zip(truth,seqs)]
    def perf(at):
        return tally([a>=at for a in z],[p>=at for p in pred])
    pairs=[i for i,v in enumerate(truth) if len(v)>1]
    mixed=[i for i in pairs if len(set(truth[i]))>1]
    return dict(n=len(ids),matrix=classes,one_or_more=perf(1),two_or_more=perf(2),
                row_count_equal=sum(a==b for a,b in zip(z,pred)),count_abs=sum(abs(a-b) for a,b in zip(z,pred)),
                overflow=sum(a>=K for a in z),pred_overflow=pred.count(K),
                nonempty_order=[sum(x and a>0 for x,a in zip(exact,z)),sum(a>0 for a in z)],
                repeated_order=[sum(exact[i] for i in pairs),len(pairs)],
                distinct_order=[sum(exact[i] for i in mixed),len(mixed)])

def paired(rows,lens,ys,q,med,strict):
    # Pairing never reads labels or predictions. Residual speaker confounding remains.
    pairs=[]
    for source,ids in groups(rows).items():
        if source=="all":continue
        rng=random.Random(OPT["seed"])
        rng.shuffle(ids);ids.sort(key=lambda i:lens[i]);a=0
        while a+1<len(ids):
            i,j=ids[a:a+2]
            if lens[j]-lens[i]<=strict:
                pairs.append((i,j));a+=2
            else:a+=1
    def stats(ab):
        x=[len(ys[i]) for pair in ab for i in pair]
        u=[med[i] for pair in ab for i in pair]
        z=[med[i] for pair in ab for i in pair[::-1]]
        orient=[]
        for i,j in ab:
            a,b=min(K,len(ys[i])),min(K,len(ys[j]))
            if a==b:continue
            margin=q[i,a]*q[j,b]-q[i,b]*q[j,a]
            orient.append(1 if margin>0 else -1 if margin<0 else 0)
        def summarize(v):
            return dict(present=tally([bool(a) for a in x],[bool(a) for a in v]),
                        multi=tally([a>=2 for a in x],[a>=2 for a in v]),
                        mae=rate(sum(abs(a-b) for a,b in zip(x,v)),len(x)))
        return dict(pairs=len(ab),different_wtl=[orient.count(i) for i in (1,0,-1)],
                    actual=summarize(u),swapped=summarize(z))
    result={"all":stats(pairs)}
    for src in groups(rows):
        if src!="all":result[src]=stats([p for p in pairs if rows[p[0]][1]==src])
    return result

@torch.no_grad()
def joins(head,rows,store,start,ys):
    # Join complete calibration representations, not speech. Each duplicate and its
    # non-negative control keep identical source and nearly identical total length.
    pairs=[]
    for src,ids in groups(rows).items():
        if src=="all":continue
        pool={j for j in ids if not ys[j]}
        for i in ids:
            if len(ys[i])!=1:continue
            options=[(abs(int(store.lens[i+start]-store.lens[j+start])),j) for j in pool]
            if options:
                gap,j=min(options)
                if gap<=2:pairs.append((i+start,j+start));pool.remove(j)
    if not pairs:return dict(pairs=0)
    rng=random.Random(OPT["seed"]);rng.shuffle(pairs);pairs=pairs[:128]
    probes=[];bounds=[]
    for i,j in pairs:
        for a,b in ((i,i),(i,j),(j,i),(j,j)):
            probes.append((a,b));bounds.append(int(store.lens[a]))
    probs=[]
    for idx in range(0,len(probes),32):
        batch=probes[idx:idx+32]
        parts=[x for p in batch for x in p]
        x,m=store.batch(parts)
        y=[torch.cat([x[j][m[j]],x[j+1][m[j+1]]],0) for j in range(0,len(parts),2)]
        lens=torch.tensor(list(map(len,y)),device=x.device)
        xx=nn.utils.rnn.pad_sequence(y,batch_first=True)
        mask=torch.arange(xx.shape[1],device=x.device)[None,:]<lens[:,None]
        pp=project(head(xx,mask).log_softmax(-1)).exp().cpu().numpy()
        for u,r in zip(pp,y):probs.append(u[:len(r)].astype(np.float64))
    _,med,paths=decode(probs)
    hit=[]
    for k,(boundary,path) in enumerate(zip(bounds,paths)):
        first,second=((1,1),(1,0),(0,1),(0,0))[k%4]
        hit.append(int(sum(t<boundary for t,s in path)==first and sum(t>=boundary for t,s in path)==second
                       and med[k]==first+second))
    return dict(pairs=len(pairs),exact_side=[sum(hit[i::4]) for i in range(4)],
                exact_count=[med[i::4].count(n) for i,n in enumerate((2,1,1,0))],
                both_swaps=sum(hit[i+1]*hit[i+2] for i in range(0,len(hit),4)),
                all_four=sum(all(hit[i:i+4]) for i in range(0,len(hit),4)))

def audit(rows,store,ids,q,med,paths):
    ys=[negative(seq(r[3])) for r in rows]
    lens=[int(store.lens[i]) for i in ids]
    return dict(groups={k:counts(ys,med,paths,v) for k,v in groups(rows).items()},
                same_frames=paired(rows,lens,ys,q,med,0),near_frames=paired(rows,lens,ys,q,med,2))

def miss_probability(q,n):
    # No extrapolation from the top-coded count bucket.
    return float(q[n+1:].sum()) if n<K else None

def trigger(q,n):
    p=miss_probability(q,n)
    return p is not None and p>=OPT["alert"]

def compare(rows,candidates,q,med,paths,lens):
    ys=[negative(seq(r[3])) for r in rows]
    truth=list(map(len,ys))
    summary={};private=[];flags={}
    for name,hyp in candidates.items():
        spoken=[negative(seq(t)) for t,_ in hyp]
        sizes=list(map(len,spoken))
        pred=[trigger(q[i],n) for i,n in enumerate(sizes)]
        marks=[bool(w.MARK.search(t)) for t,_ in hyp]
        flags[name]=pred
        def report(indices):
            miss=[truth[i]>sizes[i] for i in indices]
            fired=[pred[i] for i in indices]
            naked=[not marks[i] for i in indices]
            hits=[i for i in indices if pred[i] and truth[i]>sizes[i]]
            return dict(n=len(indices),warnings=sum(fired),deficit=tally(miss,fired),
                        no_previous_mark=tally([x for x,m in zip(miss,naked) if m],
                                               [x for x,m in zip(fired,naked) if m]),
                        zero_to_positive=tally([truth[i]>0 for i in indices if sizes[i]==0],
                                                [pred[i] for i in indices if sizes[i]==0]),
                        one_to_multi=tally([truth[i]>=2 for i in indices if sizes[i]==1],
                                            [pred[i] for i in indices if sizes[i]==1]),
                        extra=sum(sizes[i]>truth[i] for i in indices),
                        equal_count_order_disagreement=sum(sizes[i]==truth[i] and spoken[i]!=ys[i] for i in indices),
                        unscored=sum(sizes[i]>=K for i in indices),
                        non_ok=sum(hyp[i][1]!="ok" for i in indices),
                        predicted_exact_among_hits=sum(med[i]==truth[i] for i in hits))
        summary[name]={g:report(ids) for g,ids in groups(rows).items()}
    for i,(n,_,_,_) in enumerate(rows):
        active=[k for k,v in flags.items() if v[i]]
        if active:
            # The order of a missing event is uncertain. Keep ALL acoustic proposals.
            times=[round((t//13)+min(.99,(8*(t%13)+4)/100),2) for t,_ in paths[i]]
            private.append(dict(row=n,frames=lens[i],count=med[i],at_seconds=times,
                                active=active,tail=[round(float(v),6) for v in q[i]]))
    return summary,private

def check_trainable(targets,lens):
    return [i for i,y in enumerate(targets)
            if max(required(y),required(negative(y)))<=int(lens[i])]

def train(resume):
    start=time.monotonic()
    versions=checkscripts()
    status("verify_cache")
    fit,cal,store,seal=read_cache()
    ys=[seq(r[3]) for r in fit]
    fit_ids=check_trainable(ys,store.lens)
    skip=set(range(len(fit)))-set(fit_ids)
    check(len(fit_ids)>40000,"too_many_infeasible_alignments")
    cal_ids=list(range(len(fit),len(fit)+len(cal)))
    truth=np.array([min(K,len(negative(seq(z[3])))) for z in cal])
    cfg=dict(method="CTC-W2-v1",scripts=versions,torch=str(torch.__version__),w1=seal,
             options=OPT,fit_order=digest([fit[i][0] for i in fit_ids]),fit_active=len(fit_ids),
             omitted=dict(Counter(fit[i][1] for i in skip)),omitted_neg=sum(bool(negative(ys[i])) for i in skip),
             fit_hist=dict(Counter(str(len(negative(ys[i]))) for i in fit_ids)))
    if (OUT/"config.json").exists():
        check(resume and read(OUT/"config.json")==cfg,"signature_mismatch")
    else:dump(OUT/"config.json",cfg)
    torch.manual_seed(OPT["seed"]);torch.cuda.manual_seed(OPT["seed"])
    head=Polarity(seal["width"],OPT["width"]).to(DEVICE)
    optimizer=torch.optim.AdamW(head.parameters(),lr=OPT["lr"],weight_decay=.015,fused=True)
    rec=dict(signature=digest(cfg),epoch=0,step=0,next=0,best_epoch=0,best_loss=None,best=None,
             curves=[],sum=0.,seen=0,spent=0.)
    if (OUT/"checkpoint.pt").exists():
        check(resume,"checkpoint_conflict")
        saved=run.verified_resume(OUT)
        rec=saved["trainer"]
        check(rec["signature"]==digest(cfg),"checkpoint_signature")
        head.load_state_dict(saved["head"]);optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"]);torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    old=rec["spent"]
    def save():
        rec["spent"]=old+time.monotonic()-start
        run.checkpoint(OUT,rec,head,optimizer)
    steps=len(run.batches(store.lens,fit_ids,OPT["batch"],OPT["seed"]))
    total=steps*OPT["epochs"]
    for epoch in range(rec["epoch"],OPT["epochs"]):
        plan=run.batches(store.lens,fit_ids,OPT["batch"],OPT["seed"]+epoch)
        check(len(plan)==steps and 0<=rec["next"]<=steps,"batch_plan")
        head.train()
        for j in range(rec["next"],steps):
            if run.pause_requested(OUT):
                save();status("paused",step=rec["step"],total=total)
                raise SystemExit(75)
            idx=plan[j];step=rec["step"]+1
            lr=OPT["lr"]*min(1.,step/75.)*(.12+.88*.5*(1.+math.cos(math.pi*step/total)))
            optimizer.param_groups[0]["lr"]=lr
            optimizer.zero_grad(set_to_none=True)
            logits=head(*store.batch(idx))
            loss=objective(logits,[ys[i] for i in idx],store.lens[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            rec.update(next=j+1,step=step,seen=rec["seen"]+len(idx),sum=rec["sum"]+float(loss.detach())*len(idx))
            if step%75==0:
                status("fit",step=step,total=total,epoch=epoch+1,loss=rec["sum"]/rec["seen"],
                       lr=lr,best=rec["best_epoch"],seconds=old+time.monotonic()-start)
            if step%225==0:save()
        check(rec["seen"]==len(fit_ids),"sample_count")
        q=posterior(infer(head,store,cal_ids))
        nll=float(-np.log(q[np.arange(len(q)),truth].clip(min=1.e-15)).mean())
        check(math.isfinite(nll),"nonfinite_holdout")
        if rec["best_loss"] is None or nll<rec["best_loss"]:
            rec.update(best_loss=nll,best_epoch=epoch+1,
                       best={k:t.detach().clone().cpu() for k,t in head.state_dict().items()})
        note=dict(epoch=epoch+1,train_loss=rec["sum"]/rec["seen"],cal_count_nll=nll,
                  cal_mae=float(np.abs((q.cumsum(1)<.5).sum(1)-truth).mean()),best_epoch=rec["best_epoch"])
        rec["curves"].append(note)
        rec.update(epoch=epoch+1,next=0,seen=0,sum=0.)
        save()
        dump(OUT/"curves.json",rec["curves"])
        status("holdout",step=rec["step"],total=total,**note)
    check(rec["step"]==total,"train_steps")
    best=OUT/"best.safetensors";tmp=OUT/"best.safetensors.tmp"
    save_file(rec["best"],str(tmp))
    replace(tmp,best)
    fresh=Polarity(seal["width"],OPT["width"]).to(DEVICE)
    fresh.load_state_dict(load_file(str(best)))
    q,med,paths=decode(infer(fresh,store,cal_ids))
    nll=float(-np.log(q[np.arange(len(q)),truth].clip(min=1.e-15)).mean())
    check(abs(nll-rec["best_loss"])<1.e-5,"reload")
    report=audit(cal,store,cal_ids,q,med,paths)
    report["joined_cal_features"]=joins(fresh,cal,store,len(fit),[negative(seq(r[3])) for r in cal])
    dump(OUT/"train.json",dict(model=sha(best),checkpoint=sha(OUT/"checkpoint.pt"),
         config=cfg,config_sha256=sha(OUT/"config.json"),best_epoch=rec["best_epoch"],
         cal_count_nll=nll,curves=rec["curves"],steps=total,seconds=old+time.monotonic()-start,
         peak_mib=round(torch.cuda.max_memory_allocated()/2**20),cal=report))
    status("done",step=total,total=total,best_epoch=rec["best_epoch"],cal_count_nll=nll)

def dev1():
    from r3_witness_eval import load_candidates
    start=time.monotonic()
    versions=checkscripts()
    trained=read(OUT/"train.json");cfg=read(OUT/"config.json")
    check(trained["config"]==cfg and trained["config_sha256"]==sha(OUT/"config.json")
          and cfg["scripts"]==versions and cfg["options"]==OPT and sha(OUT/"best.safetensors")==trained["model"]
          and sha(OUT/"checkpoint.pt")==trained["checkpoint"],"unverified_model")
    rows=run.read_approved(RUNROOT,"validation")
    roster=digest([r[0] for r in rows])
    check(len(rows)==487 and roster=="60fc5486320eb385535b14cbf258f5b38ab43cea2ba1caa013cebb6874a34584",
          "roster")
    status("encode_dev1",step=0,total=len(rows))
    frozen=run.frozen()
    block=run.pack(frozen,rows,32)
    del frozen;torch.cuda.empty_cache()
    n,dim=block["q"].shape
    check(dim==cfg["w1"]["width"],"input_width")
    store=run.Store([block],n,dim,DEVICE)
    head=Polarity(dim,OPT["width"]).to(DEVICE)
    head.load_state_dict(load_file(str(OUT/"best.safetensors")))
    ids=list(range(len(rows)))
    q,med,paths=decode(infer(head,store,ids))
    report=audit(rows,store,ids,q,med,paths)
    candidates={}
    for k,(path,h) in CONTROL.items():
        f=P("runs")/path
        check(f.resolve()==P.cwd()/f and sha(f)==h,"candidate_signature")
        candidates[k]=load_candidates(f,rows)
    warnings,private=compare(rows,candidates,q,med,paths,store.lens.tolist())
    alerts=OUT/"alerts_private.json"
    if alerts.exists():check(read(alerts)==private,"different_private_output")
    else:dump(alerts,private)
    dump(OUT/"summary.json",dict(sha256=sha(OUT/"train.json"),model=trained["model"],roster=roster,
         candidates={k:h for k,(_,h) in CONTROL.items()},threshold=OPT["alert"],counts=report,
         warnings=warnings,alerts_union=len(private),alerts_sha256=sha(alerts),
         seconds=time.monotonic()-start,peak_mib=round(torch.cuda.max_memory_allocated()/2**20)))
    status("dev1_done",step=len(rows),total=len(rows),alerts_union=len(private))

def selfcheck():
    torch.manual_seed(45);torch.set_num_threads(1)
    check(negative(seq("弗是搓……弗是搓"))==[1,1] and negative(seq("不是搓就是唱"))==[1],
          "negation_count")
    check(negative(seq("不对，没去，[不确定]没来。"))==[1,2,2],"negation_order")
    check(negative(seq("[听不清][不确定]"))==[],"mark")
    check(check_trainable([[2,2],[1],[]],[2,1,1])==[1,2],"infeasible_guard")
    rng=np.random.default_rng(43)
    probs=[];expected=[]
    for n in [3,1,5,4,2,4]:
        p=rng.dirichlet([3,1,1,1,1],n)
        probs.append(p)
        q=np.zeros(K+1);best={}
        for path in itertools.product(range(5),repeat=n):
            seqp=[[i,s] for i,s in enumerate(path) if s!=0 and (i==0 or s!=path[i-1])]
            m=len(seqp);v=np.prod(p[np.arange(n),list(path)])
            q[m]+=v
            if m not in best or best[m][0]<v:best[m]=(v,seqp)
        for k,(v,events) in best.items():
            check(viterbi(p,k)==events,"viterbi")
        expected.append(q)
    check(np.allclose(posterior(probs),expected,atol=1.e-12),"count_exact")
    a=np.eye(5)[[1,1,0,1,1,0]]
    b=np.eye(5)[[0,0,1,1,1,0]]
    c=np.eye(5)[[0]*6]
    q,med,paths=decode([a,b,c,np.tile(a,(6,1))])
    check(med==[2,1,0,K] and trigger(q[0],1) and not trigger(q[1],1) and not trigger(q[-1],K),"trigger")
    rows=[(1,"x",None,"不是，不是"),(2,"x",None,"不"),(3,"y",None,"是"),(4,"x",None,"没")]
    summary,private=compare(rows,{"toy":[("不是","ok"),("不","ok"),("是","ok"),("[不确定]","ok")]},
                            q,med,paths,[6]*3+[36])
    check(summary["toy"]["all"]["deficit"]["tp"]==2 and len(private)==2,"warning")
    pairs=paired(rows,[6,6,6,36],[[1,1],[1],[],[2]],q,med,0)
    check(pairs["all"]["pairs"]==1 and pairs["all"]["different_wtl"]==[1,0,0],"match")
    logits=torch.randn(3,9,V,requires_grad=True)
    prob=project(logits.log_softmax(-1)).exp()
    check(torch.allclose(prob.sum(-1),torch.ones(3,9)),"projection")
    for targets in ([[1,6,1],[],[3,3]],[[],[],[]]):
        loss=objective(logits,targets,[9,4,3])
        loss.backward()
        check(torch.isfinite(loss) and torch.isfinite(logits.grad).all(),"finite")
    check(logits.grad[1,4:].abs().max()==0.,"invalid_frame_grad")
    head=Polarity(10,32).eval()
    x=torch.randn(5,18,10)
    lengths=torch.tensor([12,18,17,10,3]);mask=torch.arange(18)[None,:]<lengths[:,None]
    y=head(x,mask)
    x[~mask]=42
    check(torch.equal(head(x,mask)[mask],y[mask]),"padding")
    check(torch.allclose(y[0,:12],head(x[:1,:12],mask[:1,:12])[0],atol=1.e-6),"isolation")
    optimizer=torch.optim.AdamW(head.parameters(),lr=.002)
    head.train()
    for step in range(4):
        optimizer.zero_grad()
        loss=objective(head(x,mask),[[1,6,1],[2,2],[6,7],[],[1,1]],lengths)
        loss.backward();optimizer.step()
        check(torch.isfinite(loss),"update")
    fake_q,fake_s=w.quantize(x[mask])
    store=run.Store([dict(q=fake_q,s=fake_s,lengths=lengths)],len(fake_q),10,torch.device("cpu"))
    idx=[0,1,2,3]
    q,med,paths=decode(infer(head,store,idx))
    audit(rows,store,idx,q,med,paths)
    j=joins(head,rows,store,0,[[1],[2],[],[]])
    check(j["pairs"]==1,"joins")
    print("[PASS] W2 synthetic CPU only, CTC/exact counts/Viterbi/repeats/empty/padding/controls")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["selfcheck","train","dev1"])
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.action=="selfcheck":
        return selfcheck()
    import fcntl
    os.umask(0o077)
    check(P.cwd()==RUNROOT and W1.resolve()==RUNROOT/W1 and OUT.resolve()==RUNROOT/OUT,"working_directory")
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"single_gpu")
    if a.action=="train" and not a.resume:
        OUT.mkdir(mode=0o700,exist_ok=False)
    check(OUT.is_dir() and not any(x.is_symlink() for x in OUT.iterdir()),"output_guard")
    with (OUT/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=="train":
            check(not (OUT/"train.json").exists() and not (OUT/"summary.json").exists(),"already_complete")
            signal.signal(signal.SIGTERM,run.signal_pause)
            signal.signal(signal.SIGINT,run.signal_pause)
            train(a.resume)
        else:
            check(not a.resume and not (OUT/"summary.json").exists(),"already_evaluated")
            dev1()
    print("[DONE]",flush=True)

if __name__=="__main__":
    try:main()
    except Exception as e:
        # Suppress possible original paths/messages, especially on failed waveform reads.
        trace=e.__traceback__;lines=[]
        while trace is not None:
            if P(trace.tb_frame.f_code.co_filename).name in (P(__file__).name,*W1_HASHES):
                lines.append(trace.tb_lineno)
            trace=trace.tb_next
        print("[ERROR]",type(e).__name__,lines,flush=True)
        raise SystemExit(1)
