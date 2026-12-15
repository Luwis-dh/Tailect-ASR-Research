"""M01 train-only acoustic relation pilot. No reference text reaches the query scorer."""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import os
from pathlib import Path
import random
import signal
import time

import r3_order_count as o
import r3_witness_run as w
import r3_sem as s
from r3_sem import check
from r3_witness_run import read,dump,digest,sha
import numpy as np
import torch
from safetensors.torch import load_file, save_file

START=time.monotonic()
HISTORY=w.ROOT/"tt_asr_R01"
CACHE=Path("runs/R03_W1")
DEVICE=torch.device("cuda:0")


def bind(path,d):
    if path.exists():
        check(read(path)==d,"stale_"+path.name)
    else:
        dump(path,d)


def status(dest,stage,**kw):
    d=dict(stage=stage,seconds=round(time.monotonic()-START,2),ts=time.time(),**kw)
    print("[M01]",w.compact(d),flush=True)
    dump(dest/"progress.json",d)


def initial():
    cfg=read(CACHE/"config.json")
    selection=read(CACHE/"selection.json")
    check(cfg["selection"]==digest(selection) and cfg["base"]==w.BASE_HASHES and
          cfg["scripts"]["witness"]==sha(w.w.__file__),"cache_version")
    rows=selection["fit"]+selection["cal"]
    index={i:j for j,i in enumerate(rows)}
    ids=[int(t) for t in (HISTORY/"runs/R02_audit/train.ids").read_text().split()]
    check(digest(ids)==o.ALLOW_SHA and len(index)==len(rows) and set(index)<=set(ids)
          and sha(o.TRAIN)==o.TRAIN_SHA and o.TRAIN.resolve()==o.TRAIN,"train_binding")
    permit=set(ids)
    speakers={}
    sources={}
    voices={}
    for n,z in enumerate(o.train_metadata(HISTORY/"runs/R02_audit/train_private.json"),1):
        if n not in permit:
            continue
        check(z[0]==n,"train_metadata")
        if z[1] not in ("magic","scene"):
            continue
        sources[n]=z[1]
        if n in index and z[1]=="magic" and 1.1<=float(z[2])<=8.0:
            who=o.speaker(z[5],speakers)
            if who:
                voices[n]=who
    check(n==129270,"metadata_count")
    docs={}
    prior=set()
    # Do not parse any yubao labels until the dictionary has been fixed.
    with o.TRAIN.open("rb") as f:
        for i,line in enumerate(f,1):
            if i not in sources:
                continue
            item=w.json.loads(line)
            check(item["text"].startswith(w.TAG) and w.source(Path(item["audio"]))==sources[i],"source")
            key,widths=o.script(item["text"][len(w.TAG):])
            if 1<=len(key)<=5:
                prior.add(key)
            if i in voices and 8<=len(key)<=50:
                d=s.Doc(index[i],voices[i],key,widths)
                if key not in docs or s.fingerprint(i)<s.fingerprint(rows[docs[key].index]):
                    docs[key]=d
    ordered=sorted(docs.values(),key=lambda d:s.fingerprint(d.index))
    fit,held,banned=s.reserve(ordered,prior)
    dictionary=set(b.term for b in held)
    check(all(set(s.all_words(d.key))&dictionary=={b.term} for b in held for d in b.docs),
          "support_cross_labels")
    return cfg,selection,fit,held,dict(docs=len(ordered),excluded_for_eval=banned,
       support_prior=sum(b.term in prior for b in held),scripts_disjoint=True,
       support_known_reader_ids=len({d.speaker for b in held for d in b.docs}),
       fit_known_reader_ids=len({d.speaker for b in fit for d in b.docs}),
       fit_by_width=dict(Counter(str(len(b.term)) for b in fit)),
       support_by_width=dict(Counter(str(len(b.term)) for b in held)),
       fit_count=len(fit),support_count=len(held))


def preflight(dest):
    cfg,sel,fit,held,counts=initial()
    def sig(pool):
        return digest([(b.term,[(d.index,d.speaker) for d in b.docs],b.frequency) for b in pool])
    ledger=dict(script=sha(__file__),model=sha(s.__file__),selection=digest(sel),fit_sha=sig(fit),
                support_sha=sig(held),train=o.TRAIN_SHA,allow=o.ALLOW_SHA,order=sha(o.__file__),
                helper=sha(w.__file__),cache_configuration=digest(cfg),seed=s.SEED,
                epochs=s.EPOCHS,batch=s.BS,minimum_queries=s.MIN_TEST,minimum_fit=s.MIN_FIT,
                counts=counts)
    bind(dest/"design.json",ledger)
    status(dest,"support_frozen",**counts)
    # Only now check independent short targets. Never feed them to fitting.
    rows=w.read_approved(HISTORY,"train")
    actual=w.train_partition(rows,cfg["seed"],cfg["n_fit"],cfg["n_cal"])
    check([r[0] for r in actual[0]]==sel["fit"] and [r[0] for r in actual[1]]==sel["cal"],"cache_population")
    queries=[r for r in rows if r[1]=="yubao_sentence" and 1<=len(o.normalize(r[3]))<=5]
    keys=[o.normalize(r[3]) for r in queries]
    terms={b.term for b in held}
    covered=set(keys)&terms
    n_multi=sum(len(t)>=2 for t in covered)
    conditions=[]
    if len(fit)<s.MIN_FIT:
        conditions.append("too_few_training_tasks")
    if len(held)<64:
        conditions.append("too_few_choices")
    if n_multi<s.MIN_TEST:
        conditions.append("too_few_covered_multichar_types")
    summary=dict(design=ledger,train_query_count=len(queries),train_query_types=len(set(keys)),
                 train_query_sha=digest([r[0] for r in queries]),covered_types=len(covered),
                 covered_multi_types=n_multi,covered_multi_audio=sum(k in terms and len(k)>=2 for k in keys),
                 covered_widths=dict(Counter(str(len(k)) for k in covered)),unknown_query_speakers=True,
                 stop_reasons=conditions)
    bind(dest/"support.json",summary)
    return sel,fit,held,queries,summary


def cache(sel):
    ids=sel["fit"]+sel["cal"]
    total=0
    parts=[]
    hashes=[]
    dims=set()
    for i in range(0,len(ids),1024):
        f=CACHE/"cache"/("block-%04d.safetensors"%(i//1024))
        record=read(f.with_suffix(".json"))
        check(sha(f)==record["sha256"] and record["ids"]==digest(ids[i:i+1024]),"frame_cache_identity")
        parts.append(f)
        hashes.append(record["sha256"])
        total+=record["frames"]
        dims.add(record["dim"])
    check(len(dims)==1,"cache_dim")
    dim=dims.pop()
    store=w.Store((load_file(str(f)) for f in parts),total,dim,DEVICE)
    check(len(store.lens)==len(ids),"cache_count")
    return store,dim,digest(hashes)


def learn(dest,fit,store,dim,signature):
    model=s.Relation(dim).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.01)
    path=dest/"resume.pt"
    curves=[]
    if path.exists():
        state=torch.load(path,map_location=DEVICE,weights_only=True)
        check(state["signature"]==signature,"changed_training")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        curves=state["curves"]
    for epoch in range(len(curves),s.EPOCHS):
        rng=random.Random(s.SEED+epoch)
        groups=list(fit)
        rng.shuffle(groups)
        total=0
        loss_sum=0.
        correct=0
        masked=0
        pairs=0
        for i in range(0,len(groups),s.BS):
            if w.pause_requested(dest):
                return None,None
            group=groups[i:i+s.BS]
            if len(group)<4:
                continue
            valid=s.valid_pairs(group)
            check(valid.diagonal().all(),"invalid_target")
            pairs+=valid.size-len(group)
            masked+=int((~valid).sum())
            idx=[]
            for b in group:
                docs=list(b.docs)
                rng.shuffle(docs)
                idx.extend(d.index for d in docs)
            x,m=store.batch(idx)
            opt.zero_grad(set_to_none=True)
            cost,hits=s.loss(model,x,m,torch.as_tensor(valid,device=DEVICE))
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss_sum+=float(cost.detach())*len(group)
            total+=len(group)
            correct+=int(hits)
        curves.append(dict(epoch=epoch+1,mean_loss=round(loss_sum/total,6),tasks=total,
                       in_batch_accuracy=round(correct/total,5),masked_fraction=round(masked/pairs,5)))
        tmp=dest/"resume.tmp"
        torch.save(dict(signature=signature,curves=curves,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
        w.replace(tmp,path)
        status(dest,"fitting",**curves[-1])
    tmp=dest/"relation.tmp"
    save_file({k:v.detach().cpu() for k,v in model.state_dict().items()},str(tmp))
    w.replace(tmp,dest/"relation.safetensors")
    fresh=s.Relation(dim)
    fresh.load_state_dict(load_file(str(dest/"relation.safetensors")))
    return fresh.eval().to(DEVICE),curves


@torch.inference_mode()
def prototypes(store,held,encoder):
    vectors=[]
    for j in range(0,len(held),16):
        chunk=held[j:j+16]
        x,m=store.batch([d.index for b in chunk for d in b.docs])
        z=encoder(x,m)
        vectors.append(s.consensus(z.view(len(chunk),3,m.shape[1],-1),m.view(len(chunk),3,-1)))
    return torch.cat(vectors)


@torch.inference_mode()
def query_rank(query_store,vectors,encoder):
    out=[]
    for i in range(0,len(query_store.lens),32):
        ids=list(range(i,min(len(query_store.lens),i+32)))
        x,m=query_store.batch(ids)
        value=s.scores(encoder(x,m),m,vectors)
        check(torch.isfinite(value).all().item(),"nonfinite")
        out.append(value.topk(3,dim=-1).indices.cpu().numpy())
    return np.concatenate(out)


def query_cache(queries):
    # Frozen base, complete original approved train waveforms only.
    wrapper=w.frozen()
    block=w.pack(wrapper,queries,32)
    n,dim=block["q"].shape
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return w.Store([block],n,dim,DEVICE)


def run(args):
    import fcntl
    os.umask(0o077)
    dest=args.work
    check(dest.name.startswith("R03_M01") and dest.resolve().is_relative_to(w.ROOT) and not dest.is_symlink(),
          "output_path")
    dest.mkdir(exist_ok=True,parents=True)
    guard=(dest/"job.lock").open("a+")
    fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGUSR1,w.signal_pause)
    signal.signal(signal.SIGTERM,w.signal_pause)
    status(dest,"training_index")
    sel,fit,held,queries,summary=preflight(dest)
    if summary["stop_reasons"] or args.count_only:
        status(dest,"insufficient_support" if summary["stop_reasons"] else "count_only",
               reasons=summary["stop_reasons"],covered=summary["covered_multi_types"])
        return
    if w.pause_requested(dest):
        return status(dest,"paused")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"single_GPU_bf16")
    torch.manual_seed(s.SEED)
    torch.set_num_threads(1)
    store,dim,cache_hash=cache(sel)
    sig=digest(dict(summary=summary,cache=cache_hash,torch=str(torch.__version__),dim=dim))
    model,curves=learn(dest,fit,store,dim,sig)
    if model is None or w.pause_requested(dest):
        return status(dest,"paused")
    status(dest,"support_prototypes")
    learned=prototypes(store,held,model)
    raw=prototypes(store,held,s.raw)
    del store
    gc.collect()
    torch.cuda.empty_cache()
    if w.pause_requested(dest):
        return status(dest,"paused")
    status(dest,"train_query_encoding",queries=len(queries))
    query=query_cache(queries)
    ranks=query_rank(query,learned,model)
    origin=query_rank(query,raw,s.raw)
    # All audio predictions are fixed at this point. Labels only for diagnostics below.
    keys=[o.normalize(r[3]) for r in queries]
    index=s.shuffled_controls(keys,query.lens)
    frequency=sorted(range(len(held)),key=lambda k:(-held[k].frequency,s.fingerprint(held[k].term)))[:3]
    random_order=np.random.default_rng(s.SEED).permutation(len(held))
    shuffled=np.zeros(len(held),dtype=int)
    shuffled[random_order]=np.roll(random_order,1)
    check(not np.any(shuffled==np.arange(len(held))),"counterfactual_derangement")
    rankings=dict(learned=ranks,raw=origin,wrong=ranks[index],permuted=shuffled[ranks],
                  frequency=np.repeat(np.array([frequency]),len(keys),axis=0))
    metrics=s.summarize(keys,[b.term for b in held],rankings)
    metrics.update(signature=sig,cache_sha=cache_hash,relation_sha=sha(dest/"relation.safetensors"),
                   curves=curves,summary=summary,control_unique_queries=len(set(index.tolist())),
                   peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                   host_peak_MiB=o.ram_mib(),session_s=round(time.monotonic()-START,3),
                   scope="Original training only. Unknown short-query speaker identity. "
                         "Three long speakers per class by provided ID. No translation accuracy estimate.")
    dump(dest/"summary.json",metrics)
    status(dest,"finished",investigate=metrics["investigate"],covered=summary["covered_multi_types"])


def selfcheck():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    def doc(i,text,who=None):
        key,width=o.script(text)
        return s.Doc(i,i+1 if who is None else who,key,width)
    names=["天气","价格","书包","橘子","海边","教室","运动","火车"]
    docs=[]
    for name in names:
        for j in range(5):
            i=len(docs)
            flank="".join(chr(0x5400+(8*i+k)) for k in range(8))
            docs.append(doc(i,flank[:4]+name+flank[4:]))
    docs.append(doc(110,"随便打个比方天，气"))
    fit,held,_=s.reserve(docs,set(names))
    check(held and fit,"synthetic_bags")
    check(all(not any(b.term in d.key for b in held) for g in fit for d in g.docs),"no_held_in_fit")
    check(not s.pick(names[0],[doc(i,d.key,1) for i,d in enumerate(docs[:5])],3),"speaker_exclusion")
    a=fit[0]
    b=s.Bag("海岸",tuple(doc(300+i,"海岸"+a.term+str(i)) for i in range(4)),4)
    check(not s.valid_pairs([a,b])[0,1],"false_negative_mask")
    model=s.Relation(24)
    x=torch.randn(16,17,24)
    mask=torch.ones((16,17),dtype=torch.bool)
    mask[:,12:]=False
    y=x.clone()
    y[:,12:]=500
    check(torch.equal(model(x,mask),model(y,mask)),"padding")
    loss,hits=s.loss(model,x,mask,torch.ones((4,4),dtype=torch.bool))
    loss.backward()
    check(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),
          "backprop")
    z=torch.eye(6)[:,None,None,:].repeat(1,3,4,1)
    valid=torch.ones(z.shape[:-1],dtype=torch.bool)
    proto=s.consensus(z,valid)
    vector=s.scores(z[:,0],valid[:,0],proto)
    check(torch.equal(vector.argmax(1),torch.arange(6)),"semantic_retrieval")
    keys=names+names
    order=s.shuffled_controls(keys,np.arange(len(keys)))
    check(all(keys[i]!=keys[j] for i,j in enumerate(order)),"swap")
    ranks=np.tile(np.arange(3)[None,:],(len(keys),1))
    report=s.summarize(keys,names,{k:ranks for k in ("learned","raw","wrong","permuted","frequency")})
    check(not report["investigate"] and report["covered_multi"]["types"]==len(names),"gate")
    w.compact(report)
    print("[M01 PASS] synthetic exclusion, multi-reader support, false negatives, backward, scoring, controls")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=Path("runs/R03_M01"))
    p.add_argument("--count-only",action="store_true")
    p.add_argument("--selfcheck",action="store_true")
    args=p.parse_args()
    return selfcheck() if args.selfcheck else run(args)


if __name__=="__main__":
    main()
