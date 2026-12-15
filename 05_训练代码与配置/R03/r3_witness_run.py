"""W1 driver. Train does not open validation or candidate files. Eval only admits dev1."""
import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
import r3_witness as w
from r3_witness import check,sha

ROOT=Path("/root/autodl-tmp")
DATA=ROOT/"tiantai_ready_1214"
BASE=ROOT/"Qwen3-ASR-1.7B"
TAG="language Tiantai<asr_text>"
CAP=6*1024**3-2*1024**2  # leave room for small per-shard receipts
PAUSE=False
SPLITS={
    "train":(129270,"f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b",
             "97b52e82d7115cf6f258309c6d1c9f3bd7ac49bf5f3a5cf6bd1e612ab5e4842e"),
    "validation":(6234,"0969e71bf800946bea6154ad16edd5dfc49d3907d5bc2d6864c12ece53771bb1",
                  "6382ea81580269789908d0d99598fd762ea7acad88fa81bb1e82e265d4a204a3")}
BASE_HASHES={
    "model-00001-of-00002.safetensors":"a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
    "model-00002-of-00002.safetensors":"6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
    "model.safetensors.index.json":"f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60",
    "config.json":"2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f",
    "preprocessor_config.json":"45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d"}


def compact(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)


def digest(value):
    return hashlib.sha256(compact(value).encode("utf8")).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def replace(tmp,dest):
    with open(tmp,"rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp,dest)
    if os.name=="posix":
        fd=os.open(dest.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)


def dump(path,obj):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(compact(obj)+"\n",encoding="utf8")
    replace(tmp,path)


def progress(dest,stage,**kwargs):
    d=dict(stage=stage,ts=time.time(),peak_mib=round(torch.cuda.max_memory_allocated()/2**20),**kwargs)
    print("[W1]",compact(d),flush=True)
    dump(dest/"progress.json",d)


def signal_pause(*args):
    global PAUSE
    PAUSE=True


def pause_requested(dest):
    return PAUSE or (dest/"PAUSE").exists()


def source(p):
    parts=p.relative_to(DATA/"audio").parts
    check(".." not in parts,"unsafe_audio_path")
    allowed={"110_audio","magic","scene","ttrjs","douyin","yubao_sentence","yubao_vocabulary","luyin"}
    keys=allowed.intersection(parts[:-1])
    check(len(keys)==1,"source")
    k=keys.pop()
    i=parts.index(k)
    return "audio/110_audio" if k=="110_audio" and i and parts[i-1]=="audio" else k


def read_approved(old,split):
    check(split in SPLITS,"split")
    expected,manifest_hash,ids_hash=SPLITS[split]
    runs=old/"runs"
    numbers=[int(t) for t in (runs/"R02_audit"/(split+".ids")).read_text().split()]
    check(numbers==sorted(set(numbers)) and digest(numbers)==ids_hash,"R02_allowlist_mismatch")
    ids=set(numbers)
    if split=="validation":
        for key in read(runs/"R02_probe/ids.json"):
            check(re.fullmatch("validation-[0-9]+",key),"bad_probe_id")
            ids.add(int(key.split("-")[1]))
        ids.update([637,3131,3435,4095])
        roster=["validation-"+str(i) for i in sorted(ids)]
        check(len(roster)==487 and roster==read(runs/"R02_mid/ids.json"),"dev1_487_only")
    path=DATA/(split+".jsonl")
    check(path.resolve()==path and sha(path)==manifest_hash,"manifest_hash")
    rows=[]
    with path.open("rb") as f:
        for n,raw in enumerate(f,1):
            if n not in ids:continue
            x=json.loads(raw)
            a=Path(x["audio"])
            t=x["text"]
            check(x.get("split",split)==split and t.startswith(TAG) and t.count("<asr_text>")==1,
                  "manifest_format")
            t=t[len(TAG):].strip()
            check(t and "<|" not in t,"label")
            rows.append((n,source(a),a,t))
    check(n==expected and len(rows)==len(ids),"split_count")
    return rows


def train_partition(rows,seed,n_fit,n_cal):
    # Group by normalized script. A duplicated script cannot cross fit/calibration.
    fit,cal=[],[]
    for r in rows:
        key=(str(seed)+"|"+w.norm(r[3])).encode()
        val=int.from_bytes(hashlib.sha256(key).digest()[:4],"little")
        (cal if val%8==0 else fit).append(r)
    rng=random.Random(seed)
    rng.shuffle(fit);rng.shuffle(cal)
    check(len(fit)>=n_fit and len(cal)>=n_cal,"split_too_small")
    fit,cal=fit[:n_fit],cal[:n_cal]
    check(not {w.norm(r[3]) for r in fit}.intersection(w.norm(r[3]) for r in cal),"script_overlap")
    return fit,cal


def waveform(row):
    import soundfile as sf
    import soxr
    p=row[2]
    check(p.resolve(strict=True).is_relative_to((DATA/"audio").resolve()),"outside_audio_dir")
    x,sr=sf.read(p,dtype="float32",always_2d=True)
    check(0<len(x)<=30*sr and np.isfinite(x).all(),"audio_duration_or_values")
    y=x.mean(1)
    if x.shape[1]>1 and y.std()<.12*x.std():
        y=x[:,x.std(axis=0).argmax()]
    if sr!=16000:
        y=soxr.resample(y,sr,16000)
    check(0<len(y)<=480000,"no_truncation")
    return y


def frozen():
    from qwen_asr import Qwen3ASRModel
    for k,v in BASE_HASHES.items():
        check(sha(BASE/k)==v,"original_model_hash")
    check(not (BASE/"model.safetensors").exists(),"unexpected_unsharded_override")
    model=Qwen3ASRModel.from_pretrained(str(BASE),dtype=torch.bfloat16,device_map="cuda:0",
                         local_files_only=True,attn_implementation="flash_attention_2")
    model.model.eval().requires_grad_(False)
    w.prepare_tower(model)
    # Deterministic synthetic inputs only, check independence before encoding real rows.
    a=np.sin(np.arange(26700)*.07).astype("float32")*.1
    b=np.cos(np.arange(53456)*.09).astype("float32")*.05
    x=w.encode(model,[a,b])[0]
    y=w.encode(model,[a,np.roll(b,1800)])[0]
    z=w.encode(model,[a])[0]
    sim=F.cosine_similarity(x.float(),z.float(),dim=-1).mean().item()
    check(torch.equal(x,y) and sim>.99,"packed_audio_isolation")
    print("[ISOLATION]",len(x),x.shape[1],round(sim,6),flush=True)
    return model


def safe_encode(model,waves):
    try:
        return w.encode(model,waves)
    except torch.cuda.OutOfMemoryError:
        if len(waves)==1:raise
    torch.cuda.empty_cache()
    cut=len(waves)//2
    return safe_encode(model,waves[:cut])+safe_encode(model,waves[cut:])


def pack(model,rows,batch):
    """Transient length buckets inside a shard, restore the original order on disk."""
    q_chunks,scale_chunks,lengths=[],[],[]
    for i in range(0,len(rows),128):
        xs=[waveform(r) for r in rows[i:i+128]]
        order=sorted(range(len(xs)),key=lambda j:len(xs[j]))
        results=[None]*len(xs)
        for start in range(0,len(xs),batch):
            idx=order[start:start+batch]
            for j,h in zip(idx,safe_encode(model,[xs[j] for j in idx]),strict=True):
                results[j]=h
        q,s=w.quantize(torch.cat(results,dim=0))
        q_chunks.append(q.cpu());scale_chunks.append(s.cpu())
        lengths.extend(map(len,results))
    return {"q":torch.cat(q_chunks),"s":torch.cat(scale_chunks),"lengths":torch.tensor(lengths,dtype=torch.int32)}


def cache_train(dest,rows,batch):
    folder=dest/"cache"
    folder.mkdir(exist_ok=True)
    check(not folder.is_symlink(),"cache_symlink")
    parts=[]
    for n in range(0,len(rows),1024):
        chunk=rows[n:n+1024]
        p=folder/("block-%04d.safetensors"%(n//1024))
        m=p.with_suffix(".json")
        parts.append((chunk,p,m))
    used=0;done=0;cached=[];pending=[];frame_total=0;dim=None
    for chunk,p,m in parts:
        if not m.exists():
            pending.append((chunk,p,m))
            continue
        d=read(m)
        check(d["ids"]==digest([r[0] for r in chunk]) and p.is_file() and sha(p)==d["sha256"],
              "corrupt_or_mismatched_cache")
        used+=p.stat().st_size;done+=len(chunk)
        cached.append((p,d["frames"]))
        frame_total+=d["frames"];dim=d["dim"]
    check(used<=CAP,"cache_cap")
    if pending:
        progress(dest,"prepare",done=done,total=len(rows),cache_bytes=used)
        model=frozen()
        start=time.monotonic();start_count=done
        for chunk,p,m in pending:
            if pause_requested(dest):break
            block=pack(model,chunk,batch)
            size=sum(v.numel()*v.element_size() for v in block.values())+4096
            check(used+size<=CAP and shutil.disk_usage(folder).free>size+512*1024**2,"cache_space")
            tmp=p.with_name(p.name+".tmp")
            save_file(block,str(tmp));replace(tmp,p)
            frames,dim=block["q"].shape
            dump(m,dict(ids=digest([r[0] for r in chunk]),sha256=sha(p),dim=dim,frames=frames))
            done+=len(chunk);frame_total+=frames;used+=p.stat().st_size
            cached.append((p,frames))
            sps=(done-start_count)/(time.monotonic()-start)
            progress(dest,"encode",done=done,total=len(rows),cache_bytes=used,sps=round(sps,2),
                     eta_seconds=round((len(rows)-done)/sps))
        del model
        torch.cuda.empty_cache()
    if pause_requested(dest):
        progress(dest,"paused",done=done,total=len(rows));return None
    check(done==len(rows) and len(cached)==len(parts),"incomplete_cache")
    return sorted(cached),frame_total,dim


class Store:
    def __init__(self,blocks,n_frames,dim,device):
        self.q=torch.empty((n_frames,dim),device=device,dtype=torch.int8)
        self.s=torch.empty((n_frames,1),device=device,dtype=torch.float16)
        lengths=[];p=0
        for d in blocks:
            n=len(d["q"]);lens=d["lengths"].tolist()
            check(sum(lens)==n and min(lens)>0 and max(lens)<=390 and d["q"].shape==(n,dim),"block_shape")
            self.q[p:p+n].copy_(d["q"]);self.s[p:p+n].copy_(d["s"])
            lengths.extend(lens);p+=n
        check(p==n_frames,"cache_count")
        self.lens=np.array(lengths,dtype=np.int64)
        self.offset=np.cumsum(self.lens)-self.lens
        self.device=device

    def batch(self,idx):
        lens=self.lens[idx]
        t=torch.arange(int(lens.max()),device=self.device)
        valid=t[None,:]<torch.as_tensor(lens,device=self.device)[:,None]
        loc=(torch.as_tensor(self.offset[idx],device=self.device)[:,None]+t[None,:]).masked_fill(~valid,0)
        ix=loc.reshape(-1)
        x=self.q.index_select(0,ix).float()*self.s.index_select(0,ix).float()
        return x.view(len(idx),len(t),-1),valid


def batches(lens,indices,batch,seed=None):
    rng=random.Random(seed)
    buckets=defaultdict(list);result=[]
    for i in indices:buckets[int(lens[i])//16].append(i)
    for bucket in buckets.values():
        if seed is not None:rng.shuffle(bucket)
        k=min(batch,max(1,12288//int(lens[bucket].max())))
        result.extend(bucket[i:i+k] for i in range(0,len(bucket),k))
    if seed is not None:rng.shuffle(result)
    return result


@torch.no_grad()
def predict(head,store,indices):
    head.eval()
    out=np.empty((len(indices),head.output.out_features),dtype=np.float32)
    start=indices[0]
    for ids in batches(store.lens,indices,128):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=store.device.type=="cuda"):
            pred=head(*store.batch(ids))
        out[np.array(ids)-start]=pred.float().cpu().numpy()
    check(np.isfinite(out).all(),"nonfinite_prediction")
    return out


def checkpoint(dest,trainer,head,optimizer):
    state=dict(trainer=trainer,head=head.state_dict(),optimizer=optimizer.state_dict(),
               rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
    tmp=dest/"checkpoint.pt.tmp"
    torch.save(state,tmp)
    # If interrupted between the two renames, the pending receipt covers the new state.
    pending=dest/"checkpoint.pending"
    dump(pending,dict(sha256=sha(tmp),epoch=trainer["epoch"],
          next_batch=trainer["next"],step=trainer["step"],best_epoch=trainer["best_epoch"]))
    replace(tmp,dest/"checkpoint.pt")
    replace(pending,dest/"checkpoint.json")


def verified_resume(dest):
    p=dest/"checkpoint.pt";h=sha(p)
    for path in [dest/"checkpoint.json",dest/"checkpoint.pending"]:
        if path.exists() and read(path)["sha256"]==h:
            state=torch.load(p,map_location="cpu",weights_only=True)
            check(state["trainer"]["step"]==read(path)["step"],"checkpoint_step")
            if path.name=="checkpoint.pending":
                replace(path,dest/"checkpoint.json")
            return state
    raise ValueError("checkpoint_checksum")


def train(args):
    dest=args.work
    rows=read_approved(args.r02,"train")
    fit,cal=train_partition(rows,args.seed,args.limit,args.holdout)
    del rows
    ids={"fit":[r[0] for r in fit],"cal":[r[0] for r in cal]}
    labels=w.vocabulary((r[3] for r in fit))
    signature=dict(seed=args.seed,n_fit=len(fit),n_cal=len(cal),epochs=args.epochs,batch=args.batch,
                   encoder_batch=args.encoder_batch,lr=args.lr,width=args.width,base=BASE_HASHES,
                   scripts={"runner":sha(__file__),"witness":sha(w.__file__)},torch=str(torch.__version__),
                   data=SPLITS["train"],selection=digest(ids),vocabulary=digest(labels),
                   fit_sources=dict(Counter(r[1] for r in fit)),cal_sources=dict(Counter(r[1] for r in cal)))
    signature=json.loads(compact(signature))
    config_path=dest/"config.json"
    if args.resume:
        check(config_path.is_file() and read(config_path)==signature,"resume_signature")
        if (dest/"selection.json").exists():
            check(read(dest/"selection.json")==ids,"resume_ids")
        else:
            dump(dest/"selection.json",ids)
    else:
        check(not config_path.exists() and not any(p.name!=".lock" for p in dest.iterdir()),"use_new_dir_or_resume")
        dump(config_path,signature);dump(dest/"selection.json",ids)
    if (dest/"witness.json").exists() and (dest/"verified.json").exists():
        receipt=read(dest/"verified.json")
        check(receipt["signature"]==digest(signature) and receipt["meta"]==sha(dest/"witness.json"),
              "finished_signature")
        w.Witness.open(dest,device="cpu")
        print("[DONE] already trained");return
    all_rows=fit+cal
    cache=cache_train(dest,all_rows,args.encoder_batch)
    if cache is None:return
    files,n_frames,dim=cache
    device=torch.device("cuda:0")
    store=Store((load_file(str(p)) for p,_ in files),n_frames,dim,device)
    check(len(store.lens)==len(all_rows),"sample_count")
    y=w.targets([r[3] for r in all_rows],labels)
    train_y=torch.from_numpy(y[:len(fit)]).to(device)
    cal_y=y[len(fit):].astype(np.float32)
    prior=(y[:len(fit)].sum(0,dtype=np.float64)+1)/(len(fit)+2)
    weight=np.sqrt((1-prior)/prior).clip(1.,12.)
    emphasis=np.array([2.5 if k.startswith("key:") else 1.6 if k.startswith(("num:","unit:")) else 1.
                       for k in labels])
    class_weight=torch.tensor(emphasis,dtype=torch.float32,device=device)
    pos_weight=torch.tensor(weight,dtype=torch.float32,device=device)
    torch.manual_seed(args.seed);torch.cuda.manual_seed(args.seed)
    head=w.Head(dim,len(labels),args.width).to(device)
    with torch.no_grad():
        head.output.bias.copy_(torch.tensor(w.logit(prior)+np.log(weight)-.2,device=device))
    opt=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=.01,fused=True)
    rec=dict(signature=digest(signature),epoch=0,next=0,step=0,best=None,best_epoch=0,best_score=-1.,
             curves=[],total_loss=0.,count=0)
    if (dest/"checkpoint.pt").exists():
        check(args.resume,"unexpected_checkpoint")
        saved=verified_resume(dest)
        rec=saved["trainer"];check(rec["signature"]==digest(signature),"checkpoint_signature")
        head.load_state_dict(saved["head"]);opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"]);torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    fixed_steps=len(batches(store.lens,range(len(fit)),args.batch,args.seed))
    total=args.epochs*fixed_steps
    for epoch in range(rec["epoch"],args.epochs):
        plan=batches(store.lens,range(len(fit)),args.batch,args.seed+epoch)
        check(len(plan)==fixed_steps and 0<=rec["next"]<=len(plan),"batch_plan")
        head.train()
        for j in range(rec["next"],len(plan)):
            if pause_requested(dest):
                checkpoint(dest,rec,head,opt);progress(dest,"paused",step=rec["step"],total=total);return
            idx=plan[j];x,valid=store.batch(idx)
            target=train_y.index_select(0,torch.tensor(idx,device=device)).float()
            step=rec["step"]+1
            frac=step/total
            lr=args.lr*min(1,step/max(1,min(100,total//12)))*(.1+.9*(1+math.cos(math.pi*frac))*.5)
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=head(x,valid)
            loss=F.binary_cross_entropy_with_logits(logits,target,pos_weight=pos_weight,weight=class_weight)
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec.update(step=step,next=j+1,count=rec["count"]+len(idx),
                       total_loss=rec["total_loss"]+float(loss.detach())*len(idx))
            if step%100==0:
                progress(dest,"fit",epoch=epoch+1,step=step,total=total,loss=rec["total_loss"]/rec["count"])
            if step%300==0:
                checkpoint(dest,rec,head,opt)
        raw=predict(head,store,range(len(fit),len(all_rows)))
        supported=cal_y.sum(0)>=8
        check(supported.any(),"insufficient_holdout")
        ap=w.quality(cal_y,raw)
        score=float(np.average(ap[supported],weights=emphasis[supported]))
        if score>rec["best_score"]:
            rec.update(best_score=score,best_epoch=epoch+1,
                       best={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
        summary=dict(epoch=epoch+1,train_loss=rec["total_loss"]/rec["count"],
                     holdout_weighted_ap=score,supported=int(supported.sum()),best_epoch=rec["best_epoch"])
        rec["curves"].append(summary)
        rec.update(epoch=epoch+1,next=0,total_loss=0.,count=0)
        checkpoint(dest,rec,head,opt);dump(dest/"curves.json",rec["curves"])
        progress(dest,"holdout",step=rec["step"],total=total,**summary)
    head.load_state_dict(rec["best"])
    raw=predict(head,store,range(len(fit),len(all_rows)))
    calibration=w.calibrate(labels,prior,np.log(weight),raw,cal_y)
    tmp=dest/"witness.safetensors.tmp"
    save_file(rec["best"],str(tmp));replace(tmp,dest/"witness.safetensors")
    meta=dict(format=1,dim=dim,width=args.width,labels=labels,calibration=calibration,
              signature=rec["signature"],best_epoch=rec["best_epoch"],sha256=sha(dest/"witness.safetensors"))
    dump(dest/"witness.json",meta)
    fresh=w.Witness.open(dest,device=device)
    check(np.allclose(predict(fresh.head,store,range(len(fit),len(all_rows))),raw,atol=1e-4),
          "reloaded_head")
    dump(dest/"verified.json",dict(signature=rec["signature"],meta=sha(dest/"witness.json")))
    progress(dest,"done",step=rec["step"],total=total,labels=len(labels),best_epoch=rec["best_epoch"],
             usable=int(np.sum(fresh.weight>0)),cache_bytes=sum(p.stat().st_size for p,_ in files))
    print("[DONE]",flush=True)


def evaluate(args):
    from r3_witness_eval import load_candidates,report
    rows=read_approved(args.r02,"validation")
    check(read(args.work/"verified.json")["meta"]==sha(args.work/"witness.json"),"not_verified")
    obj=w.Witness.open(args.work,device="cuda:0")
    source=read(args.work/"config.json")
    check(source["scripts"]["witness"]==sha(w.__file__) and source["base"]==BASE_HASHES,
          "inference_version")
    check(read(args.work/"witness.json")["signature"]==digest(source),"head_signature")
    left=load_candidates(args.left,rows);right=load_candidates(args.right,rows)
    model=frozen()
    start=time.monotonic()
    block=pack(model,rows,args.encoder_batch)
    del model;torch.cuda.empty_cache()
    n,dim=block["q"].shape
    store=Store([block],n,dim,torch.device("cuda:0"))
    raw=predict(obj.head,store,range(len(rows)))
    prob=obj.probabilities(raw)
    elapsed=time.monotonic()-start
    check(prob.shape==(487,len(obj.labels)),"dev_shape")
    info=report(obj,prob,rows,store.lens,left,right)
    info["inputs"]={"left_sha":sha(args.left),"right_sha":sha(args.right),"head_sha":sha(args.work/"witness.safetensors"),
                    "roster":digest([r[0] for r in rows]),"scoring_sha":sha(Path(__file__).with_name("r3_witness_eval.py")),
                    "encoder_and_head_batch_seconds":elapsed,"peak_mib":round(torch.cuda.max_memory_allocated()/2**20)}
    output=args.work/("dev1_"+digest(info["inputs"] | {"encoder_and_head_batch_seconds":None,"peak_mib":None})[:12]+".json")
    dump(output,info)
    print("[DEV1]",output.name,compact(info["utility"]["all"]["policies"]["witness"]),flush=True)
    print("[DONE]",flush=True)


def selfcheck():
    from r3_witness_eval import synthetic_check
    torch.set_num_threads(1);torch.manual_seed(123)
    check(w.tags("三点……不对，四点左右。")==w.tags("3点不对，4点左右"),"number_equivalence")
    check("key:neg" in w.tags("没来") and "key:neg" not in w.tags("[不确定]来"),"negation")
    check(w.feature_lengths(torch.tensor([1,8,9,99,100,101,3000])).tolist()==[1,1,2,13,13,14,390],"lengths")
    examples=[(i,"x",None,"句子"+str(i//2)) for i in range(1800)]
    check(train_partition(examples,123,600,64)==train_partition(examples,123,600,64),"partition")
    lens=[1,5,13,2,4,9,37,11]
    x=torch.randn(sum(lens),12);q,s=w.quantize(x)
    store=Store([{"q":q,"s":s,"lengths":torch.tensor(lens)}],sum(lens),12,torch.device("cpu"))
    xx,valid=store.batch([2,0,7])
    check((xx[0,:13]-x[6:19]).abs().max().item()<.05,"quantization")
    head=w.Head(12,5,width=16).eval()
    a=head(xx,valid);xx[~valid]=41
    check(torch.equal(a,head(xx,valid)) and torch.allclose(a[1],head(*store.batch([0]))[0],atol=1e-5),"padding")
    b=io.BytesIO()
    torch.save(head.state_dict(),b);b.seek(0)
    fresh=w.Head(12,5,width=16).eval()
    fresh.load_state_dict(torch.load(b,weights_only=True))
    check(torch.equal(a,fresh(xx,valid)),"state")
    check(np.isfinite(predict(fresh,store,range(len(lens)))).all(),"prediction")
    synthetic_check()
    print("[PASS] CPU synthetic, no real data, no pretrained model, no optimization",flush=True)


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="mode",required=True)
    sub.add_parser("selfcheck")
    fit=sub.add_parser("train");ev=sub.add_parser("eval")
    for p in (fit,ev):
        p.add_argument("--work",type=Path,default=Path("runs/R03_W1"))
        p.add_argument("--r02",type=Path,default=ROOT/"tt_asr_R01")
        p.add_argument("--encoder-batch",type=int,default=32)
    fit.add_argument("--limit",type=int,default=40960)
    fit.add_argument("--holdout",type=int,default=2048)
    fit.add_argument("--epochs",type=int,default=6)
    fit.add_argument("--batch",type=int,default=96)
    fit.add_argument("--width",type=int,default=256)
    fit.add_argument("--seed",type=int,default=317)
    fit.add_argument("--lr",type=float,default=.002)
    fit.add_argument("--resume",action="store_true")
    ev.add_argument("--left",required=True,type=Path);ev.add_argument("--right",required=True,type=Path)
    args=parser.parse_args()
    if args.mode=="selfcheck":return selfcheck()
    import fcntl
    os.umask(0o077)
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"need_one_bf16_gpu")
    check(1<=args.encoder_batch<=64,"encoder_batch")
    check(args.work.resolve().is_relative_to(ROOT) and args.work.name.startswith("R03_W")
          and not args.work.is_symlink(),"work_directory")
    if args.mode=="train":
        check(2048<=args.limit<=100000 and 512<=args.holdout<=8192 and 1<=args.epochs<=20
              and 1<=args.batch<=256 and 32<=args.width<=512 and 0<args.lr<=.01,"train_args")
        args.work.mkdir(parents=True,exist_ok=True)
        signal.signal(signal.SIGTERM,signal_pause);signal.signal(signal.SIGINT,signal_pause)
    with (args.work/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="train":train(args)
        else:evaluate(args)


if __name__=="__main__":
    main()
