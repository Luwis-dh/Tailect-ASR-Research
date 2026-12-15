"""EP0 matched CE, EP1 paired margin + future head, EP2 paired margin alone."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import io
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
import torch.nn.functional as F

# Background synthetic tests can import the adjacent source folders on Windows.
for folder in (Path(__file__).resolve().parent.parent/"R02",
               Path(__file__).resolve().parents[2]/"03_子Agent研究成果"):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))
import r3_train as e
import r3_probehead_plan as plan
import r3_probehead_aux as ph
from r3_probehead_plan import check
a=e.a
rp=e.rp

PARENT="R03_E0"
PARENT_SHA="7815e03057426e070c5e84f858f0f7b57626238071388613adb044a5f271ff95"
PARENT_SIG="72ab776459db9c61d67a36a995ed9e90b510a5ca68deb4f9e3d79aeccb096400"
ROOT=a.ROOT/"tt_asr_R01"
ARMS=("EP0","EP1","EP2")


def stamp(x):
    return hashlib.sha256(a.encode(x).encode()).hexdigest()


def bind(path,data):
    if path.exists():
        check(a.read_obj(path)==data,"binding_change_"+path.name)
    else:
        a.atomic(path,data)


def waveform(unit,byid,reader):
    _,ids,gaps,speed,snr,seed=unit
    check(speed==100 and snr==0 and len(gaps) in (len(ids)-1,len(ids)),"unaltered_units")
    parts=[]
    for j,i in enumerate(ids):
        parts.append(reader(byid[i]))
        if j<len(gaps):
            parts.append(np.zeros(round(gaps[j]*16),dtype=np.float32))
    x=parts[0] if len(parts)==1 else np.concatenate(parts)
    if seed%2:
        x=x+np.random.default_rng(seed).standard_normal(len(x),dtype=np.float32)*np.float32(.0005)
    check(0<len(x)<=480000 and np.isfinite(x).all(),"duration_or_signal")
    return x


def verify_schedule(train,peer,seed):
    # Invert exactly the initial shuffle of adapt.sample_at, keeping each pair in
    # the same duration bin, update, and every aligned microbatch of size >=2.
    a.FIXED_SIZE=32
    emitted=a.sample_at(train,0,len(train),seed,{})
    order=[-row[0]-1 for row in emitted]
    check(sorted(order)==list(range(len(train))),"not_permutation")
    for q,i in enumerate(order):
        if i in peer:
            check(order[q^1]==peer[i],"split_pair")
    for start in (0,32,len(train)//2,len(train)-32):
        replay=a.sample_at(train,start,32,seed,{})
        check([r[0] for r in replay]==[r[0] for r in emitted[start:start+32]],"order_restart")
    counts=[sum(i in peer for i in order[j:j+32])//2 for j in range(0,len(order),32)]
    return dict(order_sha=stamp(order),pair_min=min(counts),pair_max=max(counts),pairs=sum(counts))


class Study(e.Study):
    def __init__(self,branch,dry=False):
        check(branch in ARMS,"branch")
        super().__init__("ce",PARENT,plan.SEED)
        check(self.pointer["step"]==1280 and self.pointer["signature"]==PARENT_SIG and
              a.sha(self.ckpt)==PARENT_SHA,"E0_parent")
        self.branch=branch
        self.dry=dry
        self.aux=None
        self.original_update=a.update
        self.original_restore=a.restore

    def make_data(self,args):
        check(args.steps==plan.STEPS and args.batch*args.accum==32 and args.batch in (4,8,16) and
              args.seed==plan.SEED,"fixed_design")
        check(Path(args.out).name==("R03_EPcheck" if self.dry else "R03_"+self.branch),"branch_path")
        orig=rp.schedule,rp.assemble
        def schedule(rows,meta,n,seed):
            check(n==plan.STEPS*32 and seed==plan.SEED,"rows_or_seed")
            p,self.peer,self.held,self.plan_counts=plan.make(rows,meta)
            return p,dict(Counter(item[0] for item in p))
        rp.schedule,rp.assemble=schedule,plan.assemble
        try:
            data,summary=super().make_data(args)
        finally:
            rp.schedule,rp.assemble=orig
        self.censored={i for i,r in self.byid.items() if plan.censored(r)}
        check(len(self.censored)==281,"censored_population")
        check(all(not (set(z[1])&self.censored) for z in self.plan if len(z[1])>1),"censored_in_pair")
        self.initial=verify_schedule(data["train"],self.peer,args.seed)
        check(self.initial["pairs"]==plan.STEPS*8,"pair_count")
        bind(self.out/"diagnostic_private.json",self.held)
        self.design=dict(schedule=summary["schedule"],diagnostic=stamp(self.held),peer=stamp(sorted(self.peer.items())),
                         order=self.initial,counts=self.plan_counts,parent=PARENT_SHA,
                         train_source=a.sha(__file__),planner=a.sha(plan.__file__),head=a.sha(ph.__file__),
                         train_manifest=e.TRAIN_SHA,censored_single_eos=sum(z[1][-1] in self.censored for z in self.plan))
        bind(self.out/"design.json",self.design)
        for key in ("EPcheck","EP0","EP1","EP2"):
            p=Path("runs")/("R03_"+key)/"design.json"
            if p.exists():
                check(a.read_obj(p)==self.design,"arm_design_mismatch")
        summary.update(arm=self.branch,extension=self.design,auxiliary=self.branch=="EP1",
                       paired_weight=ph.PAIR_WEIGHT if self.branch!="EP0" else 0.,
                       future_weight=ph.FUTURE_WEIGHT if self.branch=="EP1" else 0.)
        return data,summary

    def prepare_targets(self,tok):
        self.expected,self.annotations,stats=plan.annotations(tok,self.byid,self.plan,self.peer)
        diagnostic=[z for pair in self.held for z in pair]
        seq,info,held_stats=plan.annotations(tok,self.byid,diagnostic,{i:i^1 for i in range(len(diagnostic))})
        summary=dict(train=stats,train_target_sha=stamp([self.expected,self.annotations]),
                     diagnostic=held_stats,diagnostic_target_sha=stamp([seq,info]))
        bind(self.out/"targets.json",summary)
        for key in ("EPcheck","EP0","EP1","EP2"):
            p=Path("runs")/("R03_"+key)/"targets.json"
            if p.exists():
                check(a.read_obj(p)==summary,"tokenization_changed")
        print("[EP TARGETS]",a.encode(summary),flush=True)
        for info in (stats,held_stats):
            check(info.get("voice_valid",0)>=.70*info["voice_total"],"insufficient_spoken_replacements")
        return summary

    def audio(self,r):
        if r[0]>0:
            return self.orig_audio(r)
        x=waveform(r[2],self.byid,self.orig_audio)
        check(abs(len(x)/16000-a.DUR[r[0]])<.01,"audio_metadata_drift")
        return x

    def attach(self,wrapper,rank,layers):
        main=super().attach(wrapper,rank,layers)
        check(len(main)==336 and all(name.endswith((".A",".B")) for name in main),"adapter_schema")
        self.prepare_targets(self.tok)
        if self.branch=="EP1":
            native=wrapper.model.thinker.lm_head
            self.aux=ph.Auxiliary(native.weight.shape[1],native.weight.device)
            check(not set(map(id,self.aux.head.parameters())).intersection(map(id,main.values())),"aux_in_main")
            print("[EP HEAD]",sum(x.numel() for x in self.aux.head.parameters()),flush=True)
        return main

    def restore(self,folder,signature,params,opt,sched):
        if self.aux:
            self.aux.hooks(opt)
        p=self.original_restore(folder,signature,params,opt,sched)
        if self.aux:
            check(self.aux.steps==p["step"],"aux_resume_cursor")
        return p

    def checkpoint(self,out,sig,meta,params,opt,sched,progress):
        check(len(params)==336 and all(k.endswith((".A",".B")) for k in params),"bad_adapter")
        if self.aux:
            self.aux.hooks(opt)
            check(self.aux.steps==progress["step"],"optimizer_steps")
        details=dict(meta,format="R03-expanded-scale2",arm=self.branch,parent=PARENT)
        return self.orig_checkpoint(out,sig,details,params,opt,sched,progress)

    def backward(self,w,rows,language,micro):
        if self.aux:
            # adapt.update may retry this entire effective batch on OOM.
            self.aux.opt.zero_grad(set_to_none=True)
        indices=[-r[0]-1 for r in rows]
        check(len(indices)==32 and all(i not in self.peer or self.peer[i] in indices for i in indices),"peer_batch")
        weight=self.branch!="EP0"
        ntok=sum(len(self.expected[i]) for i in indices)
        ncomp=sum(self.annotations[i]["competitor"] is not None for i in indices)
        nslot=sum(len(self.annotations[i]["targets"]) for i in indices)
        totals=Counter()
        for j in range(0,len(rows),micro):
            idx=indices[j:j+micro]
            exp=[self.expected[i] for i in idx]
            anns=[self.annotations[i] for i in idx]
            batch,labs,seconds=a.collate(w,rows[j:j+micro],language,"cuda",torch.bfloat16)
            logits,y,pair,aux,pc,sc=ph.causal_readout(w.model.thinker,batch,labs,self.aux,exp,anns)
            losses=F.cross_entropy(logits.float(),y,reduction="none")
            end=0
            mask=[]
            for i,row in zip(idx,exp):
                end+=len(row)
                if self.plan[i][1][-1] in self.censored:
                    check(row[-1]==plan.EOS,"stop_token")
                    mask.append(end-1)
            if mask:
                factor=torch.ones_like(losses)
                factor[mask]=0
                losses=losses*factor
            ce=losses.sum()
            loss=ce
            if weight:
                loss=loss+ph.PAIR_WEIGHT*(ntok/max(1,ncomp))*pair
            if self.aux:
                loss=loss+ph.FUTURE_WEIGHT*(ntok/max(1,nslot))*aux
            check(torch.isfinite(loss).item(),"nonfinite_objective")
            loss.backward()
            totals.update(dict(ce=float(ce.detach()),pair=float(pair.detach()),future=float(aux.detach()),
                               loss=float(loss.detach()),tokens=len(y),comp=pc,slots=sc,seconds=seconds))
            del batch,labs,logits,losses,y,loss,ce,pair,aux
        check((totals["tokens"],totals["comp"],totals["slots"])==(ntok,ncomp,nslot),"loss_counters")
        self.last=dict(main_ce=totals["ce"]/ntok,pair_loss=totals["pair"]/max(1,ncomp),
                       future_ce=totals["future"]/max(1,nslot) if self.aux else None,
                       pair_directions=ncomp,slots=nslot)
        return totals["loss"]/ntok,ntok,totals["seconds"]

    def update(self,w,rows,args,params,opt,sched,progress,monitor):
        result=self.original_update(w,rows,args,params,opt,sched,progress,monitor)
        if self.aux:
            self.last["aux_norm"]=self.aux.step(result[3],progress["step"])
        monitor.state.update(self.last)
        return result

    def run(self):
        a.update=self.update
        a.restore=self.restore
        return super().run()


def precheck():
    import fcntl
    from transformers import Qwen2TokenizerFast
    out=Path("runs/R03_EPcheck")
    out.mkdir(exist_ok=True,parents=True,mode=0o700)
    lock=(out/".lock").open("a+")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.DUR={}
    trial=Study("EP0",dry=True)
    args=SimpleNamespace(language="Tiantai",allow_110=True,rank=16,layers=28,seed=plan.SEED,out=str(out),
        train_ids="runs/R02_audit/train.ids",val_ids="runs/R02_audit/validation.ids",
        steps=plan.STEPS,batch=8,accum=4,resume=(out/"schedule.json").exists())
    data,summary=trial.make_data(args)
    tok=Qwen2TokenizerFast.from_pretrained(str(a.BASE),local_files_only=True)
    targets=trial.prepare_targets(tok)
    bins=Counter()
    sizes=[]
    for i,r in enumerate(data["train"]):
        kind=trial.plan[i][0]
        if not kind.endswith("A") or bins[kind]>=16:
            continue
        left=trial.audio(r)
        right=trial.audio(data["train"][trial.peer[i]])
        if kind!="voiceA":
            sizes.append(abs(len(left)-len(right)))
            check(sizes[-1]<=160,"silence_length_drift")
        bins[kind]+=1
    result=dict(design=trial.design,targets=targets,units=summary["units"],unique=summary["unique"],
                audio_pairs_checked=dict(bins),max_silence_drift_samples=max(sizes),
                input_hours=round(sum(a.DUR[r[0]] for r in data["train"])/3600,4))
    bind(out/"preflight.json",result)
    print("[PREFLIGHT PASS]",a.encode(result),flush=True)


def selfcheck():
    torch.set_num_threads(1)
    torch.manual_seed(3812)
    rows={}
    meta=[]
    for i in range(1,3201):
        body=chr(0x4e00+i)+("乙文" if i%3==0 else "丙丁戊己庚辛")+("。" if i%4!=1 else "")
        rows[i]=(i,"magic",None,body)
        meta.append([i,"magic",1.9+.01*(i%23),None,None,"r"+str(i%5)])
    schedule,peer,held,counts=plan.make(rows,meta,steps=10)
    check(len(held)==512 and len(peer)==160 and counts["forced_short_singles"]==24,"synthetic_design")
    train=[(-j-1,k[0],k,plan.assemble(k,rows)) for j,k in enumerate(schedule)]
    a.DUR={-j-1:rp.duration(k,meta) for j,k in enumerate(schedule)}
    check(verify_schedule(train,peer,plan.SEED)["pairs"]==80,"synthetic_replay")
    class Tok:
        def encode(self,s,**kw):
            return [ord(c) for c in s]
        def decode(self,ids,**kw):
            return "".join(chr(c) for c in ids)
    expected,ann,stats=plan.annotations(Tok(),rows,schedule,peer)
    check(stats["voice_valid"]==stats["voice_total"]==32,"voice_pairs")
    for i,u in enumerate(schedule):
        v=ann[i]
        if i in peer:
            check(expected[peer[i]][v["pos"]]==v["competitor"],"pair_competitor")
            if u[0]=="endB":
                check(expected[i][v["pos"]]==151645 and not v["targets"],"no_forced_continuation")
        y=waveform(u,rows,lambda r:np.ones(round(16000*meta[r[0]-1][2]),dtype=np.float32))
        check(abs(len(y)/16000-a.DUR[-i-1])<.001,"wave_length")
    check(plan.hidden("甲，乙")==plan.hidden("甲乙"),"script_isolation")
    test_training_state()
    print("[EP PASS] synthetic coupled schedule, exact replay, waveform, causal anchors, gradients and resume")


def test_training_state():
    class Tower(torch.nn.Module):
        def forward(self,x):
            return SimpleNamespace(last_hidden_state=x)
    class Thinker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_tower=Tower()
            self.lm_head=torch.nn.Linear(12,33,bias=False).requires_grad_(False)
            self.source=torch.nn.Parameter(torch.randn(2,7,12))
            self.acoustic=torch.nn.Parameter(torch.randn(5,12))
        def forward(self,input_ids,use_cache):
            z=self.audio_tower(self.acoustic).last_hidden_state
            check(len(z)==5,"mock_tower")
            return SimpleNamespace(logits=self.lm_head(self.source))
    model=Thinker()
    aux=ph.Auxiliary(12,"cpu",8)
    inputs=torch.tensor([[0,151676,151676,1,2,3,4],[151676,151676,151676,1,2,5,6]])
    labels=torch.tensor([[-100]*4+[2,3,4],[-100]*4+[2,5,6]])
    expected=[[2,3,4],[2,5,6]]
    anns=[dict(pos=1,competitor=5,targets=[(0,3),(1,4)]),dict(pos=1,competitor=3,targets=[(0,5),(1,6)])]
    def forward():
        return ph.causal_readout(model,dict(input_ids=inputs),labels,aux,expected,anns)
    logits,y,pair,future,pc,sc=forward()
    check(pc==2 and sc==4 and torch.equal(y,torch.tensor([2,3,4,2,5,6])),"label_shift")
    check(torch.equal(logits,model.lm_head(model.source[:,3:6,:].reshape(-1,12))),"predecessor")
    with torch.no_grad():
        model.source[:,5:,:].add_(40)
        check(torch.allclose(future,forward()[3]),"future_leak")
        model.source[:,5:,:].sub_(40)
    opt=torch.optim.AdamW([model.source,model.acoustic],lr=.001)
    aux.hooks(opt)
    logits,y,pair,future,pc,sc=forward()
    loss=F.cross_entropy(logits,y)+pair+future
    loss.backward()
    check(model.acoustic.grad.abs().sum()>0 and model.source.grad.abs().sum()>0,"no_gradient")
    opt.step()
    opt.zero_grad(set_to_none=True)
    aux.step(6,1)
    buf=io.BytesIO()
    torch.save(opt.state_dict(),buf)
    buf.seek(0)
    payload=torch.load(buf,map_location="cpu",weights_only=True)
    check(ph.AUX_KEY in payload,"missing_head_payload")
    fresh=ph.Auxiliary(12,"cpu",8)
    other=torch.optim.AdamW([model.source,model.acoustic],lr=.01)
    fresh.hooks(other)
    other.load_state_dict(payload)
    check(fresh.steps==1 and len(other.state)==2 and
          all(torch.equal(v,t) for v,t in zip(aux.head.parameters(),fresh.head.parameters())),"resume")
    for x,y in zip(aux.head.parameters(),fresh.head.parameters()):
        check(torch.equal(aux.opt.state[x]["exp_avg"],fresh.opt.state[y]["exp_avg"]),"head_moment")
    check(not model.lm_head._forward_pre_hooks and not model.audio_tower._forward_hooks,"hooks_removed")


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--ep",choices=ARMS)
    p.add_argument("--selfcheck",action="store_true")
    p.add_argument("--precheck",action="store_true")
    args,rest=p.parse_known_args()
    check(__debug__ and sum([args.selfcheck,args.precheck,bool(args.ep)])==1,"one_mode")
    if args.selfcheck:
        return selfcheck()
    check(Path.cwd().resolve()==ROOT.resolve(),"project_root")
    if args.precheck:
        return precheck()
    sys.argv=sys.argv[:1]+rest
    return Study(args.ep).run()


if __name__=="__main__":
    raise SystemExit(main())
