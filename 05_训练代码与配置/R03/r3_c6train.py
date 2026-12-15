"""EC0 and EC1 paired training. Requires verified C6 train-only probe and capacity check."""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import gc
import io
import math
import os
from pathlib import Path as P
import random
import socket
import sys
import time
import r3_c6probe as c
import numpy as np
import torch
import torch.nn.functional as F

a,e,rp=c.a,c.e,c.rp
need,stamp=c.need,c.stamp
SEED,STEPS,BS,EOS=c.SEED,c.STEPS,c.BS,c.EOS
DRY=P('runs/R03_C6dry')
ARMS={'EC0':0.,'EC1':1.}
PROBE='37c6e1224bf3dfec047be0f37e7266c916e20f35f50c1435560df9f932e54657'
TOTALS=('pairs','tokens','positions','masked','flips','ce_left','ce_right','js')


def passed(summary,binding,state):
    need(summary['completed_pairs']==state['completed_pairs']==512 and
         summary['binding']==binding and state['binding']==stamp(binding) and
         state['checksum']==stamp(state['totals']),'probe_incomplete')
    measures=c.report(state['totals'])
    need(summary['metrics']==measures and summary['checks']==c.gate(measures) and
         summary['training_signal_pass'] is True and all(c.gate(measures).values()),
         'probe_rejected')
    for mode in c.MODES:
        m=measures[mode]
        need(m['first']['n']==m['end']['n']+m['masked_end']['n']==512 and
             m['body']['n']==m['body_without_stop']['n']==measures['identical']['body']['n'] and
             m['body']['n']>=512,'probe_counts')
    # Mismatch has no training uses. Refuse if substitution did not even hurt likelihood.
    need(measures['different_audio']['body']['nll_delta']>0,'check_audio_dependence')


def gate():
    folder=c.OUT
    need(folder.absolute()==folder.resolve(),'probe_path')
    paths=[folder/f for f in ('summary.json','binding.json','progress.json')]
    need(all(p.is_file() and not p.is_symlink() for p in paths),'requires_real_probe')
    summary,binding,state=map(a.read_obj,paths)
    passed(summary,binding,state)
    expected=dict(schema='C6-probe-1',probe=PROBE,study=a.sha(e.__file__),adapt=a.sha(a.__file__),
        planner=a.sha(rp.__file__),predicate=a.sha(c.ca.__file__),allow=c.ALLOW_SHA,train=e.TRAIN_SHA,
        metadata=c.META_SHA,parent=c.PARENT_SHA,parent_signature=c.SIGNATURE,torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),micro_pairs=4,design=binding['design'])
    need(a.sha(c.__file__)==PROBE and binding==expected,'requires_matching_probe')
    for f,h in [(rp.A/'train.ids',c.ALLOW_SHA),(rp.A/'train_private.json',c.META_SHA),
                (a.DATA/'train.jsonl',e.TRAIN_SHA)]:
        need(f.resolve(strict=True)==f.absolute() and a.sha(f)==h,'training_files')
    return dict(script=a.sha(__file__),launcher=a.sha(P(__file__).with_suffix('.sh')),
                summary=a.sha(paths[0]),binding=stamp(binding),design=binding['design'])


def block(path,doc):
    if path.exists():
        need(not path.is_symlink() and a.read_obj(path)==doc,'binding_'+path.name)
    else:
        a.atomic(path,doc)


def new_stats():
    return {k:0 for k in TOTALS}


def objective(stat,lam):
    return stat['ce_left']+stat['ce_right']+2*lam*stat['js']


def receipt(d,lam):
    return dict(totals=dict(d),coefficient=lam,nll=(d['ce_left']+d['ce_right'])/max(1,d['tokens']),
        mean_js=d['js']/max(1,d['positions']),top_changed=d['flips']/max(1,d['positions']),
        loss=objective(d,lam)/max(1,d['tokens']))


@torch.no_grad()
def gradients(logits,il,ir,target,lens,bad,lam,chunk=16,eos=EOS):
    """Exact CE and first order JS derivatives. Never downselect vocabulary or split pairs."""
    size=len(target)
    need(len(il)==len(ir)==sum(lens)==size==len(logits)//2 and len(bad)==len(lens) and
         len(logits)==size*2 and lam in (0.,1.),'loss_geometry')
    device=logits.device
    grad=torch.empty_like(logits)
    last=torch.tensor(np.cumsum(lens)-1,device=device,dtype=torch.long)
    stop=target==eos
    need(int(stop.sum())==len(lens) and stop[last].all().item(),'stop_mismatch')
    live=torch.ones(size,device=device,dtype=torch.bool)
    live[last]=~torch.tensor(bad,dtype=torch.bool,device=device)
    sums=torch.zeros(4,dtype=torch.float32,device=device)
    for start in range(0,size,chunk):
        sl=slice(start,start+chunk)
        i,j,y=il[sl],ir[sl],target[sl]
        active=live[sl].float()
        body=(~stop[sl]).float()
        l=F.log_softmax(logits[i].float(),dim=-1)
        r=F.log_softmax(logits[j].float(),dim=-1)
        m=torch.logaddexp(l,r)-math.log(2.)
        p,q=l.exp(),r.exp()
        u,v=l-m,r-m
        k=(p*u).sum(-1)
        h=(q*v).sum(-1)
        # Stop is retained as an alternative on body tokens. Both forms of real end are JS-free.
        ix=torch.arange(len(y),device=device)
        sums[0]-=(l[ix,y]*active).sum()
        sums[1]-=(r[ix,y]*active).sum()
        sums[2]+=((k+h)*body*.5).sum()
        sums[3]+=((l.argmax(-1)!=r.argmax(-1)).float()*body).sum()
        # For 2*lambda*JS the logit derivative is lambda*p*(log(p/m) - KL(p||m)).
        for idx,prob,term,kl in ((i,p,u,k),(j,q,v,h)):
            g=prob*(active[:,None]+(lam*body)[:,None]*(term-kl[:,None]))
            g[ix,y]-=active
            grad[idx]=g.to(logits.dtype)
        del l,r,m,p,q,u,v,k,h,prob,term,g,kl
    ce0,ce1,js,flips=sums.tolist()
    m=size-len(lens)
    need(all(math.isfinite(t) for t in (ce0,ce1,js,flips)) and
         -2e-5*m<=js<=(math.log(2)+2e-5)*m,'nonfinite_loss')
    stat=dict(pairs=len(lens),tokens=len(logits),positions=m,masked=sum(bad),
              flips=int(flips),ce_left=ce0,ce_right=ce1,js=js)
    return grad,stat


def merge(total,part):
    for k in TOTALS:
        total[k]+=part[k]


def audit(d,steps,expected):
    need(steps in expected and (d['pairs'],d['tokens'],d['masked'])==expected[steps] and
         d['positions']*2+2*d['pairs']==d['tokens'] and
         0<=d['flips']<=d['positions'] and all(math.isfinite(x) for x in d.values()),'ledger')


class Paired(e.Study):
    def __init__(self,arm,proof,micro):
        super().__init__('ce',c.PARENT,SEED)
        c.bind(self)
        self.branch=arm
        self.lam=ARMS[arm]
        self.proof=proof
        self.micro=micro
        self.native_update=a.update
        self.native_restore=a.restore

    def prepare(self,rows,md):
        cfg,diagnostic,wrong,self.bad=c.design(rows,md)
        need(cfg==self.proof['design'] and cfg['withheld_stops']['all']==281,'probe_population')
        _,ids=c.partition(rows,md)
        self.byid,self.meta=rows,md
        self.plan=c.schedule(ids)
        self.ordered=c.replay(self.plan,rows,md)
        self.order=[r[0] for r in self.ordered]
        need(len(self.order)==BS*STEPS and stamp(self.order)==cfg['order_sha'] and
             len({r[2][1][0] for r in self.ordered})==8192,'replayed_order')
        return diagnostic,wrong

    def make_data(self,args):
        need(args.out=='runs/R03_'+self.branch and
             (args.batch,args.accum,args.steps,args.seed)==(self.micro,BS//self.micro,STEPS,SEED),
             'arm_arguments')
        regular=rp.schedule
        def schedule(rows,md,n,seed):
            need(n==BS*STEPS and seed==SEED,'schedule_parameters')
            self.prepare(rows,md)
            return self.plan,dict(Counter(u[0] for u in self.plan))
        try:
            rp.schedule=schedule
            data,s=super().make_data(args)
        finally:
            rp.schedule=regular
        need(s['schedule']==self.proof['design']['schedule_sha'] and s['units']==s['occurrences']==16384
             and s['unique']==8192 and s['pointer']['step']==1280 and s['parent']==c.PARENT,
             'schedule_binding')
        # Also verify the sampler against the actual training entries and effective batch.
        a.FIXED_SIZE=BS
        actual=a.sample_at(data['train'],0,BS*STEPS,SEED,{})
        need(actual==self.ordered,'paired_entries')
        cfg=dict(reference=self.proof,dry=a.sha(DRY/'summary.json'),micro=self.micro,
                 design='paired_ce_js_v1',schedule=s['schedule'],parent=c.PARENT_SHA)
        for tag in ARMS:
            path=P('runs/R03_'+tag)/'paired.json'
            if path.exists():
                need(a.read_obj(path)==cfg,'cross_arm_design')
        block(self.out/'paired.json',cfg)
        s.update(arm=self.branch,js_multiplier=self.lam,paired=cfg)
        return data,s

    def audio(self,row):
        if row[0]>0:
            return self.orig_audio(row)
        kind,ids,gaps,speed,snr,noise=row[2]
        need(kind in ('original','jitter') and len(ids)==1 and not gaps and
             (speed,snr,noise)==(100,0,0),'unit')
        i=ids[0]
        x=self.orig_audio(self.byid[i])
        need(abs(len(x)/16000-self.meta[i-1][2])<.001,'audio_metadata')
        return x if kind=='original' else c.padded(x,*c.pads(i))

    def targets(self,tok):
        self.expected={}
        ids=[r[2][1][0] for r in self.ordered[::2]]
        for start in range(0,len(ids),512):
            group=ids[start:start+512]
            batch=tok.backend_tokenizer.encode_batch([self.byid[i][3] for i in group],add_special_tokens=False)
            for i,z in zip(group,batch,strict=True):
                need(z.ids and max(z.ids)<151643,'target_special')
                self.expected[i]=z.ids+[EOS]
        self.prefix={0:(0,0,0)}
        nt=masked=0
        for j,i in enumerate(ids,1):
            nt+=2*len(self.expected[i])
            masked+=int(i in self.bad)
            if not j%16:
                self.prefix[j//16]=(j,nt,masked)
        need(masked==self.proof['design']['withheld_stops']['updates'],'stop_plan')
        self.target_summary=dict(target_sha=stamp(sorted(self.expected.items())),tokens=nt,masked_pairs=masked)
        return self.target_summary

    def attach(self,w,rank,layers):
        params=super().attach(w,rank,layers)
        parent=e.load_file(str(self.ckpt),device='cpu')
        need(len(params)==336 and set(params)==set(parent) and
             all(torch.equal(p.detach().cpu(),parent[k]) for k,p in params.items()),'initial_values')
        self.targets(self.tok)
        if hasattr(self,'out'):
            need(a.read_obj(DRY/'summary.json')['targets']==self.target_summary,'tokenization')
        print('[C6 INITIAL]',self.branch,len(params),a.encode(self.target_summary),flush=True)
        return params

    def backward(self,w,rows,language,micro):
        need(micro==self.micro and micro in (2,4,8) and len(rows)==BS and language=='Tiantai',
             'no_split_or_unmatched_micro')
        stats=new_stats()
        total=0.
        for j in range(0,BS,micro):
            group=rows[j:j+micro]
            ids=[]
            for left,right in zip(group[::2],group[1::2],strict=True):
                need(left[2][0]=='original' and right[2][0]=='jitter' and left[2][1:]==right[2][1:]
                     and left[3]==right[3],'pair_junction')
                ids.append(left[2][1][0])
            batch,labels,seconds=a.collate(w,group,language,'cuda',torch.bfloat16)
            z,il,ir,y,counts=c.readout(w.model.thinker,batch,labels)
            need(counts==[len(self.expected[i]) for i in ids] and
                 y.tolist()==[t for i in ids for t in self.expected[i]],'actual_labels')
            grad,summary=gradients(z,il,ir,y,counts,[i in self.bad for i in ids],self.lam)
            z.backward(grad)
            merge(stats,summary)
            total+=seconds
            del z,grad,batch,labels,il,ir,y
        self.last=stats
        return objective(stats,self.lam)/stats['tokens'],stats['tokens'],total

    def update(self,w,rows,args,params,opt,sched,progress,monitor):
        pos=progress['samples']
        need(pos==BS*progress['step'] and [r[0] for r in rows]==self.order[pos:pos+BS],'order')
        audit(progress['c6'],progress['step'],self.prefix)
        value=self.native_update(w,rows,args,params,opt,sched,progress,monitor)
        merge(progress['c6'],self.last)
        audit(progress['c6'],progress['step'],self.prefix)
        r=receipt(self.last,self.lam)
        monitor.state.update(c6_js=r['mean_js'],c6_ce=r['nll'],c6_flip=r['top_changed'])
        return value

    def restore(self,folder,signature,params,opt,sched):
        p=self.native_restore(folder,signature,params,opt,sched)
        need(p['samples']==BS*p['step'] and p['micro']==self.micro,'restored_order')
        audit(p['c6'],p['step'],self.prefix)
        return p

    def checkpoint(self,out,sig,meta,params,opt,sched,progress):
        step=progress['step']
        if step==0:
            progress.setdefault('c6',new_stats())
        audit(progress['c6'],step,self.prefix)
        need(len(params)==336 and all(k.endswith(('.A','.B')) for k in params),'parameter_set')
        details=dict(meta,format='R03-expanded-scale2',arm=self.branch,parent=c.PARENT)
        saved=self.orig_checkpoint(out,sig,details,params,opt,sched,progress)
        summary=dict(step=step,arm=self.branch,**receipt(progress['c6'],self.lam))
        a.atomic(out/('objective_%08d.json'%step),summary)
        a.atomic(out/'objective.json',summary)
        return saved

    def run(self):
        original=a.read_data,a.read_audio,a.attach,a.checkpoint,a.backward
        a.update,a.restore=self.update,self.restore
        try:
            return super().run()
        finally:
            a.update,a.restore=self.native_update,self.native_restore
            a.read_data,a.read_audio,a.attach,a.checkpoint,a.backward=original


@contextlib.contextmanager
def locked(folder):
    import fcntl
    need(folder.absolute()==folder.resolve(),'folder')
    folder.mkdir(exist_ok=True,mode=0o700)
    with (folder/'.lock').open('a+') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def capacity(proof):
    z=a.read_obj(DRY/'summary.json')
    need(z['gate']==proof and z['micro'] in (2,4,8) and z['verified'] is True and
         z['tries'][-1]['micro']==z['micro'] and z['tries'][-1]['fits'] is True,'dry_required')
    return z['micro']


def dry(proof):
    from qwen_asr import Qwen3ASRModel
    with locked(DRY):
        if (DRY/'summary.json').exists():
            print('[C6 dry cached]',capacity(proof),flush=True)
            return
        trial=Paired('EC1',proof,8)
        trial.prepare(*c.training_only())
        w=Qwen3ASRModel.from_pretrained(str(a.BASE),dtype=torch.bfloat16,device_map='cuda:0',
                local_files_only=True,attn_implementation='flash_attention_2')
        a.fast_audio(w)
        p=trial.attach(w,16,28)
        model_bytes=sum(x.numel()*x.element_size() for x in p.values())
        cap=min(29.25*2**30,torch.cuda.get_device_properties(0).total_memory-2**30)
        trials=[]
        selected=0
        original=a.read_audio
        try:
            a.read_audio=trial.audio
            for size in (8,4,2):
                trial.micro=size
                starts=list(range(0,len(trial.ordered),size))
                def load(j):
                    left=trial.ordered[j:j+size:2]
                    ids=[r[2][1][0] for r in left]
                    seconds=[trial.meta[i-1][2]+sum(c.pads(i))/16000 for i in ids]
                    tokens=[len(trial.expected[i]) for i in ids]
                    return sum(seconds),sum(tokens),max(seconds),max(tokens)
                loads=[load(j) for j in starts]
                worst={starts[max(range(len(starts)),key=lambda x:loads[x][k])]//BS for k in range(4)}
                indices=sorted(worst|{0})
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                oom=False
                try:
                    for index in indices:
                        for v in p.values():
                            v.grad=None
                        rows=trial.ordered[index*BS:(index+1)*BS]
                        loss,n,seconds=trial.backward(w,rows,'Tiantai',size)
                        need(math.isfinite(loss) and n>0 and seconds>0 and
                             all(v.grad is not None for v in p.values()),'dry_gradients')
                        for v in p.values():
                            v.grad.div_(n)
                        torch.nn.utils.clip_grad_norm_(list(p.values()),1.,error_if_nonfinite=True)
                except torch.cuda.OutOfMemoryError:
                    oom=True
                peak=torch.cuda.max_memory_allocated()
                for v in p.values():
                    v.grad=None
                gc.collect()
                torch.cuda.empty_cache()
                estimate=peak+2*model_bytes+768*2**20
                fits=not oom and estimate<=cap
                trials.append(dict(micro=size,oom=oom,peak_mib=round(peak/2**20),
                    projected_mib=round(estimate/2**20),limit_mib=round(cap/2**20),
                    fits=fits,planned_batches=len(indices)))
                print('[C6 dry]',a.encode(trials[-1]),flush=True)
                if fits:
                    selected=size
                    break
        finally:
            a.read_audio=original
        summary=dict(gate=proof,micro=selected,targets=trial.target_summary,
                tries=trials,verified=bool(selected))
        a.atomic(DRY/'summary.json',summary)
        need(selected,'capacity_rejected')


def assess(proof,arm):
    """Re-evaluate the disjoint training diagnostic at exactly step 512, no updates."""
    root=P('runs/R03_'+arm)
    loader=e.Study('ce',root.name,SEED)
    f=a.read_obj(root/'latest.json')
    ck=root/f['path']
    need(f['step']==STEPS and f['verified_reload'] and f['signature']==stamp(loader.cfg) and
         ck.resolve().parent==(root/'checkpoints').resolve() and
         a.read_obj(ck/'checksums.json')==f['hashes'] and
         loader.cfg['data']['paired']['reference']==proof and loader.cfg['data']['arm']==arm,'child')
    loader.pointer=f
    loader.ckpt=ck/'adapter.safetensors'
    need(a.sha(loader.ckpt)==f['hashes']['adapter.safetensors'],'child_hash')
    with locked(P('runs/R03_'+arm+'_internal')):
        save=P('runs/R03_'+arm+'_internal/summary.json')
        cfg=dict(gate=proof,arm=arm,step=STEPS,weights=a.sha(loader.ckpt))
        if save.exists():
            need(a.read_obj(save)['binding']==cfg,'diagnostic_signature')
            print('[C6 assessment cached]',arm,flush=True)
            return
        rows,md=c.training_only()
        design,d,wrong,bad=c.design(rows,md)
        need(proof['design']==design,'diagnostic_order')
        w=c.load_model(loader)
        values=c.empty()
        smallest=8
        for j in range(0,len(d),8):
            group=d[j:j+8]
            ids=[r[2][1][0] for r in group[::2]]
            store={i:(a.read_audio(rows[i]),a.read_audio(rows[wrong[i]])) for i in ids}
            chunk,n=c.trial(w,group,store,bad)
            for m in c.MODES:
                c.add(values[m],chunk[m])
            smallest=min(smallest,n)
        score=c.report(values)
        need(all(score[m]['first']['n']==512 for m in c.MODES),'assessment_counts')
        a.atomic(save,dict(binding=cfg,metrics=score,smallest_rows=smallest))
        print('[C6 assessment]',arm,a.encode(score['jitter']['body']),
              score['different_audio']['body']['nll_delta'],flush=True)


def train(proof,arm,pause,resume):
    micro=capacity(proof)
    out=P('runs/R03_'+arm)
    need(out.absolute()==out.resolve() and (pause is None or 0<pause<STEPS),'output')
    argv=['--out',str(out),'--train-ids','runs/R02_audit/train.ids',
          '--val-ids','runs/R02_audit/validation.ids','--allow-110','--language','Tiantai',
          '--rank','16','--layers','28','--batch',str(micro),'--accum',str(BS//micro),
          '--lr','0.000020','--warmup','32','--steps',str(STEPS),'--eval-every','256',
          '--save-every','256','--val-batch','12','--patience','4','--seed',str(SEED)]
    if pause is not None:
        argv.extend(['--pause-at',str(pause)])
    if resume:
        argv.extend(['--resume','latest'])
    sys.argv=sys.argv[:1]+argv
    return Paired(arm,proof,micro).run()


def selftest():
    c.selftest()
    torch.manual_seed(3106)
    # Trusted stop + withheld stop, different lengths. Independently coded differentiable reference.
    il=torch.tensor([0,1,2,6,7])
    ir=torch.tensor([3,4,5,8,9])
    y=torch.tensor([1,2,22,4,22])
    live=y!=22
    for mode in ('standard','equal','saturated'):
        for lam in ARMS.values():
            z=torch.randn(10,23)
            if mode=='equal':
                z[ir]=z[il]
            if mode=='saturated':
                z*=50.
            z.requires_grad_(True)
            grad,d=gradients(z,il,ir,y,[3,2],[True,False],lam,chunk=2,eos=22)
            left,right=z[il],z[ir]
            mask=torch.tensor([1.,1.,0.,1.,1.])
            ce=sum((F.cross_entropy(t,y,reduction='none')*mask).sum() for t in (left,right))
            ref=ce+2*lam*c.js_logits(left[live],right[live]).sum()
            ref.backward()
            need(math.isclose(objective(d,lam),float(ref.detach()),rel_tol=1e-6,abs_tol=1e-5) and
                 torch.allclose(grad,z.grad,rtol=1e-5,atol=3e-6) and
                 not grad[[2,5]].any() and grad[[7,9]].abs().sum()>0,'ce_js_reference')
            swapped,v=gradients(z,ir,il,y,[3,2],[True,False],lam,chunk=5,eos=22)
            need(torch.allclose(swapped,grad,atol=1e-6) and v['masked']==1,'swap_symmetry')
    # Verify exact CPU parameter, optimizer, scheduler, diagnostic ledger and RNG restoration.
    def initial():
        p=torch.nn.Parameter(torch.randn(10,23))
        opt=torch.optim.AdamW([p],lr=.003)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:a.lr_factor(n,2,8))
        return p,opt,sched,new_stats()
    def steps(state,n):
        p,o,s,d=state
        for _ in range(n):
            o.zero_grad(set_to_none=True)
            z=p+(torch.rand_like(p)-.5)*.25
            g,v=gradients(z,il,ir,y,[3,2],[True,False],1.,chunk=2,eos=22)
            z.backward(g)
            p.grad.div_(v['tokens'])
            torch.nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)
            o.step()
            s.step()
            merge(d,v)
    ref=initial()
    steps(ref,2)
    p,o,s,d=ref
    payload=io.BytesIO()
    torch.save((p.detach(),o.state_dict(),s.state_dict(),d,a.rng_state(False)),payload)
    steps(ref,6)
    payload.seek(0)
    p0,o0,s0,d0,rng=torch.load(payload,map_location='cpu',weights_only=True)
    p,o,s,_=initial()
    p.data.copy_(p0)
    o.load_state_dict(o0)
    s.load_state_dict(s0)
    a.restore_rng(rng)
    steps((p,o,s,d0),6)
    need(torch.equal(p,ref[0]) and d0==ref[3] and s.last_epoch==8 and
         all(torch.equal(o.state[p][k],ref[1].state[ref[0]][k]) for k in o.state[p]),'resume')
    audit(d0,8,{8:(16,80,8)})
    # Guard against a stale, edited or failed training signal file.
    totals=c.empty()
    for k in c.MODES:
        for name in ('body','first','end','body_without_stop'):
            x=totals[k][name]
            x[0]=512
            if k!='identical':
                x[2]=3.
                x[3]=6
                x[5]=100.
    scores=c.report(totals)
    state=dict(binding=stamp({}),totals=totals,checksum=stamp(totals),completed_pairs=512)
    summary=dict(binding={},metrics=scores,training_signal_pass=True,completed_pairs=512,checks=c.gate(scores))
    passed(summary,{},state)
    for bad in (dict(summary,training_signal_pass=False),dict(summary,checks={}),dict(summary,completed_pairs=511)):
        try:
            passed(bad,{},state)
        except ValueError:
            continue
        raise AssertionError('failed_gate')
    print('[C6 train PASS] exact JS gradients and vetoes, stop masks, symmetry, optimizer and RNG replay')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',nargs='?',choices=tuple(ARMS))
    ap.add_argument('--dry',action='store_true')
    ap.add_argument('--selftest',action='store_true')
    ap.add_argument('--assess',choices=tuple(ARMS))
    ap.add_argument('--pause-at',type=int)
    ap.add_argument('--resume',choices=['latest'])
    args=ap.parse_args()
    need(__debug__ and sum(map(bool,(args.arm,args.dry,args.selftest,args.assess)))==1 and
         (args.arm or (args.pause_at is None and args.resume is None)),'mode')
    if args.selftest:
        return selftest()
    need(P.cwd().resolve()==c.ROOT and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c','target')
    need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'gpu')
    os.umask(0o077)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    proof=gate()
    if args.dry:
        return dry(proof)
    if args.assess:
        return assess(proof,args.assess)
    return train(proof,args.arm,args.pause_at,args.resume)


if __name__=='__main__':
    raise SystemExit(main())
