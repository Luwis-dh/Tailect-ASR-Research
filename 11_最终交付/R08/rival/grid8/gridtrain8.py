"""Train the independent local map matcher. No evaluation files are read here."""
import os,sys,time,math,json,resource,hashlib,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
CORE=HERE.parents[1]/'core'
sys.path.insert(0,str(CORE))
from metatrain8 import Groups,D,save,load,digest
import torch
from torch import nn
from torch.nn import functional as F
from gridnet8 import Grid

def episode(net,batch,hard=11,random=5):
    r,x,m,center,skip,words=batch
    b,t=m.size()
    lab=torch.arange(b,device=m.device)
    k=net.key(r)
    q=net.search(x,m)
    z=net.image(q,k)
    # Weak auxiliary alignment, plus hard confusers among *other* supports.
    # Keep a full all-pairs score for the auxiliary objective.
    avg=z.mean(3).masked_fill(~m[:,None,:,None],-1.)
    align=avg.amax(2).float().mean(-1).masked_fill(skip,-1.)
    rough=F.cross_entropy(align*30.,lab)+F.cross_entropy(align.T*30.,lab)
    with torch.no_grad():
        mine=align.detach().clone()
        mine.fill_diagonal_(-9.)
        mine[skip]=-9.
        high=mine.topk(k=hard,dim=-1).indices
        lottery=torch.rand_like(align)
        lottery.scatter_(1,high,-10.)
        lottery.fill_diagonal_(-10.)
        lottery[skip]=-10.
        ix=torch.cat([lab[:,None],high,lottery.topk(k=random,dim=-1).indices],-1)
    n=ix.size(1)
    a=z[lab[:,None],ix].flatten(0,1)
    bg=q[1][:,None,:].expand(b,n,t).reshape(-1,t)
    fg=k[1].mean(1)[ix].flatten()
    keep=m[:,None,:].expand(b,n,t).reshape(-1,t)
    score=net.decide(a,bg,fg,keep).reshape(b,n,t)
    step=torch.arange(t,device=m.device)
    dist=step[None,:]-center[:,None]
    main=score[:,0]
    target=(-.5*(dist/1.2).float().square()).masked_fill(~m,-100).softmax(-1)
    timing=F.cross_entropy(main,target)
    pos=main.masked_fill(dist.abs()>2,-30.).amax(-1)
    wrong=score[:,1:].amax(2).masked_fill(skip.gather(1,ix[:,1:]),-30.)
    row=torch.cat([pos[:,None],wrong],1)
    # Pair classification places the origin near the hard-negative decision point.
    calibrated=F.softplus(-pos).mean()+3*F.softplus(wrong).mean()
    discr=F.cross_entropy(row,torch.zeros_like(lab))
    loss=discr+.48*calibrated+.38*timing+.26*rough
    stats=[loss.detach(),(pos>wrong.max(1).values).float().mean(),
           ((main.argmax(1)-center).abs()<=2).float().mean(),pos.mean().detach(),
           wrong.max(1).values.mean().detach(),(align.argmax(1)==lab).float().mean()]
    return loss,stats

def train(name,steps,batch,seed,seconds,kind):
    if not name.isalnum():raise ValueError(name)
    begin=time.perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(min(.32,9.7*1024**3/torch.cuda.get_device_properties(0).total_memory))
    torch.manual_seed(seed)
    if kind=='matched':sampler=Groups('hearB')
    else:
        from dialoggrid8 import Mixed
        sampler=Mixed('hearB')
    spec=dict(steps=steps,batch=batch,seed=seed,base='hearB',kind=kind,
        source=digest(HERE/'gridnet8.py'),script=digest(Path(__file__)),
        sampler=digest(CORE/'metatrain8.py') if kind=='matched' else digest(HERE/'dialoggrid8.py'),
        encoder=digest(D/'hearB.pt'))
    print('[INIT]',name,spec,'MiB torch',torch.cuda.memory_allocated()//1048576,'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    net=Grid().cuda()
    params=list(net.parameters())
    opt=torch.optim.AdamW(params,lr=.001,fused=True,weight_decay=.05)
    path=HERE/(name+'.resume')
    start=0
    if path.exists():
        z=load(path);assert z['spec']==spec
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['j']
        print('[RESUME]',start)
    print('[START]',sum(p.numel() for p in params),'parameters')
    allstats=[]
    for j in range(start,steps):
        s=seed*1131357+j;torch.manual_seed(s)
        d=sampler.batch(s,batch,True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss,stats=episode(net,d)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]['lr']=.00125*min(1.,(j+1)/110)*(.06+.94*.5*(1+math.cos(math.pi*j/steps)))
        nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        opt.step()
        allstats.append(torch.stack(stats))
        if j==0 or (j+1)%100==0 or j+1==steps:
            a=torch.stack(allstats).mean(0).tolist();allstats=[]
            elapsed=time.perf_counter()-begin
            print('[PROGRESS]',j+1,[round(v,4) for v in a],round(elapsed,2),'s; MiB',torch.cuda.max_memory_allocated()//1048576,'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
            if (j+1)%500==0 or j+1 in (100,steps//2,steps) or elapsed>seconds:
                state=dict(net=net.state_dict(),spec=spec,j=j+1)
                save(dict(**state,opt=opt.state_dict()),path)
                if j+1 in (500,steps//2,steps) or elapsed>seconds:
                    save(state,HERE/f'{name}-{j+1}.pt')
                if j+1==steps:save(state,HERE/f'{name}.pt')
            if elapsed>seconds and j+1<steps:
                print('[BOUNDED]',j+1,'of',steps)
                return
    print('[DONE]',name,round(time.perf_counter()-begin,3),'s',digest(HERE/f'{name}.pt'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--steps',type=int,default=4000);p.add_argument('--batch',type=int,default=144)
    p.add_argument('--seed',type=int,default=8079);p.add_argument('--seconds',type=float,default=254.)
    p.add_argument('--kind',choices=('matched','mixed'),default='matched')
    train(**vars(p.parse_args()))
