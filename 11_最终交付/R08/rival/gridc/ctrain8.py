"""GridC. Warm-start GridB, pair confusable sounds, use both directions of the contrast.
Inputs restricted to approved hearB training data. No evaluation data is read.
"""
from cpre8 import *
from dialoggrid8 import Mixed
from torch.nn import functional as F
from torch import nn
import random,math,argparse
class Contrast(Mixed):
    def __init__(self,device):
        super().__init__('hearB',device)
        p=load(HERE/'confusers.pt')
        meta=p['spec']
        assert digest(B/'gridB.pt')==meta['gridB'] and digest(D/'hearB.pt')==meta['hearB']
        assert digest(out('hearB'))==meta['dialogue'] and digest(outpath('hearB',90000,817))==meta['support']
        assert digest(HERE/'cpre8.py')==meta['script']
        words=sorted(self.vocab,key=lambda w:(len(w),w))
        assert hashlib.sha256(('\n'.join(words)+'\n').encode()).hexdigest()==meta['keys_sha']
        self.closest={w:[words[j] for j in row if j>=0] for w,row in zip(words,p['near'].tolist(),strict=True)}
        self.duo=[w for w in self.full if len(w)==2]
        self.long=[w for w in self.full if len(w)>2]
        rows,x=fitdata('hearB')
        off=np.cumsum([0]+list(map(len,x)))
        assert len(rows)==55801 and off[-1]==len(self.x)
        self.whole=len(self.refs)-len(p['edges'])
        assert self.whole==90000
        self.edges=torch.tensor([(off[i],off[i]+a,off[i]+b,off[i+1]-1) for i,a,b in p['edges']],device=device)
        note('[CONTRAST]',len(self.one),len(self.duo),len(self.long),len(self.clips))
    def sample(self,seed,batch):
        rng=random.Random(seed*17)
        selected={}
        def push(w,whole):
            if len(selected)<batch and w not in selected:selected[w]=whole
        def close(w):
            choices=self.closest[w]
            if not choices:return
            # Rotate through 16 template neighbours, biased toward the top but not just the top.
            for _ in range(3):
                j=min(len(choices)-1,int(len(choices)*rng.random()**1.8))
                other=choices[j]
                if other in selected:continue
                assert len(other)==len(w) and w!=other
                push(other,other in self.real and (other not in self.crop or rng.random()<.7))
                break
        for group,k,rate in [(self.one,batch//24,.58),(self.duo,batch//7,.63),(self.long,batch//12,.48)]:
            for w in rng.sample(group,k):
                push(w,True)
                if rng.random()<rate:close(w)
        for w in rng.sample(self.clips,batch):
            if len(selected)>=batch:break
            push(w,False)
            if rng.random()<.42:close(w)
            elif rng.random()<.32:
                t=rng.choice(self.peers[rng.choice((w[0],w[-1]))])
                push(t,t not in self.crop)
        assert len(selected)==batch
        words=list(selected);ix=[];qs=[]
        for w,whole in selected.items():
            start,arr=rng.choice(self.real[w] if whole else self.crop[w])
            j=rng.randrange(len(arr))
            ix.append(start+j);qs.append(self.text[arr[j]])
        skip=np.array([[w in s for w in words] for s in qs],bool)
        assert np.all(np.diag(skip));np.fill_diagonal(skip,False)
        return ix,skip,words
    def batch(self,seed,batch,t):
        device=self.device
        ix,skip,words=self.sample(seed,batch)
        ref,center,a,b=self.loc[torch.as_tensor(ix,device=device)].T
        u=self.refs[ref].float()
        # For independent prompts, sometimes keep real margin frames from that recording.
        lo,l,r,hi=self.edges[(ref-self.whole).clamp_min(0)].T
        jitter=torch.rand(batch,device=device)
        cap=(jitter<.38).long()*3+(jitter<.10).long()*6
        left=torch.maximum(lo,l-(torch.rand(batch,device=device)*(cap+1)).floor().long())
        right=torch.minimum(hi,r+(torch.rand(batch,device=device)*(cap+1)).floor().long())
        grid=torch.arange(16,device=device)[None,:]
        idx=left[:,None]+((right-left)[:,None]*grid+7)//15
        side=self.x[idx].float()
        changed=(ref>=self.whole)&((left<l)|(right>r))
        u=torch.where(changed[:,None,None],side,u)
        shift=torch.randint(-1,2,(batch,1),device=device)*(torch.rand(batch,1,device=device)<.40)
        warp=(torch.rand(batch,1,device=device)-.5)*2*(torch.rand(batch,1,device=device)<.35)
        ind=(grid+shift+warp*(1.-((grid-7.5)/7.5).square())).round().long().clamp(0,15)
        support=u[torch.arange(batch,device=device)[:,None],ind]
        loc=torch.randint(5,t-5,(batch,),device=device)
        pts=center[:,None]+torch.arange(t,device=device)[None,:]-loc[:,None]
        mask=(pts>=a[:,None])&(pts<=b[:,None])
        x=self.x[pts.clamp(0,len(self.x)-1)].float()*mask[...,None]
        return support,x,mask,loc,torch.from_numpy(skip).to(device),changed
def step(net,data):
    r,x,m,center,skip,changed=data
    b,t=m.size()
    ix=torch.arange(b,device=m.device)
    k=net.key(r);q=net.search(x,m)
    z=net.image(q,k)
    align=z.mean(3).masked_fill(~m[:,None,:,None],-1.).amax(2).float().mean(-1).masked_fill(skip,-1.)
    rough=F.cross_entropy(align*30.,ix)+F.cross_entropy(align.T*30.,ix)
    with torch.no_grad():
        negatives=align.detach().clone()
        negatives.fill_diagonal_(-9.)
        negatives[skip]=-9.
        picks=negatives.topk(9,dim=-1).indices
        rev=negatives.T.topk(7,dim=-1).indices
        draw=torch.rand_like(align);draw.scatter_(1,picks,-10.)
        draw.fill_diagonal_(-10.);draw[skip]=-10.
        adv=torch.cat([ix[:,None],picks,draw.topk(4,dim=-1).indices],1)
        sources=torch.cat((ix[:,None].expand_as(adv),rev),1)
        targets=torch.cat((adv,ix[:,None].expand_as(rev)),1)
    n=targets.size(1)
    fv=z[sources,targets].flatten(0,1)
    keep=m[sources].reshape(-1,t)
    frame=q[1][sources].reshape(-1,t)
    prompt=k[1].mean(1)[targets].flatten()
    score=net.decide(fv,frame,prompt,keep).reshape(b,n,t)
    dist=torch.arange(t,device=m.device)[None,:]-center[:,None]
    main=score[:,0]
    target=(-.5*(dist/1.2).float().square()).masked_fill(~m,-100).softmax(-1)
    timing=F.cross_entropy(main,target)
    pos=main.masked_fill(dist.abs()>2,-30.).amax(-1)
    wrong=score.amax(2).masked_fill(skip[sources,targets],-30.)[:,1:]
    row=wrong[:,:adv.size(1)-1]
    col=wrong[:,adv.size(1)-1:]
    labels=torch.zeros_like(ix)
    def ordered(v):
        return F.cross_entropy(torch.cat([pos[:,None],v],dim=-1),labels)
    rowloss=ordered(row);colloss=ordered(col)
    calibrated=F.softplus(-pos).mean()+3*F.softplus(wrong).mean()
    loss=.78*rowloss+.48*colloss+.48*calibrated+.38*timing+.22*rough
    stats=[loss.detach(),(pos>row.max(1).values).float().mean(),(pos>col.max(1).values).float().mean(),
        ((main.argmax(1)-center).abs()<=2).float().mean(),pos.mean().detach(),wrong.max(1).values.mean().detach(),
        changed.float().mean()]
    return loss,torch.stack(stats)
def train(steps,batch,seed,seconds,smoke):
    tic=time.monotonic();torch.set_num_threads(2)
    torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
    dev='cpu' if smoke else 'cuda'
    if not smoke:
        limit=min(.32,9.7*1024**3/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(limit)
    original=check()
    m=Grid().to(dev);m.load_state_dict(original['net'])
    spec=dict(steps=steps,batch=batch,seed=seed,base='hearB',kind='confusable',
        source=digest(B/'gridnet8.py'),script=digest(Path(__file__)),sampler=digest(B/'dialoggrid8.py'),
        pre=digest(HERE/'cpre8.py'),confusers=digest(HERE/'confusers.pt'),
        encoder=digest(D/'hearB.pt'),warm=digest(B/'gridB.pt'))
    note('[INIT]',spec)
    sampler=Contrast(dev)
    params=list(m.parameters())
    opt=torch.optim.AdamW(params,lr=.00028,fused=not smoke,weight_decay=.04)
    path=HERE/'gridC.resume';start=0
    if not smoke and path.exists():
        z=load(path);assert z['spec']==spec
        m.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['j']
        note('[RESUME]',start)
    averages=[]
    for j in range(start,steps):
        s=seed*1131357+j
        torch.manual_seed(s)
        data=sampler.batch(s,batch,45 if j%3==0 else 27)
        with torch.autocast(dev,dtype=torch.bfloat16,enabled=not smoke):
            loss,stats=step(m,data)
        opt.zero_grad(set_to_none=True);loss.backward()
        opt.param_groups[0]['lr']=.00028*min(1.,(j+1)/60)*(.12+.88*.5*(1+math.cos(math.pi*j/steps)))
        nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step();averages.append(stats)
        if smoke or j==0 or (j+1)%100==0 or j+1==steps:
            avg=torch.stack(averages).mean(0).tolist();averages=[]
            elapsed=time.monotonic()-tic
            note('[STEP]',j+1,[round(v,4) for v in avg],round(elapsed,1),'s',
                  'torch MiB',0 if smoke else torch.cuda.max_memory_allocated()//1048576,
                  'RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
            if smoke:continue
            if (j+1)%500==0 or j+1 in (100,steps//2,steps) or elapsed>seconds:
                state=dict(net=m.state_dict(),spec=spec,j=j+1)
                save(dict(**state,opt=opt.state_dict()),path)
                if j+1 in (steps//2,steps) or elapsed>seconds:save(state,HERE/f'gridC-{j+1}.pt')
                if j+1==steps:save(state,HERE/'gridC.pt')
            if elapsed>seconds and j+1<steps:
                note('[BOUNDED]',j+1,'of',steps)
                return
    if smoke:note('[SMOKE-PASS]',steps);return
    note('[DONE]',round(time.monotonic()-tic,3),'s',digest(HERE/'gridC.pt'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=8139);p.add_argument('--seconds',type=int,default=295)
    p.add_argument('--smoke',action='store_true')
    train(**vars(p.parse_args()))
