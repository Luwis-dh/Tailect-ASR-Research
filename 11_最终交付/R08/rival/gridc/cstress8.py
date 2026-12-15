"""Historical real-margin stress. Restores original support edge frames without synthesizing speakers.
Frame-level perturbations affect the template, never the query. No new panel is read.
"""
from ceval8 import *
from tapes8 import engine,span
def prompts(part,w,rt):
    if part=='proxy':
        original=list(zip(getpart('mine'),geth('hearB','mine')))
        assert [r['word'] for r,x in original]==w
    elif part=='cold':
        table={r['ref']:(r,x) for r,x in zip(getpart('learn'),geth('hearB','learn')) if r['kind']=='word'}
        table.update({r['word']:(r,x) for r,x in zip(getpart('coldref'),geth('hearB','coldref'))})
        original=[table[k] for k in w]
    else:raise ValueError(part)
    info=[];sources=[]
    for x,(r,h) in zip(rt,original,strict=True):
        wav=engine.read_audio(r['audio'])
        i,j=span(wav,h)
        assert torch.equal(h[i:j],x)
        l,r0=round(i*16000/13.),round(j*16000/13.)
        speech=wav[l:r0]
        prepost=np.r_[wav[:l],wav[r0:]]
        rms=lambda a:np.sqrt(np.mean(np.square(a,dtype=np.float64))) if len(a) else 0.
        ratio=20*np.log10((rms(prepost)+1.e-6)/(rms(speech)+1.e-6))
        info.append([i,len(h)-j,j-i,ratio])
        sources.append((h,i,j))
    return sources,np.array(info)
def perturb(sources,mode):
    values=[]
    for h,i,j in sources:
        if mode=='core':l,r=i,j
        elif mode=='all':l,r=0,len(h)
        elif mode=='pad4':l,r=max(0,i-4),min(len(h),j+4)
        elif mode=='inset':l,r=(i+1,j-1) if j-i>=5 else (i,j)
        else:raise ValueError(mode)
        values.append(resample(h[l:r],16))
    return torch.stack(values).float()
def measure(a,b,y,flag,orig,near):
    cut=cutoff(b)
    hit=a>cut
    rk=(-a).argsort(1).argsort(1)+1
    known=(-orig).argsort(1).argsort(1)+1
    results={}
    for tag,mask in flag.items():
        yes=y&mask[None,:]
        no=~y&mask[None,:]
        empty=~y.any(1)
        results[tag]=dict(templates=int(mask.sum()),positive=int(yes.sum()),
                first=int((yes&(rk==1)).sum()),hit=int((yes&hit).sum()),
                gained=int((yes&(rk==1)&(known!=1)).sum()),lost=int((yes&(rk!=1)&(known==1)).sum()),
                fp=int((no&hit).sum()),fp_near=int((no&near&hit).sum()),
                fp_empty=int((no&hit)[empty].any(1).sum()))
    return dict(stats=summary(a,y),cut=round(cut,5),groups=results)
@torch.inference_mode()
def main(model):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    start=time.monotonic()
    net=restore(model)
    out=dict(design=DESIGN,model=digest(MODELHOME[model]/(model+'.pt')),script=digest(Path(__file__)),
            scoring=digest(HERE/'ceval8.py'),panels={})
    bg=checkbg()
    for part in ('cold','proxy'):
        w,rt,xs,v,y=material('hearB',part)
        sources,info=prompts(part,w,rt)
        margin=info[:,0]+info[:,1]
        quiet=(margin>=13)&(info[:,3]<=-18.)
        active=(margin>=13)&(info[:,3]>-18.)
        labels=dict(all=np.ones(len(w),bool),long_quiet=quiet,long_other=active,short_margin=margin<13,
                    short_prompt=info[:,2]<=8)
        def overlaps(q,s):
            return len(q)>1 and (q[1:] in s or q[:-1] in s) and q not in s
        near=np.array([[overlaps(k,row['ref']) for k in w] for row in v])
        original,t,b,sig=cache(model,part,net,None,xs,bg,w,v,y)
        trials={}
        for mode in ('core','inset','pad4','all'):
            r=perturb(sources,mode)
            if mode=='core':
                assert torch.equal(r,torch.stack([resample(z,16) for z in rt]).float())
                a=original;u=b
            else:
                k=net.key(r)
                a,_=score(net,k,xs)
                u,_=score(net,k,bg)
            result=measure(a,u,y,labels,original,near)
            if part=='cold':
                x=legacy(a,t,u,part,w,[q['id'] for q in v])
                result['double']=x['double']
                result['pomelo_rank']=x['pomelo']['rank']
            trials[mode]=result
            note('[STRESS]',model,part,mode,result['stats']['ap'],result['groups']['all']['first'],
                 result['groups']['long_quiet'],round(time.monotonic()-start,1))
        out['panels'][part]=dict(source=sig,tests=trials,margin_quantiles=np.quantile(margin,[.25,.5,.75]).round(2).tolist())
    write('stress.'+model+'.json',out)
if __name__=='__main__':main(sys.argv[1])
