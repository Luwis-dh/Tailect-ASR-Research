"""Counterfactual intervention on the already-opened proxy.
No edited waveform is saved. Tested positions are diagnostics obtained after scoring.
"""
from localproof8 import *
from gridapi8 import GridScorer
from native8 import engine
from collections import Counter

def prepare():
    w,tapes,xs,v,y=material('hearB','proxy')
    spans,_=positions(w,xs,v,y)
    kept=[];excluded=Counter()
    for (i,j),a in spans.items():
        if len(a)!=1:excluded['repeat']+=1;continue
        x=engine.read_audio(v[i]['audio']).astype('f')
        _,l,r=a[0]
        lo=max(0,round(l*16000/13));hi=min(len(x),round(r*16000/13))
        n=hi-lo
        if n<640:excluded['short']+=1;continue
        starts=np.arange(0,len(x)-n+1,160)
        starts=starts[(starts+n+1280<=lo)|(starts>=hi+1280)]
        if not len(starts):excluded['no_disjoint_control']+=1;continue
        mass=np.r_[0.,np.cumsum(x.astype('f8')**2)]
        energy=mass[hi]-mass[lo]
        other=mass[starts+n]-mass[starts]
        db=np.abs(10.*np.log10((energy+1e-10)/(other+1e-10)))
        k=np.argmin(db)
        if db[k]>8.:excluded['energy_difference']+=1;continue
        z=int(starts[k])
        kept.append((int(i),int(j),lo,hi,z,float(db[k]),x))
    print('[PLAN]',len(kept),excluded,flush=True)
    return w,tapes,v,kept,excluded
def erase(x,lo,hi):
    v=x.copy()
    fade=160
    v[lo:hi]=0.
    ramp=(np.cos(np.linspace(0.,np.pi,fade))*.5+.5).astype('f')
    v[lo:lo+fade]=x[lo:lo+fade]*ramp
    v[hi-fade:hi]=x[hi-fade:hi]*ramp[::-1]
    return v

def stats(rows,groups,terms,threshold):
    z=np.array(rows)
    values=z[:,:,0];winner=z[:,:,1]
    dif=values[:,2]-values[:,1]
    def interval(g):
        ids,ix=np.unique(g,return_inverse=True)
        rg=np.random.default_rng(889713+len(ids))
        weights=rg.multinomial(len(ids),[1./len(ids)]*len(ids),999)
        avg=(weights@np.bincount(ix,weights=dif))/(weights@np.bincount(ix))
        return [round(float(x),5) for x in np.quantile(avg,[.025,.975])]
    def vector(x):
        return [round(float(v),5) for v in x]
    return dict(n=len(z),columns=['original','mute_target','mute_elsewhere'],
        mean=vector(values.mean(0)),median=vector(np.median(values,0)),
        mean_drop=vector((values[:,0,None]-values[:,1:]).mean(0)),
        median_drop=vector(np.median(values[:,0,None]-values[:,1:],0)),
        first=winner.sum(0).astype(int).tolist(),above=(values>threshold).sum(0).astype(int).tolist(),
        bg_cut=round(float(threshold),6),
        first_kept_from_original=(winner[:,0,None]*winner[:,1:]).sum(0).astype(int).tolist(),
        above_kept_from_original=((values[:,0,None]>threshold)&(values[:,1:]>threshold)).sum(0).astype(int).tolist(),
        control_beats_target_mute=int((dif>0).sum()),mean_control_minus_target=round(float(dif.mean()),5),
        grouped_intervals=dict(query=interval(groups),word=interval(terms)))

@torch.inference_mode()
def run(names):
    t0=time.perf_counter()
    torch.set_num_threads(2)
    w,rt,v,examples,exc=prepare()
    if names==['check']:return
    from ear8 import Encoder
    torch.cuda.set_per_process_memory_fraction(min(.24,5.85*1024**3/torch.cuda.get_device_properties(0).total_memory))
    enc=Encoder()
    # Registration input is kept identical across interventions and both versions.
    refs=torch.stack([resample(a,16) for a in rt]).float().cuda()
    models={n:GridScorer(HERE/f'{n}.pt',device='cuda',hear_sha=digest(D/'hearB.pt')).register(refs) for n in names}
    terms=[j for i,j,*_ in examples];groups=[v[i]['group'] for i,j,*_ in examples]
    table=dict(code=digest(Path(__file__)),encoder=digest(CORE/'ear8.py'),api=digest(HERE/'gridapi8.py'),
        eligible=len(examples),excluded=dict(exc),query_groups=len(set(groups)),terms=len(set(terms)),
        median_seconds=round(float(np.median([(r[3]-r[2])/16000 for r in examples])),4),
        energy_db=[round(float(x),5) for x in np.quantile([r[5] for r in examples],[.5,.95,1.])],methods={})
    results={n:[] for n in names}
    start=time.perf_counter()
    for p,(i,j,lo,hi,z,db,x) in enumerate(examples):
        vals={n:[] for n in names}
        for a in (x,erase(x,lo,hi),erase(x,z,z+hi-lo)):
            h=enc.frame(a)
            for n,model in models.items():
                best=model(h).amax(0)
                vals[n].append(torch.stack([best[j],(best.argmax()==j).float()]))
        for n in names:results[n].append(torch.stack(vals[n]))
        if p%40==0:print('[PROGRESS]',p+1,round(time.perf_counter()-start,2),'peak',torch.cuda.max_memory_allocated()//1048576,flush=True)
    for n in names:
        peaks=np.load(HERE/f'scores.{n}.proxy.npz')['bg'].max(1)
        cutoff=-np.partition(-peaks,int(.01*len(peaks)))[int(.01*len(peaks))]
        rec=stats(torch.stack(results[n]).cpu().numpy(),groups,terms,cutoff)
        table['methods'][n]=dict(**rec,model=digest(HERE/f'{n}.pt'))
        print('[RESULT]',n,rec,flush=True)
    print('[DONE]',write('occlude.'+'-'.join(names)+'.json',table),round(time.perf_counter()-t0,3),'peak',torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':run(sys.argv[1:])
