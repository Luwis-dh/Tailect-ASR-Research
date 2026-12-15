"""Pre-encoding controls for 186 historical demonstrations. Queries and scores are not accessed.
Every condition shares the same underlying speech samples, order and batch schedule.
"""
from cpre8 import *
from tapes8 import getpart,engine,nets,getctc,encode,q8,padint,Q,span,MASK
from terms8 import resample
MODES=('original','core','natural120','zero120','zero1500')
def prompts(part):
    if part=='proxy':
        seq=getpart('mine')
        assert len(seq)==112
        return [(z['word'],z) for z in seq]
    assert part=='cold'
    rows={z['ref']:z for z in getpart('learn') if z['kind']=='word' and z['ref'] in MASK}
    for z in getpart('coldref'):rows[z['word']]=z
    assert len(rows)==74
    return sorted(rows.items())
def surgery(y,mode):
    i,j=map(int,nets.wordrange(y))
    c=y[i:j]
    assert len(c)>640
    if mode=='original':z,l,r=y,i,j
    elif mode=='core':z,l,r=c,0,len(c)
    elif mode=='natural120':
        pre=1920
        ext=np.pad(y,(pre,pre))
        z=ext[i:j+2*pre];l=pre;r=pre+len(c)
    elif mode in ('zero120','zero1500'):
        pre=1920 if mode=='zero120' else 24000
        z=np.pad(c,(pre,pre));l=pre;r=pre+len(c)
    else:raise ValueError(mode)
    assert np.array_equal(c,z[l:r])
    return z.astype(np.float32,copy=False),l,r
def sources():
    data={}
    info={}
    for part in ('proxy','cold'):
        entries=prompts(part)
        raw=[engine.read_audio(z['audio']) for _,z in entries]
        bounds=np.array([[len(y),*nets.wordrange(y)] for y in raw])
        widths=bounds[:,2]-bounds[:,1]
        counts={key:sum(len(surgery(y,key)[0]) for y in raw) for key in MODES}
        words=hashlib.sha256(('\n'.join(w for w,r in entries)+'\n').encode()).hexdigest()
        info[part]=dict(n=len(entries),order=words,min_core_samples=int(widths.min()),
            median_core_samples=int(np.median(widths)),modes=counts)
        data[part]=raw
    return data,info
@torch.inference_mode()
def main(check_only=False):
    torch.set_num_threads(2)
    tic=time.monotonic()
    data,info=sources()
    note('[WAVES]',info)
    if check_only:return
    torch.cuda.set_per_process_memory_fraction(min(.30,9.7*1024**3/torch.cuda.get_device_properties(0).total_memory))
    output=HERE/'demonstrations.pt'
    assert not output.exists()
    e=engine.Engine(Q);net,_,_=getctc('hearB')
    spec=dict(script=digest(Path(__file__)),encoder=digest(D/'hearB.pt'),source=info,batch=24,
        model=Q.name,pre=digest(CORE/'cache8.py'),listener=digest(CORE/'listener8.py'),
        goal='compare energy-trimmed frame tensors against recoding cropped, natural +120, zero +120 and zero +1500 ms waveforms')
    features={}
    for part,raw in data.items():
        features[part]={}
        for mode in MODES:
            values=[];auto=[];delta=[];frames=[]
            for offset in range(0,len(raw),24):
                setup=[surgery(y,mode) for y in raw[offset:offset+24]]
                waves=[y for y,l,r in setup]
                seq=encode(e.w,waves)
                lengths=list(map(len,seq))
                unpack=q8(torch.cat(seq).cuda()).split(lengths)
                x,m=padint(unpack)
                with torch.autocast('cuda',dtype=torch.bfloat16):h=net(x,m)
                for z,n,(y,l,r) in zip(h,lengths,setup,strict=True):
                    lo=min(n-1,int(l*13/16000));hi=min(n,max(lo+1,round(r*13/16000)))
                    a,b=span(y,z[:n])
                    assert 0<=a<b<=n and 0<=lo<hi<=n
                    values.append(resample(z[lo:hi],16).half())
                    auto.append(resample(z[a:b],16).half())
                    delta.append([a-lo,b-hi])
                    frames.append([n,lo,hi])
            fixed=torch.stack(values).cpu();actual=torch.stack(auto).cpu()
            assert torch.isfinite(fixed).all() and torch.isfinite(actual).all()
            features[part][mode]=dict(exact=fixed,auto=actual,delta=delta,frames=frames)
            note('[MODE]',part,mode,len(raw),'changed',sum(a!=0 or b!=0 for a,b in delta),round(time.monotonic()-tic,1))
    save(dict(spec=spec,features=features),output)
    note('[DONE]',digest(output),output.stat().st_size,'MiB',torch.cuda.max_memory_allocated()//1048576,
         'seconds',round(time.monotonic()-tic,2))
if __name__=='__main__':main('--check' in sys.argv)
