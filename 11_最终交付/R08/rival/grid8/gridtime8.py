"""Scorer-only deployment timing on cached hearB frames, no ASR frontend."""
from pathlib import Path
import torch,numpy as np,time,hashlib,sys,json,os
from gridapi8 import GridScorer
HERE=Path(__file__).resolve().parent
C=Path(os.environ.get('MEM8','/dev/shm/r08'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
    r=torch.load(C/'support.hearB.90000.817.pt',map_location='cpu',mmap=True,weights_only=True)
    refs=r['refs'][:128].float().clone()
    data=torch.load(C/'h8.hearB.practice.pt',map_location='cpu',mmap=True,weights_only=True)
    assert data['digest']==r['digest']
    # Shapes only. Concatenating cached development frames never creates a linguistic test item.
    h=data['h'][:4*325].reshape(4,325,384).float().clone()
    return refs,h,r['digest']
def quant(times):
    return [round(float(t),5) for t in np.quantile(times,[.5,.95,.99])]
def write(p,d):
    b=(json.dumps(d,sort_keys=True,indent=1)+'\n').encode()
    if p.exists():raise FileExistsError(p)
    with p.open('xb') as f:f.write(b)
    print('[DONE]',p.name,sha(p))
@torch.inference_mode()
def test(name,device):
    gpu=device=='cuda'
    torch.set_num_threads(2)
    if gpu:
        maxfrac=min(.12,(1.65*1024**3)/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(maxfrac)
    def sync():
        if gpu:torch.cuda.synchronize()
    def reset():
        if gpu:torch.cuda.reset_peak_memory_stats()
    r,h,shahear=inputs()
    net=GridScorer(HERE/f'{name}.pt',device=device,hear_sha=shahear)
    h=h.to(device);r=r.to(device)
    m=torch.arange(h.size(1),device=device)[None,:]<torch.tensor([325,293,187,97],device=device)[:,None]
    report=dict(model=sha(HERE/f'{name}.pt'),api=sha(HERE/'gridapi8.py'),code=sha(Path(__file__)),device=device,
        device_model=torch.cuda.get_device_name(0) if gpu else 'CPU',threads=torch.get_num_threads(),
        torch=torch.__version__,times={},sampling='wall ms after synchronization, median, 95th, 99th percentile')
    assert net(h[0]).shape==(325,0)
    net.register(r)
    score=net(h[0])
    assert tuple(score.size())==(325,128) and torch.isfinite(score).all()
    assert torch.equal(net(h[0]),score)
    ref=net.net.evidence(h[0],net.net.key(r))
    bat=net(h,m)
    assert tuple(bat.size())==(4,325,128) and (bat[~m]==-30.).all()
    mask_errors=[]
    for j in range(4):
        s=net(h[j,m[j]])
        mask_errors.append(round(float((s-bat[j,m[j]]).abs().max()),6))
    deltas=dict(same_input_equal=True,blocked=float((score-ref).abs().max()),
           padded_batch=mask_errors,peak_time_unchanged=int((score.argmax(0)==bat[0].argmax(0)).sum()))
    # Interleaving the register order must only permute the score columns.
    net.register(r.flip(0))
    deltas['reorder']=float((net(h[0]).flip(1)-score).abs().max())
    net.register(r)
    report['delta']=deltas
    print('[VERIFY]',name,deltas)
    def profile(label,action,n):
        for _ in range(min(6,n)):action()
        sync();reset()
        start=time.perf_counter()
        timings=[]
        for _ in range(n):
            t=time.perf_counter_ns();a=action();sync()
            timings.append((time.perf_counter_ns()-t)/1e6)
        item=dict(n=n,ms=quant(timings),total_seconds=round(time.perf_counter()-start,4))
        if gpu:item.update(peak_torch_mib=round(torch.cuda.max_memory_allocated()/2**20,2),
                          reserved_torch_mib=round(torch.cuda.max_memory_reserved()/2**20,2))
        print('[PROFILE]',label,item)
        report['times'][label]=item
    profile('register128',lambda:net.register(r),60 if gpu else 8)
    profile('single325x128',lambda:net(h[0]),120 if gpu else 20)
    profile('single65x128',lambda:net(h[0,:65]),120 if gpu else 20)
    profile('batch4x325x128',lambda:net(h,m),60 if gpu else 8)
    net.register(None)
    assert tuple(net(h[0]).size())==(325,0)
    write(HERE/f'timing.{name}.{device}.json',report)
if __name__=='__main__':test(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'cuda')
