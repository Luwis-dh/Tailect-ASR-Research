"""V5.1 diagnostic encoding only. Run via R06/gpu.lock. No gradients or ASR prompts."""
from pathlib import Path
import sys,time,os,hashlib,json,io
import numpy as np
import soundfile as sf
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'core'))
from cache8 import engine,encode,ctc,rows,A,O,S,panel
from cases8 import IDS,FILES,pcm
WINS={
 'Pomelo1':(4.55,5.00),'Pomelo2':(1.228,1.51),'Pomelo3':(.50,.727),'Pomelo4':(2.26,2.468),
 'Oil1':(8.96,9.29),'W10':(1.75,2.53),'F04':(1.10,1.52),'Fruit':(1.68,2.824)}
def waves():
    lookup={z['id']:z['audio'] for z in panel('cold')}
    pack=json.loads((HERE/'cases8.json').read_text(encoding='utf8'))
    for i,n,t in zip(IDS,FILES,pack['items'],strict=True):
        assert i==t['id'] and n==t['file']
        b=Path(lookup[i]).read_bytes()
        assert hashlib.sha256(b).hexdigest()==t['sha256'] and pcm(b)[0]==t['pcm']
        yield n[:-4],sf.read(io.BytesIO(b),dtype='float32')[0]
    w=next(z for z in panel('coldref') if z['id']=='validation-3437')
    s=next(z for z in panel('fresh') if z['id']=='pd884d70492e5b84ea600')
    f=next(z for z in panel('learn') if z['id']==78253)
    for k,z in [('W10',w),('F04',s),('Fruit',f)]:
        b=Path(z['audio']).read_bytes()
        if k=='W10':assert pcm(b)[0]=='2cc24fdeeefad9b269f2175f646b5a318ba25222bfea192d1ac968cf28facb59'
        if k=='F04':assert pcm(b)[0]=='bdba106be410db259773b54ff235176302e6ac6ca6592d8d7d0a1bcb6819c915'
        x,r=sf.read(io.BytesIO(b),dtype='float32')
        assert r==16000
        yield k,x
@torch.inference_mode()
def run():
    start=time.perf_counter()
    print('[START]',__file__)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.27)
    print('[ENV]',torch.cuda.get_device_name(0),torch.cuda.mem_get_info())
    dest=HERE/'isolates8.pt'
    assert not dest.exists()
    clips=dict(waves())
    e=engine.Engine(A/'model')
    net,_=ctc()
    def heads(x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=net.hidden(x[:,2048:].cuda())
        return torch.cat([x.half(),h.cpu().half()],dim=-1)
    def process(w):
        return heads(encode(e.w,[w])[0])
    results={}
    for k,x in clips.items():
        a,b=WINS[k]
        i,j=round(a*16000),round(b*16000)
        a0=x[i:j]
        v={'single':process(x),'repeat':process(x)}
        z=x.copy();z[i:j]=0
        v['muted']=process(z)
        for tag,l,r in [('trim',.12,.12),('left',.14,.12),('pad',1.68,1.68),('offset',1.72,1.68)]:
            y=np.pad(a0,(round(l*16000),round(r*16000)))
            v[tag]=process(y)
        for tag in ('single','repeat','muted','trim','left','pad','offset'):
            assert torch.isfinite(v[tag]).all() and v[tag].shape[1]==6528
        results[k]=v
        print('[PROGRESS]',k,tuple(v['single'].shape),torch.equal(v['single'],v['repeat']))
    together=encode(e.w,list(clips.values()))
    for (k,x),v in zip(clips.items(),together):
        results[k]['batch']=heads(v)
        print('[BATCH]',k,torch.equal(results[k]['single'],results[k]['batch']))
    peak=torch.cuda.max_memory_allocated()
    print('[METRIC] max MiB',peak//2**20)
    info=dict(data=results,windows=WINS,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              cache=hashlib.sha256((HERE.parent/'core/cache8.py').read_bytes()).hexdigest())
    tmp=dest.with_suffix('.tmp')
    torch.save(info,tmp);tmp.replace(dest)
    print('[DONE]',hashlib.sha256(dest.read_bytes()).hexdigest(),dest.stat().st_size,round(time.perf_counter()-start,2))
if __name__=='__main__':run()
