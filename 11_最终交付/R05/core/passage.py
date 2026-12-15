"""R05 contextual one-recording registration. Seconds [start, end) in, inclusive 13 Hz frames out.
Passage shares an initialized runtime5.Finder and never reads the source recording's text.
"""
import math,sys
import numpy as np
import torch
import runtime5 as rt
from runtime5 import base,dt,MUTEX,precision

def _waves(waves):
    xs=[np.asarray(w,dtype=np.float32) for w in waves]
    if any(x.ndim!=1 or not 0<len(x)<=480000 or not np.isfinite(x).all() for x in xs):
        raise ValueError('只接受 30 秒内的单声道波形')
    return [x if len(x)>=1600 else np.pad(x,(0,1600-len(x))) for x in xs]

def _project(net,y):
    return dt.netproject(net,torch.cat(y)).split(list(map(len,y)))

def _background(finder):
    if not hasattr(finder,'_passage_bg'):
        y=[x.cuda() for x in rt.readfile(rt.BG)[0]]
        finder._passage_bg=_project(finder.md[2],y)
    return finder._passage_bg

def _prepare(m,xs):
    # Supply the same right padding as an ordinary mixed-duration batch.
    pad=xs[0].new_zeros((max(map(len,xs))+1,5,1024))
    return dt.prep(m,[*xs,pad])[:-1]

def _match(net,query,z):
    scores,_,where=dt.spansearch(query,z,net)
    return scores,where

class Passage:
    """Do not cut the token from its waveform. Supply a complete utterance and seconds."""
    @torch.inference_mode()
    def __init__(self,finder,wave,start,end):
        src=_waves([wave])[0]
        start,end=float(start),float(end)
        duration=len(wave)/16000
        if not 0<=start<end or not math.isfinite(end) or start>=duration or end>duration+1/13+1e-6:
            raise ValueError('请在登记原句范围内指定起止秒数')
        if src[int(start*16000):math.ceil(end*16000)].std()<1e-5:
            raise ValueError('所选片段没有可辨声音')
        self.finder=finder
        m,_,net,_=finder.md
        with MUTEX,precision('highest'):
            xs=base.encode(finder.w,[src])
            n=len(xs[0])
            lo=min(n-1,max(0,math.floor(start*13+1e-6)))
            hi=min(n,max(lo+1,math.ceil(end*13-1e-6)))
            self.frames=lo,hi-1
            self.query=dt.querybank(net,_prepare(m,xs),[(lo,hi)])[None]
            bg,_=_match(net,self.query,_background(finder))
            self.mu=bg.mean(0)
            self.std=bg.std(0).clamp_min(.02)

    @torch.inference_mode()
    def search(self,waves):
        waves=_waves(waves)
        if not waves:return np.empty(0,np.float32),np.empty((0,2),np.int64)
        m,_,net,_=self.finder.md
        scores=[];locations=[]
        with MUTEX,precision('highest'):
            for j in range(0,len(waves),32):
                xs=base.encode(self.finder.w,waves[j:j+32])
                y=_prepare(m,xs)
                vals,pos=_match(net,self.query,_project(net,y))
                scores.append(((vals-self.mu)/self.std)[:,0].cpu().numpy())
                locations.append(pos[:,0].cpu().numpy())
        return np.concatenate(scores),np.vstack(locations)

@torch.inference_mode()
def check(split):
    f=rt.Finder(split)
    net=f.md[2]
    ref=np.load(rt.D/f'{split}.alignedmetric.npy')
    ranges=np.load(rt.D/f'{split}.donor.spans.npy')
    xs=dt.data(split+'.inputs')
    b=dt.data('bg')
    ys=dt.prep(f.md[0],b+xs)
    q=dt.prep(f.md[0],dt.data(split+'.alternate'))
    bank=dt.querybank(net,q,ranges)[None]
    vals,_=_match(net,bank,_project(net,ys))
    v=vals[:len(b)]
    replay=((vals[len(b):]-v.mean(0))/v.std(0).clamp_min(.02)).cpu().numpy()
    def cmp(title,a,b):
        delta=np.abs(a-b)
        assert delta.shape==a.shape==b.shape and np.isfinite(a).all()
        print(title,a.shape,'mean,p99,max',np.round([delta.mean(),np.quantile(delta,.99),delta.max()],7),
              'corr',round(float(np.corrcoef(a.ravel(),b.ravel())[0,1]),7))
    cmp('replay',replay,ref)
    v,_=_match(net,bank,_background(f))
    vals=[]
    for j in range(0,len(xs),32):
        vals.append(_match(net,bank,_project(net,_prepare(f.md[0],xs[j:j+32])))[0])
    result=((torch.cat(vals)-v.mean(0))/v.std(0).clamp_min(.02)).cpu().numpy()
    cmp('service',result,ref)
    if split=='dev':
        waves=[base.read(v['audio']) for v in base.loadrows(base.P/'dev.inputs.jsonl')[:32]]
        demos=base.loadrows(base.P/'dev.alternate.jsonl')
        for i in (0,1):
            wave=base.read(demos[i]['audio'])
            lo,hi=ranges[i]
            p=Passage(f,wave,lo/13,hi/13)
            assert p.frames==(lo,hi-1)
            score,loc=p.search(waves)
            assert (loc[:,0]<=loc[:,1]).all()
            cmp('live',score,ref[:len(score),i])
            a,b=p.search(waves[:1])
            print('single_vs_batch',abs(float(a[0]-score[0])),bool((b[0]==loc[0]).all()))
    print('check OK',split)

if __name__=='__main__':
    torch.set_num_threads(2)
    check(sys.argv[1])
