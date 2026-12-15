"""Optional R07 research-only boundary correction, plus an isolated CPU check.
No inputs from active test panels. No legacy files or weights are modified.
"""
from cohort8 import ROOT,OLD,sha,save
import sys,json,types,contextlib
sys.path.insert(0,str(OLD/'auto'))
import torch,numpy as np
from torch.nn import functional as F
import nets
from parser7 import ctc_evidence

def avg(x,width):
    return F.avg_pool1d(x.transpose(1,2),width,1,width//2,count_include_pad=False).transpose(1,2)
def localmean(x,mask,width):
    m=mask[...,None].to(x.dtype)
    # Counts for centered windows use the number of real samples per item.
    return avg(x*m,width)/avg(m,width).clamp_min(1./width)*m
def components(metric,duet,h,mask):
    rows=torch.arange(len(h),device=h.device)[:,None]
    last=mask.sum(1,keepdim=True)-1
    t=torch.arange(h.size(1),device=h.device)[None,:]
    mean=localmean(h,mask,7)
    raw=metric(mean)
    x=localmean(duet.pre(h),mask,3)
    u=torch.cat([x[rows,(t-2).clamp_min(0)],x,x[rows,torch.minimum(t+2,last)]],-1)
    pair=F.normalize(duet.enc(u)+duet.raw(mean),dim=-1)
    return raw,pair
def fixed(d,h,sizes):
    """Only the temporal pooling and masking differ from R07/auto/parser7.py."""
    mask=torch.arange(h.size(1),device=h.device)[None,:]<torch.tensor(sizes,device=h.device)[:,None]
    left,right=components(d.metric,d.duet,h,mask)
    valid=mask[...,None]
    raw=(left@d.keys.T).masked_fill(~valid,-100)
    pair=right@d.refs.T
    ct,cp,single=ctc_evidence(h,mask,d.table,d.enc)
    match=(2.8*raw+3*pair).masked_fill(~valid,-100)
    d.at=match.argmax(1);d.audio=match.amax(1)-2.91
    d.loc_key=d.loc.acoustic(h).transpose(1,2)
    d.mask=mask
    d.local=F.max_pool1d(F.pad(match.transpose(1,2),(2,4),value=-100),7,1).transpose(1,2)
    rep=single*d.table[2]*.10*torch.sigmoid(20*(F.max_pool1d(raw.transpose(1,2),7,1,3).transpose(1,2)-.50))
    d.ct=torch.where(d.table[4],torch.maximum(cp,rep).sum(1).clamp_min(1e-12).log(),-7.)
    d.sizes=sizes;d.last=[];d.state=[None]*len(nets.LAY);d.lastword=None
    d.progress=torch.zeros((len(sizes),len(d.words)),device=h.device,dtype=torch.long)
    d.cache=torch.zeros_like(d.progress,dtype=torch.float)
def listen(d,x,sizes):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=d.ctc.hidden(x)
    padded=torch.nn.utils.rnn.pad_sequence(h.float().split(sizes),batch_first=True)
    fixed(d,padded,sizes)
@contextlib.contextmanager
def boundary_fix(d):
    original=d.listen
    d.listen=types.MethodType(listen,d)
    try:yield
    finally:d.listen=original
def restore_net(cls,p):
    model=cls();model.load_state_dict(torch.load(OLD/'auto'/p,map_location='cpu',weights_only=True)['net'])
    return model.eval().requires_grad_(False)
def reference(d,h,sizes):
    mask=torch.arange(h.size(1))[None,:]<torch.tensor(sizes)[:,None]
    raw=d.metric(avg(h,7))@d.keys.T
    pair=d.duet.scan(h)@d.refs.T
    ct,cp,single=ctc_evidence(h,mask,d.table,d.enc)
    match=(2.8*raw+3*pair).masked_fill(~mask[...,None],-100)
    d.at=match.argmax(1);d.audio=match.amax(1)-2.91
    d.loc_key=d.loc.acoustic(h).transpose(1,2)
    d.local=F.max_pool1d(F.pad(match.transpose(1,2),(2,4),value=-100),7,1).transpose(1,2)
    rep=single*d.table[2]*.10*torch.sigmoid(20*(F.max_pool1d(raw.transpose(1,2),7,1,3).transpose(1,2)-.50))
    d.ct=torch.where(d.table[4],torch.maximum(cp,rep).sum(1).clamp_min(1e-12).log(),-7.)
    return d
def fields(d,i,n):
    return dict(local=d.local[i,:n].clone(),ct=d.ct[i].clone(),audio=d.audio[i].clone(),
                at=d.at[i].clone(),loc=d.loc_key[i,:,:n].T.clone())
@torch.inference_mode()
def run():
    assert not torch.cuda.is_available()
    torch.manual_seed(87029);torch.set_num_threads(1)
    d=types.SimpleNamespace()
    d.metric=restore_net(nets.Relate,'relate900.pt')
    d.duet=restore_net(nets.Duet,'duet2000.pt')
    d.loc=restore_net(nets.Locator,'loc1500.pt')
    d.words=list(range(64))
    # Artificial independent vectors only. This tests the boundary arithmetic, not recognition quality.
    d.keys=d.metric(torch.randn(64,384))
    d.refs=d.duet(torch.randn(64,7,384))
    a=torch.randint(1,190,(64,));b=torch.randint(1,190,(64,));b[:18]=a[:18]
    d.table=(a,b,(b==a).float(),torch.arange(64)>54,torch.ones(64,dtype=torch.bool))
    d.enc=(torch.randn(196,384)*.06,torch.zeros(196))
    rows=[]
    for k in range(8):
        lengths=torch.randint(18,184,(16,)).tolist()
        lengths[-1]=215
        waves=[torch.randn(t,384) for t in lengths]
        h=torch.nn.utils.rnn.pad_sequence(waves,batch_first=True)
        baseline=[fields(reference(d,v[None],[len(v)]),0,len(v)) for v in waves]
        reference(d,h,lengths)
        original=[fields(d,i,n) for i,n in enumerate(lengths)]
        fixed(d,h,lengths)
        aligned=[fields(d,i,n) for i,n in enumerate(lengths)]
        for i,(b,r,c) in enumerate(zip(baseline,original,aligned)):
            row=dict(padded=lengths[i]<max(lengths))
            for name,l in [('before',r),('after',c)]:
                for kk,v in l.items():
                    diff=(b[kk].float()-v.float()).abs()
                    row[name+kk]=float(diff.max())
                    if kk=='local':
                        row[name+'remote']=float(diff[:-7].max())
                        row[name+'frames']=int((diff.amax(1)>1e-5).sum())
                    if kk=='at':row[name+'moves']=int((diff>0).sum())
            rows.append(row)
    out={}
    for typ in [False,True]:
        block=[r for r in rows if r['padded']==typ]
        agg=dict(n=len(block))
        for name in ['before','after']:
            a={}
            for key in ['local','audio','ct','at','loc','remote','moves','frames']:
                arr=np.array([r[name+key] for r in block])
                a[key]=dict(median=float(np.median(arr)),maximum=float(arr.max()),events=int((arr>1e-5).sum()),total=float(arr.sum()))
            agg[name]=a
        out['right_padded' if typ else 'max_length']=agg
    print('[TEST]',[(k,n,out[k][n]['local'],out[k][n]['audio']) for k in out for n in ('before','after')])
    assert out['right_padded']['before']['local']['events']==120
    assert out['right_padded']['after']['local']['maximum']<1e-5
    assert out['right_padded']['before']['remote']['maximum']<1e-5
    assert out['max_length']['before']['local']['maximum']<1e-5
    out['code']=sha(__file__)
    out['weights']={p:sha(OLD/'auto'/p) for p in ['relate900.pt','duet2000.pt','loc1500.pt']}
    save(ROOT/'edges.json',out)
if __name__=='__main__':run()
