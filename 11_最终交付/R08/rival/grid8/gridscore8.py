"""CPU scoring restricted to opened R07 panels and historical R08 practice proxy."""
import os,sys,time,json,hashlib,argparse,resource
from pathlib import Path
HERE=Path(__file__).resolve().parent
CORE=HERE.parents[1]/'core'
sys.path.insert(0,str(CORE))
from gridnet8 import Grid
from inspectmeta8 import material,background,C,D,digest,load,resample,spanmask,summary
import torch,numpy as np
from torch.nn import functional as F
from collections import Counter
from sklearn.metrics import average_precision_score

def restore(name):
    state=load(HERE/f'{name}.pt')
    assert state['spec']['source']==digest(HERE/'gridnet8.py')
    assert state['spec']['encoder']==digest(D/'hearB.pt')
    model=Grid()
    model.load_state_dict(state['net'])
    return model.eval(),state

def write(name,v):
    p=HERE/name
    encoded=(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+'\n').encode()
    if p.exists():assert p.read_bytes()==encoded
    else:
        with p.open('xb') as f:f.write(encoded)
    return digest(p)

def score(model,keys,xs):
    order=sorted(range(len(xs)),key=lambda j:len(xs[j]))
    n=len(keys[0])
    a=torch.empty((len(xs),n));t=torch.empty_like(a,dtype=torch.int16)
    while order:
        width=max(1,min(48,1050//len(xs[order[-1]])))
        ii=order[-width:];del order[-width:]
        rows=[xs[j] for j in ii]
        h=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True).float()
        m=spanmask(torch.tensor(list(map(len,rows))),h.size(1))
        q=model.search(h,m)
        out=model.score(q,keys,m)
        best,pos=out.max(2)
        a[ii]=best;t[ii]=pos.to(t.dtype)
    assert torch.isfinite(a).all()
    return a.numpy(),t.numpy()

def subset(a,y,mask):
    yy=y&mask
    rank=(-a).argsort(1).argsort(1)[yy]+1
    return dict(event=int(yy.sum()),hit1=int((rank<=1).sum()),hit5=int((rank<=5).sum()))

def details(v,w,y,a,part):
    out={'all':summary(a,y)}
    lengths=np.array(list(map(len,w)))
    for l in (1,2,3,4,5):
        p=lengths[None,:]==l
        if (y&p).any():out[str(l)]=subset(a,y,p)
    if part=='proxy':
        from proxy8 import targets
        refs=targets()[0]
        for typ in (0,1,2):
            p=np.array([r['form']==typ for r in refs])[None,:]
            if (y&p).any():out['form'+str(typ)]=subset(a,y,p)
    if part=='cold':
        from native8 import MASK
        p=np.array([len(t)==2 and t not in MASK for t in w])[None,:]
        out['cold2']=subset(a,y,p)
        j=w.index('柚子')
        out['pomelo']=((-a).argsort(1).argsort(1)[y[:,j],j]+1).tolist()
    return out

def controls(x,y,adj):
    z={}
    for key,v in [('rotated',adj),('reversed',x)]:
        if v is None:continue
        z[key]=summary(v,y)
    return z

def normalize(q,b):
    return q-.60*np.quantile(b,.985,axis=0)

def paired(part,v,w,y,name):
    path=C/f'meta8.{name}.{part}.npz'
    with np.load(path) as p:
        assert p['words'].tolist()==w and np.array_equal(y,p['y'])
        assert p['ids'].tolist()==[r['id'] for r in v]
        return p['raw'][0],p['bg'][0],p['t'][0]

@torch.inference_mode()
def main(name,parts,reverse=False):
    torch.set_num_threads(2 if name.endswith('-500') else 3)
    torch.set_num_interop_threads(1)
    m,state=restore(name)
    print('[MODEL]',name,state['j'],state['spec']['kind'],digest(HERE/f'{name}.pt'))
    bg=background('hearB')
    for part in parts:
        assert part in ('proxy','dev','old','cold')
        tic=time.perf_counter()
        w,rt,xs,v,y=material('hearB',part)
        base,ref_bg,ref_t=paired(part,v,w,y,'patchA')
        if part=='proxy':
            from proxy8 import targets
            refs=targets()[0]
            assert len(w)==112 and y.sum()==201
            assert all(refs[j]['group']!=v[i]['group'] and refs[j]['ref']!=v[i]['ref'] for i,j in zip(*np.where(y)))
        print('[MATERIAL]',part,len(w),len(xs),int(y.sum()))
        r=torch.stack([resample(z,16) for z in rt]).float()
        k=m.key(r)
        path=HERE/f'scores.{name}.{part}.npz'
        if path.exists():
            z=np.load(path)
            assert str(z['model'])==digest(HERE/f'{name}.pt')
            a,t,b=[z[k] for k in ('raw','t','bg')]
            assert np.array_equal(z['y'],y)
        else:
            a,t=score(m,k,xs)
            print('[RAW]',part,summary(a,y),'seconds',round(time.perf_counter()-tic,2))
            b,_=score(m,k,bg)
            arrays=dict(raw=a,t=t,bg=b,y=y,words=w,ids=[r['id'] for r in v],model=digest(HERE/f'{name}.pt'))
            with path.open('xb') as f:np.savez_compressed(f,**arrays)
        out=dict(base=state['spec'],step=int(state['j']),model=digest(HERE/f'{name}.pt'),
                 eval_code=digest(Path(__file__)),scores=digest(path),part=part,methods={})
        rev=score(m,m.key(r.flip(1)),xs)[0] if reverse and part=='proxy' else None
        r0=normalize(base,ref_bg)
        z=normalize(a,b)
        for tag,q in [('patchA',base),('grid',a),('patchA_ad',r0),('grid_ad',z)]:
            report=details(v,w,y,q,part)
            print('[METRIC]',part,tag,report['all'])
            out['methods'][tag]=report
        out['control']=controls(rev,y,np.roll(a,1,axis=1))
        if part=='proxy':
            u=m.evidence(xs[0].float(),k).max(0).values.numpy()
            out['singleton_max_abs_delta']=round(float(np.max(np.abs(u-a[0]))),7)
        out['score_rank_rotated']=int((a.argmax(1)==base.argmax(1)).sum())
        outname=f'report.{name}.{part}'+('.rev' if reverse and part=='proxy' else '')+'.json'
        print('[DONE]',part,write(outname,out),'seconds',round(time.perf_counter()-tic,2),'MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('parts',nargs='+');p.add_argument('--reverse',action='store_true')
    main(**vars(p.parse_args()))
