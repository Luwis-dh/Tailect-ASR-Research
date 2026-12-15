"""Offline mining for gridC from clean training pairs and the frozen gridB.
No validation, historical panels, or test material is opened.
"""
from pathlib import Path
import sys,json,time,resource,hashlib
HERE=Path(__file__).resolve().parent
CORE=HERE.parents[1]/'core'
B=HERE.parent/'grid8'
sys.path[:0]=[str(CORE),str(B)]
from dialogue8 import fitdata,anchors,load,out,outpath,digest,D,save
from gridnet8 import Grid
import torch,numpy as np
from torch.nn.functional import normalize
from collections import Counter
SEED=193383
def note(*args):print(*args,flush=True)
def check():
    base=load(B/'gridB.pt')
    assert base['spec']['encoder']==digest(D/'hearB.pt')
    assert digest(B/'gridB.pt')=='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
    assert digest(B/'gridnet8.py')==base['spec']['source']
    return base
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.manual_seed(SEED)
    tic=time.monotonic()
    net=Grid().eval()
    net.load_state_dict(check()['net'])
    g,x=fitdata('hearB');assert len(g)==55801
    h=load(out('hearB'),mmap=True)
    d=load(outpath('hearB',90000,817),mmap=True)
    assert h['checksum']==d['digest']==digest(D/'hearB.pt')
    pos=anchors('hearB')['pos'];n=len(d['refs'])
    # Verify the exact frames in whole word demonstrations before expanding their margins.
    edges=[]
    for k,i in enumerate(h['supports']):
        y=x[i].half().float();v=h['values'][k].float()
        dist=(y[:,None]-v[None,[0,15]]).square().mean(-1)
        assert dist.amin(0).max()==0
        a,b=dist.argmin(0).tolist()
        assert torch.equal(y[torch.linspace(a,b,16).round().long()],v)
        assert g[i]['kind']!='phone'
        edges.append((i,a,b))
    note('[EDGES]',len(edges))
    table={}
    for w,opts in h['tasks'].items():
        for i,j,occ in opts:
            if not any(pos[k][t+len(w)-1]-pos[k][t]<=21 for k,t in occ):continue
            ref=n-1-j if j<0 else j
            # A real whole example takes priority. Only one representative is used for mining.
            if w not in table or (ref>=n and table[w]<n):table[w]=ref
    lex=sorted(table,key=lambda k:(len(k),k));ids=torch.tensor([table[w] for w in lex])
    note('[TABLE]',len(lex),Counter(map(len,lex)))
    keys=[]
    for v in (d['refs'],h['values']):
        for part in v.split(384):
            z=net.key(part.float())[0].reshape(len(part),8,160)
            keys.append(normalize(z.flatten(1),dim=-1).half())
    z=torch.cat(keys,0)[ids]
    del keys
    # Seeded 96D projection only retrieves candidates; rescore on ordered 1280D keys.
    matrix=torch.randn(z.shape[1],96)
    project=normalize(z.float()@matrix,dim=-1)
    out_idx=torch.full((len(z),16),-1,dtype=torch.int32)
    out_val=torch.full((len(z),16),-1.)
    for k,count in sorted(Counter(map(len,lex)).items()):
        if count<20:continue
        group=torch.tensor([i for i,w in enumerate(lex) if len(w)==k],dtype=torch.long)
        y=project[group].T.contiguous()
        for ix in group.split(384):
            rough=project[ix]@y
            top=group[rough.topk(min(40,count),dim=1).indices]
            exact=(z[top].float()*z[ix,None,:].float()).sum(-1)
            # Identical and nearly identical prompts are unfit as explicit adversaries.
            exact[(top==ix[:,None])|(exact>.90)]=-1.
            score,rank=exact.topk(16,dim=1)
            chosen=top.gather(1,rank)
            out_idx[ix]=torch.where(score>0,chosen,-1).int()
            out_val[ix]=score
        note('[MINE]',k,count,out_val[group,0].quantile(torch.tensor([.25,.5,.75])).tolist(),round(time.monotonic()-tic,1))
    # Do not archive training text as an extra file. The sorted vocabulary must match at load time.
    keys_sha=hashlib.sha256(('\n'.join(lex)+'\n').encode()).hexdigest()
    stats=dict(seed=SEED,rows=len(g),edges=len(edges),vocab=len(lex),real=int((ids>=n).sum()),
        keys_sha=keys_sha,first=int((out_idx[:,0]>=0).sum()),full16=int((out_idx[:,-1]>=0).sum()),
        gridB=digest(B/'gridB.pt'),hearB=digest(D/'hearB.pt'),script=digest(Path(__file__)),
        support=digest(outpath('hearB',90000,817)),dialogue=digest(out('hearB')))
    obj=dict(edges=edges,near=out_idx,values=out_val,spec=stats)
    p=HERE/'confusers.pt'
    assert not p.exists()
    save(obj,p)
    stats['cache_sha']=digest(p)
    with (HERE/'cpre8.json').open('x') as f:json.dump(stats,f,indent=1,sort_keys=True)
    note('[DONE]',stats,'elapsed',round(time.monotonic()-tic,1),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':main()
