"""Grid ablation with dynamic query choices and whole short utterances in place of fixed crops."""
from pathlib import Path
import sys,random,time,resource
from collections import defaultdict,Counter
import torch,numpy as np
from dialogue8 import fitdata,anchors,load,out,outpath,digest,D
class Mixed:
    def __init__(self,name,device='cuda'):
        self.device=device
        g,x=fitdata(name)
        off=np.cumsum([0]+list(map(len,x)))
        h=load(out(name),mmap=True)
        d=load(outpath(name,90000,817),mmap=True)
        assert h['checksum']==d['digest']==digest(D/(name+'.pt'))
        self.x=torch.empty((int(off[-1]),384),dtype=torch.float16,device=device)
        for j in range(0,len(x),512):
            rows=x[j:j+512]
            self.x[int(off[j]):int(off[j+len(rows)])].copy_(torch.cat(rows))
        del x
        self.refs=torch.empty((len(d['refs'])+len(h['values']),16,384),dtype=torch.float16,device=device)
        self.refs[:len(d['refs'])].copy_(d['refs'])
        self.refs[len(d['refs']):].copy_(h['values'])
        pos=anchors(name)['pos']
        self.real={};self.crop={};self.lex=[];self.peers=defaultdict(list)
        self.text=[r['ref'] for r in g]
        codes=[]
        # Each task holds a single demonstration plus an indexed list of eligible other utterances.
        for w,options in h['tasks'].items():
            for i,j,occ in options:
                kref=len(d['refs'])-1-j if j<0 else j
                dst=self.real if j<0 else self.crop
                start=len(codes);usable=[]
                for k,t in occ:
                    assert self.text[k][t:t+len(w)]==w and self.text[k]!=self.text[i]
                    assert g[k]['sha']!=g[i]['sha'] and g[k]['group']!=g[i]['group']
                    left=pos[k][t];right=pos[k][t+len(w)-1]
                    if right-left>21:continue
                    center=int((left+right)//2)
                    codes.append((kref,off[k]+center,off[k],off[k+1]-1))
                    usable.append(k)
                if usable:dst.setdefault(w,[]).append((start,usable))
            if w not in self.crop and w not in self.real:continue
            self.lex.append(w)
            for c in set(w[0]+w[-1]):self.peers[c].append(w)
        self.loc=torch.as_tensor(np.asarray(codes,dtype=np.int64),device=device)
        self.full=[w for w in self.real if len(w)>1];self.one=[w for w in self.real if len(w)==1]
        self.clips=sorted(self.crop)
        self.vocab=set(self.lex)
        print('[DYNAMIC]',len(self.lex),len(self.full),len(self.one),len(codes),self.refs.shape,self.x.shape,
            'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
    def choose(self,seed,batch):
        rng=random.Random(seed)
        flag={}
        for choices,n in ((self.full,batch//8),(self.one,batch//40)):
            for w in rng.sample(choices,min(n,len(choices))):flag[w]=1
        for w in rng.sample(self.clips,batch):
            if len(flag)>=batch:break
            flag.setdefault(w,0)
            if len(flag)<batch and rng.random()<.6:
                v=rng.choice(self.peers[rng.choice((w[0],w[-1]))])
                flag.setdefault(v,int(v not in self.crop))
        assert len(flag)==batch
        words=list(flag)
        ix=[];qs=[]
        for w,full in flag.items():
            start,arr=rng.choice(self.real[w] if full else self.crop[w])
            i=rng.randrange(len(arr))
            ix.append(start+i)
            qs.append(self.text[arr[i]])
        # Exclude every other term known to occur anywhere in the query.
        skip=np.zeros((batch,batch),bool)
        lut={w:i for i,w in enumerate(words)}
        for i,s in enumerate(qs):
            for n in range(1,min(8,len(s))+1):
                for t in range(len(s)+1-n):
                    j=lut.get(s[t:t+n])
                    if j is not None and j!=i:skip[i,j]=True
        return ix,skip,words
    def batch(self,seed,batch,hard):
        device=self.device
        ix,skip,words=self.choose(seed,batch)
        ref,center,a,b=self.loc[torch.as_tensor(ix,device=device)].T
        u=self.refs[ref].float()
        shift=torch.randint(-1,2,(batch,1),device=device)*(torch.rand(batch,1,device=device)<.45)
        warp=(torch.rand(batch,1,device=device)-.5)*2*(torch.rand(batch,1,device=device)<.35)
        j=torch.arange(16,device=device)[None,:]
        ind=(j+shift+warp*(1.-((j-7.5)/7.5).square())).round().long().clamp(0,15)
        support=u[torch.arange(batch,device=device)[:,None],ind]
        loc=torch.randint(5,22,(batch,),device=device)
        pt=center[:,None]+torch.arange(27,device=device)[None,:]-loc[:,None]
        valid=(pt>=a[:,None])&(pt<=b[:,None])
        x=self.x[pt.clamp(0,len(self.x)-1)].float()*valid[...,None]
        return support,x,valid,loc,torch.from_numpy(skip).to(device),words
