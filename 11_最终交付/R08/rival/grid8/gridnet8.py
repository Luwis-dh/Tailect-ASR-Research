"""R08 independent audio-only local interaction model.
The encoder is shared with R08. Neither textual references nor lengths of spellings are required here.
"""
import torch,math
from torch import nn
from torch.nn import functional as F

class Filter(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.op=nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
        self.norm=nn.LayerNorm(width)
        self.Drop=nn.Dropout(.08)
    def forward(self,h,m):
        y=self.op(h.transpose(1,2)).transpose(1,2)
        y=F.silu(self.norm(y))
        return (h+self.Drop(y))*m

class Grid(nn.Module):
    """Each point of the recording compares to all eight positions in the example.
    No orthography enters the scoring module. The same weights slide throughout the utterance.
    """
    def __init__(self,dim=384,width=224,heads=2,n=80,k=8,mix=48,drop=.12):
        super().__init__()
        self.front=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,width),nn.LayerNorm(width),
                      nn.SiLU(),nn.Dropout(drop),nn.Linear(width,width))
        self.skip=nn.Linear(dim,width,bias=False)
        self.context=nn.Sequential(nn.LayerNorm(width*3),nn.Linear(width*3,width*2),nn.GLU(),nn.Dropout(drop))
        self.shared=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,n*heads))
        self.role=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,n*heads))
        self.speech=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        self.mixer=nn.Sequential(nn.Linear(heads*k+2,mix),nn.SiLU())
        self.layers=nn.ModuleList([Filter(mix,i) for i in (1,2,4)])
        self.out=nn.Sequential(nn.LayerNorm(mix),nn.Linear(mix,1))
        self.h,self.n,self.k=heads,n,k
    def encode(self,x,m=None,query=False):
        u=self.front(x)+self.skip(x)
        if m is not None:u=u*m[...,None]
        v=F.pad(u,(0,0,1,1))
        z=self.context(torch.cat([v[:,:-2],u,v[:,2:]],-1))
        t=u+z
        if not query:t=F.adaptive_avg_pool1d(t.transpose(1,2),self.k).transpose(1,2)
        q=self.shared(t)
        if not query:q=q+.4*self.role(t)
        a=self.speech(t).squeeze(-1).float()
        q=F.normalize(q.view(*q.shape[:-1],self.h,self.n).float(),dim=-1)
        return q,a
    def key(self,x):
        return self.encode(x)
    def search(self,x,m):
        return self.encode(x,m,True)
    def image(self,q,k):
        u,sa=q;r,sb=k
        b,t,h,n=u.size()
        w,z,_,_=r.size()
        x=u.permute(2,0,1,3).reshape(h,b*t,n)
        y=r.permute(2,3,0,1).reshape(h,n,w*z)
        dot=torch.bmm(x,y)
        return dot.view(h,b,t,w,z).permute(1,3,2,0,4)
    def decide(self,a,bg,fg,keep):
        # a: [number of comparisons, time, head, support position].
        x=a.flatten(2).float()*7.5
        x=torch.cat([x,bg.unsqueeze(-1),fg[:,None,None].expand(-1,x.shape[1],1)],dim=-1)
        h=self.mixer(x);m=keep[...,None].to(h.dtype);h=h*m
        for op in self.layers:h=op(h,m)
        s=self.out(h).squeeze(-1).float()
        return (s*2.5).masked_fill(~keep,-30.)
    def score(self,q,k,m):
        z=self.image(q,k);b,w,t,h,e=z.shape
        a=q[1][:,None].expand(b,w,t)
        c=k[1].mean(1)[None].expand(b,w)
        keep=m[:,None].expand(b,w,t)
        return self.decide(z.reshape(-1,t,h,e),a.reshape(-1,t),c.reshape(-1),keep.reshape(-1,t)).reshape(b,w,t)
    def evidence(self,h,keys):
        # [utterance steps, number of templates], chunked to keep activation memory bounded.
        m=torch.ones((1,len(h)),dtype=torch.bool,device=h.device)
        q=self.search(h[None].float(),m)
        out=[]
        for j in range(0,len(keys[0]),32):
            ks=[x[j:j+32] for x in keys]
            out.append(self.score(q,ks,m)[0].T)
        return torch.cat(out,1)
