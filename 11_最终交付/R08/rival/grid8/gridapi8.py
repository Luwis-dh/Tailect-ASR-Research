"""One utterance or padded batches. Only hearB frame tensors enter the scorer.
Usage when this directory is on sys.path:
    detector=GridScorer('/path/to/gridA.pt',device='cuda')
    detector.register(teach16)           # (n,16,384)
    raw=detector(h)                      # (t,n); uncalibrated detector logits
    batch=detector(h3,mask)              # (b,t,n); invalid positions are -30
"""
from pathlib import Path
import torch
from torch import nn
try:
    from .gridnet8 import Grid
except ImportError:
    from gridnet8 import Grid

class GridScorer(nn.Module):
    def __init__(self,path=None,device='cuda',*,hear_sha=None,cap=46080):
        super().__init__()
        file=Path(path) if path else Path(__file__).resolve().with_name('gridA.pt')
        state=torch.load(file,weights_only=True,map_location='cpu')
        self.spec=state['spec']
        if self.spec.get('base')!='hearB' or (hear_sha is not None and self.spec['encoder']!=hear_sha):
            raise ValueError('Grid and hearB versions must match')
        self.net=Grid()
        self.net.load_state_dict(state['net'],strict=True)
        self.net.eval().requires_grad_(False)
        self.register_buffer('key_audio',torch.empty(0,8,self.net.h,self.net.n),persistent=False)
        self.register_buffer('key_gate',torch.empty(0,8),persistent=False)
        self.to(device)
        self.cap=max(1,int(cap))
        self.eval()
    @torch.inference_mode()
    def register(self,examples):
        if examples is None or len(examples)==0:
            self.key_audio=self.key_audio[:0].clone()
            self.key_gate=self.key_gate[:0].clone()
        else:
            if examples.ndim!=3 or examples.shape[1:]!=(16,384):raise ValueError('expected (terms,16,384) hearB input')
            self.key_audio,self.key_gate=self.net.key(examples.to(self.key_audio.device,dtype=torch.float32))
        return self
    @torch.inference_mode()
    def forward(self,h,mask=None):
        if h.ndim not in (2,3) or h.shape[-1]!=384:raise ValueError('expected (time,384) or (batch,time,384)')
        single=h.ndim==2
        if single:
            h=h[None]
            if mask is not None and mask.ndim==1:mask=mask[None]
        b,t,_=h.size()
        n=self.key_audio.size(0)
        h=h.to(device=self.key_audio.device,dtype=torch.float32)
        if not n or not t or not b:
            return h.new_empty((t,n) if single else (b,t,n))
        if mask is None:mask=torch.ones((b,t),device=h.device,dtype=torch.bool)
        else:
            if mask.shape!=(b,t):raise ValueError('mask has wrong shape')
            mask=mask.to(device=h.device,dtype=torch.bool)
        q=self.net.search(h,mask)
        block=max(1,self.cap//(b*t))
        output=[]
        for j in range(0,n,block):
            key=(self.key_audio[j:j+block],self.key_gate[j:j+block])
            output.append(self.net.score(q,key,mask))
        y=(output[0] if len(output)==1 else torch.cat(output,1)).transpose(1,2).contiguous()
        return y[0] if single else y
    def evidence(self,h,mask=None):
        return self(h,mask)
