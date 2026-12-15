"""Training-only EP readout; never attach this module to the exported model."""
import math
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from r3_probehead_plan import check

AUX_KEY="training_only_ep_v1"
PAIR_WEIGHT=.10
FUTURE_WEIGHT=.15
WIDTH=128


class Future(nn.Module):
    def __init__(self,dim,width=WIDTH):
        super().__init__()
        self.query=nn.Linear(dim,width,bias=False)
        self.key=nn.Linear(dim,width,bias=False)
        self.value=nn.Linear(dim,width,bias=False)
        self.out=nn.Linear(width,dim,bias=False)
        self.slot=nn.Parameter(torch.randn(3,width)*.25)

    def forward(self,h,frames,valid):
        # h is the causal state JUST BEFORE the first differing token.
        # No future body embeddings, teacher tokens, or time anchors are visible here.
        h=h.float()
        # Keep the main next-token representation from being dominated by future supervision.
        h=h.detach()*.9+h*.1
        frames=frames.float()
        q=self.query(h)[:,None,:]+self.slot[None,:,:]
        att=(q@self.key(frames).transpose(1,2))/math.sqrt(q.shape[-1])
        att=att.masked_fill(~valid[:,None,:],-torch.inf).softmax(-1)
        y=.25*h[:,None,:]+self.out(q+att@self.value(frames))
        scale=h.detach().square().mean(-1,keepdim=True).sqrt().clamp(.1,2.)
        return y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-5)*scale[:,None,:]


class Auxiliary:
    """The Adam state checkpoint contains the independent readout and its optimizer."""
    def __init__(self,dim,device,width=WIDTH):
        # Isolate RNG from the standard adapter training path.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(70219)
            self.head=Future(dim,width).to(device)
        self.opt=torch.optim.AdamW(self.head.parameters(),lr=.0008,weight_decay=.01)
        self.steps=0

    def hooks(self,opt):
        if getattr(opt,"_ep_bound",False):
            return
        def save(optimizer,payload):
            check(AUX_KEY not in payload,"head_already_saved")
            payload[AUX_KEY]=dict(model=self.head.state_dict(),opt=self.opt.state_dict(),step=self.steps)
            return payload
        def load(optimizer,payload):
            p=dict(payload)
            check(AUX_KEY in p,"missing_auxiliary_state")
            d=p.pop(AUX_KEY)
            self.head.load_state_dict(d["model"],strict=True)
            self.opt.load_state_dict(d["opt"])
            self.steps=d["step"]
            for v in self.head.parameters():
                check(torch.isfinite(v).all().item(),"head_corruption")
                if self.steps:
                    entry=self.opt.state[v]
                    check(int(entry["step"])==self.steps and all(entry[k].shape==v.shape and
                          torch.isfinite(entry[k]).all().item() for k in ("exp_avg","exp_avg_sq")),
                          "head_moments")
            return p
        opt.register_state_dict_post_hook(save)
        opt.register_load_state_dict_pre_hook(load)
        opt._ep_bound=True

    def step(self,tokens,step):
        check(self.steps+1==step,"head_step_drift")
        for p in self.head.parameters():
            check(p.grad is not None,"head_gradient")
            p.grad.div_(tokens)
        grad=nn.utils.clip_grad_norm_(self.head.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.steps=step
        return float(grad)


def instructions(expected,annotations):
    # 'active' flattened row-major for left-padded collate.
    offset=0
    anchors=[]
    contrasts=[]
    horizon=[]
    for row,(body,d) in enumerate(zip(expected,annotations,strict=True)):
        loc=d["pos"]
        check(0<=loc<len(body),"anchor_position")
        anchors.append(offset+loc)
        if d["competitor"] is not None:
            contrasts.append((offset+loc,body[loc],d["competitor"]))
        for j,target in d["targets"]:
            check(0<=j<3 and body[loc+j]==target,"future_shift")
            horizon.append((row,j,target))
        offset+=len(body)
    return anchors,contrasts,horizon,offset


def penalties(logits,contrasts):
    if not contrasts:
        return logits.new_zeros((),dtype=torch.float32)
    row,good,bad=torch.as_tensor(contrasts,device=logits.device).T
    return F.softplus(1.+logits[row,bad].float()-logits[row,good].float()).sum()


def causal_readout(model,batch,labels,aux,expected,annotations):
    anchors,comp,future,n=instructions(expected,annotations)
    active=labels[:,1:]!=-100
    actual=labels[:,1:][active]
    pairs=actual.tolist()
    check([t for row in expected for t in row]==pairs,"teacher_plan_mismatch")
    lengths=(batch["input_ids"]==151676).sum(1).tolist()
    stores=[]
    frames=[]
    def before_head(module,args):
        selected=args[0][:,:-1][active]
        if aux is not None:
            stores.append(selected[anchors])
        return (selected,)
    def after_tower(module,args,result):
        frames.append(result.last_hidden_state)
    h=model.lm_head.register_forward_pre_hook(before_head)
    tower=model.audio_tower.register_forward_hook(after_tower) if aux is not None else None
    try:
        logits=model(**batch,use_cache=False).logits
    finally:
        h.remove()
        if tower is not None:
            tower.remove()
    check(logits.ndim==2 and len(logits)==n,"native_projection")
    term=logits.new_zeros((),dtype=torch.float32)
    if aux is not None:
        check(len(stores)==len(frames)==1 and min(lengths)>0 and
              frames[0].ndim==2 and sum(lengths)==len(frames[0]),"frame_boundaries")
        acoustic=nn.utils.rnn.pad_sequence(frames[0].split(lengths),batch_first=True)
        valid=torch.arange(acoustic.shape[1],device=acoustic.device)[None,:]<torch.tensor(
            lengths,device=acoustic.device)[:,None]
        hidden=aux.head(stores[0],acoustic,valid)
        if future:
            row,j,y=torch.as_tensor(future,device=hidden.device).T
            pred=model.lm_head(hidden[row,j].to(logits.dtype))
            term=F.cross_entropy(pred.float(),y,reduction="sum")
        else:
            term=hidden.sum()*0
    return logits,actual,penalties(logits,comp),term,len(comp),len(future)
