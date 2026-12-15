"""L1. Context-to-isolated-word transfer using frozen acoustic states.

No development text, candidate model, source, ID or reference is used by suggest().
The output is a shortlist for manual listening, never an automatic replacement.
"""
import math
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
import r3_witness as w
from r3_witness import check,sha

HAN=re.compile(r"[\u4e00-\u9fff]+")
LONG_SOURCES={"magic","scene","luyin","yubao_sentence","yubao_vocabulary"}
MAX_FRAMES=104
RANK_PER_LENGTH=24
PENALTY=.9


def symbols(text):
    return w.norm(text).translate(str.maketrans("0123456789","零一二三四五六七八九"))


def make_chars(texts):
    counts=Counter(c for t in texts for c in t if HAN.fullmatch(c))
    chars=sorted((k for k,v in counts.items() if v>=4),key=lambda k:(-counts[k],k))[:2304]
    check(len(chars)>=100,"insufficient_context_characters")
    return ["","�"]+chars


def build_lexicon(texts,chars):
    """Every candidate must occur inside at least two distinct long scripts."""
    allowed=set(chars[2:])
    scripts={}
    for t in texts:
        key=symbols(t)
        if len(key)>5 and key not in scripts:
            spans=HAN.findall(unicodedata.normalize("NFKC",t))
            scripts[key]=[s for s in spans if s]
    lex=[]
    for n,cap in enumerate((2400,48000,36000,22000,12000),1):
        counts=Counter()
        for spans in scripts.values():
            grams={s[j:j+n] for s in spans for j in range(len(s)-n+1)}
            counts.update(grams)
        keep=((k,v) for k,v in counts.items() if v>=2 and all(c in allowed for c in k))
        lex.extend(sorted(keep,key=lambda kv:(-kv[1],kv[0]))[:cap])
    check(len(lex)>=8,"empty_context_dictionary")
    return lex


class TemporalHead(nn.Module):
    """Shallow local CTC. The tower is frozen, its output is already contextual."""
    def __init__(self,dim,classes,width=320):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.GELU())
        self.local=nn.Sequential(nn.Conv1d(width,width,5,padding=2,groups=width),nn.GELU(),
                                 nn.Conv1d(width,width,1,bias=False))
        self.classify=nn.Sequential(nn.LayerNorm(width),nn.Dropout(.16),nn.Linear(width,classes))
        with torch.no_grad():
            self.classify[-1].bias[0]=math.log(classes*.35)

    def forward(self,x,mask):
        h=self.project(x).masked_fill(~mask[:,:,None],0.)
        delta=self.local(h.transpose(1,2)).transpose(1,2)
        return self.classify(h+delta).float()


def collapsed(sequence,chars):
    prev=-1;out=[]
    for c in sequence:
        if c and c!=prev:
            out.append(chars[c])
        prev=c
    return "".join(out)


def ctc_paths(logp,lens,words,lengths):
    """Exact CTC log mass for one, two and three copies of each proposed word.

    No cropping. B,T,V log probabilities, B,K,5 padded candidates with B,K lengths.
    Evaluation only. One dynamic program reuses the prefixes of longer paths.
    """
    B,T,V=logp.shape
    K=words.shape[1]
    device=logp.device
    reps=torch.arange(1,4,device=device)
    pos=torch.arange(15,device=device)[None,None,:]%lengths[:,:,None]
    extended=torch.zeros((B,K,31),dtype=torch.long,device=device)
    extended[:,:,1::2]=words.gather(2,pos)
    allow=torch.zeros_like(extended,dtype=torch.bool)
    allow[:,:,2:]=(extended[:,:,2:]!=0)&(extended[:,:,2:]!=extended[:,:,:-2])
    flat=extended.reshape(B,-1)
    state=logp.new_full(extended.shape,-torch.inf)
    state[:,:,0]=0
    for t in range(T):
        shifted=F.pad(state[:,:,:-1],(1,0),value=-torch.inf)
        skip=F.pad(state[:,:,:-2],(2,0),value=-torch.inf).masked_fill(~allow,-torch.inf)
        mass=torch.logaddexp(torch.logaddexp(state,shifted),skip)
        emissions=logp[:,t,:].gather(1,flat).reshape_as(mass)
        state=torch.where((lens>t)[:,None,None],mass+emissions,state)
    end=lengths[:,:,None]*2*reps
    return torch.logaddexp(state.gather(2,end),state.gather(2,end-1))


class Decoder:
    def __init__(self,chars,lex,device):
        self.chars=chars;self.lex=lex;self.device=device
        idx={c:i for i,c in enumerate(chars)}
        self.words=[x[0] for x in lex]
        self.ids=torch.tensor([[idx[c] for c in v]+[0]*(5-len(v)) for v in self.words],device=device)
        self.freq=torch.tensor([n for _,n in lex],device=device,dtype=torch.float32)
        self.ranges=[]
        for n in range(1,6):
            rows=[i for i,s in enumerate(self.words) if len(s)==n]
            if not rows:continue
            a,b=rows[0],rows[-1]+1
            check(len(rows)==b-a,"lexicon_not_grouped")
            self.ranges.append((a,b,n))

    def shortlist(self,logp,mask):
        # Coarse retrieval is independent of word order. The CTC stage restores order.
        peaks=logp.masked_fill(~mask[:,:,None],-torch.inf).amax(1)
        idx=[]
        for a,b,n in self.ranges:
            pos=self.ids[a:b,:n]
            scores=peaks.index_select(1,pos.reshape(-1)).view(len(logp),b-a,n).sum(-1)
            scores+=.025*self.freq[a:b].log()
            idx.append(scores.topk(min(RANK_PER_LENGTH,b-a),dim=1).indices+a)
        return torch.cat(idx,dim=1)

    @torch.no_grad()
    def decode(self,logits,mask):
        logp=logits.float().log_softmax(-1)
        lens=mask.sum(1)
        idx=self.shortlist(logp,mask)
        words=self.ids[idx]
        letters=(words!=0).sum(-1)
        paths=ctc_paths(logp,lens,words,letters)
        adjusted=paths-torch.tensor([0.,PENALTY,2*PENALTY],device=logp.device)
        best,repeat=adjusted.max(-1)
        score,rank=best.topk(4,dim=1)
        top=idx.gather(1,rank)
        count=repeat.gather(1,rank[:,:1]).squeeze(1)+1
        single_top=idx.gather(1,paths[:,:,0].topk(3,dim=1).indices)
        maximum,free=logp.max(-1)
        greedy_lp=(maximum*mask).sum(1)
        blank_lp=(logp[:,:,0]*mask).sum(1)
        emission=(1-logp[:,:,0].exp())*mask
        exp_tokens=emission.sum(1).clamp_min(1.)
        total_chars=letters.gather(1,rank[:,:1]).squeeze(1)*count
        s=score[:,0]
        features=torch.stack([
            (s-greedy_lp)/exp_tokens,(s-blank_lp)/exp_tokens,
            s/lens,(s-score[:,1]),s-score[:,3],(score[:,2]-score[:,3]),
            torch.log(self.freq[top[:,0]]),lens.float()/13,
            (total_chars.float()-exp_tokens).abs()/exp_tokens,
            (logp[:,:,1].exp()*mask).sum(1)/exp_tokens,count.float(),
            (emission>.45).sum(1).float()/lens],dim=1).nan_to_num(0.,20.,-20.).clamp(-20,20)
        check(torch.isfinite(s).all().item(),"no_valid_ctc_path")
        output=[]
        for ids,one,p,path,n,r in zip(top.tolist(),single_top.tolist(),features.tolist(),
                                      free.tolist(),lens.tolist(),count.tolist(),strict=True):
            names=[self.words[j] for j in ids[:3]]
            greedy=collapsed(path[:n],self.chars)
            p.extend([float(greedy==names[0]*r),float("�" in greedy),float(not greedy)])
            output.append(dict(top=names,one=[self.words[j] for j in one],greedy=greedy,
                               repeats=r,features=p))
        return output


def signal_gate(wave):
    """Conservative rejection for silence, isolated transients and nearly pure tones."""
    x=np.asarray(wave,dtype=np.float32)
    check(x.ndim==1 and np.isfinite(x).all() and 0<len(x)<=480000,"expected_finite_16k_audio")
    if len(x)<3200 or len(x)>8*16000:return "duration"
    y=np.pad(x,(0,(-len(x))%320)).reshape(-1,320)
    y=y-y.mean(axis=1,keepdims=True)
    energy=(y*y).mean(1)
    peak=float(energy.max())
    if peak<1e-9:return "silent"
    active=energy>max(1e-9,peak*.001)
    if active.sum()<8 or np.convolve(energy,np.ones(4),"valid").max()>.88*energy.sum():
        return "transient"
    spectrum=abs(np.fft.rfft(y[active]*np.hanning(320),axis=1))**2
    total=spectrum.sum(1).clip(min=1e-12)
    if np.median(spectrum.max(1)/total)>.48:return "tonal"
    flat=np.exp(np.log(spectrum+1e-12).mean(1))/(spectrum.mean(1)+1e-12)
    if np.median(flat)>.43:return "noise"
    return "ok"


def confidence(cal,rows):
    x=np.array([r["features"] for r in rows],dtype=np.float64)
    z=np.clip((x-cal["mean"])/np.asarray(cal["std"]),-5,5)
    return w.sigmoid(z@np.asarray(cal["coef"])+cal["bias"])


def fit_calibration(rows,y):
    x=np.array([r["features"] for r in rows],dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    mu=x.mean(0);sigma=x.std(0).clip(min=.04)
    design=np.column_stack([np.clip((x-mu)/sigma,-5,5),np.ones(len(x))])
    beta=np.zeros(design.shape[1]);penalty=np.eye(len(beta))*8;penalty[-1,-1]=.4
    for _ in range(20):
        prob=w.sigmoid(design@beta)
        h=design.T@(design*(prob*(1-prob))[:,None])+penalty
        step=np.linalg.solve(h,design.T@(y-prob)-penalty@beta)
        beta+=np.clip(step,-1.,1.)
        if abs(step).max()<1e-7:break
    return dict(mean=mu.tolist(),std=sigma.tolist(),coef=beta[:-1].tolist(),bias=float(beta[-1]))


def wilson(hit,n):
    if n==0:return 0.
    z=1.96
    p=hit/n
    return (p+z*z/(2*n)-z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n)


def gate_stats(p,hit,long,threshold):
    active=p>=threshold
    n=int(active.sum());correct=int((active&hit).sum());fp=int((active&long).sum())
    return dict(accepted=n,hit3=correct,precision=correct/n if n else None,
                lower95=wilson(correct,n),long_n=int(long.sum()),long_fired=fp,
                long_rate=fp/max(int(long.sum()),1))


def choose_gate(p,hit,long):
    # If nothing passes, keep the research probe disabled rather than forcing an answer.
    for q in np.arange(.50,.991,.01):
        t=round(float(q),2)
        st=gate_stats(p,hit,long,t)
        if st["accepted"]>=20 and st["lower95"]>=.70 and st["long_n"]>=40 and st["long_rate"]<=.025:
            return t
    return 2.


class LexProto:
    """One serial Qwen wrapper per worker. No source metadata used at inference."""
    def __init__(self,path,wrapper=None,device="cuda:0"):
        p=Path(path)
        meta=json.loads((p/"lex.json").read_text(encoding="utf8"))
        check(meta["format"]==1 and meta["sha256"]==sha(p/"lex.safetensors"),"lex_checksum")
        self.head=TemporalHead(meta["dim"],len(meta["chars"]),meta["width"])
        self.head.load_state_dict(load_file(str(p/"lex.safetensors"),device="cpu"))
        self.device=torch.device(device)
        self.head.to(self.device).eval().requires_grad_(False)
        self.decoder=Decoder(meta["chars"],meta["lex"],self.device)
        self.cal=meta["calibration"];self.wrapper=wrapper

    @torch.inference_mode()
    def suggest(self,wave,frames=None):
        reason=signal_gate(wave)
        if reason!="ok":return dict(candidates=[],reason=reason)
        if self.cal["threshold"]>1:return dict(candidates=[],reason="uncalibrated_domain")
        if frames is None:
            check(self.wrapper is not None,"missing_wrapper_or_frames")
            frames=w.encode(self.wrapper,[wave])[0]
        check(1<=len(frames)<=MAX_FRAMES and frames.ndim==2,"length_or_shape")
        q,s=w.quantize(frames.to(self.device))
        mask=torch.ones(1,len(q),device=self.device,dtype=torch.bool)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.device.type=="cuda"):
            logits=self.head((q.float()*s.float())[None],mask)
        result=self.decoder.decode(logits,mask)
        p=float(confidence(self.cal,result)[0])
        if p<self.cal["threshold"]:return dict(candidates=[],reason="weak_evidence",score=p)
        return dict(candidates=result[0]["top"],reason="listen_again",score=p)
