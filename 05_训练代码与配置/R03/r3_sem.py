"""M01: learn acoustic relations, not textual classes, frame boundaries or character order."""
from __future__ import annotations
from collections import defaultdict,Counter
from dataclasses import dataclass
import hashlib
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED=132201
SUPPORT_LIMIT=1200
SINGLE_LIMIT=96
FIT_LIMIT=3000
MIN_FIT=256
MIN_TEST=24
EPOCHS=5
BS=24


def check(ok,message):
    if not ok:
        raise ValueError(message)


def fingerprint(s):
    return hashlib.sha256((str(SEED)+"|"+str(s)).encode()).digest()


@dataclass(frozen=True)
class Doc:
    index:int
    speaker:int
    key:str
    widths:bytes


@dataclass(frozen=True)
class Bag:
    term:str
    docs:tuple
    frequency:int


def parts(s,n):
    return {s[j:j+n] for j in range(len(s)-n+1)}


def all_words(s):
    for n in range(1,6):
        yield from parts(s,n)


def occurrences(doc):
    for k,width in enumerate(doc.widths):
        for n in range(1,min(5,width)+1):
            term=doc.key[k:k+n]
            if doc.key.find(term)==k and doc.key.find(term,k+1)<0:
                yield term


def index_docs(docs):
    pool=defaultdict(list)
    for d in docs:
        for term in occurrences(d):
            pool[term].append(d)
    return pool


def pick(term,group,n):
    """Disjoint scripts/speaker IDs; avoid sharing a larger expression across the triple."""
    if len(group)<n or len(group)>256:
        return None
    if len({d.speaker for d in group})<n:
        return None
    chosen=[]
    contexts=set()
    target=parts(term,2)
    pairs=[]
    for d in group:
        if any(d.speaker==r.speaker or d.key==r.key for r in chosen):
            continue
        k=d.key.index(term)
        ctx=d.key[max(0,k-2):k]+"|"+d.key[k+len(term):k+len(term)+2]
        if ctx in contexts:
            continue
        non_target=parts(d.key,2)-target
        if any(len(non_target & g)>.45*min(len(non_target),len(g)) for g in pairs):
            continue
        if any(non_target & g & h for i,g in enumerate(pairs) for h in pairs[:i]):
            continue
        chosen.append(d)
        contexts.add(ctx)
        pairs.append(non_target)
        if len(chosen)==n:
            return Bag(term,tuple(chosen),len(group))
    return None


def reserve(docs,short_prior):
    """Select using long magic scripts and non-yubao short priors only.

    All occurrences across punctuation and repeats are removed from the fitting
    pool even if the script itself could never serve as a positive example.
    """
    pool=index_docs(docs)
    eligible={k for k,v in pool.items() if 3<=len(v)<=128}
    anywhere=defaultdict(set)
    for d in docs:
        for term in all_words(d.key):
            if term in eligible:
                anywhere[term].add(d.index)
    held=[]
    banned=set()
    vocabulary=set()
    in_support=set()
    for single,limit,budget in [(False,SUPPORT_LIMIT,.32),(True,SINGLE_LIMIT,.36)]:
        candidates=[k for k in eligible if (len(k)==1)==single]
        candidates.sort(key=lambda k:(k not in short_prior,fingerprint(k)))
        added=0
        for term in candidates:
            if added==limit or len(banned)>=int(len(docs)*budget):
                break
            if term in in_support or len(banned)+len(anywhere[term]-banned)>int(len(docs)*budget):
                continue
            # No held term may appear in any other member's contexts.
            group=[d for d in pool[term] if d.index not in banned]
            bag=pick(term,group,3)
            if bag is None:
                continue
            held.append(Bag(term,bag.docs,len(pool[term])))
            vocabulary.add(term)
            banned.update(anywhere[term])
            for d in bag.docs:
                in_support.update(all_words(d.key))
            added+=1
    remaining=[d for d in docs if d.index not in banned]
    check(all(not any(t in vocabulary for t in all_words(d.key)) for d in remaining),
          "held_term_in_fit")
    fit=[]
    seen_docs=set()
    fitting=index_docs(remaining)
    possible=[k for k,v in fitting.items() if 4<=len(v)<=256]
    possible.sort(key=lambda k:(len(k)==1,fingerprint(k)))
    for term in possible:
        if len(fit)==FIT_LIMIT:
            break
        # Reserve each audio for one fitting bag only.
        if any(term in key for key in vocabulary):
            continue
        group=[d for d in fitting[term] if d.index not in seen_docs]
        b=pick(term,group,4)
        if b:
            fit.append(b)
            seen_docs.update(d.index for d in b.docs)
    check(len(vocabulary)==len(held) and not (seen_docs&banned),"split")
    return fit,held,len(banned)


def valid_pairs(bags):
    """Use only unambiguous negatives. A true class always keeps its diagonal."""
    matrix=np.ones((len(bags),len(bags)),dtype=bool)
    for i,b in enumerate(bags):
        for j,c in enumerate(bags[:i]):
            if (any(b.term in d.key for d in c.docs) or any(c.term in d.key for d in b.docs)
                or any(x.speaker==y.speaker for x in b.docs for y in c.docs)):
                matrix[i,j]=matrix[j,i]=False
    return matrix


def prepare(x,m):
    """Within-utterance center; all acoustic frames retained, no onset or time supervision."""
    keep=m.unsqueeze(-1)
    x=x.masked_fill(~keep,0)
    mu=x.sum(1,keepdim=True)/keep.sum(1,keepdim=True).clamp_min(1)
    x=(x-mu).masked_fill(~keep,0)
    return x+.2*(F.pad(x[:,1:],(0,0,0,1))+F.pad(x[:,:-1],(0,0,1,0)))


class Relation(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.map=nn.Sequential(nn.Linear(dim,160,bias=False),nn.LayerNorm(160),nn.GELU(),
                               nn.Linear(160,96,bias=False))

    def forward(self,x,m):
        return F.normalize(self.map(prepare(x,m)).float(),dim=-1).masked_fill(~m.unsqueeze(-1),0.)


def raw(x,m):
    return F.normalize(prepare(x,m).float(),dim=-1).masked_fill(~m.unsqueeze(-1),0.)


def consensus(z,m):
    """Bag of three whole recordings -> prototype of their common frame patterns.

    A frame must have a close neighbour in both other utterances. There is no
    alignment to text, learned term ID, prescribed duration, or transcript input.
    """
    b,n,t,dim=z.shape
    check(n==3,"three_contexts")
    agreements=[[] for _ in range(3)]
    for i,j in ((0,1),(0,2),(1,2)):
        sim=torch.bmm(z[:,i],z[:,j].transpose(1,2)).float()
        agreements[i].append(sim.masked_fill(~m[:,j,None,:],-1.e4).amax(-1))
        agreements[j].append(sim.masked_fill(~m[:,i,:,None],-1.e4).amax(1))
    strength=torch.stack([torch.minimum(u,v) for u,v in agreements],1)
    weight=(strength/.045).masked_fill(~m,-1.e4).softmax(-1)
    return F.normalize((weight[...,None]*z).sum((1,2)),dim=-1)


def scores(query,mask,prototype):
    """Similarity of each complete query to each consensus. Inputs contain no labels."""
    sim=(query@prototype.T).float()
    lse=torch.logsumexp((sim/.045).masked_fill(~mask.unsqueeze(-1),-1.e4),1)
    return .045*(lse-mask.sum(1).float().log().unsqueeze(1))


def loss(model,x,m,valid):
    b=valid.shape[0]
    z=model(x,m).view(b,4,m.shape[1],-1)
    m=m.view(b,4,-1)
    proto=consensus(z[:,1:],m[:,1:])
    pred=scores(z[:,0],m[:,0],proto)
    logits=(pred/.055).masked_fill(~valid,-1.e4)
    y=torch.arange(b,device=x.device)
    cost=.5*(F.cross_entropy(logits,y)+F.cross_entropy(logits.T,y))
    return cost,(logits.argmax(-1)==y).sum()


def shuffled_controls(keys,lengths):
    """Nearest-duration distinct meaning within the same short source."""
    out=[]
    order=sorted(range(len(keys)),key=lambda i:(lengths[i],fingerprint(i)))
    for pos,i in enumerate(order):
        choices=[]
        for step in (-1,1):
            j=pos+step
            while 0<=j<len(order):
                k=order[j]
                if keys[i]!=keys[k]:
                    choices.append(k)
                    break
                j+=step
        check(bool(choices),"wrong_query_unavailable")
        out.append((i,min(choices,key=lambda j:(abs(int(lengths[i])-int(lengths[j])),fingerprint(j)))))
    return np.array([j for i,j in sorted(out)])


def summarize(keys,vocab,rankings):
    check(len(set(vocab))==len(vocab) and all(len(v)==len(keys) for v in rankings.values()),"rankings")
    idx={k:j for j,k in enumerate(vocab)}
    groups=defaultdict(list)
    for i,key in enumerate(keys):
        groups[key].append(i)
    def one(terms):
        hits={}
        for name,rank in rankings.items():
            for k in (1,3):
                hits[name+str(k)]=np.array([np.mean([idx.get(word,-1) in rank[i,:k] for i in groups[word]])
                                            for word in terms],dtype=float)
        size=len(terms)
        if not size:
            return dict(types=0)
        controls={}
        rng=np.random.default_rng(SEED)
        draws=rng.integers(size,size=(3000,size))
        for name in ("raw","wrong","permuted","frequency"):
            delta=hits["learned3"]-hits[name+"3"]
            ci=np.quantile(delta[draws].mean(1),[.025,.975])
            controls[name]=dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                delta=round(float(delta.mean()),6),ci95=np.round(ci,6).tolist())
        return dict(types=size,audio=sum(len(groups[k]) for k in terms),
                    top={k:round(float(v.mean()),6) for k,v in hits.items()},paired_top3=controls)
    all_terms=sorted(groups)
    multi=[k for k in all_terms if len(k)>=2]
    result=dict(all=one(all_terms),all_multi=one(multi),covered=one([k for k in all_terms if k in idx]),
                covered_multi=one([k for k in multi if k in idx]),
                covered_single=one([k for k in all_terms if len(k)==1 and k in idx]))
    d=result["covered_multi"]
    result["investigate"]=bool(d["types"]>=MIN_TEST and d["paired_top3"]["raw"]["gain"]>=3
        and d["top"]["learned1"]>=d["top"]["raw1"]
        and all(g["ci95"][0]>0 for g in d["paired_top3"].values()))
    return result
