"""Scoring kept separate from inference. No R07 panel or original test split used."""
import sys
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
D = Path("R06")
sys.path.insert(0, str((D/"panel").resolve()))
from score import norm, present, valid, rows
DEV = ("dev","lock")
FINAL = ("reserve","transfer","general")

def data(part):
    assert part in DEV + FINAL
    return dict(np.load(f"/dev/shm/r07/{part}.npz",allow_pickle=False))

def truth(part, a):
    assert part in DEV + FINAL
    words=a["words"].tolist()
    g=rows(D/"panel"/f"{part}.gold.jsonl")
    h=rows(D/f"{part}.V51.jsonl")
    assert [z["id"] for z in g] == [z["id"] for z in h] == a["ids"].tolist()
    tags=[norm(z["text"]) for z in h]
    y=np.array([[w in z["keywords"] and valid(z["ref"],w) for w in words] for z in g])
    take=np.array([[present(x,w,True) for w in words] for x in tags])
    other=np.array([[not present(z["ref"],w,True) for w in words] for z in g])
    foil=np.array([[w in z.get("foils",[]) for w in words] for z in g])
    natural=np.array([z["source"] in ("scene","douyin","luyin","ttrjs") for z in g])
    return y, take, other, foil, natural

def combine(scores,refs):
    return {k:np.vstack([s[k] for s in scores]) for k in scores[0]}, tuple(np.concatenate(q) for q in zip(*refs))

def examine(s, r):
    y,take,other,foil,natural=r
    pos = y & ~take
    neg = other & ~take
    rank = np.argsort(-s,axis=1).argsort(axis=1)+1
    ap=lambda p,n: round(float(average_precision_score(p[p|n],s[p|n])),5) if p.any() else None
    out=dict(top1=int((y&(rank==1)).sum()),top5=int((y&(rank<=5)).sum()),
             miss1=int((pos&(rank==1)).sum()),miss5=int((pos&(rank<=5)).sum()),
             ap=ap(y,other),ap_miss=ap(pos,neg))
    for k in (1,5,20,50,100):
        if neg.sum()>k:
            t=np.partition(-s[neg],k)[k]
            out["miss@"+str(k)]=int((pos&(-s<t)).sum())
    return out

def actions(s,r,t):
    y,take,other,foil,natural=r
    q=(s>=t)
    return dict(calls=int(q.sum()),hits=int((q&y).sum()),fp=int((q&other).sum()),miss_hit=int((q&y&~take).sum()),
                new_fp=int((q&~take&other).sum()),new_fp_rows=int((q&~take&other).any(1).sum()),
                foil_new_fp=int((q&~take&other&foil).sum()),natural_hit=int((q&~take&y&natural[:,None]).sum()),
                natural_new_fp=int((q&~take&other&natural[:,None]).sum()))

def counts(r):
    y,take,other,foil,natural=r
    return dict(n=len(y),events=int(y.sum()),missed=int((y&~take).sum()),absent=int(other.sum()),absent_missed=int((~take&other).sum()),foils=int((~take&other&foil).sum()),natural=int(natural.sum()),natural_miss=int((y&~take&natural[:,None]).sum()))

def compare(sc, ref):
    print(counts(ref))
    print("method", *examine(next(iter(sc.values())),ref).keys())
    for k,s in sc.items():
        print(k,*examine(s,ref).values())
