"""Anonymous spoken query bank derived from CTC path beams. No target text is read by inference."""
import numpy as np
from scipy.special import softmax,logsumexp
from acoustic import train_data,head,hidden,cprobs,ctcpath

def beams(q,clf,smooth=.18,penalty=-.5,n=12):
    """CTC prefix search over the single enrollment with a blank penalty."""
    chars,W,b=clf
    z=q.astype(np.float32)@W.T+b
    z[:,0]+=penalty
    z=softmax(z,axis=1)
    beam={():np.array([1.,0.])}
    for row in z:
        # Carry the best symbol and up to eight alternatives.
        choices=np.argpartition(-row[1:],7)[:8]+1
        new={}
        for seq,(blank,emit) in beam.items():
            total=blank+emit
            st=new.setdefault(seq,np.zeros(2))
            st[0]+=total*row[0]
            for c in choices:
                if len(seq) and seq[-1]==c:
                    st[1]+=emit*row[c]
                    nxt=blank
                else:nxt=total
                if not nxt or len(seq)>=5:continue
                add=new.setdefault(seq+(c,),np.zeros(2))
                add[1]+=nxt*row[c]
        beam=dict(sorted(new.items(),key=lambda v:-sum(v[1]))[:n])
    seq=[(t,np.log(max(sum(s),1e-36))) for t,s in beam.items() if t]
    if not seq:seq=[((int(z[:,1:].max(0).argmax())+1,),0.)]
    return seq

def enroll(templates,clf):
    # Combines duplicate prefixes within each query. Promotes a two-unit lexical event,
    # while allowing single-unit and longer pronunciations.
    allq=[[beams(x,clf,penalty=penalty) for x in templates] for penalty in (0.,-1.75,-3.)]
    keys=sorted(set(path for family in allq for beam in family for path,score in beam))
    keymap={t:i for i,t in enumerate(keys)}
    models={}
    for f,family in enumerate(allq):
        for favor in (0.,1.5,4.):
            prior=[]
            for beam in family:
                ix=[keymap[t] for t,val in beam]
                e=np.array([val-favor*abs(len(t)-2) for t,val in beam])
                prior.append((ix,softmax(e)))
            models[f"b{f}_{favor}"]=prior
    return keys,models

def latent(a,h,clf,bank):
    keys,models=bank
    tok=[np.array(k) for k in keys]
    p,idx=cprobs(h,tok,clf)
    ofs=a["offsets"]
    s=np.maximum.reduceat(a["scores"],ofs[:-1],axis=0)
    mass=[]
    for i in range(0,len(keys),128):
        q=ctcpath(p,ofs,idx[i:i+128])
        mass.append(np.add.reduceat(q,ofs[:-1],axis=0))
    mass=np.hstack(mass)
    out={}
    for name,model in models.items():
        best=np.stack([mass[:,ix[np.argmax(w)]] for ix,w in model],axis=1)
        latent=np.stack([mass[:,ix]@w for ix,w in model],axis=1)
        out[name+"hard"]=np.log(best.clip(1e-37))+5*s
        out[name+"soft"]=np.log(latent.clip(1e-37))+5*s
    return out

if __name__=="__main__":
    from evaluate import *
    clf=head()
    _,_,ss=train_data()
    words=data("dev")["words"].tolist()
    bank=enroll([ss[w] for w in words],clf)
    keys,models=bank
    print("hypotheses",len(keys))
    for name,m in models.items():
        pred=["".join(clf[0][c] for c in keys[ix[np.argmax(w)]]) for ix,w in m]
        print(name,sum(p==w for p,w in zip(pred,words)),np.bincount(list(map(len,pred))))
    dev=[];refs=[]
    for p in DEV:
        a=data(p)
        dev.append(latent(a,hidden(p,a),clf,bank))
        refs.append(truth(p,a))
    sc,ref=combine(dev,refs)
    compare(sc,ref)
