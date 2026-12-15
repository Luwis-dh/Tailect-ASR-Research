"""Aggregate candidate statistics only. No ASR outputs nor raw sentence exports."""
from pool8 import *
from lex8 import lookup
import numpy as np
import soundfile as sf
def valid_seed(path):
    x,s=sf.read(path,dtype='float32',always_2d=True)
    sec=len(x)/s
    if x.shape[1]!=1 or s!=16000 or not .2<=sec<=10 or not np.all(np.isfinite(x)):return 'format'
    x=x[:,0].astype(float)
    if np.mean(np.abs(x)>.995)>.01:return 'clip'
    v=x-x.mean()
    if np.max(np.abs(v))<.01 or np.sqrt(np.mean(v*v))<.001:return 'quiet'
    rms=np.sqrt(np.mean(v[:len(v)//320*320].reshape(-1,320)**2,1))
    if (rms>=max(.002,.08*rms.max())).sum()<6:return 'silent'
    return 'ok'
def text8(x,seedmode='whole',minlen=6):
    m,g,sp,audio,learn,voice,strict=map(x.get,('m','g','sp','audio','learn','voice','strict'))
    # Each split is speaker-disjoint on known people. The non-magic side lacks trustworthy identity.
    train_text={m[i][4] for i in learn};chars=set(''.join(train_text))
    l=lookup()
    demo=[i for i in strict if i in sp and g[i] in voice]
    query=[i for i in strict if i in sp and g[i] not in voice and len(m[i][4])>=minlen]
    native=[i for i in strict if i not in sp and len(m[i][4])>=minlen]
    count=Counter()
    seeds=defaultdict(list);qs=defaultdict(list);nat=defaultdict(list)
    priors=defaultdict(set)
    for k in (2,3,4,5):
        unseen=set().union(*(ngrams(t,k) for t in train_text))
        for i in demo:
            t=m[i][4]
            if not 0.2<=m[i][2]<=10:continue
            if seedmode=='whole':
                if len(t)!=k:continue
                words=[t]
            elif seedmode=='edge':
                if not k+1<=len(t)<=18 or not set(t)<=chars:continue
                words={t[:k],t[-k:]}
            elif seedmode=='any':
                if not k+1<=len(t)<=18 or not set(t)<=chars:continue
                words=ngrams(t,k)
            else:raise ValueError(seedmode)
            for w in words:
                if not CJK.fullmatch(w) or w in unseen:continue
                if seedmode!='whole' and not l(w):continue
                seeds[w].append(i)
        for group,a in ((query,qs),(native,nat)):
            for i in group:
                for w in ngrams(m[i][4],k):
                    if w in seeds:a[w].append(i)
        for i in x['block']:
            t=m[i][4]
            for w in ngrams(t,k):
                if w in seeds:priors[w].add(i)
    terms={w for w in seeds if qs[w] or nat[w]}
    return dict(terms=terms,seeds=seeds,qs=qs,nat=nat,priors=priors,l=l)
def main():
    x=prep(True)
    m,g,audio=map(x.get,('m','g','audio'))
    for mode in ('whole','edge','any'):
        v=text8(x,mode)
        terms,seeds,qs,nat,priors,l=map(v.get,('terms','seeds','qs','nat','priors','l'))
        print('[MODE]',mode)
        for k in (2,3,4,5):
            for category in sorted({bool(l(w)) for w in terms if len(w)==k}):
                ww=[w for w in terms if len(w)==k and bool(l(w))==category]
                print('[LEX]',k,category,'terms',len(ww),'nomagic',sum(bool(nat[w]) for w in ww),'q',sum(len(qs[w]) for w in ww),'n',sum(len(nat[w]) for w in ww),'priorfree',sum(not priors[w] for w in ww),'cross',sum(bool(nat[w] and qs[w]) for w in ww))
        if mode=='whole':
            print('[QC]',Counter(valid_seed(audio[i]) for w in terms for i in seeds[w]))
            # Only ordinary non-name dictionary entries are returned for a linguistic ambiguity check.
            for k in (2,3,4,5):
                print('[COMMON]',k,' '.join(w+':'+str(len(qs[w]))+'+'+str(len(nat[w])) for w in sorted(terms) if l(w) and len(w)==k))
        else:
            print('[NATIVE]',mode,' '.join(w+':'+str(len(qs[w]))+'+'+str(len(nat[w])) for w in sorted(terms) if nat[w] and l(w) and len(w)<=4)[:1000])
    print('[DONE] No model predictions read')
if __name__=='__main__':main()
