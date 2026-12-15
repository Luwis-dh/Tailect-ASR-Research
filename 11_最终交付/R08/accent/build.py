"""Sample masked 2x2 comparisons without inspecting their geometry."""
from assets import *
import itertools,re
from rapidfuzz.distance.Levenshtein import normalized_similarity as similarity

def history():
    oldw=set(z['word'] for z in document('models/factory8.json'))
    oldw.update(z['word'] for z in rows('../R07/panel/cold.refs.jsonl'))
    oldw.update(z['word'] for z in rows('sets/mine.jsonl'))
    oldr=rows('sets/mine.jsonl')+rows('sets/practice.jsonl')+rows('../R07/panel/cold.gold.jsonl')
    return oldw,{r['ref'] for r in oldr},{r['group'] for r in oldr}

def split():
    d,g=train()
    anchors=D/'private_anchors.npy'
    a=np.load(anchors,allow_pickle=False)
    assert a.shape[0]==len(d)
    oldw,oldrefs,oldgroups=history()
    assert not {r['group'] for r in d}.intersection(oldgroups)
    defs=defaultdict(dict)
    for i in sorted(range(len(d)),key=lambda k:ordering('row',d[k]['sha'])):
        defs[d[i]['ref']].setdefault(int(g[i]),i)
    source=defaultdict(list)
    utter={k:{} for k in range(93)}
    for s,m in defs.items():
        for k,i in m.items():
            source[k,len(s)].append(i)
            if len(s)<6 or len(m)>1 or s in oldrefs:
                continue
            for mt in re.finditer('(?=([一-鿿]{2}))',s):
                j,w=mt.start(),mt.group(1)
                if s.count(w)!=1 or not 1<=a[i,j+1]-a[i,j]<=12 or a[i,j]<0:
                    continue
                utter[k].setdefault(w,(i,j))
    log('[SAMPLING] eligible pairs',sum(map(len,utter.values())))
    items={}
    def keep(pair):
        return items.setdefault(pair,len(items))
    def ref(pair):
        return d[pair[0]]['ref']
    def neighbors(pair):
        i,j=pair
        s=d[i]['ref']
        return (s[j-1] if j else '^',s[j+2] if len(s)>j+2 else '$')
    def target(w):
        return ordering('holdbigram',w)[0]%4==0
    index={}
    manifest=dict(anchors=sha(anchors),pre=sha(D/'design.md'),N=len(d),groups=len(set(g)),unique=len(defs),
                  repeated_across=sum(len(m)>1 for m in defs.values()),n_anchored=int((a[:,0]>=0).sum()),
                  kept_g_w=sum(map(len,utter.values())),old_script_overlap=len(set(defs)&oldrefs))
    for fold in (0,1,2,3):
        fit=[k for k in range(93) if k%3!=fold]
        held=[k for k in range(93) if k%3==fold]
        trainwords=Counter(w for k in fit for w in utter[k] if not target(w) and w not in oldw)
        order=sorted([w for w,n in trainwords.items() if n>=8],key=lambda w:(-trainwords[w],ordering('train',w)))[:768]
        trainset=np.array([(k,idw,keep(utter[k][w])) for k in fit for idw,w in enumerate(order) if w in utter[k]],np.int32)
        assert len(np.unique(trainset[:,0]))==len(fit)
        assert not set(oldw).intersection(order)
        assert not any(target(w) for w in order)
        index['fit'+str(fold)]=trainset
        rep=dict(n_source=len(fit),n_word=len(order),n_occ=len(trainset),
                 min_per_group=int(np.unique(trainset[:,0],return_counts=True)[1].min()))
        manifest[str(fold)]=rep
        if fold==3:
            continue
        quads=[]
        words=set()
        contexts=set()
        agreements=[]
        for u,v in itertools.combinations(held,2):
            su,sv=utter[u],utter[v]
            common=sorted([w for w in set(su)&set(sv) if target(w) and w not in oldw and neighbors(su[w])!=neighbors(sv[w])],
                          key=lambda w:ordering('abx',u,v,w))
            valid=[]
            for w in common:
                p,q=su[w],sv[w]
                if similarity(ref(p),ref(q))>.70:
                    continue
                valid.append(w)
            # Use a sequence of disjoint, evenly paired lexical contrasts within each source pair.
            count=0
            while len(valid)>=2 and count<32:
                w=valid.pop(0)
                for b,z in enumerate(valid):
                    z4=[su[w],su[z],sv[w],sv[z]]
                    sr=[ref(t) for t in z4]
                    if any(similarity(x,y)>.70 for x,y in itertools.combinations(sr,2)):
                        continue
                    del valid[b]
                    contexts.update(t[0] for t in z4)
                    words.update([w,z])
                    quads.append([u,v]+[keep(t) for t in z4])
                    agreements.append(bool(set(w)&set(z)))
                    count+=1
                    break
        assert not words.intersection(order)
        full=[]
        fs=set()
        for w,m in defs.items():
            if len(m)<2 or not w.strip():
                continue
            for u,v in itertools.permutations(sorted(set(m)&set(held)),2):
                b=next((i for i in source[u,len(w)] if similarity(w,d[i]['ref'])<=.70 and len(defs[d[i]['ref']])==1),None)
                if b is None:
                    continue
                fs.add(w)
                full.append([u,v,keep((m[u],-1)),keep((b,-1)),keep((m[v],-1))])
        q=np.asarray(quads,np.int32)
        index['quad'+str(fold)]=q
        index['full'+str(fold)]=np.asarray(full,np.int32)
        rep.update(n_quad=len(q),n_quad_words=len(words),n_quad_record=len(contexts),n_quad_pair=len(np.unique(q[:,:2],axis=0)),
                   n_quad_sources=len(np.unique(q[:,:2])),shared_char_num=sum(agreements),n_full_triplet=len(full),n_full_script=len(fs),
                   n_full_sources=len({k for row in full for k in row[:2]}))
        log('[SPLIT]',fold,rep)
    index['items']=np.array(list(items),np.int32)
    manifest['n_selected']=len(items)
    manifest['selection']=hashlib.sha256(b''.join(index[k].tobytes() for k in sorted(index))).hexdigest()
    commit('sampling.json',manifest)
    p=D/'private_index.npz'
    if p.exists():
        z=np.load(p,allow_pickle=False)
        assert set(z.files)==set(index) and all(np.array_equal(z[k],index[k]) for k in z)
    else:
        with p.open('xb') as out:
            np.savez(out,**index)
    log('[DONE] index',len(items))

@torch.inference_mode()
def features():
    d,_=train()
    p=np.load(D/'private_index.npz',allow_pickle=False)
    items=p['items']
    n=len(items)
    a=np.load(D/'private_anchors.npy',allow_pickle=False)
    h,o=ctc('augment',d)
    order=np.argsort(items[:,0])
    keys=items[order,0]
    feat=torch.empty((n,2,1024),dtype=torch.float16)
    project=projector()
    log('[START] feature items',n)
    # Each block requires a few native pages, no other dataset or combined cache.
    def pattern(start,sel):
        query=items[sel]
        i,j=query.T
        isword=j>=0
        k=(np.nonzero(isword[:,None].repeat(2,1)))
        ii=i[k[0]]
        b=a[ii,j[k[0]]+k[1]]
        assert np.all(b>=0) and np.all(b<o[ii+1]-o[ii])
        ids=(k[0]*2+k[1]).repeat(3)
        fr=(o[ii,None]+np.clip(b[:,None]+np.arange(-1,2),0,(o[ii+1]-o[ii]-1)[:,None])).ravel()
        chunks,which=[fr],[ids]
        for m in np.where(~isword)[0]:
            lo,hi=o[i[m]],o[i[m]+1]
            mid=(lo+hi)//2
            for c,s in enumerate([np.arange(lo,max(lo+1,mid)),np.arange(mid,hi)]):
                chunks.append(s)
                which.append(np.repeat(2*m+c,len(s)))
        return np.concatenate(chunks)-o[start],np.concatenate(which)
    for channel in ('u','h'):
        for start in range(0,len(d),512):
            end=min(start+512,len(d))
            sel=order[np.searchsorted(keys,start):np.searchsorted(keys,end)]
            if len(sel)==0:
                continue
            idx,outid=pattern(start,sel)
            assert idx.min()>=0 and idx.max()<o[end]-o[start]
            outid=torch.from_numpy(outid.astype('int64',copy=False))
            unique,inverse=np.unique(idx,return_inverse=True)
            inverse=torch.from_numpy(inverse.reshape(-1))
            if channel=='u':
                x,l=native('augment',d,start)
                assert l==np.diff(o[start:end+1]).tolist()
                z=torch.cat([project(x[u]) for u in torch.from_numpy(unique).split(4096)])
                del x
                lo,hi=0,640
            else:
                z=h[torch.from_numpy(unique+o[start])].float()
                lo,hi=640,1024
            val=torch.zeros((len(sel)*2,hi-lo),dtype=torch.float32)
            val.index_add_(0,outid,z[inverse])
            count=torch.bincount(outid,minlength=len(val))
            assert count.min()>0
            val/=count[:,None]
            feat[sel,:,lo:hi]=val.view(len(sel),2,hi-lo).half()
            if start%8192==0:
                log('[PROGRESS]',channel,start)
            del val,z
    log('[DONE] feature memory',tuple(feat.shape))
    return feat.numpy()

if __name__=='__main__':
    split()
