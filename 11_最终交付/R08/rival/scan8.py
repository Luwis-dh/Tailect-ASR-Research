"""Time and order probe on six layers. No R08 evaluation data, no prompts, no transcript-aware candidate pruning."""
from joint8 import *

def unit(x):
    return np.ascontiguousarray(x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8),dtype=np.float32)
def maker(lay,which='cca'):
    m=np.load(HERE/f'map8_{lay}.npz')
    w=m[which]
    bias=m['mean']@w
    def project(a):
        return unit(a.float().numpy()@w-bias)
    return project

def prepared():
    """The complete bank plus a small set of diagnostics kept out of the ranking."""
    learned=inputs('learn')
    solo=json.loads((D/'solo.json').read_text())
    refs=inputs('coldref')
    cold=[z['word'] for z in refs]
    words=solo+cold
    assert len(words)==len(set(words))==74
    byword={z['ref']:i for i,z in enumerate(learned) if z['kind']=='word'}
    rows=[]
    for w in words:
        if w in solo: part='learn';i=byword[w];z=learned[i]
        else:part='coldref';i=cold.index(w);z=refs[i]
        x,s=sf.read(z['audio'],dtype='float32')
        assert s==16000
        a,b=boundaries(x)
        rows.append((part,i,a,b))
    # Separately record train-time rivals for an historical error. Do not mix into the 74-way ranking.
    at=aligned()
    for i,z in enumerate(learned):
        if '暑假' in z['ref'] and at[i] and z['src']=='magic':
            j=z['ref'].index('暑假')
            l,r=at[i][j:j+2]
            rows.append(('learn',i,max(0,l-1),r+2))
    assert len(rows)>74
    bg=[i for i,z in enumerate(learned) if z['kind']!='word' and z['src']=='magic' and 2.<=z['sec']<=20. and not any(w in z['ref'] for w in words)]
    bg=np.random.default_rng(SEED).choice(bg,512,replace=False).tolist()
    return words,rows,bg

def assemble(lay,prepared):
    words,span,bg=prepared
    sets={k:readcache(k,lay) for k in ['learn','coldref']}
    support=[sets[p][i][a:b] for p,i,a,b in span]
    assert min(map(len,support))>=1
    base=[sets['learn'][i] for i in bg]
    groups={'bg':base}
    for part in ('dev','lock','cold','fresh'):
        groups[part]=readcache(part,lay)
    return support,groups

def time_map(queries):
    ns=[];wds=[];idx=[]
    t=0
    for i,q in enumerate(queries):
        length=len(q)
        for n in sorted({max(2,round(length*a)) for a in (.35,.5,.72,.94,1.18)}):
            ids=np.clip(((np.arange(n)+.5)*length/n).astype(np.int32),0,length-1)
            ns.append(n)
            wds.append(i)
            idx.extend(ids+t)
        t+=length
    return np.array(ns,np.int32),np.array(wds,np.int32),np.array(idx,np.int32)
@njit(cache=False)
def trajectories(sim,offsets,count,nlist,words,path,reverse):
    # Compare query at several speech rates. A reversed replay preserves the same frames and lengths.
    batch=len(offsets)-1
    out=np.full((batch,count,3),-2.,dtype=np.float32)
    rev=np.full((batch,count),-2.,dtype=np.float32)
    k=0
    for a in range(len(nlist)):
        n=nlist[a];w=words[a]
        for i in range(batch):
            best=out[i,w,0];best_r=rev[i,w]
            for start in range(offsets[i],offsets[i+1]-n+1):
                cur=0.;back=0.
                for j in range(n):
                    cur+=sim[start+j,path[k+j]]
                    if reverse:back+=sim[start+n-1-j,path[k+j]]
                cur/=n;back/=n
                if cur>best:
                    best=cur;out[i,w,0]=cur;out[i,w,1]=start-offsets[i];out[i,w,2]=start-offsets[i]+n
                if reverse and back>best_r:
                    best_r=back;rev[i,w]=back
        k+=n
    return out,rev

def match(queries,project,ls,reverse=True):
    ns,words,idx=time_map(queries)
    qry=np.concatenate(queries)
    out=[];rev=[]
    for j in range(0,len(ls),64):
        group=ls[j:j+64]
        offsets=np.cumsum([0]+list(map(len,group)))
        z=project(torch.cat(group))
        sim=np.ascontiguousarray(z@qry.T,dtype=np.float32)
        a,b=trajectories(sim,offsets,len(queries),ns,words,idx,reverse)
        out.append(a);rev.append(b)
    return np.concatenate(out),np.concatenate(rev)

def main():
    start=time.perf_counter()
    setup=prepared()
    words,span,bg=setup
    print('[START]',len(words),'diagnostic rivals',len(span)-len(words),'background',len(bg))
    stats={'script':sha(Path(__file__)),'fit':sha(HERE/'fit8.json'),'inputs':{},'outputs':{}}
    for part in ('learn','coldref','cold','dev','lock','fresh'):
        stats['inputs'][part]=hashlib.sha256(json.dumps([z['id'] for z in inputs(part)]).encode()).hexdigest()
    for lay in LAYS:
        need=[m for m in ('pca','cca') if not (HERE/f'sc8_{lay}_{m}.npz').exists()]
        if need:support,groups=assemble(lay,setup)
        for method in ('pca','cca'):
            path=HERE/f'sc8_{lay}_{method}.npz'
            if method in need:
                project=maker(lay,method)
                queries=[project(q) for q in support]
                data={'words':np.array(words),'lengths':np.array(list(map(len,queries))),'background_rows':np.array(bg)}
                for part,ls in groups.items():
                    direct,reverse=match(queries,project,ls)
                    assert np.isfinite(direct).all() and np.isfinite(reverse).all()
                    data[part]=direct;data[part+'_rev']=reverse
                tmp=path.with_suffix('.npz.tmp')
                with tmp.open('wb') as f:np.savez(f,**data)
                tmp.replace(path)
            else:
                with np.load(path) as f:assert f['words'].tolist()==words and f['background_rows'].tolist()==bg
            stats['outputs'][path.name]=sha(path)
            print('[PROGRESS]',lay,method,round(time.perf_counter()-start,2),round(path.stat().st_size/2**20,3))
        if need:del support,groups
    print('[DONE]',write('scan8.json',stats),round(time.perf_counter()-start,2))
if __name__=='__main__':main()
