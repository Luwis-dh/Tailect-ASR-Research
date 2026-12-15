"""Post-hoc ablation at the two per-frame cosine heads. Original speech-gating path unchanged."""
from assets import *
from retrieval import corpus,model,score,summary,resampled_ap,ap
from abx import fit,test,summarize,METRIC,MODES
PLAN='629ac86d15070bcf2ba72e69b522086be35f638897ebe9cd4b493cc136221ab7'
MODELS=('gridB','unitjoined')
OPTIONS=('unchanged','erase2','equal2','erase8','equal8')

@torch.inference_mode()
def vectors():
    d,g=train()
    sample=json.loads((D/'sampling.json').read_text())
    index=np.load(D/'private_index.npz',allow_pickle=False)
    assert sample['selection']==hashlib.sha256(b''.join(index[k].tobytes() for k in sorted(index.files))).hexdigest()
    assert sample['anchors']==sha(D/'private_anchors.npy')
    items=index['items']
    a=np.load(D/'private_anchors.npy',allow_pickle=False)
    h,o=ctc('augment',d)
    p=projector()
    order=np.argsort(items[:,0])
    keys=items[order,0]
    models={name:model(name) for name in MODELS}
    e={name:torch.empty((len(items),2,2,80)) for name in MODELS}
    max_error=0.
    for start in range(0,len(d),512):
        end=min(len(d),start+512)
        sel=order[np.searchsorted(keys,start):np.searchsorted(keys,end)]
        if len(sel)==0:
            continue
        frames,which=[],[]
        for n,(i,j) in enumerate(items[sel]):
            lo,hi=o[i],o[i+1]
            if j<0:
                mid=(lo+hi)//2
                support=[range(lo,max(lo+1,mid)),range(mid,hi)]
            else:
                support=[[min(hi-1,max(lo,lo+a[i,k]+r)) for r in (-1,0,1)] for k in (j,j+1)]
            for k,pts in enumerate(support):
                frames.extend(pts)
                which.extend([n*2+k]*len(pts))
        centers,inverse=np.unique(frames,return_inverse=True)
        span=np.searchsorted(o,centers,side='right')-1
        ids=centers[:,None]+np.arange(-1,2)
        valid=(ids>=o[span,None])&(ids<o[span+1,None])
        assert valid[:,1].all()
        ids=np.where(valid,ids,centers[:,None])
        needed,loc=np.unique(ids.ravel(),return_inverse=True)
        loc=torch.from_numpy(loc.reshape(ids.shape))
        mask=torch.from_numpy(valid)
        x,l=native('augment',d,start)
        assert l==np.diff(o[start:end+1]).tolist()
        nu=torch.cat([p(x[u]) for u in torch.from_numpy(needed-o[start]).split(2048)])
        del x
        ch=h[torch.from_numpy(needed)].float()
        combined=torch.cat([nu,ch],-1)
        gid=torch.tensor(which,dtype=torch.long)
        for name,net in models.items():
            src=ch if name=='gridB' else combined
            v=torch.cat([net.search(src[loc[t:t+512]],mask[t:t+512])[0][:,1] for t in range(0,len(mask),512)])
            assert v.shape==(len(centers),2,80)
            out=torch.zeros((len(sel)*2,2,80))
            out.index_add_(0,gid,v[torch.from_numpy(inverse.reshape(-1))])
            count=torch.bincount(gid,minlength=len(out))
            assert count.min()>0
            out/=count[:,None,None]
            e[name][sel]=out.view(len(sel),2,2,80)
            # Recompute one whole sentence per block to test the cropped receptive field.
            if name=='gridB':
                i=span[len(centers)//2]
                selected=np.where(span==i)[0]
                xx=h[o[i]:o[i+1]].float()[None]
                full=net.search(xx,torch.ones(xx.shape[:2],dtype=torch.bool))[0][0]
                error=float((full[centers[selected]-o[i]]-v[selected]).abs().max())
                max_error=max(error,max_error)
                assert error<1.e-4
        if start%8192==0:
            log('[HEAD INPUT]',start)
        del ch,nu,combined,src,v
    log('[HEAD CHECK] crop max error',max_error)
    return {k:v.numpy() for k,v in e.items()},max_error

def head_stats():
    features,max_error=vectors()
    z=np.load(D/'private_index.npz',allow_pickle=False)
    out={};tr={};geometry={}
    for j,(name,feat) in enumerate(features.items()):
        for head in (0,1):
            layer=name+str(head)
            data=feat[:,:,head,:]
            tests=defaultdict(list)
            pairs=defaultdict(list)
            geometry[layer]=[]
            for fold in range(4):
                mu,operators,s=fit(data,z['fit'+str(fold)],SEED+500+fold*109+j*5+head)
                geometry[layer].append(s)
                if fold==3:
                    tr[layer+'_mean']=mu.astype('<f4')
                    for mode in ('erase8','equal0'):
                        tr[layer+'_'+mode]=operators[mode].astype('<f4')
                    continue
                q,f=z['quad'+str(fold)],z['full'+str(fold)]
                # fit() returns 32 ordered directions. Expose the first two as primary, eight as stress.
                small={k:v[:,:2] for k,v in operators.items()}
                small['erase32']=operators['erase8']
                answer=test(data,q,f,mu,small)
                for k,key in enumerate(METRIC):
                    tests[key].append(np.column_stack([answer[m][k] for m in MODES+['equal'+str(i) for i in range(8)]]))
                    pairs[key].append((q if k!=3 else f)[:,:2])
            out[layer]={}
            for key in METRIC:
                r=summarize(np.concatenate(pairs[key]),np.concatenate(tests[key]))
                r['mean']={m.replace('8','2').replace('32','8'):v for m,v in r['mean'].items()}
                out[layer][key]=r
                log('[HEAD ABX]',layer,key,round(r['mean']['unchanged'],4),round(r['mean']['erase2'],4),round(r['mean']['erase8'],4))
    dest=D/'private_heads.npz'
    if dest.exists():
        old=np.load(dest,allow_pickle=False)
        assert all(np.allclose(old[k],v,atol=1e-6) for k,v in tr.items())
    else:
        with dest.open('xb') as f:
            np.savez(f,**tr)
    commit('heads_abx.json',dict(abx=out,crop_error=max_error,geometry8=geometry))
    log('[DONE] heads',sha(dest))

class Cosine:
    def __init__(self,net,p,name,mode):
        self.base=net
        self.p=p
        self.mode=mode
        self.name=name
    def transform(self,vs):
        x,g=vs
        if self.mode=='unchanged':
            return x,g
        parts=[]
        for head in (0,1):
            a=x[...,head,:]
            key=self.name+str(head)
            mu=torch.from_numpy(self.p[key+'_mean'])
            op='erase8' if self.mode.startswith('erase') else 'equal0'
            k=2 if self.mode.endswith('2') else 8
            u=torch.from_numpy(self.p[key+'_'+op][:,:k])
            v=a-((a-mu)@u)@u.T
            parts.append(F.normalize(v,dim=-1))
        return torch.stack(parts,-2),g
    def key(self,refs):
        return self.transform(self.base.key(refs))
    def search(self,xx,m):
        return self.transform(self.base.search(xx,m))
    def score(self,*args):
        return self.base.score(*args)

@torch.inference_mode()
def compare():
    p=dict(np.load(D/'private_heads.npz',allow_pickle=False))
    earlier=json.loads((D/'retrieval.json').read_text())
    result={}
    for label in ('proxy','cold'):
        w,refs,q,lens,y,groups,extra=corpus(label)
        result[label]={}
        for name in MODELS:
            lo=640 if name=='gridB' else 0
            net=model(name)
            all_scores={}
            for mode in OPTIONS:
                active=Cosine(net,p,name,mode)
                a=score(active,refs[...,lo:],q[...,lo:],lens)
                all_scores[mode]=a
                log('[SCORE]',label,name,mode,round(ap(a,y),5))
                if mode=='unchanged':
                    assert abs(ap(a,y)-earlier[label][name]['all']['unchanged']['ap'])<1.e-9
            result[label][name]={}
            for key,terms in [('all',np.ones(len(w),bool))]+([('extra',extra)] if label=='cold' else []):
                cluster={k:resampled_ap(a[:,terms],y[:,terms],groups) for k,a in all_scores.items()}
                r={mode:summary(a,y,terms,w) for mode,a in all_scores.items()}
                for a,b in [('erase2','unchanged'),('erase2','equal2'),('erase8','unchanged'),('erase8','equal8')]:
                    r[a+'_vs_'+b]=[r[a]['ap']-r[b]['ap']]+np.quantile(cluster[a]-cluster[b],[.025,.975]).tolist()
                result[label][name][key]=r
                log('[HEAD METRIC]',label,name,key,[r[m]['hit1'] for m in OPTIONS])
    commit('heads_retrieval.json',result)
    log('[DONE] old bank head comparison')

if __name__=='__main__':
    assert sha(D/'mechanism.md')==PLAN
    if sys.argv[1]=='fit':
        head_stats()
    elif sys.argv[1]=='eval':
        compare()
    else:
        raise ValueError('fit or eval')
