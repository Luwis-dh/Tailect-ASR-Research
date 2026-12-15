"""Within-person matched contrasts. Characters are taken from admissible training transcripts only.
No pronunciation table or evaluation data enter cue extraction, pairing or estimation.
"""
from tones8 import *
from scipy.optimize import linear_sum_assignment
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.feature_extraction import DictVectorizer
import itertools
PAIRS=['买卖','油又','油右','是时','有油','有又','右又','是市']
PRIMARY='买卖'
NAMES=['shape','relative','height','slope','secondary','fixed','shifted','nuisance','residual']

def arrays():
    a=np.load(HERE/'records8.npz')['a']
    g=json.loads((HERE/'data8.json').read_text())
    assert g['records']==digest8(HERE/'records8.npz')
    raw=a[:,11:].reshape(len(a),4,15)
    from tapes8 import getfit
    st,train,_=getfit('hearB')
    assert g['train_ids']==st['ids_sha']
    texts=[row['ref'] for row in train]
    uids={s:i for i,s in enumerate(sorted(set(texts)))}
    sid=np.array([uids[texts[int(i)]] for i in a[:,2]])
    assert all(texts[int(row[2])][int(row[3])]==chr(int(row[0])) for row in a)
    return a[:,:11],raw,sid,texts

def features(m,r):
    p=r[:,0,:]
    # No pitch or target labels enter this nuisance vector.
    v=np.c_[m[:,7],np.log(m[:,8:11]),m[:,5]==0,m[:,6]==0,p[:,11],p[:,12],p[:,14]]
    nuisance=(v-v.mean(0))/(v.std(0)+1e-6)
    out=dict(shape=p[:,:9],relative=p[:,:9]+p[:,9,None],height=p[:,9,None],slope=(p[:,6:9].mean(1)-p[:,:3].mean(1))[:,None],
             secondary=r[:,1,:9],fixed=r[:,2,:9],shifted=r[:,3,:9],nuisance=nuisance)
    # Regress out duration, local and global speed, location, voice confidence, energy and flanking characters.
    # Five-fold held-person prediction. Target characters do not enter this regression.
    char=DictVectorizer().fit_transform([{'prev':str(int(a)),'next':str(int(b))} for a,b in m[:,5:7]])
    design=sparse.hstack([nuisance,nuisance**2,char],format='csr')
    response=p[:,:9]
    residual=np.zeros_like(response)
    for i in range(5):
        tst=m[:,1].astype('i')%5==i
        model=Ridge(alpha=10.,solver='lsqr',tol=.001,fit_intercept=True)
        residual[tst]=response[tst]-model.fit(design[~tst],response[~tst]).predict(design[tst])
    out['residual']=residual
    return out

def pairs(m,sid,label,policy):
    ca,cb=map(ord,label)
    byperson={}
    profile=[]
    for group in range(93):
        left=np.flatnonzero((m[:,0]==ca)&(m[:,1]==group))
        right=np.flatnonzero((m[:,0]==cb)&(m[:,1]==group))
        if not len(left) or not len(right):continue
        a=m[left,None,:];b=m[right][None,:,:]
        # Simultaneously constrain position and both local and whole-utterance character rates.
        phase=np.abs(a[:,:,7]-b[:,:,7])
        duration,rate,globalrate=[np.abs(np.log(a[:,:,k]/b[:,:,k])) for k in (8,9,10)]
        prev=(a[:,:,5]==b[:,:,5])&(a[:,:,5]!=0)
        following=(a[:,:,6]==b[:,:,6])&(a[:,:,6]!=0)
        valid=(sid[left,None]!=sid[right][None,:])
        edge=(a[:,:,5]==0)==(b[:,:,5]==0)
        edge&=(a[:,:,6]==0)==(b[:,:,6]==0)
        if policy!='loose':
            valid&=edge&(phase<=.25)&(duration<=np.log(1.45))&(rate<=np.log(1.36))&(globalrate<=np.log(1.45))
        if policy=='neighbor':valid&=prev|following
        cost=phase+duration+rate+globalrate-.15*prev-.15*following
        pairlist=sorted((cost[l,r],l,r) for l,r in zip(*linear_sum_assignment(np.where(valid,cost,1.e4))) if valid[l,r])
        chosen=[];used=set()
        for _,l,r in pairlist:
            i,j=left[l],right[r]
            if sid[i] in used or sid[j] in used:continue
            chosen.append((i,j));used.update((sid[i],sid[j]))
            profile.append([phase[l,r],duration[l,r],rate[l,r],globalrate[l,r],prev[l,r] or following[l,r]])
            if len(chosen)>=8:break
        if chosen:byperson[group]=np.asarray(chosen)
    ctx=np.asarray(profile)
    fields=('relative_position','duration_log_ratio','local_rate_log_ratio','global_rate_log_ratio')
    stats=dict(groups=len(byperson),pairs=len(profile))
    if len(profile):stats.update(median={k:round(float(v),5) for k,v in zip(fields,np.median(ctx[:,:4],0))},same_neighbor=int(ctx[:,4].sum()))
    return byperson,stats

def compare(m,sid,by,fx,stricter=False):
    keys=sorted(by)
    raw=defaultdict(list)
    for ai,aj in itertools.combinations(range(len(keys)),2):
        s,t=by[keys[ai]],by[keys[aj]]
        a,b=s[:,0,None],s[:,1,None]
        c,d=t[:,0][None,:],t[:,1][None,:]
        valid=np.ones((len(a),c.shape[1]),bool)
        for first in (a,b):
            for second in (c,d):
                valid&=sid[first]!=sid[second]
                if stricter:
                    for pos in (5,6):
                        x=m[first,pos];y=m[second,pos]
                        valid&=(x==0)|(x!=y)
        for label,features in fx.items():
            x0,x1,y0,y1=[features[ix] for ix in (a,b,c,d)]
            margin=((x0-x1)*(y0-y1)).sum(-1)
            good=valid&np.isfinite(margin)
            if not good.any():continue
            win=lambda v:(v>0).astype(float)+.5*(v==0)
            acc=win(margin)
            # Each direction gives an independent two-choice decision for each utterance.
            l2=lambda a,b:np.square(a-b).mean(-1)
            u=l2(x0,y0);v=l2(x0,y1);w=l2(x1,y0);z=l2(x1,y1)
            individual=(win(v-u)+win(w-z)+win(w-u)+win(v-z))*.25
            raw[label].append([ai,aj,np.mean(acc[good]),np.mean(individual[good]),good.sum()])
    return {label:infer(np.array(points),len(keys)) for label,points in raw.items() if points}

def infer(a,n):
    # A speaker pair, not all its repeated waveform combinations, receives one unit of weight.
    active=np.unique(a[:,:2].ravel().astype('i'))
    k=len(active)
    i=np.searchsorted(active,a[:,0]);j=np.searchsorted(active,a[:,1])
    r=dict(groups=k,edges=len(a),comparisons=int(a[:,4].sum()),ordered=round(float(a[:,2].mean()),6),
           single=round(float(a[:,3].mean()),6))
    if k<6:return r
    rg=np.random.default_rng(SALT+k)
    mask=np.zeros((k,k));mask[i,j]=1.
    val=np.zeros((k,k));val[i,j]=a[:,2]-.5
    solo=np.zeros((k,k));solo[i,j]=a[:,3]-.5
    sample=rg.multinomial(k,[1/k]*k,999)
    den=np.sum((sample@mask)*sample,1)
    def interval(y):
        u=np.sum((sample@y)*sample,1)
        return np.quantile(.5+u[den>0]/den[den>0],[.025,.975]).round(5).tolist()
    signs=rg.choice(np.array([-1.,1.]),size=(3999,k))
    perm=np.sum((signs@val)*signs,1)/len(a)
    p=(1+np.sum(perm>=(val.sum()/len(a)-1.e-12)))/4000
    r.update(interval=interval(val),single_interval=interval(solo),p_gt_half=round(float(p),5))
    return r

def main():
    m,r,sid,texts=arrays()
    fx=features(m,r)
    report=dict(source=digest8(Path(__file__)),data=digest8(HERE/'data8.json'),primary='买卖 / matched / shape / ordered',
        seed=SALT,out={})
    for label in PAIRS:
        block={}
        for key in ('matched','loose','neighbor'):
            by,profile=pairs(m,sid,label,key)
            res=compare(m,sid,by,fx)
            block[key]={'profile':profile,'tests':res}
            if key=='matched':
                block['no_shared_neighbor']=compare(m,sid,by,{'shape':fx['shape'],'relative':fx['relative']},True)
                print('[MATCH]',label,profile.get('groups'),profile.get('pairs'),res.get('shape'))
            if key=='neighbor' and label==PRIMARY:print('[NEIGHBOR]',profile,res.get('shape'))
        report['out'][label]=block
    print('[DONE]',save8('pair8.json',report))
if __name__=='__main__':main()
