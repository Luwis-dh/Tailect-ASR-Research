"""Inspect sensitivity of development metrics to query-specific background and length correction."""
from dev import *
def scale(z,idx):
    return collapse(z[:,:,0],idx)
def summary(p):
    block=np.load(HERE/'path'/f'{p}.npz')
    idx=block['index'];raw=block['raw'];cal=block['cal']
    s=scale(raw,idx);b=scale(cal,idx)
    return s,b
def main():
    y=truth()
    x=read('dev','inputs')
    q,idx=segments(read('dev','queries'),'dev',0,True)
    ln=np.log(np.array([len(z) for z in x]))[:,None]
    durations=np.log(np.array([min(len(q[k]) for k in np.where(idx==j)[0]) for j in range(y.shape[1])]))[None,:]
    for name in ('4.4','7.0','4.1'):
        s,b=summary(name)
        c=np.median(b,0)
        sd=b.std(0)
        p=np.quantile(b,.98,axis=0)
        print('[DISTRIBUTION]',name,'mu',c.min(),c.max(),'sigma',sd.min(),sd.max(),'positives',np.quantile(s[y],[.1,.5,.9]),'negatives',np.quantile(s[~y],[.5,.95,.999]))
        for beta in [0,.5,1.,1.5]:
            for gamma in [0.,.01,.02]:
                z=s-beta*c-gamma*ln
                print('[SCORE]',name,beta,gamma,score(y,z))
        for beta in [.25,.5,1.]:
            z=s-beta*p
            print('[TAIL]',name,beta,score(y,z))
        for beta in [-.02,.02,.05]:
            z=s+beta*durations
            print('[DURATION]',name,beta,score(y,z))
        for beta in [.15,.3,.6]:
            row=np.quantile(s,.95,1)[:,None]
            z=s-beta*row
            print('[ROW]',name,beta,score(y,z))
    for i,j in [('4.4','7.0'),('4.1','4.4'),('0.4','7.0')]:
        u,v=summary(i);x,yb=summary(j)
        for beta in (0.,.5,1.):
            z=(u+x)/2-beta*np.median((v+yb)/2,0)
            print('[MIX]',i,j,beta,score(y,z))
if __name__=='__main__':main()
