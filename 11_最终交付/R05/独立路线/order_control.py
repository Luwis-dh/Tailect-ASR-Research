"""Post-freeze mechanistic control on dev only. Never changes production banks."""
from portable import *
from dev import truth,score
import json
def main():
    torch.set_num_threads(2)
    y=truth(); rng=np.random.default_rng(60612)
    data=[np.load(HERE/f'dev.port_avg{k}.npy') for k in ('_direct','_bridge','')]
    def ap(s):
        v=np.take_along_axis(y,(-s).argsort(axis=0),axis=0)
        return ((v.cumsum(axis=0)/np.arange(1,len(y)+1)[:,None])*v).sum(0)/v.sum(0)
    delta=ap(data[-1])-ap(data[0])
    reps=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
    print('word_macro_delta',delta.mean(),'bootstrap_word_ci',np.quantile(reps,[.025,.975]),'wins_losses',int((delta>0).sum()),int((delta<0).sum()))
    print('orig',*[score(y,v) for v in data])
    env=load_env()
    d=segments(read('dev','queries'),'dev',0,True)
    b=bridged(read('dev','altbridge'),False)
    x=read('dev','inputs')
    for kind in ('reverse','flat'):
        def ctrl(q):
            if kind=='reverse':return q.flip(0)
            return q.float().mean(0,keepdims=True).expand_as(q)
        bank=[fit([ctrl(q) for q in qs],idx,env,name) for (qs,idx),name in zip([d,b],['direct','avg'])]
        batches=[infer(bank,x[i:i+80],details=True) for i in range(0,len(x),80)]
        s,t=[np.vstack([row[i][0] for row in batches]) for i in range(2)]
        print(kind,*[score(y,z) for z in [s,t,(s+t)/2]])
if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):main()
