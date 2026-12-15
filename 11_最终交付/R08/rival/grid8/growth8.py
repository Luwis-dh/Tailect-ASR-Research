"""Vocabulary-size sensitivity on historical proxy only. Every form is scored before size subsampling."""
from gridscore8 import *
from math import comb

def expected_hit(scores,y,m):
    # Exact expected rank-1 count, conditional on the true word always being enrolled.
    # Other words are chosen without replacement and ties retain the original column order.
    rank=(-scores).argsort(1,kind='stable').argsort(1,kind='stable')[y]+1
    n=scores.shape[1]
    return round(sum(comb(n-r,m-1) for r in rank)/comb(n-1,m-1),4)
def trial(scores,bg,y,draws):
    w=scores.shape[1]
    empty=scores[~y.any(1)]
    levels=(8,16,32,64,96,112)
    costs={m:[] for m in levels}
    # At each prefix, the calibration quantile is formed from a whole utterance's largest score.
    for order in draws:
        b=np.maximum.accumulate(bg[:,order],axis=1)
        a=np.maximum.accumulate(empty[:,order],axis=1)
        k=int(len(b)*.01)
        threshold=-np.partition(-b[:,np.array(levels)-1],k,axis=0)[k]
        for pos,m in enumerate(levels):
            held=a[:,m-1]
            costs[m].append((threshold[pos],(held>threshold[0]).sum(),(held>threshold[pos]).sum()))
    result={}
    for n,seq in costs.items():
        ar=np.asarray(seq)
        key=lambda i:[round(float(v),4) for v in [ar[:,i].mean(),*np.quantile(ar[:,i],[.1,.9])]]
        result[n]=dict(correct_first=expected_hit(scores,y,n),threshold=key(0),fixed8=key(1),updated=key(2))
    return result
def main(name):
    torch.set_num_threads(2)
    w,rt,xs,v,y=material('hearB','proxy')
    rg=np.random.default_rng(871334)
    orders=[rg.permutation(len(w)) for i in range(128)]
    out=dict(script=digest(Path(__file__)),n=128,seed=871334,empty=int((~y.any(1)).sum()),positive=int(y.sum()),methods={})
    for k in ('patchA','manyA',name):
        if k==name:
            item=np.load(HERE/f'scores.{name}.proxy.npz')
            assert np.array_equal(y,item['y'])
            score,bg=item['raw'],item['bg']
        else:score,bg,_=paired('proxy',v,w,y,k)
        out['methods'][k]=z=trial(score,bg,y,orders)
        print('[VOCAB]',k,[(m,v['correct_first'],v['fixed8'][0],v['updated'][0]) for m,v in z.items()])
    print('[DONE]',write(f'growth.{name}.json',out))
if __name__=='__main__':main(sys.argv[1])
