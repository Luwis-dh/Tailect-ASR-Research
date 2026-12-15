"""Use R07 admissibility exactly for old fresh and novel double-character set. Only diagnostics."""
from gridscore8 import *
from native8 import getpart
sys.path.insert(0,str(HERE.parent))
import detail8
def main(name):
    models=('patchA','manyA',name)
    out=dict(script=digest(Path(__file__)),old_rule=digest(HERE.parent/'detail8.py'),sets={})
    for p,key in (('old','fresh'),('cold','cold')):
        with np.load(HERE/f'scores.{name}.{p}.npz') as data:
            raw,b,t,w,ids=[data[u] for u in ('raw','bg','t','words','ids')]
        vocab=w.tolist() if key=='fresh' else sorted(detail8.prev.SOLO)+[z['word'] for z in getpart('coldref')]
        idx=[w.tolist().index(u) for u in vocab]
        d=detail8.parsed(key,vocab)
        assert ids[:len(d['entries'])].tolist()==[v['id'] for v in d['entries']]
        n=len(d['entries'])
        orig=d
        if p=='cold':d=detail8.subset(d,lambda w:len(w)==2)
        out['sets'][key]={}
        for tag in models:
            if tag==name:a,bg,tt=raw,b,t
            else:
                with np.load(C/f'meta8.{tag}.{p}.npz') as other:
                    assert np.array_equal(other['ids'],ids) and np.array_equal(other['words'],w)
                    a,bg,tt=[other[k][0] for k in ('raw','bg','t')]
            for mode in ('raw','adjusted'):
                z=a if mode=='raw' else normalize(a,bg)
                batch=bg if mode=='raw' else normalize(bg,bg)
                score=z[:n,idx]
                stats=detail8.stat(score,d)
                trial={}
                for alpha in (.01,.05,.10):
                    vals=batch.max(1)
                    k=int(np.floor(alpha*len(vals)))
                    cut=-np.partition(-vals,k)[k]
                    test=score[:,d['idx']]>cut
                    hit=d['P']&test;gain=hit&~d['H'];fp=d['N']&test&~d['H']
                    trial[int(100*alpha)]=dict(threshold=round(float(cut),5),above=int((vals>cut).sum()),hit=int(hit.sum()),
                           additional=int(gain.sum()),new_fp=int(fp.sum()),new_fp_rows=int(fp.any(1).sum()))
                stats['cost']=trial
                if key=='fresh':
                    row=next(i for i,k in enumerate(ids) if k==detail8.F04)
                    col=vocab.index('水果')
                    stats['f04']=dict(logit=round(float(score[row,col]),5),rank=int((score[row]>score[row,col]).sum()+1),
                        second=round(float(tt[row,idx[col]])/13.,3))
                else:
                    ok=orig['P'][:,orig['words'].index('柚子')]
                    col=vocab.index('柚子')
                    stats['pomelo_rank']=((-score).argsort(1).argsort(1)[ok,col]+1).tolist()
                    stats['pomelo_centers']=(tt[:n][ok,idx[col]].astype(float)/13).round(3).tolist()
                out['sets'][key][tag+'_'+mode]=stats
                print('[SCORE]',key,tag,mode,stats['AP'],stats['first'],stats['miss_first'],stats['cost'][1],stats.get('f04',stats.get('pomelo_rank')))
    print('[DONE]',write(f'legacy.{name}.json',out))
if __name__=='__main__':main(sys.argv[1])
