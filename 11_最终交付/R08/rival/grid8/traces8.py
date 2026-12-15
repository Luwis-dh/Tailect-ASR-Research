"""Export eight tiny display traces. No audio leaves the server through this script."""
from gridscore8 import *
from gridapi8 import GridScorer
from tapes8 import getpart,geth,bank8
sys.path.insert(0,str(HERE.parent))
from cases8 import FILES,IDS
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    path=HERE/'gridB.pt'
    net=GridScorer(path,device='cpu',hear_sha=digest(D/'hearB.pt'))
    out=dict(model=digest(path),source=digest(Path(__file__)),cases={})
    for use_cold in (True,False):
        where='cold' if use_cold else 'old'
        b=bank8('hearB',use_cold)
        target='柚子' if use_cold else '水果'
        words=sorted(b)
        x=torch.stack([resample(b[w],16) for w in words])
        net.register(x)
        scores=np.load(HERE/f'scores.gridB.{where}.npz')
        assert words==scores['words'].tolist()
        base=scores['bg'].max(1)
        cut=float(-np.partition(-base,10)[10])
        if use_cold:sets=[('cold',dict(zip(IDS,[k[:-4] for k in FILES]))),('coldref',{'validation-3437':'W10'})]
        else:sets=[('fresh',{'pd884d70492e5b84ea600':'F04'}),('learn',{78253:'Fruit'})]
        for part,keys in sets:
            g=getpart(part);xs=geth('hearB',part)
            for r,h in zip(g,xs):
                if r['id'] not in keys:continue
                key=keys[r['id']]
                trace=net(h).numpy();col=words.index(target);series=trace[:,col];maxima=trace.max(0)
                if key not in ('W10','Fruit'):
                    ix=scores['ids'].tolist().index(r['id'])
                    assert np.max(np.abs(maxima-scores['raw'][ix]))<.002
                record=dict(target=target,width=len(words),rank=int(1+(maxima>maxima[col]).sum()),cut=round(cut,4),
                       best=round(float(maxima[col]),4),at=round(int(series.argmax())/13,3),
                       series=[round(float(v),3) for v in series],self_match=key in ('W10','Fruit'))
                print('[TRACE]',key,record['rank'],record['best'],record['cut'],record['at'])
                out['cases'][key]=record
    assert len(out['cases'])==8
    print('[DONE]',write('traces8.json',out))
if __name__=='__main__':main()
