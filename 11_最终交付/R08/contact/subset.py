"""Do any jointly detected events repair a missing cue? Count opportunity only.
This file reuses the written historical criteria and cannot claim an edit occurred.
"""
from scope import *
from assay import test_kind
import numpy as np
from score import evaluate,normalized
from word8 import flat,stripped
def run():
    ref,tests=fixed()
    assert sha(M/'score.py')=='2f21b74d22ce62c3e1ae4ce6002df9f3e8a517126f0654d8cb97e2db860ef736'
    assert sha(HERE/'result.json')=='ec88a677e7c9bdf672e3ecef1fa4c5b59979513f33d39ebd7ed12897b6114c07'
    examples={r['tag']:r for r in read(HERE/'result.json')['examples']}
    words=[r['word'] for r in ref];tally=[]
    for i,(c,path,g,history) in enumerate(tests):
        if test_kind(c)=='other':continue
        v=examples[c['tag']];p=history['parts'][0]
        txt=normalized(p['original'])
        lit,cue,bad=evaluate(c,txt)
        ok=bool(txt and p['status']=='ok' and cue and not bad)
        kin=c['word'];key=words.index(kin)
        with np.load(HERE/'private1'/('%03d.npz'%i)) as q:
            scores=q['grid'][0];clock=scores[:,key].argmax()/13.
            peak=float(scores[:,key].max())
            assert abs(peak-v['scores'][0])<.00051
            a,b=c['span'];inplace=a<=clock<=b
            seq=flat(stripped(p['raw']))[0];pos=q['ctc']/13.
            assert len(seq)==len(pos)
            left=seq[:int(np.searchsorted(pos,clock-.28))]
            right=seq[int(np.searchsorted(pos,clock+.28,side='right')):]
            leak=any(re.search(regex,k) for regex in c['need'] for k in (left,right))
        u={k:int(v['ranks'][k]==1 and inplace) for k in ['natural','joint','wide_joint']}
        tally.append(dict(kind=v['label'],word=kin,literal=lit,kept=ok,leak=leak,peak=peak,
                          first=v['ranks']['natural']==1,**u))
    pos=[r for r in tally if r['kind']=='positive'];foil=[r for r in tally if r['kind']=='foil']
    def count(group):
        return {'n':len(group),**{k:sum(int(r[k]) for r in group) for k in ['first','natural','joint','wide_joint','literal','kept','leak']}}
    limit=max(r['peak'] for r in foil if r['first'])
    kept=max(r['peak'] for r in foil if r['natural'])
    result=dict(positive=count(pos),foil=count(foil),lost=count([r for r in pos if not r['kept']]),
                prior=count([r for r in pos if r['kept']]),unexposed=count([r for r in pos if not r['leak']]),
                missed_unexposed=count([r for r in pos if not r['leak'] and not r['kept']]),
                high_foil=round(limit,6),high_joint_foil=round(kept,6),
                pass_all=count([r for r in pos if r['first'] and r['peak']>limit]),
                pass_joint=count([r for r in pos if r['natural'] and r['peak']>kept]))
    write_once(HERE/'subset.json',dict(schema='contact8-gaps.1',script=sha(Path(__file__)),tables=result))
    print('[GAPS]',sha(HERE/'subset.json'))
if __name__=='__main__':run()
