"""Re-use exact D01 phase one reviewed cases with later frozen developer runs."""
if not __debug__:raise RuntimeError('checks required')
import os,sys,json
from pathlib import Path as P
import r3_priority as x
def run(k):
    os.umask(0o077)
    assert k in (2,3)
    base=P('runs/R03_D01_1')
    compare=P('runs/R03_D01_'+str(k))
    data,ref,files=x.prepare(k)
    prev=x.ac.read(base/'summary.json')
    assert prev['binding']['source']==x.ac.digest(x.__file__)
    assert all(files[t]==h for t,h in prev['binding']['files'].items())
    assert x.ac.read(compare/'summary.json')['binding']['files']==files
    cards={r['alias']:r for r in x.ac.read(base/'draw.json')['cards']}
    selected=x.ac.read(base/'private.json')
    valid={r['panel']:r['alias']for r in prev['cases']if 'panel'in r}
    assert set(cards)==set(selected)==set(valid)
    out={}
    for label,i in selected.items():
        assert x.m.alias(i)==valid[label]
        assert ref[i]['group']in x.SOURCES and '110_audio'not in ref[i]['a'] and x.safe(ref[i]['ref'])
        assert x.hashname(ref[i]['a'])==cards[label]['filename_sha']
        add={m:d[i]['hyp']for m,d in data.items()if m not in prev['binding']['files']}
        out[label]=add if all(x.safe(s)for s in add.values())else None
    x.sp.bind(compare/'revisit.json',out)
    print('[Revisit]',k,len(out),sum(r!=None for r in out.values()))
if __name__=='__main__':run(int(sys.argv[1]))
