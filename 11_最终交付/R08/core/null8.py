"""Deterministic calibration examples sampled only from allowed non-call clean training sources."""
from inspectmeta8 import background
from tapes8 import *
def prepare(n):
 torch.set_num_threads(2)
 base='hearB';x=background(base,n)
 # Enforce same exclusions as the training allowlist. No raw audio, transcripts or IDs saved with the model.
 allowed={r['id'] for r in fitdata(base)[0] if r['kind'] not in ('phone','yubao','word')}
 ids=[r['id'] for r in getpart('learn') if r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK]
 random.Random(845).shuffle(ids)
 assert set(ids[:n])<=allowed and len(x)==n
 p=D/f'null8_{n}.pt'
 d=dict(base=base,version=digest(D/(base+'.pt')),n=n,ids_digest=linesha(ids[:n]),z=torch.cat(x).half(),lengths=list(map(len,x)))
 if p.exists():
  old=load(p);assert old['ids_digest']==d['ids_digest'] and torch.equal(old['z'],d['z'])
 else:save(d,p)
 print('[SAVE]',base,d['z'].shape,n,d['ids_digest'],digest(p))
if __name__=='__main__':prepare(int(sys.argv[1]))
