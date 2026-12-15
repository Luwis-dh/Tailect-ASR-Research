"""Collect small aggregate logs. Remove only this run's temporary, reproducible files after verification."""
from pathlib import Path
import json,hashlib,socket,os,subprocess
D=Path(__file__).resolve().parent
assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
assert D==Path('/root/autodl-tmp/tt_asr_R01/R04')
jobs='extract match2 train spot pilot final verify timing'.split()
assert all((D/(j+'.rc')).read_text().strip()=='0' for j in jobs)
assert not list((D/'io').iterdir())
for f in ['frozen.sha256','freezeB.sha256']:
 subprocess.run(['sha256sum','-c','--quiet',str(D/f)],check=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
evidence={}
for k in ('long_train-149','validation-655','validation-2189','validation-1161','validation-2535','validation-2575','validation-2627','validation-5916'):
 p=D/(k+'.wav')
 if not p.exists():continue
 s,i=k.split('-')
 src=Path(json.loads((D.parents[1]/'tiantai_ready_1214'/(s+'.jsonl')).read_text().splitlines()[int(i)-1])['audio'])
 assert p.is_file() and not p.is_symlink() and '/magic/' in str(src) and src!=p and digest(p)==digest(src)
 evidence[k]=digest(p)
 p.unlink()
cache=Path('/dev/shm/r04_v51_l21')
if cache.exists():
 assert cache.resolve()==cache and not cache.is_symlink()
 files=[cache/f'{j:06d}.pt' for j in range(0,125609,2048)]
 assert set(files)==set(cache.iterdir()) and all(p.is_file() and not p.is_symlink() for p in files)
 for p in files:p.unlink()
 cache.rmdir()
record=dict(input_copies=evidence,hashes={p.name:digest(p) for p in D.iterdir() if p.suffix in ('.py','.sh','.pt','.sha256')},runs={j:(D/(j+'.log')).read_text().splitlines() for j in jobs})
(D/'closeout.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
print('[DONE]',len(evidence),len(record['hashes']))
