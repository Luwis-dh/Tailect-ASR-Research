"""Discard only the disposable RAM caches from this run, after validating the archived model copy."""
from pathlib import Path
import os,re,hashlib,socket,subprocess,json,sys
C=Path('/dev/shm/r07');R=Path('/root/autodl-tmp/tt_asr_R01/R07')
def main():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert Path(__file__).resolve().parent==R and R.parent==Path.cwd()
 assert C.is_dir() and C.resolve()==C and not C.is_symlink()
 assert (R/'reload.rc').read_text().strip()=='0'
 out=C/'standalone'
 assert out.is_dir() and not out.is_symlink() and out.resolve()==out
 models={out/file for _,file in [s.split('  ',1) for s in (R/'release7.sha256').read_text().splitlines()]}
 assert len(models)==42 and all(k.is_relative_to(out) and k.resolve()==k for k in models)
 entries=list(out.rglob('*'))
 assert not any(f.is_symlink() for f in entries)
 assert models=={p for p in entries if not p.is_dir()}
 for v in (out,R/'auto'):subprocess.run(['sha256sum','--quiet','-c',str(R/'release7.sha256')],cwd=v,check=True)
 stages=['diag','dev','lock'];groups=stages+['reserve','transfer','general'];allgroups=groups+['learn']
 temp={'align.pt','fresh.rivals','foil.rivals'}
 temp.update(f'{p}.states' for p in stages+['learn'])
 temp.update(f'{p}.{suffix}' for p in stages for suffix in ['audit.npz','timed'])
 temp.update(f'{p}_trace.pt' for p in stages)
 temp.update(f'{p}.npz' for p in groups)
 temp.update(f'{p}_ctc.npz' for p in allgroups+[k+t for k in ['coldold','cold','field'] for t in ['', '_refs']])
 temp.update(f'{p}{k}.pt' for p in allgroups for k in range(0,15195 if p=='learn' else 377 if p=='diag' else 600,512))
 temp.update(f'{p}_{b}{i}.{ext}' for p in stages for i in (100,500,1000,1500,2000) for b,ext in [('ptr','npz'),('duet','npy')])
 files={q for q in C.iterdir() if q.name in temp}
 assert files|{out}==set(C.iterdir())
 allfiles=files|models
 def verify(p):
  assert p.resolve()==p and C in p.parents and p.is_file() and not p.is_symlink() and p.stat().st_nlink==1
 for p in allfiles:verify(p)
 info={str(p.relative_to(C)):p.stat().st_size for p in allfiles}
 print('checked RAM',len(files),len(models),sum(info.values()),flush=True)
 if sys.argv[1:]!=['--discard-verified-R07-ram']:return
 assert (R/'pack.rc').read_text().strip()=='0'
 with (R/'regenerable.json').open('x') as f:json.dump(info,f,sort_keys=True)
 for p in allfiles:
  verify(p);p.unlink()
 for p in sorted((k for k in entries if k.is_dir()),key=lambda k:len(k.parts),reverse=True):
  assert p.resolve()==p and out in p.parents;p.rmdir()
 out.rmdir();C.rmdir()
 print('released RAM only',flush=True)
if __name__=='__main__':main()
