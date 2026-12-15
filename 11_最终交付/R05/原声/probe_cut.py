"""Secondary timing-only correction. Original probe results remain frozen."""
from pathlib import Path
import hashlib
D=Path(__file__).resolve().parent
src=(D/'probe.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='bf5bfb108c33fe7e5734841a6f1ce2eaee9445a2ad21ba53202412a9d6a9bc86'
timings={s.split()[0]:s.split()[1:] for s in (D/'alias_cut.txt').read_text().splitlines()}
assert len(timings)==24
code=src.decode().replace("i,lab,l,h,_=ln.split()","i,lab,l,h,_=ln.split()\n  if lab=='y':l,h=timings[i]")
code=code.replace("manual24=np.vstack(strong)","manual24=np.vstack(strong),manual23=np.vstack(strong[:-1])").replace("probe.out.json","probe.cut.json")
exec(compile(code,'probe.py','exec'))
