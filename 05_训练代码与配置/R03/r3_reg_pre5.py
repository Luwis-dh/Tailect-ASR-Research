"""Exercise official-evaluation dependencies on already seen dev1 only. No registration."""
from pathlib import Path as P
import r3_register5 as reg
import r3_slices3 as s
import os,sys,json
ac=reg.ac
if not __debug__:raise RuntimeError('checks required')
reg.work.test()
os.umask(0o077)
out=P("runs/R03_proto_pre5")
out.mkdir(mode=0o700,exist_ok=True)
rows=reg.sp.subset("dev1")
print("[INPUTS]",reg.inputs(out,rows))
print("[SOURCES]",len(reg.technical()))
for t in ["R02_C1@480","R03_E0@1280","R03_F0@1280"]:
 tag,step=t.split('@')
 q=reg.xp.annotate(rows,tag,step)[1]
 print("[EXPOSURE]",tag,q['unique'],q['exposed'])
files={'base':'R02_mid/base.jsonl','v51':'R02_mid/v51.jsonl','r02':'R02_lastdev/release.jsonl','E0':'R03_E0_dev_best/new.jsonl','F0':'R03_c_dev1_R03_F0_1280/pred.jsonl'}
files.update(bcontrol='R03_same_dev1_bcontrol_best/pred.jsonl',vcontrol='R03_same_dev1_vcontrol_best/pred.jsonl')
batch={k:P("runs")/v for k,v in files.items()}
assert sum(v['status']=='empty' for v in reg.sp.m.read_file(batch['bcontrol']).values())==1
report=s.report(batch,{})
assert report['inputs']['sha256']['batch']=={k:ac.digest(f) for k,f in batch.items()}
assert 'E0' in report['batch']['paired']['F0']
print("[REPORT]",len(report['rows']['data']),len(json.dumps(report,allow_nan=False)))
print('[TESTED]',ac.digest(reg.__file__),ac.digest(s.__file__))

assert 'partial' in reg.sp.m.STATUSES and reg.sp.m.score(dict(status='partial',ref='三点改四点',hyp='三点'))['failed']==1
