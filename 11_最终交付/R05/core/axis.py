"""Post hoc check of normalization axis. Never modifies frozen artifacts."""
import localize as lt, qbe, combine
from base import *
from torch.nn import functional as F
from shutil import copyfile
class Fixed(lt.Tower):
 def sentence(self,x):
  y=self.inp(x)
  return F.normalize(self.v(y+self.conv(y.transpose(1,2)).transpose(1,2)).float(),dim=-1)
dst=D/'axis';dst.mkdir(exist_ok=True)
lt.D=qbe.D=combine.D=dst
lt.Tower=Fixed
torch.set_num_threads(2)
if not (dst/'local2200.pt').exists():lt.learn_local()
for tag in ['dev','lock','freq','mine']:
 lt.test(tag,[2200])
 for k in ['label1e1400','context1e1400','direct1e1400']:
  for ext in ['.npy','z.npy','.loc.npy']:
   name=tag+'.'+k+ext
   if not (dst/name).exists():(dst/name).symlink_to(D/name)
for t in ['panel','alt']:
 if not (dst/t).exists():(dst/t).symlink_to(D/t)
combine.fit()
for tag in ['dev','lock','freq','mine']:combine.infer(tag)
import scorefreq
for tag in ['lock','freq']:
 y,g=combine.truth(tag)
 for k in ['speech','both','many2200','one2200']:
  for d in [D,dst]:
   r=scorefreq.ranks(y,np.load(d/(tag+'.'+k+'.npy')))
   print('COMPARE',tag,k,d.name,round(r['mAP'],4),round(r['microAP'],4))
print('[DONE]')
