"""Match the existing 640 on-device non-telephone calibration examples by exact ID and length.
Write only the int8 projected input under the same license and access scope as null8_640.
"""
from unitcache8 import QUERY,load,getfit,digest,D,R,getpart,torch,save
from null8 import MASK,linesha
import random
def prepare():
 torch.set_num_threads(2)
 data=load(QUERY,mmap=True);state,g,ix=getfit('hearB')
 assert state['ids_sha']==data['ids']
 q=load(D/'null8_640.pt')
 ids=[r['id'] for r in getpart('learn') if r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK]
 random.Random(845).shuffle(ids);ids=ids[:640]
 assert linesha(ids)==q['ids_digest']
 loc={r['id']:i for i,r in enumerate(g)}
 assert all(g[loc[i]]['kind'] not in ('phone','word','yubao') for i in ids)
 u=data['x'].split(data['lens'])
 sel=[u[loc[i]] for i in ids]
 assert q['lengths']==list(map(len,sel)) and len(sel)==640
 p=D/'null8_unit.pt'
 new=dict(z=torch.cat(sel),source=digest(D/'null8_640.pt'),pca=digest(D/'acoustics8.pt'))
 if p.is_file():
  v=load(p);assert all(torch.equal(v[k],a) if torch.is_tensor(a) else a==v[k] for k,a in new.items())
 else:save(new,p)
 print('[CONTROL]',len(ids),new['z'].shape,new['z'].dtype,digest(p))
if __name__=='__main__':prepare()

