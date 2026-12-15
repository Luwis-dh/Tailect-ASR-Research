"""Read-only checks of the isolated-clip archive. Aggregate only, no audio or text export."""
from pcscore8 import *
def main():
 plan=ready()
 meta=D/'private_isolated.npz'
 a=np.load(meta,allow_pickle=False)
 v=a['tape'];c=a['cos'];sig=str(a['sig']);h=a['h']
 assert sig=='ce3fb033a85949aeb93cca8f2c60807a993ec245228f28e10a810002bb3c905f'
 assert h.shape==(5882,2,16,384) and v.shape==(5882,4) and len(c)==10
 assert np.isfinite(c).all() and np.isfinite(h).all()
 assert ((0<=v[:,1])&(v[:,1]<v[:,2])&(v[:,2]<=v[:,0])).all()
 assert ((v[:,3]==0)|(v[:,3]==1)).all()
 tag=[];link=[]
 for j,r in enumerate(plan):
  n=len(r['words'])
  assert len(r['pos'])==2*n and (r['kind']=='lex')==(n==2)
  cat=[r['kind']]*(2*n)+['mix']*(4*(n==2))
  tag.extend(cat);link.extend([j]*len(cat))
 tag=np.asarray(tag);link=np.asarray(link)
 assert len(tag)==5882 and (tag=='mix').sum()==1312 and (tag=='lex').sum()==1312
 summary={}
 for k in ['lex','triplet','mix','all']:
  sel=np.ones(len(tag),bool) if k=='all' else tag==k
  w=v[sel];ok=w[:,3].astype(bool);changed=(h[sel,0]!=h[sel,1]).any(axis=(1,2))
  summary[k]=dict(n=len(ok),accepted=int(ok.sum()),different=int(changed.sum()),
   tighter=int(((w[:,2]-w[:,1])<w[:,0]).sum()),
   samples=np.percentile(w[:,0],[0,10,50,90,100]).tolist(),
   bad_plans=len(np.unique(link[sel][~ok])))
 print('[CUT]',summary)
 input_file=digest(meta)
 # Runtime is optional at independent replay. Never include command lines or unrelated logs.
 log=R/'logs/pairCrop1.log';runtime={}
 if log.is_file():
  s=log.read_text(encoding='utf8',errors='ignore')
  if input_file in s:
   z=re.findall(r'\[DONE\]\s+([0-9.]+)\s+([0-9]+)',s)
   if z:runtime={'elapsed_seconds':float(z[-1][0]),'peak_torch_allocated_MiB':int(z[-1][1])}
 print('[VALID]',len(c),float(c.min()),float(c.mean()),runtime)
 commit('gpu8.json',dict(input=sig,feature=input_file,bytes=meta.stat().st_size,counts=summary,
   shape=list(h.shape),dtype=str(h.dtype),single_cos_min=float(c.min()),single_cos_mean=float(c.mean()),
   single_checked=len(c),runtime=runtime,program=digest(Path(__file__)),
   generator=digest(D/'pcclip8.py'),protocol=digest(D/'clip8.md')))
if __name__=='__main__':main()
