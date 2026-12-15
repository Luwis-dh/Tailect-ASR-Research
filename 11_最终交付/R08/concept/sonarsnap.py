"""Sound-only verification and portable, deterministic forest inference.
No recognizer output, names, target lengths, spelling, speaker or clip metadata are used by Sonar.
"""
from sound8 import Acoustic,run,queries,full,B,group,Index,readbank,decode,sha,D,R,torch,sys,time,Path,np,json
from sensors8 import Sensors,CG
from audgrid8 import Project
from auxrefs8 import readaux
from forest8 import apply
from evidence8 import permutation
import os
class Trees:
 def __init__(self,name):
  self.name=name
  obj=json.load(open(D/(name+'.json')))
  self.spec=obj['spec'];self.tree=obj['tree'];self.fit=self.spec['fit'];self.digest=sha(D/(name+'.json'))
  self.bridge=obj.get('bridge')
  if self.bridge:
   assert sha(R/'core/bridgecal8.py')==self.bridge['code']
   assert sha(D/(self.bridge['parent']+'.json'))==self.bridge['digest']
  f=self.fit
  assert sha(R/'core/sensors8.py')==f['sensors'] and sha(D/'hearB.pt')==f['base']
  if f['extra']:assert sha(CG/'gridC.pt')==f['third']
  if f['unit']:assert sha(D/(f['unit']+'.pt'))==f['units']
  self.columns=np.array(self.spec['columns'])
  # Forest nodes are stored contiguously. Leaf parents remain on the same node for a fixed traversal.
  trees=self.tree['trees']
  starts=[];indices=[];vals=[];lt=[];gt=[];weights=[]
  for tx in trees:
   k=len(indices);starts.append(k)
   for n in tx:
    if len(n)==1:
     lt.append(len(indices));gt.append(len(indices));indices.append(0);vals.append(0.);weights.append(n[0])
    else:
     i,v,l,r=n
     lt.append(l+k);gt.append(r+k);indices.append(self.columns[i]);vals.append(v);weights.append(0.)
  self.starts=np.array(starts);self.l=np.array(lt);self.r=np.array(gt);self.w=np.array(weights)
  self.feat=np.array(indices);self.cut=np.array(vals);self.rounds=0
  # Determine maximum depth using every internal node, not the shape of the first tree.
  assert self.tree["width"]==len(self.columns)
  def depth(k):
   if self.l[k]==k:return 0
   return 1+max(depth(self.l[k]),depth(self.r[k]))
  self.rounds=max(map(depth,self.starts));assert self.rounds<16
  self.checked=False
 def __call__(self,x):
  assert x.ndim==2 and np.isfinite(x).all()
  x=x.astype('float16',copy=False).astype('float32')
  loc=self.starts[None,:];ri=np.arange(len(x))[:,None]
  for _ in range(self.rounds):
   loc=np.where(x[ri,self.feat[loc]]<=self.cut[loc],self.l[loc],self.r[loc])
  assert (loc==self.l[loc]).all()
  out=self.tree['bias']+self.w[loc].sum(1)
  if not self.checked:
   assert np.max(np.abs(out-apply(self.tree,x[:,self.columns])))<1e-8
   self.checked=True
  return out.astype('float32')
class Sonar:
 def __init__(self,index,names):
  self.rules=[Trees(n) for n in names]
  meta=self.rules[0].fit
  assert all(m.fit==meta for m in self.rules)
  self.project=Project() if meta['unit'] else None
  self.s=Sensors(index,extra=meta['extra'],unit=meta['unit'])
 @torch.inference_mode()
 def install(self,x,unit=None,install=True):
  self.s.register(x,unit,install=install)
 @torch.inference_mode()
 def listen(self,h,unit=None,d=None):
  m=torch.ones(1,len(h),device='cuda',dtype=torch.bool)
  if d is not None:d={k:v[None] for k,v in d.items() if k in ('gridA','gridB','a','an')}
  z,b,c=self.s.batch(h[None],m,None if unit is None else unit[None],d=d)
  x=z[0].cpu().numpy();raw=b[0].cpu().numpy();t=c[0].cpu().numpy()
  # Continuous residual preserves a weak acoustic ordering inside saturated forest leaves.
  # The same residual is used for decisions, not only the ranking.
  result={}
  for r in self.rules:
   base=r(x)+np.float32(.001)*raw
   if r.bridge:
    from bridgecal8 import score
    base=score(raw,base,r.bridge['coeff'])
   result[r.name]=base
  return x,raw,t,result
class Extra(Acoustic):
 def __init__(self,names):
  self.index=Index(grids=['gridA','gridB'])
  self.sonar=Sonar(self.index,names)
  self.methods=names
 @torch.inference_mode()
 def configure(self,p):
  b=full(p)
  if 'blind' in b:
   self.ids=b['record_ids'];entries=b['blind']
  else:self.ids,entries,_=readbank(b['config'],self.index.encoder.fmt)
  x=torch.stack([decode(e,self.index.encoder.fmt) for e in entries]).cuda()
  unit=readaux(p,self.sonar.project,entries) if self.sonar.project else None
  self.sonar.install(x,unit)
  assert self.index.text is None and self.index.table is None and len(x)==len(self.ids)
 @torch.inference_mode()
 def one(self,x):
  if self.sonar.project:h,u=self.sonar.project.frames(self.index.encoder,x)
  else:h=self.index.encoder.frame(x);u=None
  data,raw,t,d=self.sonar.listen(h,u)
  return torch.as_tensor(np.stack([np.stack([raw,d[k],t]) for k in self.methods]),device='cpu',dtype=torch.float32)
def shuffled(v,out,mode):
 p=np.load(v)
 idx=permutation(p['rid'].astype('str').tolist(),mode)
 q={k:p[k] for k in ['qid','rid']}
 for k in ['raw','score','t']:q[k]=p[k][:,idx]
 if out.is_file():
  z=np.load(out);assert all(np.array_equal(z[k],t) for k,t in q.items())
 else:
  tmp=out.with_suffix('.partial')
  with open(tmp,'wb') as f:np.savez(f,**q)
  tmp.replace(out)
def evalrun(names,folder,parts):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 e=Extra(names)
 for part in parts:
  stem=folder/part;stem.mkdir(exist_ok=True,parents=True)
  conf=stem/'sonar.json'
  hashes={r.name:r.digest for r in e.sonar.rules}
  if conf.exists():assert json.load(open(conf))==hashes
  else:
   with open(conf,'x') as f:json.dump(hashes,f)
  run(e,part,folder)
  for n in names:
   for mode in ['swap','salt']:shuffled(stem/(n+'.npz'),stem/(n+'_'+mode+'.npz'),mode)
def devcurves(names,folder,parts):
 from hearddev8 import report,source,wordlist
 curves={}
 for label in parts:
  assert label in ('proxy','cold')
  g=source(label)[1];words=wordlist(label)
  gold=np.array([[w in r['ref'] for w in words] for r in g],bool)
  hours=sum(np.load(f)['durations'].sum() for f in (folder/label).glob('scores*.npz'))/3600.
  levels=np.round(np.arange(-3.,4.25,.25),3).tolist()
  table={}
  for k in names:
   for tag in ('','_salt','_swap'):
    obs=np.load(folder/label/(k+tag+'.npz'))
    assert obs['qid'].tolist()==[str(r['id']) for r in g]
    rid=obs['rid'].tolist();idx=[rid.index(w) for w in words];assert len(idx)==len(rid)
    s=obs['score'][:,idx];a=report(gold,s,hours,levels)
    if not tag:
     table[k+'.raw']=report(gold,obs['raw'][:,idx],hours,[])
     print('[METRIC]',label,k,a['ap'],a['top'],a['p80'],[z for z in a['curve'] if z[0] in [-2.,-1.,0.,1.,2.]])
    table[k+tag]=a
  curves[label]=table
 text=json.dumps(curves,allow_nan=False,indent=1)
 f=folder/'dev.json'
 if f.exists():assert f.read_text()==text
 else:f.write_text(text)
if __name__=='__main__':
 os.umask(0o077);tag=sys.argv[1];names=sys.argv[2].split(',')
 assert tag.isalnum() and all(k.isalnum() for k in names)
 parts=['cold','proxy'];folder=R/'training'/tag
 evalrun(names,folder,parts);devcurves(names,folder,parts)

