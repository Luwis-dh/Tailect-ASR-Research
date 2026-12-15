"""Blind search by example. This file never imports a gold reference or ASR decoder output."""
from banks8 import *
from evidence8 import Index,soundscore
from lexicon7 import decode7
from parser7 import net
import os,time
GPU='cuda'
def floor(x):
 return not len(x) or engine.silence_or_noise(x) or (np.max(np.abs(x))<=.00050 and np.mean(x*x)<1.e-8)
def query_source(p):
 if p in ('natural','scarce'):return R/'panel/phone.inputs.jsonl'
 if p=='meaning':return R/'meaning/meaning.inputs.jsonl'
 if p=='proxy':return R/'sets/practice.jsonl'
 if p=='cold':return S/'panel/cold.inputs.jsonl'
 if p in ('core','general','phone','playback','cut','wideA','wideB'):return R/'panel'/f'{p}.inputs.jsonl'
 raise ValueError(p)
def queries(p):
 a=readrows(query_source(p))
 if p=='proxy':a=[dict(id=r['id'],audio=r['audio']) for r in a]
 assert all(set(r)=={'id','audio'} for r in a) and len(set(r['id'] for r in a))==len(a)
 return a
class Legacy:
 def __init__(self):
  self.e=engine.Engine(A/'model');self.e.w.model.thinker.model=None;self.e.w.model.thinker.lm_head=None
  torch.cuda.empty_cache()
  self.ctc=net(Bridge,'ctc7.pt');self.metric=net(nets.Relate,'relate900.pt');self.duet=net(nets.Duet,'duet2000.pt')
  self.cal=torch.load(A/'calib7.pt',map_location='cuda',weights_only=True)
 @torch.inference_mode()
 def register(self,values):
  self.key=self.metric(values[:,0]);self.refs=self.duet(values[:,1:])
  b=self.cal['y'].float()@self.key.T
  v=self.cal['z'].float()@self.refs.T
  self.adj=((2.8*b+3*v)/5.8).quantile(.9993,dim=0)
  self.dadj=v.quantile(.9993,dim=0)
 @torch.inference_mode()
 def raw(self,x):
  y=nets.encode(self.e.w,[x])[0].cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):h=self.ctc.hidden(y).float()
  h=h[None]
  u=self.metric(F.avg_pool1d(h.transpose(1,2),7,1,3,count_include_pad=False).transpose(1,2))@self.key.T
  v=self.duet.scan(h)@self.refs.T
  z=(2.8*u+3*v)/5.8
  raw,t=z[0].max(0);d,tt=v[0].max(0)
  return {'r07':(raw,raw-self.adj,t),'duet':(d,d-self.dadj,tt)}
class Acoustic:
 def __init__(self):
  self.legacy=Legacy();self.index=Index(grids=['gridA','gridB'])
 @torch.inference_mode()
 def configure(self,p):
  b=full(p)
  if 'blind' in b:
   self.ids=b['record_ids'];entries=b['blind']
  else:
   self.ids,entries,_=readbank(b['config'],self.index.encoder.fmt)
  x=torch.stack([decode(e,self.index.encoder.fmt) for e in entries]).cuda()
  v=torch.stack([decode7(e) for e in entries]).cuda()
  assert len(x)==len(v)==len(self.ids)
  self.index.install(x,None)
  assert self.index.text is None and self.index.table is None
  self.legacy.register(v)
  self.methods=['r07','duet','patch','gridA','gridB','sound','mix']
 @torch.inference_mode()
 def one(self,x):
  d=self.legacy.raw(x);h=self.index.encoder.frame(x)
  a=self.index.listen(h)
  assert 'letter' not in a and 'b' not in a
  for op in ['gridA','gridB']:
   u,t=a[op].max(0);d[op]=(u,u,t)
  p,pt=a['a'].max(0)
  d['patch']=(p,a['an'].amax(0),pt)
  # Primary isolated sound rule. No ASR, word count prior, spelling-length or assigned pronunciation.
  for key,weights in [('sound',{'gridB':1.}),('mix',{'gridB':.65,'gridA':.35})]:
   u=soundscore(a,weights,2.8)
   peak=sum(v*a[op] for op,v in weights.items())+2.8*(a['an']-1.)
   d[key]=(u,u,peak.argmax(0))
  return torch.stack([torch.stack([v.float() for v in d[k]]) for k in self.methods])
 @torch.inference_mode()
 def record(self,x):
  outs=[];m=len(self.methods);n=len(self.ids)
  for a,b,hard in engine.bounds(x,pauses=False):
   y=x[a:b]
   if floor(y):continue
   u=self.one(y)
   u[:,2].div_(13.).add_(a/16000.)
   outs.append(u)
  if not outs:
   u=np.zeros((m,3,n),np.float32);u[:,:2]=-50.;return u
  cells=torch.stack(outs)
  idx=cells[:,:,1].argmax(0)
  # The frozen protocol selects a segment by adjusted score; raw and t come from that segment.
  trial=cells.gather(0,idx[None,:,None,:].expand(1,-1,3,-1))[0].cpu().numpy()
  assert np.isfinite(trial).all()
  return trial
def run(e,p,folder):
 data=queries(p);e.configure(p)
 stem=folder/p;stem.mkdir(mode=0o700,exist_ok=True,parents=True)
 tag=sha(query_source(p))+'-'+sha(B/(group(p)+'.json'))+'-'+sha(__file__)+'-'+os.environ.get('FROZEN8','development')
 tag+='|'+'|'.join(e.methods)
 write_or_check(stem/'scope.sha',tag.encode())
 ids=np.asarray(list(map(lambda t:str(t['id']),data)));rid=np.asarray(list(map(str,e.ids)))
 report=[];seconds=0;tic=time.monotonic()
 for i in range(0,len(data),24):
  path=stem/f'scores{i}.npz'
  rr=data[i:i+24]
  if not path.is_file():
   vals=[];sec=[]
   for row in rr:
    x=engine.read_audio(row['audio']);sec.append(len(x)/16000.)
    vals.append(e.record(x))
   temp=path.with_suffix('.tmp')
   with open(temp,'wb') as f:np.savez(f,qid=ids[i:i+24],rid=rid,data=vals,durations=sec,methods=e.methods)
   temp.replace(path)
  z=np.load(path)
  assert np.array_equal(z['qid'],ids[i:i+24]) and np.array_equal(z['rid'],rid) and z['methods'].tolist()==e.methods
  report.append(z['data']);seconds+=z['durations'].sum()
  if i%120==0:print('[SOUND]',p,i,len(data),round(time.monotonic()-tic,1))
 scores=np.concatenate(report)
 for i,name in enumerate(e.methods):
  v=stem/(name+'.npz')
  arrays=dict(qid=ids,rid=rid,raw=scores[:,i,0],score=scores[:,i,1],t=scores[:,i,2])
  if not v.is_file():
   tmp=v.with_suffix('.partial')
   with open(tmp,'wb') as f:np.savez(f,**arrays)
   tmp.replace(v)
  with np.load(v) as check:
   assert set(check.files)==set(arrays) and all(np.array_equal(check[k],q) for k,q in arrays.items())
 print('[END]',p,scores.shape,round(seconds,2),round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 f=Path(sys.argv[1]);e=Acoustic()
 for part in sys.argv[2:]:run(e,part,f)
