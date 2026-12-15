"""Equal-sized vocabulary stress: every original column and entire additional fold are evaluated at once."""
from pccpu8 import *
from pcscore8 import ready
from pcbstat8 import ap8
def write_scores():
 from gridapi8 import GridScorer
 no_cuda();tic=time.monotonic()
 g,w,src,d,m=old('proxy')
 h=tensor('practice',g)
 f=D/'private_cpu.npz'
 assert digest(f)==json.loads((D/'cpu8.json').read_text())['output']
 bank=np.load(f,allow_pickle=False)
 obj={z['word']:z for z in jsondata('banks/proxy.json')['config']['entries']}
 ref=torch.from_numpy(np.stack([np.frombuffer(base64.b64decode(obj[t]['sound8']),dtype='<f2').reshape(16,384) for t in w])).float()
 keys=torch.cat([torch.from_numpy(bank['h']).float(),ref])
 assert keys.shape==(286,16,384)
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 model.register(keys)
 order=sorted(range(len(g)),key=lambda j:len(h[j]))
 vals=[]
 for j in range(0,len(g),12):
  xs=[h[z].float() for z in order[j:j+12]]
  x=torch.nn.utils.rnn.pad_sequence(xs,batch_first=True)
  mask=torch.arange(x.size(1))[None,:]<torch.tensor(list(map(len,xs)))[:,None]
  u=model(x,mask).masked_fill(~mask[...,None],-torch.inf).amax(1)
  if j%120==0:
   v=model(xs[0]).amax(0)
   assert float((v-u[0]).abs().max())<.001
   print('[GRID]',j,round(time.monotonic()-tic,2))
  vals.append(u.numpy())
 score=np.concatenate(vals,0)[np.argsort(order)]
 markwrite('private_oldscores.npz',dict(s=score))
 return score
def rankname(b):
 best=b.max(1,keepdims=True)
 index=b.argmax(1)
 index[(b==best).sum(1)>1]=-1
 return index
def summary(mode,s,w,g,truth,candidates,raw):
 old=s[:,:112];top=rankname(old)
 base=rankname(raw)
 assert s.shape==(615,174)
 out=dict(ids=len(g),accepted=len(w),tie=int((top<0).sum()),
  differences=int((top!=base).sum()),mae=float(np.mean(abs(old-raw))),
  ap=ap8(truth,old),top=int(np.sum((top>=0)&truth[np.arange(len(top)),top])))
 fold={}
 for k in (0,1):
  sel=[i for i,x in enumerate(candidates) if x['fold']==k]
  assert len(sel)<=16
  a=np.array([112+2*i for i in sel])
  b=np.array([112+2*i+1 for i in sel])
  full1=np.concatenate([old,s[:,a]],axis=1)
  full2=np.concatenate([old,s[:,b]],axis=1)
  r1=rankname(full1);r2=rankname(full2)
  assert np.all((r1==top)|(r1>=112)|(r1<0)) and np.all((r2==top)|(r2>=112)|(r2<0))
  fold[k]=[r1,r2]
  allrows=[]
  for label,u,v in [('b',r1,a),('c',r2,b)]:
   colwords=[candidates[i][label] for i in sel]
   assert len(set(colwords+w))==len(colwords)+len(w)
   ext=np.array([[t in row['ref'] for t in colwords] for row in g])
   oldok=(top>=0)&truth[np.arange(len(top)),top]
   aidx=np.where(u>=112)[0]
   newhit=ext[aidx,u[aidx]-112]
   allrows.append(dict(extra_true=int(ext.sum()),top_new=int(len(aidx)),top_extra_match=int(newhit.sum()),
                       displaced=int((oldok&(u!=top)).sum()),no_original=int((~truth.any(1)&(u>=112)).sum())))
  out['fold'+str(k)]=dict(size=112+len(a),near=allrows[0],far=allrows[1])
 entries=defaultdict(list)
 for i,x in enumerate(candidates):
  a=x['a'];b=112+i*2;c=b+1
  left,right=fold[x['fold']]
  keys=[('all',x['all']),('valid',x['valid']),('bank',x['bank']),('unseen',x['unseen']),('seen',x['nohold'])]
  for cond,flag in [('eq',x['eq']),('match',x['match']),('close',min(x['near'])>=.7),('two',len(w[a])==2),('long',len(w[a])>2)]:
   if flag:keys.append((cond,x['valid']))
  for key,q in keys:
   if not q:continue
   assert truth[q,a].all()
   comp=np.zeros((len(q),12),dtype='f8')
   comp[:,0]=top[q]==a
   comp[:,1]=left[q]==a
   comp[:,2]=right[q]==a
   comp[:,3]=s[q,a]>s[q,b]
   comp[:,4]=s[q,a]>s[q,c]
   comp[:,5]=s[q,b]>s[q,c]
   comp[:,6]=s[q,a]-s[q,b]
   comp[:,7]=s[q,a]-s[q,c]
   comp[:,8]=comp[:,4]-comp[:,3]
   comp[:,9]=comp[:,2]-comp[:,1]
   comp[:,10]=(s[q,b]>s[q,a])&(s[q,a]>s[q,c])
   comp[:,11]=(s[q,c]>s[q,a])&(s[q,a]>s[q,b])
   entries[key].append(comp)
 titles=['base','near','far','pairAB','pairAC','bAboveC','marginAB','marginAC','gapPair','gapBank','bWinsOnly','cWinsOnly']
 assert entries['valid']
 for k,v in entries.items():
  A=np.stack([x.mean(0) for x in v]);T=np.concatenate(v)
  out[k]=dict(n=len(v),queries=len(T),weights=dict(zip(titles,np.round(A.mean(0),7).tolist())),sums=dict(zip(titles,np.round(T.sum(0),6).tolist())))
  if k=='valid' or mode=='cpu' and k in ('eq','close','unseen','bank','match'):
   print('[OLD]',mode,k,len(v),len(T),[round(float(m),4) for m in A.mean(0)[:6]],T.sum(0)[:6].tolist())
 return out
@torch.inference_mode()
def run():
 no_cuda()
 ready()
 c=inputplan();g,w,src,d,m=old('proxy');n=len(w)
 truth=np.array([[t in r['ref'] for t in w] for r in g])
 f=D/'private_oldscores.npz'
 if not f.is_file():score=write_scores()
 else:score=np.load(f,allow_pickle=False)['s']
 a=np.load(R/'training/heard01/proxy/gridB.npz',allow_pickle=False)
 assert a['rid'].tolist()==w and a['qid'].tolist()==[str(z['id']) for z in g]
 raw=a['score'];comp=score[:,:174]
 result={}
 for mode,x in [('cpu',comp),('stored',np.c_[score[:,174:],comp[:,112:]]),('legacy',np.c_[raw,comp[:,112:]])]:
  result[mode]=summary(mode,x,w,g,truth,c,raw)
  print('[CHECK]',mode,result[mode]['mae'],result[mode]['differences'],result[mode]['top'])
 commit('oldgrowth8.json',dict(version=digest(Path(__file__)),plan=digest(D/'extension8.json'),scores=digest(f),
   arrays=digest(D/'cpu8.json'),result=result))
if __name__=='__main__':run()

