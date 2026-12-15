"""Raw, manually parameterized MFCC/DTW countercheck; no learned metric. Training waveform only."""
from pcbase8 import *
from pcscore8 import ready
from pcstats8 import met,meta,summaries
from scipy.fft import rfft,dct
import soundfile as sf
def bank():
 hz=np.fft.rfftfreq(512,1/16000.)
 lo,hi=np.log1p(np.array([70.,7500.])/700.)
 nodes=np.expm1(np.linspace(lo,hi,42))*700.
 curves=[]
 for i in range(1,41):
  a,b,c=nodes[i-1:i+2]
  curves.append(np.minimum((hz-a)/(b-a),(c-hz)/(c-b)).clip(min=0))
 return np.stack(curves,1)
TRI=bank();WIN=np.hanning(400)
def mfcc(raw):
 assert raw.ndim==1
 y=raw.astype(np.float64)
 y[1:]-=.97*y[:-1]
 frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(200,200)),400)[::160]*WIN[None]
 strong=np.sum(frames*frames,1)
 voiced=strong>=np.max(strong)*.0001
 power=np.abs(rfft(frames,n=512,workers=1))**2
 bands=power@TRI
 log=np.log(np.maximum(bands,bands.max()*1.e-7+1.e-12))
 c=dct(log,type=2,norm='ortho',axis=-1,workers=1)[:,1:14]
 c=(c-c[voiced].mean(0))/np.maximum(c[voiced].std(0),.001)
 assert np.isfinite(c).all()
 return c.clip(-4.,4.)
def interp(feats,a,b):
 u=a+(b-a)*(np.arange(21)+.5)/21
 v=(u*(100./13)).clip(0,len(feats)-1)
 l=v.astype(np.int64);r=np.minimum(l+1,len(feats)-1)
 return feats[l]+(v-l)[:,None]*(feats[r]-feats[l])
def segment(feats,p,j,i,l,r,n,k,choice):
 if choice=='equal':
  a=l+(r-l)/n;b=r-(r-l)/n
 else:
  a=(p[j][i]+p[j][i+1])*.5
  b=(p[j][i+n-2]+p[j][i+n-1])*.5
 delta={'prep':-.52,'delay':.52,'mid':0.,'equal':0.}[choice]
 assert l<a<=b<r or n==2 and l<a<r and abs(a-b)<.0001
 left=interp(feats,l+delta,a+delta)
 right=interp(feats,b+delta,r+delta)
 full=interp(feats,l+delta,r+delta)
 return [left,right,full] if k==0 else [right,left,full]
def dtw(u,v):
 assert u.shape==v.shape and u.shape[-2:]==(21,13)
 a=u.reshape(-1,21,13);b=v.reshape(-1,21,13)
 vals=[]
 for j in range(0,len(a),256):
  x=a[j:j+256];y=b[j:j+256]
  t=np.sum(x*x,2)[:,:,None]+np.sum(y*y,2)[:,None,:]-2*x@y.transpose(0,2,1)
  t=t.clip(0)/13.
  table=np.full((len(t),22,22),np.inf)
  table[:,0,0]=0.
  for q in range(1,22):
   for k in range(max(1,q-4),min(22,q+5)):
    local=t[:,q-1,k-1]
    table[:,q,k]=local+np.minimum(np.minimum(table[:,q-1,k],table[:,q,k-1]),table[:,q-1,k-1]+local)
  vals.append(table[:,21,21]/42.)
 return np.concatenate(vals).reshape(u.shape[:-2])
def confidence(a,b):
 return (a<b)+.5*(a==b)
def get(plan,g,p):
 arr=[]
 tic=time.monotonic()
 for q,v in enumerate(plan):
  n=len(v['words'][0]);k=v['k']
  assert k in (0,n-1) and len(v['pos'])==6
  out=[]
  for j,i,l,r in v['pos']:
   x,sr=sf.read(g[j]['audio'],dtype='float32',always_2d=True)
   assert sr==16000 and x.shape[1]==1 and np.isfinite(x).all()
   assert hashlib.sha256(str((sr,x.shape)).encode()+x.tobytes()).hexdigest()==g[j]['sha']
   f=mfcc(x[:,0])
   out.append([segment(f,p,j,i,l,r,n,k,choice) for choice in ('mid','equal','prep','delay')])
  arr.append(np.asarray(out,dtype='f'))
  if q%100==0:print('[MFCC]',q,round(time.monotonic()-tic,2))
 x=np.asarray(arr).reshape(len(plan),2,3,4,3,21,13)
 assert np.isfinite(x).all()
 return x
def run():
 t0=time.monotonic()
 plan=ready();g,tr=train();p=pos();tri=[r for r in plan if r['kind']=='triplet']
 lex,stem,groups,aux=meta(plan,tri,g)
 assert not lex.any()
 x=get(tri,g,p)
 model=np.load(D/'private_inside.npz',allow_pickle=False)
 test=np.array([plan[i]['kind']=='triplet' for i in model['row']])
 near=model['whole'][test&(model['comp']==1),:,0,:]
 far=model['whole'][test&(model['comp']==2),:,0,:]
 export={};rawmeans=[]
 for j,tag in enumerate(('mid','equal','prep','delay')):
  feats=x[:,:,:,j].astype('f8')
  a,b,c=[feats[:,:,k] for k in range(3)]
  assert dtw(a[:20],a[:20]).max()<1.e-9
  ab=dtw(a,b);ac=dtw(a,c)
  assert np.max(abs(dtw(b[:50],a[:50])-ab[:50]))<1.e-9
  pref=confidence(ab,ac)
  data={}
  for ix,name in enumerate(('vary','same','whole')):
   data[name]=pref[:,:,ix].mean(1)
   data[name+'_both']=(pref[:,:,ix]==1).all(1)
   data[name+'_farther']=(pref[:,:,ix]==0).all(1)
   data[name+'_distance']=(ac[:,:,ix]-ab[:,:,ix]).mean(1)
  data['difference']=data['vary']-data['same']
  data['change_in_distance']=data['vary_distance']-data['same_distance']
  for y,label in [(b,'AB'),(c,'AC')]:
   # Query equal to speaker 1 minus demonstration source. Compare independently with both references.
   # Reverse the two speakers inside each trial. Reversing axis 0 would mix trials.
   assert a.shape[:2]==(len(tri),2) and y.shape==a.shape
   aa,yy=a[:,::-1],y[:,::-1]
   assert np.array_equal(aa[:,0],a[:,1]) and np.array_equal(yy[:,1],y[:,0])
   d0=dtw(aa,a);d1=dtw(aa,y);d2=dtw(yy,a);d3=dtw(yy,y)
   assert np.allclose(d0[:,0],d0[:,1]) and np.allclose(d3[:,0],d3[:,1])
   assert np.allclose(d1[:,0],d2[:,1]) and np.allclose(d1[:,1],d2[:,0])
   for ix,name in enumerate(('vary','same','whole')):
    delta=np.stack([d1[:,:,ix]-d0[:,:,ix],d2[:,:,ix]-d3[:,:,ix]],2)
    z=met(delta)
    for field in ('both','hit'):data[label+'_'+name+'_'+field]=z[field]
  rawmeans.append(np.stack([ab,ac]))
  flags={'all':np.ones(len(x),bool)}
  flags.update({k:aux[k] for k in ('first','last','close','long','two','unshared','equalDiff','rare')})
  flags['agree']=(pref[:,:,0]==1).all(1)
  flags['disagree']=(pref[:,:,0]==0).all(1)
  data['gridGap']=met(far)['both']-met(near)['both']
  section=summaries(flags,data,stem,groups)
  export[tag]=section
  print('[SPECTRUM]',tag,{k:section['all']['means'][k] for k in ['vary','same','difference','vary_both','vary_farther','AB_vary_both','AC_vary_both']})
 markwrite('private_spectrum.npz',dict(dist=np.asarray(rawmeans)))
 commit('spectrum8r2.json',dict(program=digest(Path(__file__)),input=digest(D/'selection8.json'),protocol=digest(D/'spectrum8.md'),
       elapsed_excluded=True,private=digest(D/'private_spectrum.npz'),results=export))
 print('[DONE]',round(time.monotonic()-t0,2))
if __name__=='__main__':run()

