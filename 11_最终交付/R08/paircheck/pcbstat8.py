"""Evaluate independent background adjustments. The score offsets never depend on a challenge label."""
from pcbase8 import *
from pcstats8 import met,meta,summaries
from pcscore8 import ready
from pcold8 import old
def coeff(v):
 mu,high=np.quantile(v,[.5,.95],axis=0)
 return dict(raw=(mu*0,mu*0+1),median=(mu,mu*0+1),p95=(high,mu*0+1),scale=(mu,np.maximum(high-mu,.25)))
def pv(mode):
 path=D/('private_bg_'+mode+'.npz')
 lock=json.loads((D/('bg_'+mode+'.json')).read_text())
 assert digest(path)==lock['sha']
 f=np.load(path,allow_pickle=False)
 assert f['score'].shape==f['y'].shape
 return f['score'].astype(float),f['y']
def independence(a):
 v=a.ravel();s=np.sort(v)
 hit=float((v>0).mean());n=len(v)
 left=np.searchsorted(s,-v,'left');right=np.searchsorted(s,-v,'right')
 pairwise=float((((n-left)+(n-right))*.5/n).mean())
 observed=met(a)
 return dict(single=hit,both_actual=float(observed['both'].mean()),both_ind=hit**2,
             paired_actual=float(observed['paired'].mean()),paired_ind=pairwise)
def corr(x,y):
 return round(float(np.corrcoef(np.ravel(x),np.ravel(y))[0,1]),7)
def by_trial(mode):
 plans=ready();g,_=train();features=np.load(D/('private_'+mode+'.npz'),allow_pickle=False)
 m=features['matrix'].astype(float)
 rows=features['row'];col=features['comp']
 assert m.shape==(1414,2,2,2)
 v,y=pv(mode)
 index=[]
 off=0
 for x in plans:
  n=len(x['words'])
  for k in range(1,n):index.append([[off,off+k],[off+n,off+n+k]])
  off+=2*n
 assert off==v.shape[1]
 I=np.array(index)
 adj=coeff(v)
 # split by donor group, rather than reusing a voice in both halves
 assert len(v)==120
 check=[coeff(v[:60]),coeff(v[60:])]
 items=np.array(plans,dtype=object)[rows]
 lex,stem,group,aux=meta(plans,items,g)
 tables={}
 for key,mask in [('lex',lex),('near',~lex&(col==1)),('far',~lex&(col==2))]:
  metric={};reliab={};m0=None
  arr=m[mask]
  for label,(offset,scale) in adj.items():
   ix=I[mask]
   z=(arr-offset[ix][:,:,None,:])/scale[ix][:,:,None,:]
   diff=z[:,:,:,0]-z[:,:,:,1];diff[:,:,1]*=-1
   stats1=met(diff)
   if label=='raw':
    m0=stats1
    assert np.max(np.abs(diff-features['whole'][mask,:,0,:]))<1.e-5
    base=independence(diff)
   if label in ('median','p95'):
    assert np.allclose(stats1['paired'],m0['paired'])
    medians=[]
    for block in check:
     u=block[label][0][ix]
     medians.append(u[:,:,0]-u[:,:,1])
    ratio=offset[ix][:,:,0]-offset[ix][:,:,1]
    # Mean pairwise preference towards A, averaged across the two query recordings.
    choice=.5*((arr[:,:,0,0]-arr[:,:,0,1])+(arr[:,:,1,0]-arr[:,:,1,1]))
    reliab[label]=dict(split=corr(*medians),bias=corr(choice,ratio),
                  preference_sd=round(float(choice.std()),7),adjustment_sd=round(float(ratio.std()),7))
   for k in ['hit','both','paired','margin','reverse']:
    metric[label+'_'+k]=stats1[k]
    if label!='raw':metric[label+'_delta_'+k]=stats1[k]-m0[k]
  positive=y[:,I[mask]].any((0,2,3))
  sel=dict(all=np.ones(len(arr),bool),clean=~positive)
  result=summaries(sel,metric,stem[mask],group[mask])
  tables[key]=dict(independence=base,consistency=reliab,tables=result)
  t=result['all']['means'];print('[RESULT]',mode,key,{k:t[k] for k in ['raw_both','median_both','p95_both','scale_both']},base,reliab)
 return tables
def ap8(y,s):
 v=y.ravel();z=s.ravel()
 order=np.argsort(-z,kind='stable');a=z[order];r=v[order]
 end=np.where(np.r_[a[:-1]!=a[1:],True])[0]
 tp=np.cumsum(r)[end];add=np.diff(np.r_[0,tp])
 return float(np.sum(tp/(end+1)*add)/v.sum())
def previous():
 x,y=pv('old');off=0
 table={}
 for label in ['proxy','cold']:
  g,w,src,d,m=old(label);n=len(w)
  bank=R/'training/heard01'/label/'gridB.npz'
  a=np.load(bank,allow_pickle=False)
  assert a['qid'].tolist()==[str(t['id']) for t in g] and a['rid'].tolist()==w
  truth=np.array([[u in r['ref'] for u in w] for r in g])
  ref=np.array([u in src for u in w])
  result={}
  for cond,(k,v) in coeff(x[:,off:off+n]).items():
   s=(a['score']-k)/v
   best=(s==s.max(1,keepdims=True));best=best&(best.sum(1)[:,None]==1)
   result[cond]=dict(ap=round(ap8(truth,s),7),top=int((truth&best).sum()),
       top_custom=int((truth&best&ref).sum()),custom=int((truth&ref).sum()),n=int(truth.sum()))
  off+=n;table[label]=dict(inputs=digest(bank),scores=result)
  print('[LEGACY]',label,result)
 assert off==x.shape[1]
 return table
def main(mode):
 assert digest(D/'bias8.md')=='8b2a873c873f2f96d5184d1a5462562d6ae357fbdb571266b57467a97cfc4e5a'
 assert mode in ('old','inside','cut','trim')
 out=previous() if mode=='old' else by_trial(mode)
 commit('bias_'+mode+'.json',dict(mode=mode,result=out,code=digest(Path(__file__)),background=digest(D/('bg_'+mode+'.json'))))
if __name__=='__main__':
 for md in sys.argv[1:]:main(md)

