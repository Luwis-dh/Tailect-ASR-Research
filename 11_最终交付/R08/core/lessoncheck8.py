"""Audit why edit-forest gains on internal folds do not guarantee useful edits.
Reuse training offers only. Compare a fixed held set across all training sizes.
No evaluation labels or per-participant details are exported."""
from fitforest8 import compile8,fit8,BASE,average_precision_score,log_loss,np,json,time,checksum
from pack8 import load,planpath,fitdata
from collections import Counter
import hashlib,sys,os
def grouping(x,n):
 return int.from_bytes(hashlib.sha256(('R08/check2/'+str(x)).encode()).digest()[:7],'little')%n
def describe(x,f,ix,word,m):
 return dict(slots=int(m.sum()),queries=len(np.unique(ix[m])),words=len(np.unique(word[m])),events=int(f[m,0].sum()),term=int(f[m,2].sum()))
def study(n):
 assert n==8192
 x,f,ix,trace=compile8(n)
 plan=load(planpath(16384));g,_=fitdata('hearB');assert len(plan['rows'])==16384
 rows=plan['rows'][:n];words=[];sources=[];qs=[];pos=0
 for j in range(0,n,128):
  inp=np.load(BASE/'training/gate8'/('part%05d.npz'%j))
  basis={w:k for w,k,r in plan['context'][j//128]}
  for raw,items in json.loads(inp['context'].tobytes()):
   for z in items:
    i=int(ix[pos]);pos+=1;w=z['word'];k=basis[w];q=rows[i]['q']
    assert j<=i<j+128 and g[q]['kind']!='phone' and g[q]['sha']!=g[k]['sha'] and g[q]['ref']!=g[k]['ref']
    assert (w in g[q]['ref'])==bool(f[pos-1,2])
    words.append(w);sources.append(k);qs.append(q)
 assert pos==len(x)==len(ix)
 word=np.array(words)
 # Entire banks and terms can repeat across the original validation tasks.
 def column(k,ids):return np.array([str(g[i][k]) for i in ids])
 gp=column('group',qs);gs=column('group',sources);texts=column('ref',qs);demo=column('ref',sources)
 wave=column('sha',qs);support=column('sha',sources)
 valid=(ix//128)%7==1;train=~valid
 def overlap(train,valid):
  def shared(test,fit):
   ok=np.isin(test[valid],fit)
   return dict(shared=int(ok.sum()),out_of=len(ok),events=int(f[valid,0][ok].sum()),unique=int(len(np.intersect1d(test[valid],fit))),total_unique=int(len(np.unique(test[valid]))))
  return dict(term=shared(word,word[train]),enrollment=shared(support,support[train]),query=shared(wave,wave[train]),
       query_both=shared(wave,np.r_[wave[train],support[train]]),script=shared(texts,texts[train]),script_both=shared(texts,np.r_[texts[train],demo[train]]),
       group=shared(gp,np.r_[gp[train],gs[train]]),demo_group=shared(gs,np.r_[gp[train],gs[train]]))
 log={'n':n,'sha':checksum(planpath(16384)),'all':describe(x,f,ix,word,ix>=0),'common':overlap(train,valid),'sets':{}}
 # Sizes share a single test. Holdout task IDs follow the original editC formula.
 # Extra masks are defined by IDs and speaker components, without predictions.
 def compare(name,tr,te,extra=None):
  assert not (tr&te).any()
  info=log['sets'][name]=dict(train=describe(x,f,ix,word,tr),test=describe(x,f,ix,word,te),overlap=overlap(tr,te))
  if extra:info['exclusions']=extra
  if f[te,0].sum()<10 or f[tr,0].sum()<120:return
  for h,key in [(0,'edit'),(2,'term')]:
   y=f[:,h].astype(bool);tree,clf=fit8(x,f,tr,80486,y)
   p=clf.predict_proba(x[te])[:,1];t=y[te]
   info[key]=dict(ap=round(float(average_precision_score(t,p)),6),loss=round(float(log_loss(t,p)),6),
    predicted=float(p.sum()),points=[[c,int((p>=c).sum()),int(((p>=c)&t).sum())] for c in [.1,.3,.5,.7,.9]])
  print('[TEACH8]',name,int(tr.sum()),int(te.sum()),int(f[te,0].sum()),info['edit']['ap'],info['edit']['points'][2],info['term']['ap'])
 for k in [1536,4096,8192]:compare('fixed'+str(k),train&(ix<k),valid)
 # A second split has a stronger support and speaker holdout. Exclude the scored term
 # from other training targets and the supervised slot's raw reference and source.
 ids={v:grouping(v,3) for v in set(gp)|set(gs)};qg=np.array([ids[v] for v in gp]);sg=np.array([ids[v] for v in gs])
 held=(qg==0)&(sg==0)&(gp!=gs)&(gp!='None')&(gs!='None')&(gp!='')&(gs!='')
 main=(qg!=0)&(sg!=0)
 compare('source',main,held)
 # Test words are distinct as scored candidate types in the two partitions.
 unique=sorted(set(word[held]));cold={w for w in unique if grouping(w,2)==0 and len(w)>=2}
 masked=np.isin(word,list(cold))
 def contains(s):
  return any(s[i:i+n] in cold for n in lengths for i in range(len(s)-n+1))
 lengths=sorted(set(map(len,cold)))
 flags={t:contains(t) for t in set(texts)|set(demo)}
 disjoint=np.array([not flags[s] and not flags[t] for s,t in zip(texts,demo,strict=True)])
 assert not any(flags[s] for s in texts[main&disjoint&~masked]) and not (main&held).any()
 compare('source+word',main&~masked,held&masked)
 compare('source+word+text',main&~masked&disjoint,held&masked,dict(withheld=len(cold),retained=int((main&~masked&disjoint).sum())))
 # On the SAME most strictly held events, use every other example as the permissive control.
 compare('same_test_no_group_purge',~held,held&masked)
 print('[SHARED]',log['common'])
 with open(BASE/'logs/lessoncheck8.json','x') as a:json.dump(log,a,allow_nan=False,indent=1)
if __name__=='__main__':study(8192)
