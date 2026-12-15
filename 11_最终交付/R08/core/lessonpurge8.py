"""Second audit of decision training. Disjoint query texts include the full origin of a crop.
For the final variants also filter out all high-similarity normalized strings on either side.
The upstream tapes, model, and choice of competing offers are fixed before this split.
Do not interpret this as an end-to-end model holdout.
"""
from lessoncheck8 import *
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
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
  base=x[te,-1]-1.45-(f[te,6]==1)*1.2
  info['hand']=dict(ap=round(float(average_precision_score(f[te,0],base)),6),points=[[c,int((base>=c).sum()),int(((base>=c)&(f[te,0]==1)).sum())] for c in [-1.,-.5,0.]])
  for h,key in [(0,'edit'),(2,'term')]:
   y=f[:,h].astype(bool);tree,clf=fit8(x,f,tr,80486,y)
   p=clf.predict_proba(x[te])[:,1];t=y[te]
   info[key]=dict(ap=round(float(average_precision_score(t,p)),6),loss=round(float(log_loss(t,p)),6),
    predicted=float(p.sum()),points=[[c,int((p>=c).sum()),int(((p>=c)&t).sum())] for c in [.1,.3,.5,.7,.9]])
  print('[TEACH8]',name,int(tr.sum()),int(te.sum()),int(f[te,0].sum()),info['edit']['ap'],info['edit']['points'][2],info['term']['ap'])
 # A second split has a stronger support and speaker holdout. Exclude the scored term
 # from other training targets and the supervised slot's raw reference and source.
 ids={v:grouping(v,3) for v in set(gp)|set(gs)};qg=np.array([ids[v] for v in gp]);sg=np.array([ids[v] for v in gs])
 held=(qg==0)&(sg==0)&(gp!=gs)&(gp!='None')&(gs!='None')&(gp!='')&(gs!='')
 main=(qg!=0)&(sg!=0)
 # Test words are distinct as scored candidate types in the two partitions.
 unique=sorted(set(word[held]));cold={w for w in unique if grouping(w,2)==0 and len(w)>=2}
 masked=np.isin(word,list(cold))
 def contains(s):
  return any(s[i:i+n] in cold for n in lengths for i in range(len(s)-n+1))
 lengths=sorted(set(map(len,cold)))
 flags={t:contains(t) for t in set(texts)|set(demo)}
 disjoint=np.array([not flags[s] and not flags[t] for s,t in zip(texts,demo,strict=True)])
 assert not any(flags[s] for s in texts[main&disjoint&~masked]) and not (main&held).any()
 test=held&masked
 def purge(name,test,main):
  bank=np.unique(np.r_[demo[test],texts[test]]).tolist()
  known=np.unique(np.r_[demo[main],texts[main]]).tolist()
  assert bank and known
  near=set(bank)
  for i in range(0,len(known),256):
   scores=process.cdist(known[i:i+256],bank,scorer=Levenshtein.normalized_similarity,score_cutoff=.70,workers=1)
   near.update(known[j+i] for j in np.flatnonzero(scores.max(1)>0))
  base=main&~masked&disjoint
  clean=base&~np.isin(texts,bank)&~np.isin(demo,bank)
  far=base&~np.isin(texts,list(near))&~np.isin(demo,list(near))
  a=len(set(bank)&set(known))
  info=dict(cold=len(cold),test_scripts=len(bank),seen_scripts=len(known),same=a,near=len(near-set(bank)),before=int(base.sum()),after_exact=int(clean.sum()),after_near=int(far.sum()))
  print('[PURGE]',name,info)
  compare(name+'_exact',clean,test,info)
  compare(name+'_distant',far,test,info)
  for c in ['exact','distant']:
   rep=log['sets'][name+'_'+c]['overlap']
   assert all(k['shared']==0 for k in rep.values())
  return far
 # Use a permissive control excluding all other candidate slots involving the same query
 # and any occurrence of its source waveform as a demonstration. Match by slot count too.
 both=np.r_[wave[test],support[test]]
 ctrl=~np.isin(wave,both)&~np.isin(support,both)
 compare('control',ctrl,test)
 far=purge('both_ends',test,main)
 rng=np.random.default_rng(87876)
 for rep in range(3):
  sample=np.zeros_like(far);sample[rng.choice(np.flatnonzero(ctrl),far.sum(),replace=False)]=True
  compare('control_equal'+str(rep),sample,test)
 # Additionally hold out whole episodes and their entire competing bank as a version.
 # Same word in an unrelated auxiliary slot may still have been a competitor before purge.
 fold=(ix//128)%2==1
 final=purge('plus_episodes',test&fold,main&~fold)
 assert not set(ix[test&fold]//128)&set(ix[final]//128)
 with open(BASE/'logs/lessonpurge8.json','x') as fp:json.dump(log,fp,allow_nan=False,indent=1)
if __name__=='__main__':study(8192)
