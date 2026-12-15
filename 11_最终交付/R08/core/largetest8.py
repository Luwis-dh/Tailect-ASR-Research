"""Old panels only. Report order flips, correct changes, and risks when an LM votes.
Oracle pair questions over nine historical examples are NOT an automatic system."""
import json,sys
from lingotest8 import openrule,sha_file,ROOT,load_cache,select,values,source,wordlist,clamp,L,permitted,rewrite,normalize,np,average_precision_score,roc_auc_score
from large8 import STUDY
def features(z):
 a,b,p,u,v,low,cost,n,first,g,h,j,k,prior=z['ext']
 # g,j positive for the new spelling vs old. h,k positive for new vs abstention.
 return [a,b,(a+b)/2,min(a,b),g,j,(g+j)/2,min(g,j),min(g,h,j,k),p,u,v,p-prior,values(z,'manual'),z['ll'],z['txt']]
def grade(z,name):
 f=values(z,'manual')
 if name=='original' or 'ext' not in z:return f
 a,b,p,u,v,low,cost,n,first,g,h,j,k,prior=z['ext']
 agree=min(g,h,j,k)
 lo=min(g,j);hi=max(g,j)
 if name=='likelihood':return f+.16*clamp(p,-7.,7.)
 if name=='relative':return f+.16*clamp(p-prior,-7.,7.)
 if name=='forced':return f+.20*clamp((a+b)/2,-5.,5.)
 if name=='blank':return f+.20*clamp((g+j)/2,-5.,5.)
 if name=='both':return f+.24*clamp(agree,-5.,5.)
 if name=='veto':return f if hi>=-1.5 or max(h-g,k-j)<0 else min(-3.,f)
 if name=='rescue':
  score=f+.22*clamp((g+j)/2,-5.,5.)+.10*clamp(p,-6.,6.)
  if z['anchor']>=.51 and z['ll']>=-4.5 and z['txt']>-.5 and agree>1.:return max(score,-.38+.12*clamp(agree,1.,4.))
  return score
 raise ValueError(name)
def stats(pool):
 if not pool:return {}
 x=np.array([p[1] for p in pool]);y=np.array([p[0] for p in pool],bool)
 keys=['a','b','avg','min','ab','ba','blank','stable','over_c','lm','body','suffix','minus_prior','manual','ll','txt']
 assert x.shape==(len(y),len(keys))
 out={'n':len(y),'positive':int(y.sum())}
 for kind,(a,b) in {'forced':(x[:,0],x[:,1]),'blank':(x[:,4],x[:,5])}.items():
  m=(a>0)^(b>0);both=(a>0)&(b>0)
  out[kind]={'flip':int(m.sum()),'flip_true':int((m&y).sum()),'choose_new':int(both.sum()),'true_new':int((both&y).sum())}
 out['over_c']=int((x[:,8]>0).sum());out['true_c']=int(((x[:,8]>0)&y).sum())
 if y.max()!=y.min():
  out['ap']={k:round(float(average_precision_score(y,v)),5) for k,v in zip(keys,x.T,strict=True)}
  out['auc']={k:round(float(roc_auc_score(y,v)),5) for k,v in zip(keys,x.T,strict=True)}
 return out
def test(scale,label):
 fname=ROOT/'training'/('large8.'+str(scale)+'.'+label+'.npz')
 m=np.load(fname)
 assert m['code'].item()==sha_file(ROOT/'core/large8.py')
 old=ROOT/'training'/('lingo8.'+label+'.npz')
 assert m['derived'].item()==sha_file(old)
 prev=np.load(old);x=m['values']
 assert np.all(prev['values'][:,0]==x[:,0])
 result={'sha':sha_file(fname),'rev':str(m['rev']),'all':len(x),'visited':int(x[:,0].sum())}
 for key in ['tally','control']:
  if not len(m[key]):continue
  for arity in [2,3]:
   t=m[key][m[key][:,0]==arity]
   result[key+str(arity)]={'n':len(t),'outside':int((t[:,1]==0).sum()),'distribution':np.bincount(t[:,1].astype(int),minlength=arity+1).tolist(),'mean_mass':float(t[:,3].mean()),'under_half':int((t[:,3]<.5).sum())}
 if label=='meaning':
  result['solo']={k:np.round(v.astype(float),4).tolist() for k,v in zip(STUDY,m['study'],strict=True)}
  result['batch']={k:np.round(v.astype(float),4).tolist() for k,v in zip(STUDY,m['batch'],strict=True)}
  return result
 rows=load_cache('v51','before','normal',label,openrule('editB'));w=wordlist(label);ref=source(label)[1]
 pool=[];at=0
 for i,(r,record) in enumerate(zip(rows,ref,strict=True)):
  assert r['id']==record['id'] and m['offsets'][i]==at
  base=normalize(''.join(q['original'] for q in r['parts']));t=record['ref']
  for part in r['parts']:
   for z in part['offers']:
    covered,*v=x[at].tolist();at+=1
    if 'll' not in z:assert not covered;continue
    z['permitted']=permitted(z,part,w)
    if not covered:continue
    z['ext']=v
    if not z['permitted']:continue
    hyp=normalize(''.join(q['original'] if q is not part else rewrite(part['original'],part['raw'],z) for q in r['parts']))
    good=z['word'] in t and z['word'] not in base and z['word'] in hyp and L.distance(hyp,t)<L.distance(base,t)
    pool.append([good,features(z),z['old']!='',z['anchor']>=.51])
 assert at==len(x)
 result['eligible']=stats(pool);result['substitutions']=stats([p for p in pool if p[2]]);result['anchored']=stats([p for p in pool if p[3]])
 print('[EVIDENCE]',scale,label,result['eligible'])
 result['metrics']={}
 for style in ['original','likelihood','relative','forced','blank','both','veto','rescue']:
  for r in rows:
   for part in r['parts']:
    for z in part['offers']:
     if 'll' in z:z['decision']=grade(z,style)
  for threshold in [-.75,-.50,-.25,0.,.25,.50]:
   c=select(rows,w,ref,style,threshold);result['metrics'][style+str(threshold)]=c
   if threshold==-.5:print('[COMBINE]',scale,label,style,[c.get(k,0) for k in ['good','types','gain','fp','lost','delta','worse']])
 return result
if __name__=='__main__':
 scale=int(sys.argv[1]);out={q:test(scale,q) for q in ['meaning','cold','proxy']}
 with open(ROOT/'logs'/('large8.'+str(scale)+'.json'),'x') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)
