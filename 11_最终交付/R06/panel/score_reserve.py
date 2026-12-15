"""Compare frozen hypotheses to the R06 panel, with pairwise block bootstrap."""
from make import *
from general import DIG,NEG
import numpy as np
import argparse
from senses import DROP,ALIAS
SKIP={'reserve':set(),'dev':{90,137,141,221,346,377,476,495,530,535},'lock':{32,325,479},'general':set(),'transfer':set()}
# Ambiguous Chinese referents on this panel. Do not conflate mother-in-law, grandmother or maternal elders.
SYN=dict(ALIAS,妻子='老婆|媳妇|太太',老婆='妻子|媳妇|太太',媳妇='老婆|妻子|太太',老公='丈夫',奶奶='祖母',爷爷='祖父',外婆='外祖母|姥姥',外公='外祖父|姥爷',晓得='知道|懂得',麻糍='麻糍|麻滋|麻糬|麻粢|麻糍粑',钞票='钞票|钱|现金',女儿='闺女',舅舅='娘舅')
SPECIAL_DROP=dict(DROP,奶奶='吃奶奶|求爷爷告奶奶',爷爷='毛爷爷|求爷爷告奶奶',姥姥='太姥姥',媳妇='儿媳妇',上学='上学期|上学习|上学历|上学的路上学',朋友='女朋友|男朋友|小朋友|朋友圈',生气='有生气|生气勃勃|没生气',高兴='不高兴',回家='回家乡',名字='签名字',手指='手指甲|手指着',头发='开头发|源头发')
SPECIAL_DROP.pop('高兴')
def norm(t):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',t) if c.isalnum())
def contains(t,w):
 return bool(re.search(('(?<!外)' if w in ('祖父','祖母') else '')+re.escape(w),t))
def present(t,w,mode=False):
 if contains(t,w):return True
 if not mode:return False
 for x in SYN.get(w,'').split('|'):
  if not x:continue
  if w=='钞票' and x=='钱':
   # "money" can be an acceptable translation. Do not automatically accept words for small change or a wallet.
   if re.search('(?<!零)钱(?!包)',t):return True
  elif contains(t,x):return True
 return False
def valid(ref,w):return not (w in SPECIAL_DROP and re.search(SPECIAL_DROP[w],ref))
def ratio(a,b):return round(float(a/b),7) if b else None
def signed(x):return int(x)
def subset(t,chars):return ''.join(c for c in t if c in chars)
def bootstrap(g,old,new,total,metric,k=4000):
 # Reuse a common index for all comparisons on each group family.
 names,ix=np.unique(g,return_inverse=True)
 if len(names)<2:return None
 a=np.bincount(ix,weights=old);b=np.bincount(ix,weights=new);q=np.bincount(ix,weights=total)
 idx=np.random.default_rng(603019).integers(0,len(names),size=(k,len(names)))
 da=(b-a)[idx].sum(1);den=q[idx].sum(1)
 v=da[den>0]/den[den>0]
 if not len(v):return None
 return dict(groups=len(names),delta=ratio((b-a).sum(),q.sum()),ci=np.round(np.quantile(v,[.025,.975]),7).tolist(),estimand=metric)
def events(g,hyp,part,words,semantic=False,skip=False):
 # Count each reference word once per sentence, as in R05.
 vals=[];ex=0;per={}
 for j,z in enumerate(g):
  ref=z['ref']
  for w in sorted(set(z['keywords'])&words):
   if semantic and (not valid(ref,w) or skip and j in SKIP[part]):ex+=1;continue
   vals.append((j,w,present(hyp[j],w,semantic)))
   a,b=per.get(w,(0,0));per[w]=(a+int(vals[-1][2]),b+1)
 n=len(vals);tp=sum(x[2] for x in vals)
 return dict(hit=tp,n=n,r=ratio(tp,n),excluded=ex,macro=round(np.mean([a/b for a,b in per.values()]),7) if per else None,words=len(per),perword=per),vals
def false_positive(g,hyp,words):
 totals=Counter()
 for i,z in enumerate(g):
  bad=[w for w in words if w in hyp[i] and not present(z['ref'],w,True)]
  totals['events']+=len(bad);totals['rows']+=bool(bad)
  for group in ('negative','foil','hard','other'):
   if z['kind']==group:
    totals[group+'_rows']+=bool(bad)
    totals[group+'_n']+=1
 return dict(totals)
def select(g):
 f={'all':lambda z:True,'natural_sources':lambda z:z['source'] in ('scene','douyin','luyin','ttrjs'),'number':lambda z:bool(subset(z['ref'],DIG)),'negation':lambda z:bool(subset(z['ref'],NEG)),'long':lambda z:z['sec']>=10,'phone':lambda z:'110' in z['source']}
 for w in ['hard','negative','foil','other']:f[w]=lambda z,w=w:z['kind']==w
 for s in ['luyin','scene','douyin','ttrjs','magic']:f[s]=lambda z,s=s:z['source']==s
 if 'exact_train' in g[0]:
  f.update(novel=lambda z:not z['exact_train'] and not z['near_learn'],same_script=lambda z:z['exact_train'],no_near=lambda z:not z['near_learn'],new_voice=lambda z:z['known'] and not z['seen_learn'])
 return {k:[i for i,z in enumerate(g) if v(z)] for k,v in f.items()}
def result(part,methods):
 summary=json.load(open(P/('summary.json' if part in ('dev','lock') else part+'.json')))
 for k in ['gold','inputs']:
  n=part+'.'+k+'.jsonl';assert sha(P/n)==summary['files'][n]
 g=rows(P/(part+'.gold.jsonl'))
 ids=[z['id'] for z in g]
 assert ids==[z['id'] for z in rows(P/(part+'.inputs.jsonl'))]
 solo=set(json.load(open(P.parent/'solo.json')))
 assert solo<=WORDS and len(solo)==64
 refs=[z['ref'] for z in g];groups=[z['group'] for z in g];lengths=np.array(list(map(len,refs)))
 sets=select(g);res=dict(part=part,files=summary['files'],models={})
 for method in methods:
  k,filename=method.split('=',1);f=Path(filename)
  assert k not in res['models']
  a=rows(f);m={z['id']:norm(z['text']) for z in a}
  assert len(m)==len(a)==len(ids) and set(m)==set(ids),(len(m),len(a),len(ids))
  hy=[m[j] for j in ids]
  err=np.array([L.distance(t,x) for t,x in zip(refs,hy)])
  if not res['models']:
   base=k;others=hy;err0=err;ev0={};res['base']=base
  rec=dict(file=sha(f),groups={},keyword={},extra_hard=false_positive(g,hy,HARD),extra121=false_positive(g,hy,WORDS))
  for name,ii in sets.items():
   if not ii:continue
   data=dict(rows=len(ii),chars=int(lengths[ii].sum()),errors=int(err[ii].sum()),cer=ratio(err[ii].sum(),lengths[ii].sum()),exact=int((err[ii]==0).sum()),blank=sum(not hy[i] for i in ii),length_spike=sum(len(hy[i])>=2*len(refs[i])+8 for i in ii),changed=sum(hy[i]!=others[i] for i in ii),better=int((err[ii]<err0[ii]).sum()),worse=int((err[ii]>err0[ii]).sum()))
   for c,allowed in [('digits',DIG),('neg',NEG)]:
    ref=[subset(refs[i],allowed) for i in ii]
    hyp=[subset(hy[i],allowed) for i in ii];prev=[subset(others[i],allowed) for i in ii]
    data[c]=dict(diff=sum(x!=t for x,t in zip(hyp,ref)),diff_vs_old=sum(x!=y for x,y in zip(hyp,prev)),lost=sum(y==t!=x for x,y,t in zip(hyp,prev,ref)),won=sum(x==t!=y for x,y,t in zip(hyp,prev,ref)))
   if k!=base and name in ('all','hard','negative','natural_sources','magic','phone'):
    data['paired']=bootstrap([groups[i] for i in ii],err0[ii],err[ii],lengths[ii],'CER')
   rec['groups'][name]=data
  for label,w,sem,skip in [('hard',HARD,True,True),('hard_literal',HARD,False,False),('solo',solo,True,False),('solo_literal',solo,False,False),('r05',WORDS,True,False),('r05_literal',WORDS,False,False)]:
   stats,ev=events(g,hy,part,w,sem,skip);rec['keyword'][label]=stats
   if k==base:ev0[label]=ev
   stats['sources']={}
   for sud,keep in [('magic',True),('nonmagic',False)]:
    ss=[z for z in ev if (g[z[0]]['source']=='magic')==keep]
    stats['sources'][sud]=[sum(z[2] for z in ss),len(ss)]
   if part=='transfer':
    for name in ['novel','same_script','no_near','new_voice']:
     ii=set(sets[name]);ss=[z for z in ev if z[0] in ii]
     stats['sources'][name]=[sum(z[2] for z in ss),len(ss)]
   if ev and k!=base:
    assert [(j,w) for j,w,b in ev]==[(j,w) for j,w,b in ev0[label]]
    b=[int(z[2]) for z in ev0[label]];c=[int(z[2]) for z in ev]
    stats.update(gain=[[ids[j],w] for (j,w,ok),prev in zip(ev,b) if ok and not prev],loss=[[ids[j],w] for (j,w,ok),prev in zip(ev,b) if prev and not ok])
    for field,names in [('word',[w for j,w,a in ev]),('speaker',[groups[j] for j,w,a in ev])]:
     stats['paired_'+field]=bootstrap(names,b,c,np.ones(len(c)),'micro recall')
  res['models'][k]=rec
  r=rec['groups']['all'];print(k,r['errors'],r['chars'],r['cer'],'better/worse',r['better'],r['worse'],'hard/solo/121',[(v['hit'],v['n']) for n,v in rec['keyword'].items() if n in ('hard','solo','r05')],'extra',rec['extra_hard']['events'])
 return res
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('part',choices=['reserve','dev','lock','general','transfer']);p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args()
 out=result(a.part,a.methods)
 with a.out.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)
 print('[DONE]',sha(a.out))
