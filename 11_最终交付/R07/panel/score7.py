"""Frozen R07 panel scoring. Candidate input = manifest audio + opaque IDs only."""
from pool7 import *
import score as six
# Include the previous panel metrics unchanged. Only substitute the new input folder, retaining R06/solo.json.
class InputDir:
 parent=P.parent
 def __truediv__(self,name):return D/name
# Supplementary conservative expansion, fixed before predictions. It is a textual proxy only.
PLUS={
 '今天':['今日'],'明天':['明日'],'去年':['上年'],'今年':['本年'],'认识':['结识','认得'],
 '姐姐':[r'(?<=[我你他她咱俺大亲表堂])姐(?![夫妻弟妹])'],'父亲':['爸爸','他爸','我爸','老爸'],
 '爸爸':['父亲','他爸','我爸','老爸'],'母亲':['妈妈','我妈','老妈'],'父母':['爸妈','爹妈','父亲和母亲','爸爸和妈妈','妈妈和爸爸'],
 '小孩':[r'(?<![男女])孩子','儿童'],'师傅':['师父'],'难过':['伤心'],
 '什么时候':['啥时候','何时'],'干什么':['干嘛','干啥','做什么'],'做饭':['烧饭','煮饭'],
 '打工':['务工'],'开玩笑':['说笑'],'女儿':['闺女'],
}
def assign(hyp,ws,expanded):
 # Literal overlaps follow the reference set (one 上学校 case). Never reuse positions for aliases.
 used=set();ok=set()
 for mode in range(1+int(expanded)):
  for w in sorted(ws-ok,key=lambda w:(-len(w),w)):
   if not mode and not valid(hyp,w):continue
   for x in [re.escape(w)] if not mode else PLUS.get(w,[]):
    for hit in re.finditer(x,hyp):
     span=set(range(*hit.span()))
     if not mode or not (span & used):
      used.update(span);ok.add(w);break
    if w in ok:break
 return ok
def visible(t):return {w for w in SOLO if w in t}
def possible(t):
 # Do not call a word unsupported if the reference allows a known alias.
 return {w for w in SOLO if present(t,w,True) or any(re.search(a,t) for a in PLUS.get(w,[]))}
def mk(g):
 out=[]
 for z in g:
  t=z['ref'];ws=set(z['keywords'])&SOLO
  eligible={w for w in ws if valid(t,w)}
  if 'positive' in z:assert set(z['positive'])==eligible
  target={z['target']} if z.get('target') and z.get('cohort')!='sense' else set()
  supported=possible(t)
  out.append(dict(raw=visible(t),eligible=eligible,allowed=supported,target=target-supported,specified=target))
 return out
def this(g,plan,hy):
 out=[]
 for z,r,hyp in zip(g,plan,hy,strict=True):
  gen=visible(hyp);ref=z['ref']
  thisrow=dict(
   chars=len(ref),err=L.distance(ref,hyp),literal=r['raw']&gen,
   strict=assign(hyp,r['eligible'],False),extended=assign(hyp,r['eligible'],True),
   extra=gen-r['allowed'],extra_raw=gen-r['raw'],repetitions=sum(max(0,hyp.count(w)-ref.count(w)) for w in gen),
   targeted=gen&r['target'],specified=gen&r['specified'],target_kept=int(bool(z.get('lure') and z.get('lure') in hyp)),
   target_eligible=int(bool(z.get('lure'))),sequence=sum(min(ref.count(w),hyp.count(w)) for w in r['raw']),
   ref_seq=sum(ref.count(w) for w in r['raw']),gen_seq=sum(hyp.count(w) for w in gen))
  out.append(thisrow)
 return out
def table(g,plan,b,h,ii):
 fields=['raw','eligible','target','specified']
 q=Counter(n=len(ii))
 for i in ii:
  y=plan[i];before=b[i];after=h[i]
  for n in fields:q[n+'N']+=len(y[n])
  q['absentN']+=len(SOLO-y['allowed'])
  for n in ['chars','err','repetitions','sequence','ref_seq','gen_seq','target_kept','target_eligible']:q[n]+=int(after[n])
  delta=after['err']-before['err']
  q['added_errors']+=max(0,delta);q['reduced_errors']+=max(0,-delta)
  q['worse']+=delta>0;q['better']+=delta<0
  for name in ['literal','strict','extended','extra','extra_raw','targeted','specified']:
   va,vb=after[name],before[name]
   q[name]+=len(va);q[name+'_added']+=len(va-vb);q[name+'_lost']+=len(vb-va)
  q['rows_extra']+=bool(after['extra'])
  q['rows_new_extra']+=bool(after['extra']-before['extra'])
  q['rows_clean_to_bad']+=bool(after['extra']) and not bool(before['extra'])
  q['rows_extra_removed']+=bool(before['extra']-after['extra'])
 q=dict(q)
 for n,u in [('cer','chars'),('literal','rawN'),('strict','eligibleN'),('extended','eligibleN'),('extra','absentN'),('targeted','targetN')]:
  q[n+'_rate']=ratio(q['err' if n=='cer' else n],q[u])
 return q
def perword(g,plan,b,h):
 q={w:Counter(rawN=0,eligibleN=0,targetN=0,absentN=0) for w in sorted(SOLO)}
 for i,y in enumerate(plan):
  for name in ('raw','eligible','target','specified'):
   for w in y[name]:q[w][name+'N']+=1
  for w in SOLO-y['allowed']:q[w]['absentN']+=1
  for n in ('strict','extended','literal','extra','extra_raw','targeted','specified'):
   for w in h[i][n]:q[w][n]+=1
   for w in h[i][n]-b[i][n]:q[w][n+'_added']+=1
   for w in b[i][n]-h[i][n]:q[w][n+'_lost']+=1
 return q
def stats(g,plan,b,h,base=False):
 ids=list(range(len(g)))
 dest=dict(all=table(g,plan,b,h,ids),words=perword(g,plan,b,h),changes={})
 for col in ('source','cohort','group','split','seen_learn','target'):
  by=defaultdict(list)
  for i,z in enumerate(g):
   if col in z and z[col]!=None:by[str(z[col])].append(i)
  dest[col]={k:table(g,plan,b,h,ii) for k,ii in sorted(by.items())}
 for name in ('strict','extended','literal','extra','targeted'):
  delta=[]
  for i,z in enumerate(g):
   old,new=b[i][name],h[i][name]
   if old!=new:delta.append([z['id'],sorted(new-old),sorted(old-new)])
  dest['changes'][name]=delta
 for name in ('strict','extended'):
  wc=dest['words'];r=[d[name]/d['eligibleN'] for d in wc.values() if d['eligibleN']]
  dest['all'][name+'_macro']=round(float(np.mean(r)),7) if r else None
  if base:continue
  for cohort in ['all','unseen','seen','nonmagic']:
   samples=[(i,w,g[i]['group']) for i in ids if cohort=='all' or g[i].get('cohort')==cohort for w in sorted(plan[i]['eligible'])]
   if not samples:continue
   a=[int(w in b[i][name]) for i,w,s in samples];v=[int(w in h[i][name]) for i,w,s in samples]
   for j,field in [(1,'word'),(2,'speaker_or_block')]:
    dest.setdefault('paired',{}).setdefault(cohort,{})[name+'_'+field]=bootstrap([s[j] for s in samples],a,v,np.ones(len(samples)),'micro recall')
 return dest
def result7(part,methods):
 path=D if part in ('fresh','foil') else P
 if path==D:
  if (D/'lock7.sha256').exists():
   for line in (D/'lock7.sha256').read_text().splitlines():
    d,p=line.split('  ',1);assert sha(Path(p))==d,p
  six.P=InputDir()
 else:six.P=P
 six.SKIP.setdefault(part,set())
 out=six.result(part,methods)
 g=rows(path/(part+'.gold.jsonl'))
 ids=[z['id'] for z in g]
 plan=mk(g);base=None
 for method in methods:
  k,f=method.split('=',1);t=rows(Path(f));mapping={z['id']:norm(z['text']) for z in t}
  assert set(ids)==set(mapping) and len(mapping)==len(t)==len(ids)
  hy=[mapping[i] for i in ids]
  cur=this(g,plan,hy)
  if base is None:base=cur
  item=out['models'][k]
  s=item['scan64']=stats(g,plan,base,cur,base is cur)
  z=s['all']
  assert z['eligibleN']==item['keyword']['solo']['n']
  print('[scan64]',k,'literal',z['literal'],z['rawN'],'strict',z['strict'],z['eligibleN'],'expanded',z['extended'],'gain/loss',z['extended_added'],z['extended_lost'],'extra',z['extra'],z['extra_added'],z['extra_lost'],'target',z['targeted'],z['targetN'],'char+/-',z['added_errors'],z['reduced_errors'])
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('part',choices=['fresh','foil','reserve','transfer','general','lock','dev']);p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args()
 out=result7(a.part,a.methods)
 with a.out.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)
 print('[DONE]',sha(a.out))
