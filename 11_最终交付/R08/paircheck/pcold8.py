"""Freeze pair assignment using legacy demonstration features only. Queries supply eligibility, never scores."""
from pcbase8 import *
from pcselect8 import clash
def old(label):
 assert label in ('proxy','cold')
 b=jsondata(f'banks/{label}.json')['config']
 assert b['factory']==(label=='cold')
 supplied=[r['word'] for r in b['entries']]
 x=(jsondata('models/factory8.json') if label=='cold' else [])+b['entries']
 assert len({v['word'] for v in x})==len(x)
 by={v['word']:v for v in x};w=sorted(by)
 assert len(w)==({'proxy':112,'cold':74}[label])
 g=rows('sets/practice.jsonl' if label=='proxy' else '../R07/panel/cold.gold.jsonl')
 assert len(g)==({'proxy':615,'cold':250}[label])
 teacher=rows('sets/mine.jsonl' if label=='proxy' else '../R07/panel/cold.refs.jsonl')
 src={t['word']:t for t in teacher}
 assert sorted(supplied)==sorted(src)
 # The legacy enrollment checksum is rechecked over each acoustic key.
 v=[];d=[]
 for word in w:
  t=by[word]
  assert t['fmt8']=='R08-Q-'+HSHA[:20]+'-L16' and t['digest8']==hashlib.sha256((t['fmt8']+'|'+word+'|'+t['sound8']).encode()).hexdigest()
  v.append(np.frombuffer(base64.b64decode(t['sound8'],validate=True),dtype='<f2').reshape(16,384))
  l,r=t['span'];d.append(float(r-l))
 x=np.stack(v).astype(np.float64)
 assert np.isfinite(x).all() and min(d)>0
 x-=x.mean((0,1),keepdims=True)
 x/=np.linalg.norm(x,axis=2,keepdims=True).clip(min=.0001)
 y=x.reshape(len(w),-1)
 return g,w,src,np.array(d),y@y.T/16
def build(label):
 g,w,src,d,m=old(label)
 def teacher(j):
  if label=='proxy':return src[w[j]]['form']
  return w[j] in src
 q=[[t for t,z in enumerate(g) if w[j] in z['ref'] and z.get('known',True)] for j in range(len(w))]
 def allowed(v,ws):
  z=g[v];t=z['ref']
  if any(w[j] in t for j in ws[1:]):return False
  if label=='proxy':
   if any(src[w[j]]['group']==z['group'] or clash(src[w[j]]['ref'],t) for j in ws):return False
  return True
 def eligible(i,rest):
  return [v for v in q[i] if allowed(v,[i,*rest])]
 def inside(i,j):
  return len(w[i])==len(w[j]) and i!=j
 triples=[];pairs=[];matched=[];allpairs=[]
 def tri(i,S):
  # Select without query access. Prefer largest contrast under similar durations.
  opt=[]
  for j,k in itertools.permutations(S,2):
   if m[i,j]<=m[i,k]:continue
   if max(d[j],d[k])>min(d[j],d[k])*1.20:continue
   if teacher(j)!=teacher(k):continue
   cost=m[i,j]-m[i,k]-.30*abs(math.log(d[j]/d[k]))
   opt.append((-cost,horder(i,j,k),j,k))
  return min(opt)[-2:] if opt else None
 for i,a in enumerate(w):
  S=[j for j in range(len(w)) if inside(i,j) and max(d[i],d[j])<=1.35*min(d[i],d[j]) and teacher(i)==teacher(j)]
  for mode,pool in [('all',S),('disjoint',[j for j in S if set(a).isdisjoint(w[j])])]:
   alt=tri(i,pool)
   if not alt:continue
   b,c=alt;qs=eligible(i,[b,c]);qb=eligible(b,[i,c]);qc=eligible(c,[i,b])
   row=dict(mode=mode,a=i,b=b,c=c,qa=qs,qb=qb,qc=qc,sim=[float(m[i,j]) for j in (b,c)],
      duration=[float(d[j]) for j in (i,b,c)],matched=teacher(i)==teacher(b)==teacher(c),custom=a in src,
      sameAB=sum(s==t for s,t in zip(w[i],w[b])),sameAC=sum(s==t for s,t in zip(w[i],w[c])))
   if mode=='all':triples.append(row)
   else:matched.append(row)
  for j in range(i+1,len(w)):
   if not inside(i,j) or sum(u!=v for u,v in zip(a,w[j]))!=1:continue
   qa=eligible(i,[j]);qb=eligible(j,[i])
   row=dict(a=i,b=j,qa=qa,qb=qb,sim=float(m[i,j]),duration=[float(d[t]) for t in (i,j)],
      checked=bool(teacher(i)==teacher(j) and max(d[j],d[i])<=1.35*min(d[i],d[j])))
   allpairs.append(row)
   if qa and qb:pairs.append(row)
 out=dict(triples=triples,matched=matched,minimal=allpairs)
 def summarize(k,rows):
  tri=k!='minimal';usable=[x for x in rows if x['qa'] and (tri or x['qb'])]
  v=dict(candidates=len(rows),n=len(usable),paired=sum(bool(x['qb']) for x in usable),
     qA=sum(len(x['qa']) for x in usable),qB=sum(len(x['qb']) for x in usable),
     words=len({x[j] for x in usable for j in (['a','b','c'] if tri else ['a','b'])}),
     uniqueQ=len({t for x in usable for j in ('qa','qb') for t in x[j]}),
     design='duration_speaker_known' if label=='proxy' else 'duration_speaker_unknown')
  if tri and usable:
   v.update(shared_near=sum(x['sameAB']>0 for x in usable),shared_far=sum(x['sameAC']>0 for x in usable),
            custom=sum(x['custom'] for x in usable),nearsim=stats([x['sim'][0] for x in usable]),
            farsim=stats([x['sim'][1] for x in usable]),reldur=stats([abs(math.log(x['duration'][1]/x['duration'][2])) for x in usable]))
  if not tri:v['eligible_same']=sum(x['checked'] for x in usable)
  return v
 return out,{k:summarize(k,u) for k,u in out.items()}
def main():
 details={};summaries={}
 for label in ['proxy','cold']:
  details[label],summaries[label]=build(label)
  print('[PACK]',label,{k:[x['candidates'],x['n'],x['paired'],x['words']] for k,x in summaries[label].items()})
 commit('private_old.json',details)
 commit('oldplan8.json',dict(sha=digest(D/'private_old.json'),scope=summaries,
   sources={k:digest(D/k) for k in ['pcbase8.py','pcselect8.py','pcold8.py','protocol8.md']}))
if __name__=='__main__':main()

