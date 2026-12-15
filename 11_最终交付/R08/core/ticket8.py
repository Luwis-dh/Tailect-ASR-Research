"""Structured ASR teaching trials. Never sample from a challenge or the original test partition."""
from dialogue8 import *
from word8 import flat
TSEED=85923
def planpath(n):return C/f'tickets8.{n}.pt'
def labels(w,a,b,r):
 text=r['text'];s,ch=flat(text)
 if r['ref']==s and s[a:b]==w and all(ch[k]+1==ch[k+1] for k in range(a,b-1)):
  return ch[a],ch[b-1]+1
 return None
def plan(n):
 assert n%128==0
 base='hearB';g,x=fitdata(base);align=anchors(base)['pos']
 z=load(out(base),mmap=True)
 d=z['tasks'];rng=random.Random(TSEED)
 full=[];mixed=[];phrases=[]
 for w,examples in sorted(d.items()):
  if len(w)<2:continue
  phrases.append(w)
  for i,j,opts in examples:
   (full if j<0 else mixed).append((w,i,j,opts))
 print('[POOL]',len(d),len(full),len(mixed))
 # Select distinct short/medium queries. No repeated cycles in the first n episodes.
 def generate(pool,max_options):
  ls=[]
  for w,i,j,items in pool:
   v=items[:];rng.shuffle(v)
   for k,t in v[:max_options]:
    a=g[k];s=a['ref']
    if a['group'] is None or a['kind']=='phone' or not 5<=len(s)<=33 or len(x[k])>129 or s.count(w)!=1:continue
    p=labels(w,t,t+len(w),a)
    if not p:continue
    l,r=p;center=(align[k][t]+align[k][t+len(w)-1])//2
    assert g[i]['group']!=a['group'] and a['text'][l:r]==w
    ls.append((i,j,w,k,center,l,r))
  rng.shuffle(ls);return ls
 u,v=generate(full,24),generate(mixed,3);print('[OPTIONS]',len(u),len(v))
 used=set();tickets=[];by=Counter();fqa=Counter()
 for _ in range(n):
  p=u if rng.random()<.36 else v
  for ar in (p,v if p is u else u):
   while ar:
    a=ar.pop();i,j,w,k,_,_,_=a
    if k in used or fqa[w]>=14:continue
    used.add(k);tickets.append(a);fqa[w]+=1
    break
   else:continue
   break
 assert len(tickets)==n
 # Batches each form an independent dictionary. Keep at most one support per class.
 rows=[];context=[];n_syn=0;no=0;cnt=Counter()
 for step in range(0,n,128):
  group=tickets[step:step+128];bank={}
  for j,rec in enumerate(group):
   i,ref,w,k,t,l,r=rec
   if w in bank or rng.random()<.24:continue
   bank[w]=(i,ref)
  while len(bank)<128:
   w=rng.choice(phrases);i,ref,opts=rng.choice(d[w])
   bank.setdefault(w,(i,ref))
  pairs=list(bank.items());rng.shuffle(pairs)
  context.append([(w,i,r) for w,(i,r) in pairs])
  for i,ref,w,k,t,l,r in group:
   seen=w in bank and bank[w]==(i,ref)
   present=[j for j,(z,_) in enumerate(pairs) if z in g[k]['ref']]
   no+=not present;n_syn+=seen
   cnt['full_selected']+=ref<0
   cnt['known_different']+=g[i]['group'] is not None
   cnt['more']+=len(present)>1
   cnt['intended_hidden']+=not seen
   rows.append(dict(id=g[k]['id'],q=k,guided=seen,label=w,t=t,l=l,r=r,found=present,bank=step//128))
 print('[READY]',len(context),len(rows),len(fqa),n_syn,no,dict(cnt),'frames',sum(len(x[y['q']]) for y in rows))
 f=planpath(n)
 data=dict(base=base,seed=TSEED,spec=digest(D/(base+'.pt')),rows=rows,context=context)
 if f.exists():assert data==load(f)
 else:save(data,f)
 print('[OUTPUT]',f.name,digest(f))
if __name__=='__main__':
 torch.set_num_threads(2)
 plan(int(sys.argv[1]))
