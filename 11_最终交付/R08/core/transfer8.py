"""New independent episodic tasks *inside* the controlled training set.
Newly cut support strings were never target classes of the initial 90,000-crop or dynamic sampler.
This is still training. Queries may have been in the ASR and alignment training sets.
"""
from dialogue8 import *
from filter8 import blocklist,safe
from itertools import combinations
PLAN8=C/'additional8.pt'
EXAMPLES8=C/'additional8-examples.pt'
def pre(banks=216,seed=828761):
 g,x=fitdata('hearB');a=anchors('hearB');d=load(out('hearB'),mmap=True)
 assert a['digest']==d['checksum']==digest(D/'hearB.pt')
 blocked=blocklist()
 pos=a['pos'];rng=random.Random(seed)
 words=set(d['tasks'])
 orig=load(outpath('hearB',90000,817),mmap=True)
 words.update(r[4] for r in orig['plan'])
 units=defaultdict(list)
 for w,items in a['pairs'].items():
  if w in words or len(w)<2:continue
  pts=[(i,k) for i,k in items if g[i]['group'] is not None and g[i]['kind']!='phone' and
    len(x[i])<=180 and 0<pos[i][k+len(w)-1]-pos[i][k]<min(len(w)*6,18)]
  if len(pts)<2 or len({g[i]['group'] for i,k in pts})<2 or len({g[i]['ref'] for i,k in pts})<2:continue
  rng.shuffle(pts)
  ok=False
  for i,j in pts[:6]:
   for k,t in pts:
    if g[i]['group']==g[k]['group'] or g[i]['ref']==g[k]['ref'] or g[i]['sha']==g[k]['sha']:continue
    units[len(w)].append((i,j,k,t,w,0));ok=True;break
   if ok:break
 print('[NEW CLASSES]',{n:len(p) for n,p in units.items()})
 for p in units.values():rng.shuffle(p)
 short=[];whole=[]
 for w,options in d['tasks'].items():
  for i,j,choices in options:
   if j>=0:continue
   assert d['supports'][-j-1]==i
   usable=[(k,t) for k,t in choices if g[k]['kind']!='phone' and g[k]['group'] is not None and len(x[k])<=180]
   if not usable:continue
   whole.append((i,-j-1))
   rng.shuffle(usable)
   short.extend((i,j,k,t,w,1) for k,t in usable[:6])
 rng.shuffle(short);s0=len(short)
 pocket=[(i,-1) for i,v in enumerate(g) if v['kind']=='word' and len(v['ref'])<=6 and re.fullmatch('[一-鿿]+',v['ref']) and len(x[i])<=129]
 bg=[i for i,v in enumerate(g) if v['kind'] not in ('word','phone') and len(v['ref'])>=3 and len(x[i])<=148]
 assert all(safe(g[i]['ref'],blocked) for i,j in pocket)
 print('[POOL]',s0,len(pocket),len(whole),len(bg))
 ret=[];refs=[];notes=Counter();counted=Counter()
 for b in range(banks):
  # Vary the number of entries, number of target words and proportion of short templates.
  n=[64,96,128,160,192,128][b%6];aim=[24,36,42,51,30][b%5]
  full=[5,12,17,20][b%4];full=min(aim-2,full)
  bank={};src=set();src_text=set();qs={};qt=set()
  def okay(i):return i not in qs and i not in src and g[i]['ref'] not in qt and g[i]['ref'] not in src_text
  def keep(i,w,k,t,code):
   assert okay(i) and w not in bank and w in g[i]['ref'] and g[i]['kind']!='phone' and safe(w,blocked)
   if k is not None:
    assert okay(k) and w in g[k]['ref'] and g[k]['ref']!=g[i]['ref'] and g[k]['group']!=g[i]['group']
    qs[k]=(w,t);qt.add(g[k]['ref']);notes['target']+=1
    notes['trusted_pair']+=g[i]['group'] is not None
   src.add(i);src_text.add(g[i]['ref']);bank[w]=(i,code)
  while len(bank)<full:
   i,j,k,t,w,c=short.pop()
   if w in bank or not (okay(i) and okay(k)) or counted[w]>=12:continue
   keep(i,w,k,t,('whole',-j-1))
   counted[w]+=1;notes['whole_pos']+=1
  while len(bank)<aim:
   n1=rng.choice([2,2,2,2,3,3,3,4,4,5])
   i,j,k,t,w,c=units[n1].pop()
   if w in bank or not (okay(i) and okay(k)):continue
   keep(i,w,k,t,('crop',len(refs)))
   refs.append((i,j,k,t,w,0))
   notes['fresh_len'+str(n1)]+=1
  for iter8 in range(8000):
   if len(bank)>=n:break
   i,t=rng.choice(pocket if rng.random()<.58 else whole);w=g[i]['ref']
   if w in bank or not okay(i):continue
   keep(i,w,None,None,('isolated',i) if t<0 else ('whole',t))
  assert len(bank)==n
  while len(qs)<128:
   k=rng.choice(bg)
   if not okay(k):continue
   qs[k]=(None,None);qt.add(g[k]['ref'])
  assert not set(qs)&src and not qt&src_text
  wk=sorted(bank);q=list(qs);rng.shuffle(q);rng.shuffle(wk)
  y=[];pairs=[]
  for k in q:
   matches=[i for i,w in enumerate(wk) if w in g[k]['ref']]
   notes['empty']+=not matches;notes['all_events']+=len(matches);notes['pairs']+=n
   notes['incidental']+=len(matches)-int(qs[k][0] is not None)
   y.append(matches)
   target,t=qs[k]
   if target is not None:
    j=wk.index(target);assert j in matches
    pairs.append((j,(pos[k][t]+pos[k][t+len(target)-1])//2))
   else:pairs.append(None)
  ret.append(dict(rows=q,items=[bank[w] for w in wk],positive=y,loc=pairs))
 assert len({r[4] for r in refs})==len(refs)
 print('[GENERATED]',len(ret)*128,len(refs),dict(notes))
 obj=dict(spec=dict(base=a['digest'],pca=digest(D/'acoustics8.pt'),program=digest(Path(__file__)),seed=seed,
                     n=banks,stats=dict(notes)),ordinary=refs,banks=ret)
 if PLAN8.is_file():assert obj==load(PLAN8)
 else:save(obj,PLAN8)
 print('[PATH]',digest(PLAN8))
if __name__=='__main__':pre()

