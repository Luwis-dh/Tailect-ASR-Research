"""Construct reproducible multi-context tasks without using the evaluation questions.

Two pools of real examples. A whole short recording is eligible if a longer utterance
has that substring. An independent crop may have many different full-length queries.
Some source speakers are unlabeled. Keep their tasks explicit and never count them as
verified transfers. Only the approved clean training rows feed this sampler.
"""
from metatrain8 import *
from concurrent.futures import ThreadPoolExecutor
def out(name):return C/f'dialogue8.{name}.pt'
def build(name):
 tic=time.time()
 torch.set_num_threads(2)
 g,x=fitdata(name);a=anchors(name)
 d=load(outpath(name,90000,817),mmap=True)
 # Whole short demonstrations exclude calls. Prompt recordings still count as weak labels.
 whole=defaultdict(list)
 for i,r in enumerate(g):
  w=r['ref']
  if not 1<=len(w)<=8 or not re.fullmatch('[一-鿿]+',w) or r['kind']=='phone' or len(x[i])>128:continue
  whole[w].append(i)
 clips=defaultdict(list)
 for j,(i,r,k,t,w,_) in enumerate(d['plan']):clips[w].append((i,j))
 idx=set(whole)|set(clips)
 # Rows can match more than one candidate sequence. Exclude the unambiguous other positives later.
 lookup=defaultdict(list)
 for k,r in enumerate(g):
  if r['kind']=='word' or r['group'] is None:continue
  t=r['ref'];p=a['pos'][k]
  if len(t)<3 or not p:continue
  for j in range(len(t)):
   for n in range(1,min(8,len(t)-1,len(t)-j)+1):
    w=t[j:j+n]
    if w in idx and (n>1 or len(t)>=4) and p[j+n-1]-p[j] < min(n*7,26):
     lookup[w].append((k,j))
 def valid(i,k):
  a,b=g[i],g[k]
  return a['ref']!=b['ref'] and a['sha']!=b['sha'] and a['group']!=b['group']
 rng=random.Random(82084);order=[];cnt=Counter();qq=Counter();bylen=Counter()
 supports=[];tasks=defaultdict(list)
 # task tuples (source row, crop id or negative index -1-i_whole, [(query row, character index)...])
 for w in sorted(idx & set(lookup)):
  vv=lookup[w];rng.shuffle(vv)
  selected=whole.get(w,[])[:];rng.shuffle(selected)
  for i,j in ([(t,-1) for t in selected[:10]]+clips.get(w,[])):
   options=[(k,t) for k,t in vv if valid(i,k)][:96]
   if not options:continue
   full=j<0
   if full:
    j=-1-len(supports);supports.append(i)
   tasks[w].append((i,j,options))
   typ=('full' if full else 'crop')+('.unknown' if g[i]['group'] is None else '.different')
   cnt[typ]+=1;qq[typ]+=len(options)
   bylen[(typ,len(w))]+=1
 print('[TASKS]',len(tasks),cnt,'possible',qq,'bylen',sorted(bylen.items()),round(time.time()-tic,2))
 print('[SOURCES]',len(supports),Counter(g[i]['kind'] for i in supports))
 def feature(i):
  y=engine.read_audio(g[i]['audio']);l,r=span(y,x[i])
  return resample(x[i][l:r],16)
 with ThreadPoolExecutor(3) as pool:values=torch.stack(list(pool.map(feature,supports))).half()
 print('[FEATURES]',values.shape,round(time.time()-tic,2))
 save(dict(tasks=dict(tasks),supports=supports,values=values,base=name,checksum=digest(D/(name+'.pt')),tally=dict(cnt)),out(name))
if __name__=='__main__':build(sys.argv[1])
