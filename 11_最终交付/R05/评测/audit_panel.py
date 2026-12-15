from create import *
import itertools,sys,soundfile as sf
from concurrent.futures import ThreadPoolExecutor
def load(p):return list(map(json.loads,p.open()))
def audit():
 for f,expected in json.load(open(D/'hashes.json')).items():assert sha(D/f)==expected
 audio,meta,q=vocab();sp=speakers(audio,meta)
 train=set(map(int,open(D/'allowed.ids')))
 banned=set((D/'banned.txt').read_text().splitlines())
 assert len(banned)==121
 assert not any(a in b for a in banned for b in banned if a!=b)
 assert not any(w in meta[i][4] for i in train for w in banned)
 assert train.isdisjoint(set(map(int,open(D/'held.ids'))))
 sid={i:sp.get(i) for i in train}
 parts={'train':train}
 result={'train':dict(n=len(train),source=dict(Counter(meta[i][1] for i in train)),magic_speakers=len(set(sp[i] for i in train if i in sp)))}
 for g in ['dev','lock']:
  rows=load(D/f'{g}.gold.jsonl')
  inputs=load(D/f'{g}.inputs.jsonl')
  queries=load(D/f'{g}.queries.jsonl')
  terms={x['word'] for x in queries}
  assert all(q[z['word']]==z['id'] and audio[z['id']]==z['audio'] for z in queries)
  assert all(z['id']==v['id'] and z['pcm']==meta[z['id']][3] and z['ref']==meta[z['id']][4] and v['audio']==audio[z['id']] for z,v in zip(rows,inputs,strict=True))
  assert all({w for w in banned if w in z['ref']}==set(z['words'])<=terms for z in rows)
  parts[g]={z['id'] for z in rows};parts[g+'q']={z['id'] for z in queries}
  assert len(parts[g])==len(rows)==len(set(z['ref'] for z in rows))==len(set(z['pcm'] for z in rows))
  hist=Counter()
  for w in terms:
   examples=[z for z in rows if w in z['words']]
   n=len(examples)
   assert len(set(sp[z['id']] for z in examples))==n>=3
   hist[n]+=1
  idx=[meta[i][4] for i in parts[g]]
  selfsim=process.cdist(idx,idx,scorer=L.normalized_similarity,dtype=np.float32,workers=2)
  np.fill_diagonal(selfsim,0)
  result[g]=dict(seconds=round(sum(z['sec'] for z in rows),3),speaker_counts=dict(hist),multiword=sum(len(z['words'])>1 for z in rows),repeats=sum(z['ref'].count(w)>1 for z in rows for w in z['words']),within_near_pairs=int((selfsim>=.8).sum()/2),within_max=float(selfsim.max()))
 compared={}
 for a,b in itertools.combinations(parts,2):
  aa=parts[a];bb=parts[b]
  assert aa.isdisjoint(bb)
  values={}
  for k in ('sp','pcm','text'):
   def keys(ids):
    if k=='sp':return {sp[i] for i in ids if i in sp}
    return {meta[i][3 if k=='pcm' else 4] for i in ids}
   values[k]=len(keys(aa)&keys(bb))
  if a in ('train','dev') and b in ('dev','lock'):
   aa=[meta[i][4] for i in aa];bb=[meta[i][4] for i in bb]
   near=[]
   for j in range(0,len(bb),100):
    t=process.cdist(bb[j:j+100],aa,scorer=L.normalized_similarity,workers=3,dtype=np.float32)
    near.extend(t.max(1).tolist())
   values['near80']=sum(z>=.8 for z in near)
   values['max']=max(near)
  compared[a+'_'+b]=values
 result['cross']=compared
 print('[SCRIPT]',result,flush=True)
 # Robustness check against same-length scalar-gain duplicates. Compressed fingerprint on frame RMS, candidate verification on original waveform.
 ids0={i:k for k,s in parts.items() for i in s}
 ab=[i for i in ids0 if ids0[i]!='train'];lens={round(meta[i][2]*16000) for i in ab}
 relevant=[i for i in ids0 if round(meta[i][2]*16000) in lens]
 def fingerprint(i):
  x,s=sf.read(audio[i],dtype='float32');assert x.ndim==1 and s==16000
  if ids0[i]!='train':
   pcm=hashlib.sha256(str((s,(len(x),1))).encode()+x.tobytes()).hexdigest()
   assert pcm==meta[i][3],(i,'pcm')
  d=len(x);w=d//64
  e=np.linalg.norm(x[:w*64].reshape(64,w),axis=-1);e=e-e.mean()
  return i,d,e/(np.linalg.norm(e)+1.e-8)
 group=defaultdict(list)
 with ThreadPoolExecutor(3) as pool:
  for j,(i,d,e) in enumerate(pool.map(fingerprint,relevant)):
   group[d].append((i,e))
   if j%10000==0:print('[WAVE]',j,len(relevant),flush=True)
 number=0;check=0;matches=[]
 for d,l in group.items():
  ids=np.array([z[0] for z in l]);q=np.array([ids0[i]!='train' for i in ids]);a=np.stack([z[1] for z in l])
  t=a[q]@a.T
  number+=t.size
  for k,j in zip(*np.where(t>.98)):
   i1=int(ids[q][k]);i2=int(ids[j])
   if i1==i2:continue
   check+=1
   x,y=[sf.read(audio[i],dtype='float32')[0] for i in [i1,i2]]
   rho=float(np.corrcoef(x,y)[0,1])
   if abs(rho)>=.95:matches.append((i1,i2,rho))
 result['wave']=dict(checked_files=len(relevant),comparisons_incl_self=number,checked_nonself=check,matches=len(matches))
 if matches:dump('suspects.json',matches)
 print('[WAVE_DONE]',result['wave'])
 dump('audit.json',result)
if __name__=='__main__':audit()
