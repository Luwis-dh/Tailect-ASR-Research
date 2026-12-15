from create import *
def run():
 audio,meta,q=vocab();sp=speakers(audio,meta)
 groups=['dev','lock']
 banned=set((D/'banned.txt').read_text().split())
 allowed=set(map(int,open(D/'allowed.ids')))
 qry={g:list(map(json.loads,open(D/(g+'.queries.jsonl')))) for g in groups}
 tests=[r for g in groups for r in map(json.loads,open(D/f'{g}.gold.jsonl'))]
 testsp={sp[r['id']] for r in tests};testref=[r['ref'] for r in tests];testpcm={r['pcm'] for r in tests}
 assigned={};taken=set();summary={}
 for g in groups:
  alternate=[]
  options=defaultdict(list)
  for i in sp:
   if sp[i] in testsp or i in allowed:continue
   _,src,d,hsh,t,*_=meta[i]
   if hsh in testpcm or i in taken or not 1<=d<=12 or not 1.2<=len(t)/d<=7:continue
   ww=[w for w in banned if w in t]
   if len(ww)!=1 or t.count(ww[0])!=1:continue
   w=ww[0]
   if len(t)<=len(w):continue
   if any(w in r and (L.normalized_similarity(r,t)>=.75 or len(t)>=5 and t in r) for r in testref):continue
   options[w].append((len(t),h('alt'+str(i)),i))
  for z in qry[g]:
   w=z['word']
   if not options[w]:
    alternate.append(dict(**z,mode='fallback'));continue
   _,_,i=min(options[w]);taken.add(i)
   _,src,d,hsh,t,*_=meta[i];a=t.index(w)
   alternate.append(dict(id=i,word=w,audio=audio[i],mode='sentence',seconds=d,left=a,total=len(t),speaker=h(sp[i])[:16]))
  lines(g+'.alternate.jsonl',alternate)
  ok=[z for z in alternate if z['mode']=='sentence']
  summary[g]=dict(actual=len(ok),total=len(alternate),nsp=len(set(z['speaker'] for z in ok)),median_characters=float(np.median([z['total'] for z in ok])),median_duration=float(np.median([z['seconds'] for z in ok])),sha=sha(D/(g+'.alternate.jsonl')))
  print(g,summary[g])
 dump('alternate.json',summary)
if __name__=='__main__':run()
