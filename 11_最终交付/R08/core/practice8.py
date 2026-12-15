"""Development transfer proxy, from historical open validation only. No gradient use.
Select one full utterance or a clip for each multi-character sequence and other utterances as queries.
"""
from native8 import *
from unicodedata import normalize
from functools import lru_cache
M=R/'sets'
def sh(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def keep(p,rows):
 b=''.join(json.dumps(z,sort_keys=True,ensure_ascii=False)+'\n' for z in rows).encode()
 if p.exists():assert p.read_bytes()==b
 else:
  with open(p,'xb') as f:f.write(b)
def ngrams(t):
 for n in range(2,6):
  for j in range(len(t)+1-n):yield t[j:j+n]
def build():
 sys.path.insert(0,str(O/'panel'))
 import capacity
 m,g,sp,_,*_=capacity.setup()
 old=rows(Q.parent/'tiantai_ready_1214/validation.jsonl')
 block=R/'panel/block197.sha256'
 assert digest(block)=='2b422361730c379078e82f290e0befc5d629826fb8cde47daa2c31af252d624b'
 forbidden=set(block.read_text().split());assert len(forbidden)==197
 allrows,_=select(['learn','augment'])
 trained=set(v['ref'] for v in allrows);pcm={v['sha'] for v in allrows}
 known=set(w for r in trained for w in ngrams(r))
 V={};hits=defaultdict(list)
 for i in sorted(sp):
  if i<capacity.offset:continue
  local=i-capacity.offset;_,s,d,p,t,*_=m[i]
  if s!='magic' or not .35<=d<=18 or len(t)<2 or len(t)>64 or p in pcm or t in trained:continue
  if any(sh(w) in forbidden for w in ngrams(normalize('NFKC',t))):continue
  if re.search('电话|号码|微信号|身份证|住址|地址|账号|联系|报警|密码|银行卡|派出所|[零〇一二三四五六七八九幺0-9]{6}',t):continue
  V[i]=dict(id='v'+str(local),audio=old[local-1]['audio'],ref=t,sec=d,group=sh(g[i])[:16])
  for w in set(ngrams(t)):
   if re.fullmatch('[一-鿿]+',w) and w not in known and w not in MASK:hits[w].append(i)
 rng=random.Random(836);items=[]
 for w,ii in sorted(hits.items()):
  if len({g[i] for i in ii})<2 or len({V[i]['ref'] for i in ii})<2:continue
  candidates=[]
  for i in ii:
   if V[i]['sec']>10:continue
   t=V[i]['ref']
   if t.count(w)!=1:continue
   other=[j for j in ii if g[i]!=g[j] and V[j]['ref']!=t and len(V[j]['ref'])>=len(w)+3]
   if not other:continue
   typ=0 if t==w else (1 if t.startswith(w) or t.endswith(w) else 2)
   candidates.append((typ,-len(other),len(t),rng.random(),i,other))
  if candidates:
   typ,k,l,_,i,other=min(candidates)
   items.append((typ,max(k,-4),rng.random(),w,i,other))
 used=set();words=set();pos=set();refs=[];hist=Counter()
 for typ,_,__,w,i,other in sorted(items):
  if len(refs)>=112:break
  if i in used|pos or any(w in x or x in w for x in words):continue
  fresh=[j for j in other if j not in used]
  if not fresh:continue
  if hist[len(w)]>=48:continue
  hist[len(w)]+=1
  t=V[i]['ref'];a=t.index(w)
  refs.append(dict(**V[i],word=w,a=a,b=a+len(w),form=typ))
  pos.update(fresh);words.add(w);used.add(i)
 assert not pos&used
 negative=sorted(set(V)-used-pos);rng.shuffle(negative)
 final=sorted(pos|set(negative[:420]));pr=[V[i] for i in final]
 print('[DEVELOPMENT]',len(V),'admissible',len(items),'terms',len(refs),'lengths',hist,'boundary',Counter(q['form'] for q in refs),'queries',len(pr),'positive',len(pos),'events',sum(w in x['ref'] for x in pr for w in words))
 assert len(refs)>20
 M.mkdir(exist_ok=True)
 keep(M/'practice.jsonl',pr);keep(M/'source.jsonl',refs)
@torch.inference_mode()
def make():
 from crop8 import charpath,bounds8,assure
 from tapes8 import getctc
 from listener8 import padint
 import io,soundfile as sf
 e=engine.Engine(Q);net,clf,chars=getctc('hearA');idx={c:k for k,c in enumerate(chars)}
 out=[];folder=C/'practice';folder.mkdir(exist_ok=True)
 for z in rows(M/'source.jsonl'):
  x=engine.read_audio(z['audio']);a,b=z['a'],z['b']
  if z['form']==0:
   out.append(z);continue
  u=encode(e.w,[x])[0];q=q8(u.cuda());xx,m=padint([q])
  with torch.autocast('cuda',dtype=torch.bfloat16):h=net(xx,m)[0]
  pos=charpath(h,clf,z['ref'],idx)
  if not pos:continue
  l,r=bounds8(pos,a,b,len(h));y=x[int(l*16000/13):round(r*16000/13)]
  if len(y)<3200:continue
  path=folder/(z['id']+'.wav');buf=io.BytesIO();sf.write(buf,y,16000,format='WAV',subtype='PCM_16');assure(path,buf.getvalue())
  t=dict(z);t['audio']=str(path);out.append(t)
 print('[CUT]',len(out));keep(M/'mine.jsonl',out)
if __name__=='__main__':
 torch.set_num_threads(2)
 if 'prepare' in sys.argv:build()
 if 'cut' in sys.argv:make()

