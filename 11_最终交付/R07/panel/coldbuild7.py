"""R07 supplemental zero-script challenge. Additional terms registered together, never chosen per query."""
from acoustic7 import *
COLD={'不认识','乌鸦','亲嘴','柚子','柳树','棚','盖子','绿豆','芋头','衬衫'}
OLD={'零钱','公公','拉肚子','肚子疼'}
ALTS={
 '不认识':'认识 认得 知道 了解 不知道 认同 不认同 不接受',
 '乌鸦':'乌云 鸭子 乌 鱼 鸡 小鸟 鸟 动物',
 '亲嘴':'亲戚 亲人 亲自 嘴巴 嘴 相亲 关系 结婚',
 '柚子':'游子 有点 油 优点 游戏 句子 儿子 孩子 水果',
 '柳树':'流失 柳 留 读书 树 流 绿色 书',
 '棚':'朋友 碰 跑步 捧 澎 平 房子 屋里',
 '盖子':'孩子 该 被子 袜子 影子 孩 男孩子',
 '绿豆':'绿茶 豆腐 豆 绿色 都 红色 旅游',
 '芋头':'鱼头 遇到 木头 石头 头 里面 后头',
 '衬衫':'身上 衣服 穿 山 上身 衣 裤子 装',
}
def oid(i):return 'train-'+str(i) if i<offset else 'validation-'+str(i-offset)
def verify(a,p):
 x,s=sf.read(a,dtype='float32',always_2d=True)
 assert s==16000 and x.shape[1]==1 and hashlib.sha256(str((s,x.shape)).encode()+x.tobytes()).hexdigest()==p
def run():
 for line in (D/'lock7.sha256').read_text().splitlines():
  d,p=line.split('  ',1);assert sha(Path(p))==d,p
 env=setup7()
 m,g,sp,learn,voice,full,tier=map(env.get,['m','g','sp','learn','voice','full','tier'])
 aud,_,_=vocab();aud.update({offset+i:r['audio'] for i,r in enumerate(rows(Path('../tiantai_ready_1214/validation.jsonl')),1)})
 frozen={z['origin'] for p in ('fresh','foil') for z in rows(D/(p+'.gold.jsonl'))}
 avoidpcm={m[i][3] for i in frozen};avoidt={m[i][4] for i in frozen};avoid=near_check(avoidt)
 nonphone={'magic','scene','luyin','douyin','ttrjs'}
 seed={r[4]:i for i,r in m.items() if r[1].startswith('yubao') and Path(aud[i]).parent.name in {'vocabulary','word'} and i not in learn and m[i][3] not in avoidpcm and r[4] in COLD|OLD}
 assert seed.keys()==COLD|OLD and all(w not in m[i][4] for w in seed for i in learn)
 banned=frozen|learn
 pool=[i for i in m if i not in banned and m[i][1] in nonphone and m[i][3] not in avoidpcm and len(m[i][4])>=4 and 1<=m[i][2]<=30 and 1<=len(m[i][4])/m[i][2]<=7.5]
 def skip(i):
  t=m[i][4]
  return t in avoidt or avoid(t)
 plans=defaultdict(dict);ngpcm=set();ngref=set()
 def add(i,part,cohort,target=None,lure=None,similarity=None):
  t=m[i][4]
  assert i not in plans['cold'] and i not in plans['coldold']
  assert m[i][3] not in ngpcm and m[i][3] not in avoidpcm and not skip(i)
  ngpcm.add(m[i][3]);ngref.add(t)
  ws=[w for w in sorted(COLD|OLD) if w in t]
  if target:assert not ws
  plans[part][i]=dict(cohort=cohort,target=target,lure=lure,positive=ws,similarity=similarity)
 for i in pool:
  t=m[i][4]
  pos=[w for w in COLD if w in t]
  old=[w for w in OLD if w in t]
  if not pos and not old or skip(i):continue
  if pos and tier.get(i) in ('fresh','seen'):
   cohort='single' if '棚' in pos else 'composition' if '不认识' in pos else 'double'
   add(i,'cold',cohort)
  elif old:add(i,'coldold','legacy')
 print('positive',[(k,len(v),Counter(w for r in v.values() for w in r['positive'])) for k,v in plans.items()],flush=True)
 assert sum(len(r['positive']) for r in plans['cold'].values())==50
 # Include pre-existing trap words and unrelated controls; remove all terms in both supplemental banks.
 options=[]
 for i in sorted(env['pools']['fresh']+env['pools']['seen'],key=lambda i:(g[i] in voice,h('coldx'+str(i)))):
  _,s,d,p,t,*_=m[i]
  if i in banned or p in avoidpcm or p in ngpcm or t in ngref or any(w in t for w in seed) or skip(i):continue
  if '不认得' in t or '认不出' in t or '不相识' in t:continue
  options.append(i)
  if len(options)>=5500:break
 print('negative pool',len(options),flush=True)
 def usable(i):return m[i][3] not in ngpcm and m[i][4] not in ngref
 for w,vs in ALTS.items():
  options1=[i for i in options if any(v in m[i][4] for v in vs.split())]
  used=Counter();n=0
  for _ in range(10):
   def rank(i):
    k=min(j for j,v in enumerate(vs.split()) if v in m[i][4])
    return (used[g[i]],k,h('cold-lure'+str(i)))
   opt=[i for i in options1 if usable(i)]
   if not opt:break
   i=min(opt,key=rank);lure=next(v for v in vs.split() if v in m[i][4]);used[g[i]]+=1
   add(i,'cold','neighbor',w,lure);n+=1
  print('lexical foil',w,n,flush=True)
 words=sorted(COLD)
 q=[feature(aud[seed[w]],True) for w in words];ptr=np.cumsum([0]+[len(x) for x in q]);Q=np.vstack(q)
 opts=[i for i in options if usable(i) and m[i][2]<=15][:1700]
 sims=np.stack([search(Q@feature(aud[i]).T,ptr) for i in opts])
 for _ in range(5):
  for k,w in enumerate(words):
   cand=[(float(sims[j,k,0]),i) for j,i in enumerate(opts) if usable(i)]
   v,i=max(cand)
   add(i,'cold','dtw',w,similarity=round(v,5))
 for i in sorted(options,key=lambda i:h('cold-control'+str(i))):
  if len(plans['cold'])>=250:break
  if usable(i):add(i,'cold','control')
 # Holdout prior and source trace. Query words over the old panel are diagnostic only.
 short={key(z['id']) for z in rows(P/'short.inputs.jsonl')}
 for part,words in [('cold',COLD),('coldold',OLD)]:
  refs=[]
  for w in sorted(words):
   i=seed[w];verify(aud[i],m[i][3])
   refs.append(dict(id=oid(i),word=w,audio=aud[i]))
  gold=[];inputs=[];seen=Counter()
  for i,z in sorted(plans[part].items(),key=lambda k:h('coldmix'+str(k[0]))):
   _,s,d,p,t,*_=m[i]
   verify(aud[i],p)
   new=h('coldblind'+str(i))[:20]
   if part=='cold':assert tier[i] in ('fresh','seen')
   assert z['target'] not in z['positive']
   gold.append(dict(id='u'+new,origin=oid(i),source=s,group=h(g[i])[:16],known=i in sp,ref=t,sec=d,pcm=p,seen_learn=g[i] in voice,exposure=tier.get(i,'history'),script_id=h(t)[:16],first_script=not bool(seen[t]),**z));seen[t]+=1
   inputs.append(dict(id='u'+new,audio=aud[i]))
  st=dict(n=len(gold),seconds=round(sum(z['sec'] for z in gold),3),words=sorted(words),query_train=sorted(w for w in words if seed[w]<offset),query_past_short=sorted(w for w in words if seed[w] in short),cohorts=Counter(z['cohort'] for z in gold),source=Counter(z['source'] for z in gold),history=Counter(z['exposure'] for z in gold),targets=Counter(z['target'] for z in gold if z['target']),eligible=Counter(w for z in gold for w in z['positive']),novel=Counter(w for z in gold if not z['seen_learn'] for w in z['positive']),unique=Counter(w for z in gold if z['first_script'] for w in z['positive']),files={})
  for suffix,arr in [('refs',refs),('inputs',inputs),('gold',gold)]:
   n=part+'.'+suffix+'.jsonl';lines7(n,arr);st['files'][n]=sha(D/n)
  json7(part+'.json',st)
  print(part,st['n'],st['cohorts'],st['unique'],st['source'],st['history'],sha(D/(part+'.json')),flush=True)
if __name__=='__main__':run()
