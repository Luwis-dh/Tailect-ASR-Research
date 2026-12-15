from pathlib import Path
import numpy as np,os,re,hashlib,json,random
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein as L
from rapidfuzz import process
D=Path(__file__).resolve().parent
def h(x):return hashlib.sha256(x.encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
 p=D/name
 if p.exists():assert p.read_text()==obj,name
 else:p.write_text(obj)
def dump(n,obj):save(n,json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def lines(n,obj):save(n,''.join(json.dumps(z,ensure_ascii=False,sort_keys=True)+'\n' for z in obj))
def ids(n,ss):save(n,''.join(str(i)+'\n' for i in sorted(ss)))
def vocab():
 p=Path('../tiantai_ready_1214/train.jsonl');audit=Path('runs/R02_audit')
 assert sha(p)=='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
 assert sha(audit/'train.ids')=='0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188'
 assert sha(audit/'train_private.json')=='92356e0be1507cf2cdee99f74437f6b73b57f52af6046189bdc63d58ee4c2ca8'
 allow=set(map(int,open(audit/'train.ids')))
 audio={i:json.loads(s)['audio'] for i,s in enumerate(open(p),1) if i in allow}
 meta={r[0]:r for r in json.load(open(audit/'train_private.json')) if r[0] in allow}
 q={r[4]:i for i,r in meta.items() if '/yubao_sentence/vocabulary/' in audio[i] and len(r[4])>=2}
 assert len(q)==639
 return audio,meta,q
# Use both participant ID and directory name aliases. Unknown IDs are excluded from all partitions.
def speakers(audio,meta):
 parents={}
 def root(x):
  parents.setdefault(x,x)
  if x!=parents[x]:parents[x]=root(parents[x])
  return parents[x]
 groups={}
 for i,p in audio.items():
  if meta[i][1]!='magic':continue
  m=re.fullmatch('MagicData_CLAM_(S[0-9]+)(?:-(.+))?',Path(p).parent.name)
  if not m:continue
  a=root(m[1]);groups[i]=m[1]
  if m[2]:
   b=root('alias/'+m[2])
   parents[max(a,b)]=min(a,b)
 return {i:root(k) for i,k in groups.items()}
def main():
 os.umask(0o077)
 audio,meta,q=vocab();sp=speakers(audio,meta)
 texts={i:r[4] for i,r in meta.items()}
 candidates=set("""衣服 女孩 小孩 今天 妈妈 今年 男孩 名字 苹果 便宜 眼睛 爸爸 儿子 上学 姐姐 去年 女儿 水果 哪里 头发 垃圾 中午 爷爷 什么时候 下午 难受 太阳 味道 昨天 欺负 房子 哥哥 漂亮 讨厌 妹妹 裤子 吵架 忘记 女人 生气 生日 男人 父亲 石头 老人 明天 天气 教室 做饭 干什么 豆腐 手指 厕所 高兴 后悔 玉米 干净 难过 师傅 背后 肚子 母亲 打架 妻子 鞋子 上午 热水 起床 打工 亲戚 洗澡 米饭 被子 放学 自行车 跳绳 桌子 星星 翅膀 毽子 明年 帽子 农民 胳膊 鼻子 开玩笑 月亮 饺子 馒头 包子 夫妻 老鼠 筷子 半夜 西红柿 邻居 怀孕 蚂蚁 年糕 油条 炒菜 萝卜 黄瓜 蘑菇 指甲 绳子 前年 锤子 粽子 膝盖 城里 星期天 蜘蛛 舅舅 地震 竹子 和尚 脖子 胡萝卜 豆浆 核桃 眼泪 乡下 老实 嘴巴 小麦 相亲 丈夫 前天 点心 短裤 厨师 徒弟 什么地方 口水 胡子 放屁 肩膀 孙子 酱油 大门 吃药 椅子 花生 兔子 种菜 面条 做梦 辫子 蜂蜜 毛衣 开水 屋子 夜晚 打针 茶叶 叶子 芝麻 刷牙 舅妈 吃早饭 左手 水泥 父母 男朋友 朋友 学校 事情 舒服 休息 随便 方便 唱歌 考试 家里 对面 认识 记得 朋友 那里 容易 出去 回来 进来 进去 外面 垃圾 妈妈 那里 睡觉 奶奶 婆婆 手机 老师 晚上 稀饭 哪个""".split()) & set(q)
 # Remove high-risk cross-boundary short strings and substring pairs.
 candidates-={'开水','胡萝卜','短裤','男朋友','婆婆','哪里','哪个','事情','那里'}
 rx=re.compile('(?=('+'|'.join(sorted(candidates,key=lambda w:(-len(w),w)))+'))')
 words={i:set(rx.findall(t)) for i,t in texts.items()}
 sps=sorted(set(sp.values()),key=lambda s:h('R05a-'+s))
 print('[INVENTORY]',len(sp),len(sps),len(candidates))
 # A speaker component cannot be used twice even when its short ID differs.
 side=['dev','lock'];k=round(len(sps)*.24)
 pools={g:set(sps[j*k:(j+1)*k]) for j,g in enumerate(side)}
 old=set()
 for path in ('R04/natural/gold.jsonl','R04/second.jsonl'):
  old.update(json.loads(x)['ref'] for x in open(path))
 old={''.join(x.lower() for x in t if x.isalnum()) for t in old}
 valid={g:[i for i in sorted(sp,key=lambda i:h('r05-panel'+str(i))) if sp[i] in pools[g] and texts[i] not in old and 6<=len(texts[i]) and 1.3<=meta[i][2]<=14 and 1.1<=len(texts[i])/meta[i][2]<=7] for g in side}
 per={g:defaultdict(list) for g in side}
 for g in side:
  for i in valid[g]:
   for w in words[i]:per[g][w].append(i)
 counts={g:{w:min(len(set(sp[i] for i in v)),len(set(texts[i] for i in v))) for w,v in per[g].items()} for g in side}
 W={g:set() for g in side}
 priority=set('妻子 爷爷 母亲 父亲 丈夫 父母 爸爸 哥哥 妈妈 奶奶'.split())
 for w in sorted(candidates,key=lambda w:(w not in priority,min(counts[g].get(w,0) for g in side),h(w))):
  possible=[g for g in side if counts[g].get(w,0)>=3]
  if possible:
   g=min(possible,key=lambda g:(w in priority and g!='lock',len(W[g]),-counts[g][w]))
   W[g].add(w)
 print('[CANDIDATES]',[(g,len(W[g]),len(valid[g])) for g in side])
 for step in range(5):
  allw=W['dev']|W['lock']
  pos={g:[] for g in side};neg={g:[] for g in side};used=set();seenpcm=set();spk=defaultdict(set);cnt=Counter()
  def add(g,i,reason):
   t=texts[i];ww=words[i]&allw
   if t in used or meta[i][3] in seenpcm or ww-W[g]:return False
   if ww:
    if any(sp[i] in spk[w] or cnt[w]>=8 for w in ww):return False
    pos[g].append((i,reason))
    for w in ww:cnt[w]+=1;spk[w].add(sp[i])
   else:neg[g].append((i,reason))
   used.add(t);seenpcm.add(meta[i][3]);return True
  for g in side:
   for w in sorted(W[g],key=lambda w:(counts[g][w],h(w))):
    for i in sorted(per[g][w],key=lambda i:(len(words[i]&allw),h(str(i)))):
     if cnt[w]>=8:break
     add(g,i,'target')
  bad={w for w in allw if cnt[w]<3}
  if not bad:break
  print('[SHORT]',len(bad))
  for g in side:W[g]-=bad
 assert not bad
 control={'衣服':['一幅','一副','衣裳'],'房子':['防止','屋子'],'饺子':['睡觉','水饺'],'老实':['老师'],'父母':['爸妈'],'爷爷':['公公','外公','伯伯','老婆','老姨'],'母亲':['奶奶','老妈','老娘','婆婆'],'妻子':['老婆','媳妇'],'丈夫':['老公'],'今天':['今晚','今年'],'去年':['旧年'],'高兴':['开心'],'儿子':['小孩','孩子'],'我爸':['我妈'],'生气':['发火'],'哪里':['哪儿'],'女孩':['女生'],'男人':['男生'],'父亲':['爸爸'],'打架':['大家'],'米饭':['午饭','晚饭','吃饭'],'辣椒':['香蕉'],'手机':['收集']}
 for g in side:
  pool=[i for i in valid[g] if not words[i]&allw]
  for w in sorted(W[g]):
   for u in control.get(w,[]):
    n=0
    for i in pool:
     if u in texts[i] and add(g,i,'contrast:'+w+':'+u):n+=1
     if n>=4:break
  for w in sorted(W[g]):
   n=0
   for i in pool:
    if set(w)&set(texts[i]) and add(g,i,'character:'+w):n+=1
    if n>=4:break
  for i in pool:
   if len(neg[g])>=700:break
   add(g,i,'random')
  print('[SAMPLE]',g,len(W[g]),len(pos[g]),len(neg[g]),min(cnt[w] for w in W[g]),len(pools[g]))
 print('[QUERIES]',len(allw),' '.join(sorted(allw)))
 train=[i for i in meta if (meta[i][1]!='magic' or i in sp and sp[i] not in pools['dev']|pools['lock']) and meta[i][3] not in seenpcm and texts[i] not in used and not (words[i]&allw)]
 print('[TRAIN]',len(train))
 if min(map(len,W.values()))<50:raise ValueError('too few')
 # remove same passages and near-duplicate transcripts
 refs=list(sorted(used))
 selected_text=[texts[i] for i in train]
 remove=set()
 fragments=set()
 for t in refs:
  for j in range(len(t)-11):fragments.add(t[j:j+12])
  if 6<=len(t)<12:fragments.add(t)
 for i,t in zip(train,selected_text):
  if any(t[j:j+k] in fragments for k in range(6,min(len(t),12)+1) for j in range(len(t)-k+1)):remove.add(i)
 for j in range(0,len(refs),100):
  scores=process.cdist(refs[j:j+100],selected_text,scorer=L.normalized_similarity,score_cutoff=.8,dtype=np.float32,workers=3)
  remove.update(train[k] for k in np.where(scores.max(0)>=.8)[0])
 train=[i for i in train if i not in remove]
 print('[PURGED]',len(remove),len(train))
 for g in side:
  for name,ww in [('queries',sorted(W[g]))]:
   lines(g+'.'+name+'.jsonl',[dict(id=q[w],audio=audio[q[w]],word=w) for w in ww])
  rows=sorted(pos[g]+neg[g],key=lambda x:h('R05shuffle'+str(x[0])))
  lines(g+'.inputs.jsonl',[dict(id=i,audio=audio[i]) for i,r in rows])
  lines(g+'.gold.jsonl',[dict(id=i,ref=texts[i],words=sorted(words[i]&W[g]),source='magic',speaker=h(sp[i])[:16],reason=r,sec=meta[i][2],pcm=meta[i][3]) for i,r in rows])
 ids('banned.txt',allw);ids('allowed.ids',train)
 ids('held.ids',[i for i in meta if i not in train])
 dump('summary.json',dict(train=len(train),banned=len(allw),purged=len(remove),speaker_components=len(sps),unknown=sum(x[1]=='magic' and i not in sp for i,x in meta.items()),splits={g:dict(targets=len(W[g]),positive=len(pos[g]),negative=len(neg[g]),nsp=len({sp[i] for i,_ in pos[g]+neg[g]}),events=sum(cnt[w] for w in W[g]),negative_types=Counter(r.split(':')[0] for _,r in neg[g])) for g in side}))
 dump('hashes.json',{p.name:sha(p) for p in D.iterdir() if p.suffix in ('.ids','.jsonl','.txt') or p.name in ('create.py','summary.json')})
 print('[DONE]')
if __name__=='__main__':main()
