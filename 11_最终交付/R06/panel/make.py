"""Select new R06 development and sealed challenge. No test split accessed."""
from pathlib import Path
import os,sys,json,re,hashlib
from collections import Counter,defaultdict
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
P=Path(__file__).resolve().parent
os.umask(0o077)
R=Path('R05/panel');M=Path('R05/mine');V=Path('runs/R02_audit')
sys.path.insert(0,str(R.resolve()))
from create import vocab,speakers
def h(t):return hashlib.sha256(str(t).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in open(p)]
def save(n,obj):
 f=P/n
 if f.exists():assert f.read_text()==obj,n
 else:f.write_text(obj)
def dump(n,o):save(n,json.dumps(o,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
def lines(n,o):save(n,''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in o))
def ids(n,o):save(n,''.join(str(x)+'\n' for x in sorted(o)))
WORDS=set((R/'banned.txt').read_text().split())
SPECIAL=set('零钱 钞票 零钱通 找钱 找零 老婆 丈夫 妻子 公公 奶奶 婆婆 爷爷 父亲 母亲 继母 儿媳 媳妇 儿子 女儿 女婿 老公 结婚 外公 外婆 舅舅 叔叔 姑姑 兄弟 侄子 侄女 帽子 继父 老人 小孩 小朋友 囡囡 妹妹 亲戚 女孩 男孩 孩子 奶娘 老板 娘家 奶娃 孙女 孙子 老婆婆 老头 姥姥 阿姨 伯伯 老伴 老太太 父母 妈妈 爸爸 明天 明朝 明早 昨天 去年 旧年 天亮 天黑 下雨 落雨 早上 下午 中午 晚上 刚才 现在 什么时候 米饭 做饭 吃饭 菜市场 厕所 太阳 肚子 头发 漂亮 洗澡 高兴 难受 难过 知道 晓得 不晓得 多少 多少钱 什么 干什么 怎么 怎么样 这里 那里 哪里 哪儿 哪个 东西 先生 朋友 妇女 手指 手头 眼睛 衣服 房子 土豆 鸡蛋 垃圾 地方 真好 蛮好 厉害 麻糍'.split())
HARD=set('零钱 钞票 找零 找钱 老婆 妻子 公公 奶奶 婆婆 爷爷 父亲 母亲 继母 儿媳 媳妇 女儿 老公 外公 外婆 帽子 继父 姥姥 老伴 旧年 明朝 天亮 落雨 晓得 麻糍'.split())
FOIL=set('挣钱 赚钱 省钱 余额 存钱 花钱 钞 钱包 老姨 亲属卡 老母鸡 母鸡 姑娘 头发 姑父 围巾 毛头 矛头 老师 老板 娘家 老家 老婆婆 阿婆 夫妻 姐夫 银行卡 明白 明星 明显 学期 昨晚 太阳穴 朋友圈 女朋友 妈呀 哎呀 明代 清朝 药品 零食'.split())
def hits(t,bag):
 out=[]
 for w in sorted(bag,key=lambda w:(-len(w),w)):
  if w in t and not any(w in y for y in out):out.append(w)
 return out
def version():
 audio,m,q=vocab();sp=speakers(audio,m)
 used=set()
 for p in list(R.glob('*.inputs.jsonl')) +list(R.glob('*.alternate.jsonl')):used.update(x['id'] for x in rows(p))
 for p in [M/'m0.jsonl',Path('R04/natural/gold.jsonl'),Path('R04/second.jsonl')]:
  used.update(int(r['id'].split('-')[1]) for r in rows(p) if r['id'].startswith('train-'))
 for p in [M/'alias.jsonl',M/'cash.jsonl']:used.update(x['i'] for x in rows(p))
 used.update(x['id'] for x in rows(M/'extra.jsonl'))
 used.update(int(r['id'][1:]) for r in json.load(open('R05/cashcheck.json')) if r['id'].startswith('E'))
 used&=set(m)
 people=sorted({sp[r['id']] for r in rows(R/'lock.inputs.jsonl')},key=lambda s:h('6p'+s))
 assert len(people)==30
 held={i for i in sp if sp[i] in people}
 oldtext={m[i][4] for i in used}
 oldhash={m[i][3] for i in used}
 oldtext.update(x['ref'] for p in ('R04/natural/gold.jsonl','R04/second.jsonl') for x in rows(p))
 t={i:x[4] for i,x in m.items()};native={'scene','luyin','douyin','ttrjs'}
 valid=[i for i,x in m.items() if i not in used and x[3] not in oldhash and t[i] not in oldtext and 4<=len(t[i]) and 1<=x[2]<=12 and 1<=len(t[i])/x[2]<=7.5 and (i in held or x[1] in native)]
 seen=set(oldtext);pcm=set(oldhash)
 def group(i):
  _,s,_,_,_,person,*_=m[i]
  if i in sp:return sp[i]
  # Consecutive recordings may belong to the same source. Unknown identities not counted as people.
  return s+':'+str(int(re.findall('[0-9]+',Path(audio[i]).stem)[-1])//30 if re.search('[0-9]+',Path(audio[i]).stem) else i//30)
 def split(i):
  key=group(i)
  name=people.index(key)<13 if i in held else int(h('66x'+key),16)%10<=3
  return 'dev' if name else 'lock'
 def key(i):
  z=t[i];c=hits(z,SPECIAL|WORDS);f=hits(z,FOIL)
  return ('hard' if HARD.intersection(c) else 'foil' if f and not set(c)&HARD else 'other' if c else 'negative'),c,f
 tags={i:key(i) for i in valid}
 print('pool',Counter((split(i),i in held,tags[i][0]) for i in valid))
 out={}
 for side in ('dev','lock'):
  found=[];hist=Counter()
  for magic in (False,True):
   for kind,quota in zip(('hard','other','foil','negative'),([95,100,52,60] if not magic else [185,190,80,85])):
    slots=0;by=Counter();src=Counter();seenwords=Counter()
    cand=[i for i in valid if (i in held)==magic and split(i)==side and tags[i][0]==kind]
    freq=Counter(w for i in cand for w in tags[i][1])
    order=sorted(cand,key=lambda i:(min([freq[w] for w in tags[i][1] if kind!='hard' or w in HARD] or [999]),h('6pick'+str(i))))
    for i in order:
     if slots>=quota:break
     _,source,sec,signal,ref,*_=m[i]
     _,cw,fo=tags[i]
     if ref in seen or signal in pcm or by[group(i)]>=(22 if magic else 12):continue
     if not magic and src[source]>=max(18,.49*quota):continue
     if magic and kind!='negative' and len(ref)<6:continue
     focus=(set(cw)&HARD if kind=='hard' else set(fo) if kind=='foil' else set(cw))
     if focus and min(seenwords[w] for w in focus)>=12:continue
     found.append(i);seen.add(ref);pcm.add(signal);by[group(i)]+=1;src[source]+=1;seenwords.update(focus);slots+=1;hist[(kind,source)]+=1
  out[side]=sorted(found,key=lambda i:h('r06order'+str(i)))
  print(side,len(found),hist)
 tests={i for g in out.values() for i in g}
 excluded=tests|held|used
 holdref={t[i] for i in tests};holdpcm={m[i][3] for i in tests}
 who={group(i) for i in tests if i not in held}
 for i,x in m.items():
  if x[1].startswith('yubao'):continue
  if t[i] in holdref or x[3] in holdpcm or (x[1] in native and group(i) in who):excluded.add(i)
 excluded-={i for i in excluded if m[i][1].startswith('yubao')}
 train=set(m)-excluded
 ids('train.ids',train);ids('hold.ids',excluded)
 print('train',len(train),Counter(m[i][1] for i in train))
 summary={'held':len(excluded),'train':len(train),'files':{n:sha(P/n) for n in ['train.ids','hold.ids']}}
 for side,ii in out.items():
  answers=[]
  for i in ii:
   k,w,f=tags[i]
   answers.append(dict(id=f'train-{i}',ref=t[i],source=m[i][1],sec=m[i][2],group=h(group(i))[:16],known=i in sp,kind=k,keywords=w,foils=f,pcm=m[i][3]))
  for name,vals in [('inputs',[dict(id=f'train-{i}',audio=audio[i]) for i in ii]),('gold',answers)]:
   n=f'{side}.{name}.jsonl';lines(n,vals);summary['files'][n]=sha(P/n)
  summary[side]=dict(n=len(ii),nsp=len(set(sp[i] for i in ii if i in sp)),types=Counter(z['kind'] for z in answers),target=sum(len(set(z['keywords'])&WORDS) for z in answers),distinct=len(set().union(*(set(z['keywords'])&WORDS for z in answers))),sources=Counter(z['source'] for z in answers),seconds=round(sum(m[i][2] for i in ii),3))
 dump('summary.json',summary)
 print(summary)
if __name__=='__main__':version()
