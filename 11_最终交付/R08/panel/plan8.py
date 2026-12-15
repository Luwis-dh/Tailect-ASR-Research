"""Reserve untouched teaching and sentence data. This script uses reference metadata only.
No recognition output or neural model score enters any choice."""
from options8 import *
from qc8 import audit as signal_audit, sound, compare
import itertools
# Agent linguistic screening of aggregate dictionary entries and common short text forms only.
# Abbreviations, ambiguous name fragments, and deictic fillers are deliberately not sampled.
LEXICAL=set('严谨 倒霉 大腿 惨淡 撒谎 故宫 海带 清纯 炒面 甜心 皮蛋 秘籍 糯米 虾米 酸菜 铜钱 没意思 津津有味 一身正气 回忆 小白菜 精神焕发 辛辣 音效 告辞 烦躁 熏陶 北京烤鸭 斗地主 火龙果 起皮 变白 够用 文学作品'.split())
PHRASES=set('几年级 多长时间 感觉不好 更有意义 非常适合 这么快 那还好 都见过 不想啊 不要觉得 听过呀 好好看啊 就上去了 我不看 我只能吃 来吧 没有玩过 看出来了 真的太多了 给你了 酸酸的'.split())
assert not LEXICAL&PHRASES
# Keep only short, nonidentifying lexical demonstrators and coherent phrase proxies.
SKIP_CUT=re.compile(r'五小|博物$|多长$|诊室$|架上|村小|来得|民族|人肉|性别|黑人|白人|枪|炮|刀|弹|爆|号码|联系|保险|短信|密码|身份证|杀|警|血案|毒|色情|共产党|大大|主席|领导|公安|军事|赌博|枪支|火箭|导弹|金平|毛泽|周恩|国军|解放军|北京人|靠近|第一|一级|二级|三级|四级|五级|三年|四年|六年|年代|一二|二十|贫困户|大陆|中国$|日本|亚运|德国|美国|改革开放')
DAILY=set('饭 菜 衣 妈 爸 家 脚 脸 口 茶 肉 肚 孩 鸡 饼 水 果 鱼 虾 面 咸 甜 苦 工 夜 早 午 日 老 婆 奶 天 筷 豆 补 气 蛋 鞋 睡 车 手 馋 嘴 哭 跑 猫 狗 亲 帽 买 药 牙 痛 饮 街 住 钱 肺 粮 血 眼 烧 快 饿 小 门 洗 村 妹 哥 学 心 头 明 昨 明 师 饺 猪 狗 雨 笑 身 糖 地 镇 节 春 夏 秋 冬 冷 热 店 吃 酒 走 油 雪'.split())
def collide(t,u):
    return t==u or min(len(t),len(u))>=6 and (t in u or u in t) or L.normalized_similarity(t,u)>=.8
def rawid(path):
    return Path(path).parent.name.split('-')[0]
def ranksha(tag,i):
    return h('panel8|'+tag+'|'+str(i))
def oldwords():
    return SOLO|{z['word'] for p in ('cold','coldold') for z in rows(D/(p+'.refs.jsonl'))}
class Plan:
    def __init__(self,x):
        self.x=x
        self.m,self.g,self.sp,self.audio,self.learn,self.voice,self.strict=map(x.get,('m','g','sp','audio','learn','voice','strict'))
        self.qs={k:{} for k in ['core','cut','reserve','general']}
        self.seeds={k:{} for k in ['core','cut','reserve']}
        self.texts=set();self.pcms=set();self.used=set()
        self.qc={};self.prior_words=oldwords()
        self.counts=Counter()
        self.chars=set(''.join(self.m[i][4] for i in self.learn if not any(w in self.m[i][4] for w in SOLO)))
        self.rights=set(self.strict)
    def t(self,i):return self.m[i][4]
    @lru_cache(None)
    def approved(self,i):
        meta=self.m[i]
        x=sound(self.audio[i],meta[3]);a=signal_audit(x)
        self.qc[i]=a
        return a['eligible']
    def keep(self,i,also=()):
        if i in self.used or i not in self.rights:return False
        t=self.t(i);p=self.m[i][3]
        return (p not in self.pcms and t not in self.texts and
            not any(collide(t,j) for j in self.texts) and
            all(p!=self.m[j][3] and not collide(t,self.t(j)) for j in also))
    def reg(self,i):
        assert self.keep(i)
        self.used.add(i);self.texts.add(self.t(i));self.pcms.add(self.m[i][3])
    def acq(self,part,w,i,cohort,anchor=None):
        assert part in self.seeds and w not in self.prior_words
        assert not any(w in v or v in w for v in self.prior_words)
        assert w in self.t(i) and self.approved(i)
        self.reg(i)
        self.seeds[part][w]=dict(i=i,cohort=cohort,a=self.t(i).index(w) if anchor is None else anchor)
        self.prior_words.add(w)
    def add(self,part,i,cohort,probe=None,lure=None):
        self.reg(i)
        self.qs[part][i]=dict(cohort=cohort,target=probe,lure=lure)
    def origin(self,i):
        return 'unknown' if i not in self.sp else 'seen' if self.g[i] in self.voice else 'held'
    def relation(self,i,j):
        if i not in self.sp or j not in self.sp:return 'unverified'
        if self.g[i]!=self.g[j]:return 'different'
        if rawid(self.audio[i])!=rawid(self.audio[j]):return 'linked'
        return 'same_id'
    def whole(self):
        ww,seed,q,n=complete(self.x,'all',4)
        pre={w for w in ww if w in LEXICAL|PHRASES}
        proposals={}
        for w in sorted(pre):
            if any(w in v or v in w for v in self.prior_words):continue
            opts=[]
            for i in seed[w]:
                if not self.approved(i):continue
                qq=[j for j in q[w]+n[w] if self.g[i]!=self.g[j] and self.keep(j,[i])]
                if not qq:continue
                opts.append((self.origin(i)=='unknown',self.origin(i)=='held',-len(qq),ranksha('whole',i),i,qq))
            if opts:proposals[w]=min(opts)[-2:]
        for w in sorted(proposals,key=lambda w:(w not in LEXICAL,len(proposals[w][1]),ranksha('w8',w))):
            i,qq=proposals[w]
            if not self.keep(i) or any(w in v or v in w for v in self.prior_words):continue
            opts=[j for j in qq if self.keep(j,[i])]
            if not opts:continue
            self.acq('core',w,i,'lexical' if w in LEXICAL else 'phrase')
            for j in sorted(opts,key=lambda j:(j in self.sp,ranksha('case',j))):
                if self.keep(j):self.add('core',j,'novel' if j in self.sp else 'unknown')
        # Same-ID rerecordings and previously heard speakers are separate diagnostics, never counted as the held speakers.
        for w,v in sorted(self.seeds['core'].items()):
            i=v['i']
            opts=[j for j in self.strict if j in self.sp and self.g[j] in self.voice and w in self.t(j) and len(self.t(j))>=len(w)+2]
            picked=Counter()
            for j in sorted(opts,key=lambda j:(self.relation(i,j)!='same_id',ranksha('seen',j))):
                r=self.relation(i,j)
                if r=='linked' or picked[r]>=3 or not self.keep(j):continue
                self.add('core',j,'same' if r=='same_id' else 'voice_seen')
                picked[r]+=1
        print('[WHOLE]',len(pre),len(self.seeds['core']),Counter(v['cohort'] for v in self.seeds['core'].values()),Counter(v['cohort'] for v in self.qs['core'].values()),flush=True)
    def cuts(self):
        v=text8(self.x,'any',6)
        terms,seeds,q,n,priors,l=map(v.get,('terms','seeds','qs','nat','priors','l'))
        def daily(w):return bool(set(w)&DAILY)
        def options(w):
            held=[i for i in q[w] if i not in self.used]
            native=[i for i in n[w] if i not in self.used]
            return (not native,not daily(w),min(1,len(priors[w])),len(w)!=2,-min(len(set(self.g[i] for i in held)),4),ranksha('order',w))
        terms=[w for w in terms if len(w)<=4 and not SKIP_CUT.search(w) and not any(w in v or v in w for v in self.prior_words)]
        terms.sort(key=options)
        # Reserve a distinct word panel for a future architecture before allocating any extended training rows.
        strata=defaultdict(list)
        for w in terms:
            native,casual,hist,*_=options(w)
            strata[native,casual,hist].append(w)
        goals=dict(cut=96,reserve=48)
        schedule=[]
        j=0
        for k,ww in sorted(strata.items()):
            for w in ww:
                p='reserve' if j%3==2 else 'cut';j+=1
                schedule.append((p,w))
        support=Counter();review=Counter()
        for p,w in schedule:
            if len(self.seeds[p])>=goals[p]:continue
            if any(w in z or z in w for z in self.prior_words):continue
            poss=[i for i in seeds[w] if i not in self.used and self.t(i).count(w)==1]
            def priority(i):
                t=self.t(i);a=t.index(w)
                return (a>0 and a+len(w)<len(t),not set(t)<=self.chars,abs(len(t)-8),support[self.g[i]],ranksha(w,i))
            for i in sorted(poss,key=priority):
                if not self.keep(i) or not self.approved(i):continue
                # Require a changed word neighbourhood in at least one direction to reduce repeated chunks.
                t=self.t(i);a=t.index(w)
                def novel(j):
                    u=self.t(j);b=u.index(w)
                    return not (a and b and t[a-1]==u[b-1] or a+len(w)<len(t) and b+len(w)<len(u) and t[a+len(w)]==u[b+len(w)])
                possible=[j for j in q[w]+n[w] if j not in self.used and novel(j) and self.keep(j,[i])]
                if not possible:continue
                self.acq(p,w,i,'daily' if daily(w) else 'other')
                support[self.g[i]]+=1
                count=0;who=set()
                for j in sorted(possible,key=lambda j:(j in self.sp,review[self.g[j]],ranksha('cp',j))):
                    if self.g[j] in who or not self.keep(j):continue
                    self.add(p,j,'novel' if j in self.sp else 'unknown')
                    count+=1;who.add(self.g[j]);review[self.g[j]]+=1
                    if count>=5:break
                assert count
                break
        for p in ('cut','reserve'):
            z=self.seeds[p]
            print('[CUTS]',p,len(z),Counter(v['cohort'] for v in z.values()),Counter(v['cohort'] for v in self.qs[p].values()),'no_prior',sum(not priors[w] for w in z),'edge',sum(self.t(v['i']).startswith(w) or self.t(v['i']).endswith(w) for w,v in z.items()),flush=True)
    def inspect(self):
        for part,refs in self.seeds.items():
            stats=Counter()
            for i,q in self.qs[part].items():
                for w,v in refs.items():
                    if w not in self.t(i):continue
                    stats[(q['cohort'],self.relation(i,v['i']))]+=1
            print('[CHECK]',part,len(refs),'train speaker',Counter(self.origin(v['i']) for v in refs.values()),'words',Counter(len(w) for w in refs),'pairs',stats,flush=True)
def prepare():
    p=Plan(prep(True));p.whole();p.cuts();p.inspect()
    return p
if __name__=='__main__':prepare()
