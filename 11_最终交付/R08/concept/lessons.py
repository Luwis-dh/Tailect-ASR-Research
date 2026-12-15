"""Private old development questions. Constructed meanings, no phonetic or new ASR labels."""
import re, itertools, random
# One short ordinary-language definition per reference in the existing 82-item sound bank.
# Definitions are research proxies for a user's short meaning. No original character or full bank word.
TEACH=dict(line.split(' ',1) for line in """
上学 到校读书
下午 中餐后黄昏前
什么时候 在哪一刻
今天 此刻所属的日子
今年 本轮春夏秋冬
休息 停下来歇一歇
做梦 睡着时有幻境
做饭 下厨张罗一餐
公公 丈夫的男性家长
出去 由里往外走
半夜 子时前后
厨师 以烹调为职业的人
去年 上轮春夏秋冬
名字 人或事物的称呼
后悔 懊恼先前的选择
味道 舌头尝到的滋感
哥哥 年长的同胞男子
唱歌 用嗓音哼出曲调
回来 返抵原处
地震 脚下的大幅摇动
垃圾 不再要的废弃物
外面 不在屋里的空间
天亮 拂晓破暗
天气 阴晴冷暖的状况
太阳 白昼发光的恒星
头发 脑袋上长的毛
女人 成年的她
女儿 自己生养的闺囡
女孩 尚年幼的小姑娘
奶奶 爹的娘
妈妈 生养自己的娘
妻子 男方的女性配偶
姐姐 年长的同胞女子
娶妻子 男方迎新娘成婚
婆婆 丈夫的娘
学校 师生上课的地方
容易 不费力就能做到
对面 隔着彼此相向一侧
小孩 还没长大的娃
师傅 传授手艺的能人
帽子 戴在头上的遮物
干什么 正在办哪件事
开玩笑 说俏皮话逗人
徒弟 跟着人学手艺者
忘记 想不起来
手指 掌前五根分叉
打工 受雇干活挣钱
指甲 末节背侧的硬片
放学 课程结束离校
明天 紧随此日的一日
朋友 有交情的同伴
柚子 皮厚个大的柑橘
母亲 生养自己的娘
水果 植物结的鲜甜食物
水泥 拌砂用的胶凝粉
炒菜 用锅翻动食材
热水 温度高的开饮
父亲 生养自己的爹
父母 双亲
爷爷 爹的爹
爸爸 生养自己的爹
生日 每岁纪念降世之时
生气 发怒恼火
相亲 以婚配为目的见面
眼睛 视觉器官
筷子 成双夹饭的细杆
继母 爹再婚的配偶
老鼠 善打洞的啮齿动物
肚子 腹部
背后 身躯朝向的反侧
胡子 男性口周的毛
苹果 常见红皮脆甜鲜物
裤子 腰以下分腿的衣物
认识 对人或事物熟悉
讨厌 不喜欢
记得 还能想起来
进去 从外往里走
随便 由着自己挑选
难过 伤心不快
零钱 小面额现金
面条 粉团切成的长丝
高兴 快乐欢喜
""".strip().splitlines())
# Custom semantic pairs. First three columns are administration metadata, never in the model prompts.
# Empty filters are conservative topic regexes. They operate on historical references ONLY for sampling.
PAIR_DATA="""
day 今天 明天 说到的日期离现在有多远 说话时用哪张日历页 尚未翻页 要再翻一页 今天|今日|今儿|明日|明天|明儿|当天|次日|后一天|第二天
year 今年 去年 对应的年历是哪一本 所说时期属于哪一册年历 正在用的 已经用完的上一册 今年|去年|上年|本年|这年|一整年|这一年|这一年来
parent 爸爸,父亲 妈妈,母亲 所提家长属于谁 说的是哪一位长辈 家里男方 家里女方 爸|爹|父|妈|母|娘|亲人|双亲|公婆|老人
ancestor 爷爷 奶奶 这位祖辈通常是哪一方 所指隔代长辈是何人 祖辈中的男性 祖辈中的女性 爷|奶|祖|阿公|阿婆|老易|外公|外婆|孙|老娘
family 妻子 女儿 提到的这位女性与本人是什么关系 该家庭成员的辈分如何 与本人结为夫妻的一方 在本人下一辈 妻|老婆|爱人|太太|媳妇|配偶|闺女|女儿|夫人|伴侣|家人|孩子|姑娘
address 姐姐 师傅 这个称呼通常强调哪一点 这个称谓借用了哪种身份 同辈中岁数较大的女性 靠一门技术谋生的人 姐|师|长辈|妹妹|弟弟|哥哥|艺人|徒弟
motion 出去 进去 在这一步人物往哪边移动 行动越过门槛的方向是什么 离开房间 进入房间 出|进|入|回|走|跑|离|来|去|过来|过去
feeling 高兴 难过 按词语本身看心情偏向哪边 形容的是哪种感受 比较愉悦 比较低落 高兴|开心|快乐|喜|乐|兴奋|幸福|难过|伤心|难受|不舒服|悲|痛苦|哭|愉快
anger 生气 后悔 这种心情通常是什么性质 这类反应的主要特征是什么 可能想冲人发火 可能想撤销原来的决定 发火|恼|气|怒|懊|悔|早知道|不该|冲动
hair 头发 胡子 这些毛通常在哪儿生长 这个部位更靠近哪里 靠近头顶 靠近下巴 毛|头发|胡|发型|辫|刮|剃|理发|下巴
organ 手指 眼睛 用这部位通常能完成什么 在不借助工具时它能用来做哪件事 捏起硬币 辨认颜色 手|指|眼|目光|视力|看见|掌|缺指|捏|瞧|盲
object 帽子 筷子 这件东西常做什么用 通常在哪种动作中用到它 遮住头顶 把菜送到嘴边 帽|筷|餐具|遮阳|戴|夹菜|头顶|吃饭
recall 记得 忘记 这个说法本身对应哪种回忆状态 按这个词的通常含义还能回忆吗 仍有印象 已无印象 记|忘|想起来|想不起来|印象|回忆|想得起来
labor 休息 打工 所说活动通常能产生哪种结果 这一行为侧重什么 暂时恢复体力 靠劳动换取报酬 休息|打工|上班|干活|工作|歇|挣钱|工资|受雇|赚钱|累|放假
ask 什么时候 干什么 这个问法期待哪一类回答 对方需要提供哪种信息 一个时间点 一个动作内容 什么时候|何时|干什么|几点|什么|干吗|做啥|何事|干嘛|几时|哪天|哪年
location 背后 对面 以人的朝向为基准东西更可能在哪 如果向前直视目标物处于哪一侧 得转身才好看 顺着视线向前看 背后|后面|对面|前面|前方|身后|身前|对方|正对|相对
sky 太阳 天气 所说对象属于哪一类 这个说法通常让人想到什么 一颗天体 气象条件 阳光|日头|太陽|太阳|日出|天气|气象|天冷|气温|雨|雪|风|热|冷|阴|晴
edible 柚子 垃圾 按这个词的通常用法它应如何处理 通常怎么处置这样的东西 可以剥开品尝 拿到回收点处置 柚|文旦|垃圾|废|油|水果|橘|橙|果皮|厨余|回收|清扫|打扫|丢
action 做饭 唱歌 所说行动的直接成果通常是什么 进行这项活动更可能产出什么 一顿可口的餐食 一段能听到的旋律 做饭|烧饭|煮饭|下厨|炒菜|饭菜|唱|歌|哼|音乐|曲|饭店
payment 零钱 水果 提到的东西在买卖中一般扮演什么角色 按普通含义这种物品能用来干嘛 结账时可以用来付款 买下来当点心吃 钱|支付|现金|转账|余额|账户|果|零钱|吃|钞|菜|买|卖|水果
age 小孩 老鼠 这个名称按常用本义属于什么类别 提到的对象通常属于哪一类 人类的幼年成员 常在墙角出没的害兽 小孩|孩子|娃|儿童|男孩|女孩|宝宝|鼠|老鼠|婴儿|小朋友|动物|猫|小狗
name 名字 味道 这种信息通常用在什么事情上 按通常用法它能帮助人做什么 辨别是谁 评价食物口感 名字|姓名|名称|称呼|叫|味道|滋味|口味|甜|咸|酸|辣|香|难吃
"""
# Old, already adjudicated same-form or sound-alike conflicts. Classes can share a spelling.
# "+" on a bank key means that the literal baseline cannot distinguish its senses.
HARD_DATA="""
apple 苹果 + 这句话涉及的物品适合做什么 说到的具体对象通常如何使用 削皮后食用 装上软件使用 E43 E44,N08 苹果|水果|电话|手机|电脑|电子|平板|软件|品牌|iphone
sun 太阳 + 这里的具体所指是否为发光天体 在这句话里该怎样理解这个名称 指空中会照亮地面的东西 指身体部位或体育团队 E07,F08,T10,T11,U283 E08,H20 太阳|日头|阳光|天体|球队|球赛|球员|头部|额头|穴
wallet 零钱 + 这里的金额用什么方式持有 这笔金额放在哪里 手里能拿着的钞币 网上账户里的数字 C06,C07,C09,C13,C14,C20,C22 C02,C03,C04,C05,C08,C10,C11,C15,C16,C18,C19,C23,C24,C25,C26 钱|账户|银行|支付|微信|转账|付款|金额|现金|钞|红包|余额|钱包|买|卖
change 零钱 + 这里寻找或返还钱款的动作属于哪一种 说话人提到的是哪种钱款去向 翻找自己已有的钱款 结账后退给顾客的钱款 C09 C12,C17,C21,C27 钱|账户|银行|支付|微信|转账|付款|金额|现金|钞|红包|余额|钱包|买|卖
income 零钱 挣钱 描述的钱款与人有何关系 句子谈到哪种钱款场景 拿在手边的零散钞币 通过劳动获取的报酬 C06,C07,C09,C13,C14,C20,C22 M038.q04,M040.q04,M061.q04,M074.q04 钱|账户|银行|支付|微信|转账|付款|金额|现金|钞|红包|余额|钱包|买|卖|劳动|工作|打工
season 水果 暑假 实际涉及哪方面的事情 这个说法在原句里属于什么 买来当点心的吃食 停课放假的一段时间 H13,T28 F04,N04 水果|暑期|暑假|放假|假日|假期|新鲜|食物|吃|橘|果|蔬菜|学校
oil 柚子 油 这里说的东西通常如何取用 提到的东西一般怎么用 剥开厚皮吃果肉 倒进锅里煎东西 W01,W02,W03,W04 W05 油|果|柚|文旦|橘|炒|桔|吃|锅|菜
card 妻子 亲属卡 这里提到的是哪类对象 具体所指承担什么角色 某人的另一半 一种支付工具 L002,L020,L024.M010,M015.q01,M020.q01,M068.q01,M071.q01,M081.q01,Y08 M045.q01 亲属|亲情|卡|妻|老婆|爱人|夫人|伴侣|配偶|太太|媳妇|支付|银行|现金|微信|钱|货款
elder 爷爷 + 所指是家中长辈还是一种尊称 此处称呼属于哪一种 实际家庭中的长辈 用来尊称历史人物 D02,D11,D13,D15,D20,D23,D29,D32,D44,D46,D47,L006 L019,M039.q05,M055.q05 毛主席|老人|长辈|祖|爷|孙|父亲|老易|故居
sister 姐姐 大家 这句里的称呼面向谁 实际称呼的对象是哪种 用女性称谓指一个人 把听众作为一个群体 U273,X02,X03,X04,X05,X06 H11 姐|妹妹|大家|听众|各位|老师|大伙|伙计
rock 帽子 石头 这里提到的物品有什么用途 这句话的对象通常是哪类东西 穿戴物品 地质材料 Y01,X01,D36,D38,D40,D43,D50 H07 帽|戴|头上|衣物|石|岩|地质|山|土
acquaintance 认识 + 句中人与人的关系是什么 说话人讲到了哪种交往状态 实际结识了新伙伴 还没有相熟的人 X07 F10 认识|结识|认得|相熟|熟人|朋友|交往|交情|见面|交友
scale 今年 近年来 这个说法覆盖的时间有多长 原句涉及的时间尺度是什么 单个年度 持续多个年度 E27,E28,U472,U586 N06 年|季度|上月|明月|春|冬|夏|秋
"""
# One fixed global, question-independent redaction for the ASR controls.
HIDE='祖父 祖母 娘卡 老娘 祖辈 阿公 阿婆 祖父母 阿爷 爷 奶 姐 爸 爹 俺娘 老妈 母亲 母亲大人 老母亲 阿妈 妈 父 母 娘 老婆 老公 太太 丈夫 配偶 爱人 夫人 姑娘 闺女 媳妇 嫂 女娃 成年人 小朋友 娃 儿童 孩子 女孩子 小女孩 妹妹 先生 亲属卡 亲情卡 亲友卡 亲属 老婆婆 祖宗 老易 爹爹 帽 礼帽 草帽 军帽 手指头 胡须 头毛 发丝 眼 脑袋 筷 餐具 学生 名称 姓名 垃圾桶 废物 现在 今年来 今年的 今年以来 近年 近年来 近些年 这些年 上年 前年 年度 去岁 明年 今儿 今儿个 今日 明日 何时 哪天 啥时候 干嘛 做什么 做啥 忘了 想起 想不起来 记着 还记 回忆 开心 难受 伤心 伤心事 快乐 不高兴 快乐 早知道 发火 懊悔 恼火 下厨 烧饭 煮饭 歇一歇 歇会 工作 做工 受雇 回去 进去 外出 出来 走进 进去 返家 后面 身后 前方 正面 天体 日头 阳光 日光 气象 石头 象形石 水果店 鲜果 果子 蜜柚 文旦 西柚 橙子 水果 油 暑假 暑期 假期 夏天 假日 小额现金 零钱通 零钞 散钱 细钞票 现金 挣钱 赚钱 钞票 毛主席 老鼠 鼠 小孩 老师 老师傅 熟人 相识 认得 结识 大家 各位 大伙'.split()
HIDE_RX=re.compile('|'.join(map(re.escape,sorted(set(HIDE)|set(TEACH),key=lambda x:(-len(x),x)))))
def redact(s):
    # Replace all bank entries and predefined alternatives. No oracle edit positions.
    t=HIDE_RX.sub('□',s)
    assert not any(w in t for w in TEACH)
    return t
def make():
    groups=[]
    for kind,data in [('pair',PAIR_DATA),('context',HARD_DATA)]:
        for x in data.strip().splitlines():
            k,a,b,u,v,m,n,*tail=x.split()
            assert len(tail)==(3 if kind=='context' else 1),k
            letters=[a.split(','),b.split(',')]
            tags=[t.split(',') for t in tail[:-1]]
            assert all(w in TEACH for w in letters[0])
            if kind=='pair':assert all(w in TEACH for w in letters[1])
            assert not any(w in u+v+m+n for y in letters for w in y if w in TEACH),k
            assert all(w not in u+v+m+n for w in TEACH),k
            if kind=='pair':
                for i in range(2):
                    for w in letters[i]:
                        d=TEACH[w]
                        assert not any(d[j:j+2] in m+n for j in range(len(d)-1)),(k,w)
            groups.append(dict(id=k,suite=kind,words=letters,questions=[u,v],answers=[m,n,'两项都没有足够依据'],tags=tags,ignore=tail[-1]))
    assert len(set(d['id'] for d in groups))==len(groups)
    return groups
def verify():
    assert len(TEACH)==82
    for w,d in TEACH.items():
        assert 2<=len(d)<=8 and not set(w)&set(d),(w,d)
        assert not any(z in d for z in TEACH),(w,d)
    return make()
if __name__=='__main__':print(len(verify()),'families')
