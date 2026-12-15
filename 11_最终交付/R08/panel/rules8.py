"""R08 fixed lexical alternatives and competitor hypotheses. These are textual proxies."""
from pool8 import *
from score7 import PLUS as OLD_PLUS, possible as old_possible
# No absolute dialect phonology claims. Most candidates share a sound, character, or context only.
RISK8={
'严谨':'严重 眼镜 研究 眼睛', '倒霉':'到了 每天 倒是 倒下', '大腿':'大队 大家 腿部', '惨淡':'菜单 参加 单子', '撒谎':'说话 说的 谎话', '故宫':'工作 公园 皇帝', '海带':'还在 还是 海鲜', '清纯':'青春 清楚 单纯', '炒面':'场面 方便面 炒菜 面条', '甜心':'点心 现在 甜的', '皮蛋':'鸡蛋 麻烦 皮肤', '秘籍':'手机 密码 也许', '糯米':'小米 米饭 糯 糖', '虾米':'下面 什么 吃饭', '酸菜':'饭菜 蔬菜 白菜', '铜钱':'从前 挣钱 零钱', '没意思':'每一次 有意思 意见 没有', '津津有味':'有意思 经济 因为', '一身正气':'天气 身体 生气', '回忆':'会议 回来 回去', '小白菜':'小时候 白菜 小孩', '精神焕发':'精神 出发 发现', '辛辣':'心理 心里 现在 辣椒', '音效':'影响 学校 音乐', '告辞':'告诉 这次 好吃', '烦躁':'反正 烦恼 房子', '熏陶':'学校 受到 训练', '北京烤鸭':'北京 烤肉 鸭子', '斗地主':'地方 斗 地方政府', '火龙果':'水果 龙 生活', '起皮':'起来 脾气 皮肤', '变白':'变化 变成 白色', '够用':'不用 有用 足够', '文学作品':'文学 文化 文章',
'几年级':'今年 年纪 多少年', '多长时间':'多久 时间 很长', '感觉不好':'感觉很好 感觉到 好像', '更有意义':'有意思 有意义 意见', '非常适合':'非常 好像 时间', '这么快':'那么快 那么 这么', '那还好':'还好 那个', '都见过':'都没有 见面 经过', '不想啊':'不想 想要 不想去', '不要觉得':'觉得 不要 应该', '听过呀':'没听过 听说', '好好看啊':'不好看 好看 一看', '就上去了':'就下去 上去 上来', '我不看':'我看 我没看', '我只能吃':'我想吃 吃饭 只能', '来吧':'去吧 回来 过来', '没有玩过':'没有过 玩过 没有', '看出来了':'看不到 出去 出来', '真的太多了':'太多 真的 多了', '给你了':'给我 给你', '酸酸的':'甜甜的 酸的'
}
PRIOR8={
'柚子':'油 游子 邮件 鱼头','水果':'暑假 如果 水平','去年':'昨天 前年','姐姐':'大家 鞋子 大街','帽子':'猫头 毛头 猫 石头','眼睛':'眼镜','老鼠':'老师','今年':'昨天 近年来','今天':'几天 近年','小孩':'小女孩 男孩','苹果':'平局 平角','零钱':'挣钱 省钱 钱包',
}
ALIASES8={
'倒霉':['倒楣'],'撒谎':['说谎','讲假话'],'回忆':['追忆'],'多长时间':['多久'],'几年级':['多少年级'],'没意思':['没有意思','没啥意思','没什么意思'],'感觉不好':['感觉不太好','觉得不好'],'变白':['变得白'],'非常适合':['很适合','特别适合'],'没有玩过':['没玩过'],'都见过':['都见到过'],'好好看啊':['很好看啊','好好看呀'],'听过呀':['听过啊'],'不想啊':['不想呀'],'给你了':['给了你'],
}
# Only exact reference occurrences count as positive seeds. Expanded metrics permit a limited set of expressions in the output.
ALT8={**OLD_PLUS,**ALIASES8}
def allowed8(ref,vocab):
    return (old_possible(ref)&vocab)|{w for w in vocab if w in ref or any(re.search(s,ref) for s in ALT8.get(w,[]))}
def literal8(text,vocab):
    return {w for w in vocab if w in text}
def assign8(text,expected):
    occupied=set();matched=set()
    for literal in (True,False):
        for w in sorted(expected-matched,key=lambda w:(-len(w),w)):
            for rx in ([re.escape(w)] if literal else ALT8.get(w,[])):
                for m in re.finditer(rx,text):
                    span=set(range(*m.span()))
                    if occupied&span:continue
                    matched.add(w);occupied.update(span);break
                if w in matched:break
    return matched
