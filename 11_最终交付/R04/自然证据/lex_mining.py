"""Generate local phrase leads from training references, without hypothesis or test access."""
from build import *
import csv
# Leads only. Distinct Tiantai pronunciation still requires listening.
PHRASES={
'地名及地名短语':'天台山 天台县 天台话 天台人 天台山方言 赤城街道 始丰街道 福溪街道 平桥镇 坦头镇 洪畴镇 石梁镇 三合镇 白鹤镇 街头镇 南屏乡 国清寺 国清景区 国清讲寺 隋塔 济公故居 华顶 琼台仙谷 寒山寺 天台中学 天台商会',
'食物及物产':'饺饼筒 饺饼 食饼筒 麦饼 麻糍 糍粑 番薯 乌药 糯米糍 麦虾 糊拉汰 天台山云雾茶 青麻糍 青饼 青饺 天台黄茶 黄茶 糯米烧酒',
'口语及语境':'蛮好 晓得 不晓得 钟意 讨老婆 娶老婆 老婆 老公 外婆 外公 阿婆 阿公 阿爸 阿妈 前日 明朝 辰光 落雨 饭吃啊 烧晚饭 烧给你吃 一捣 四捣 七捣 八捣',
'易混义':'零钱 挣钱 赚钱 水饺 睡觉 手机 收集 房子 防止 一幅 衣服 糯米 小糯米 苹果手机 小苹果'}
def main():
    os.umask(0o077)
    a=ids(AUD/'train.ids')
    records={};Y=set()
    for s in ('train','validation','long_train'):
        for r in json.loads((AUD/(s+'_private.json')).read_text()):
            i,src,sec,pcm,t,sp,flags,*_=r
            if '110' in src:continue
            if src.startswith('yubao'):
                Y.add(t);continue
            if s=='train' and i not in a:continue
            records[s+'-'+str(i)]=(s,src,sec,t,sp)
    dst=ROOT/'phrase_leads.tsv'
    with dst.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f,delimiter='\t')
        out.writerow('类别 参考短语 语保整稿相等 正式训练条数 训练不同全文 训练来源数 训练分来源 validation条数 long_train条数 远端候选行号_每类至多三条'.split())
        for cat,ws in PHRASES.items():
            for w in ws.split():
                hit=[i for i,(_,_,_,t,_) in records.items() if w in t]
                if not hit:continue
                group=defaultdict(list)
                for i in hit:group[records[i][0]].append(i)
                tr=group['train'];src=Counter(records[i][1] for i in tr)
                samples=[]
                for k in ('train','validation','long_train'):
                    samples.extend(sorted(group[k],key=lambda i:(abs(records[i][2]-4),i))[:3])
                out.writerow([cat,w,int(w in Y),len(tr),len(set(records[i][3] for i in tr)),len(src),line(src),len(group['validation']),len(group['long_train']),','.join(samples)])
    print('SAVED',dst.name,fsha(dst))
if __name__=='__main__':main()
