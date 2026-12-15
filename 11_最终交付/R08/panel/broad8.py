from options8 import *
COMMON=set('我你他她它们在那这真太老了得又吃饭喝啊吗呢吧哈哎啥做大很就别再有怎把上到下呀嘛么的可快着谁看想没啦都被什么几多给好挺要来会能点看爱走说去是去里还找起玩不没有把让给生死跑打钱见最学东西喜欢谢从行话听过见想上哪哪儿小你他来叫出晚今明天年面水对时间哦好看着觉妈爸叫看真别只算问')
def report():
    x=prep(True)
    m,g,sp,audio,learn,voice,strict=map(x.get,('m','g','sp','audio','learn','voice','strict'))
    ww,seeds,q,n=complete(x,'all',4)
    lex=lookup();broad=lookup(True)
    print('[BROAD]',' '.join(w+':'+str(len(q[w]))+'+'+str(len(n[w])) for w in sorted(ww) if not lex(w) and broad(w)))
    print('[PHRASES]',' '.join(w+':'+str(len(q[w]))+'+'+str(len(n[w])) for w in sorted(ww) if not broad(w) and set(w)<=COMMON))
    print('[NUM]',Counter((len(w),'known' if lex(w) else 'rare' if broad(w) else 'common' if set(w)<=COMMON else 'unknown') for w in ww))
if __name__=='__main__':report()
