"""Build a private, offline sound-first comparison for the authorized Windows account."""
from pathlib import Path
import io,os,json,hashlib,base64
import numpy as np
import soundfile as sf
from cases8 import pcm,sha,FILES,IDS,HERE
PRIVATE=Path(os.environ['LOCALAPPDATA'])/'Tailect'
D=PRIVATE/'R08/实测原声'
TARGET=D/'近音听辨.html'
ORDER=['Pomelo4','W10','Oil1','Pomelo1','F04','Pomelo2','Fruit','Pomelo3']
# The review windows come from independent listening, then replay of the cropped sound at two speeds.
TIMES={'W10':(1.75,2.53),'Pomelo1':(4.55,5.0),'Pomelo2':(1.228,1.51),'Pomelo3':(.50,.727),'Pomelo4':(2.26,2.468),'Oil1':(8.96,9.29),'F04':(1.10,1.52),'Fruit':(1.68,2.824)}
def case(k,a,b,guide,written,old,peer=None,bad=None):
    return {'tag':k,'ref':a,'ear':b,'guide':guide,'v51':written,'r07':old,'peer':peer or [],'bad':bad}
DATA={
'W10':case('语保 W10','柚子','一个拖长的音，近 lö。','调查题面给的是果名。听感只能粗记，不据此认定本字。和放在整句里的说法对比，留意起音。','乱','乱',['Pomelo2','Oil1']),
'Pomelo1':case('人物甲 · 句一','还可以吃些柚子','停顿后近 you。','句末停了一会儿，最后才说出这个音。两版都写对了题面。','还可以吃些柚子','还可以吃些柚子',['Pomelo2','W10']),
'Pomelo2':case('人物甲 · 句二','可以吃点柚子，补充人体所需……','吃点之后近 you，后面很快接补充。','旧版和 R07 都写成了油。一次中层检索把柚子排在 74 个词的首位，最像的却是四秒多处。请听它找到的地方。','可以吃点油','可以吃点油',['W10','Oil1'],[4.385,4.692]),
'Pomelo3':case('人物甲 · 句三','柚子里含有丰富的维生素……','开头发音很短，近 ye 或 you，和后一个音连在一起。','这句和人物甲的另两句都在谈果物或营养，不能当成三个独立的人。','柚子里面有丰富的维生素','柚子里面有丰富的维生素',['Pomelo1','W10']),
'Pomelo4':case('人物乙','还吃柚子吗','吃后近 you，紧接着语气音。','题稿写的是水果。离开更早的对话，只靠这个问题，仍难排除“吃油”的解释。','还吃油吗','还吃油吗',['Oil1','W10']),
'Oil1':case('人物丙 · 对照','那勺子很油','近 you。','题稿是在说勺子很油，两个模型都写成了瓢。把这个局部声音教成“柚子”，反而会更容易找出几句果名。声音相近并不能代替意思。','那个瓢很油','那个瓢很油',['Pomelo4','W10']),
'F04':case('人物丁 · F04','打暑假工时认识的','打后近 shi-gu，和单说的水果很像。','R07 在选字时给“水果”的强度是 0.9926。这个数不能解释成正确概率。把前后的打和工一起听。','打暑假工时认识的','打水果工时认识的',['Fruit']),
'Fruit':case('语保登记音','水果','起头有明显的摩擦音，后半拖长。','R07 识别这条登记原声时写对了。换成相似读法的另一句话，仍会判断错误。','水果','水果',['F04'])}
def audio():
    clips={};manifest=json.loads((HERE/'cases8.json').read_text('utf8'))
    for k,f,r in zip(IDS,FILES,manifest['items'],strict=True):
        b=(D/f).read_bytes()
        assert k==r['id'] and r['file']==f and sha(b)==r['sha256'] and pcm(b)[0]==r['pcm']
        clips[f[:-4]]=b
    clips['W10']=(PRIVATE/'R04/语保六条/W10.wav').read_bytes()
    assert pcm(clips['W10'])[0]=='2cc24fdeeefad9b269f2175f646b5a318ba25222bfea192d1ac968cf28facb59'
    pair=next(z for z in map(json.loads,(PRIVATE/'R07/盲辨/post7.fresh.private.jsonl').read_text('utf8').splitlines()) if z['number']=='F04')
    clips['F04']=base64.b64decode(pair['utterance'].split(',')[-1],validate=True)
    clips['Fruit']=base64.b64decode(pair['word'].split(',')[-1],validate=True)
    assert pcm(clips['F04'])[0]=='bdba106be410db259773b54ff235176302e6ac6ca6592d8d7d0a1bcb6819c915'
    assert pcm(clips['Fruit'])[0]=='15fa87b73c3659f432fb807bce89bbf098a34af457dda162dffdb0e50a754095'
    return clips
def build():
    clips=audio();out=[]
    trace_data=(HERE/'grid8/traces8.json').read_bytes()
    traces=json.loads(trace_data)
    assert traces['model']=='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
    assert set(traces['cases'])==set(ORDER)
    for i,k in enumerate(ORDER):
        raw=clips[k]
        sig,s=sf.read(io.BytesIO(raw),dtype='float32')
        assert s==16000 and sig.ndim==1 and TIMES[k][1]<=len(sig)/s
        bars=np.array([np.max(np.abs(x)) for x in np.array_split(sig,270)])
        bars=(np.clip(bars/max(1e-7,np.percentile(bars,99)),0,1)**.67*100).round().astype(int)
        out.append(dict(**DATA[k],id=k,trace=traces['cases'][k],wave=bars.tolist(),sec=len(sig)/s,span=TIMES[k],key=sha(raw),audio=base64.b64encode(raw).decode('ascii')))
    src=(HERE/'listen8.template.html').read_text('utf8')
    assert src.count('__CASES__')==1
    blob=src.replace('__CASES__',json.dumps(out,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')).encode()
    TARGET.write_bytes(blob)
    print('[DONE]',TARGET,len(blob),sha(blob))
    return TARGET
if __name__=='__main__':build()
