"""仅从本机核验过的四段实测录音生成私有听辨页。"""
import base64, hashlib, io, json, os, sys, wave
from pathlib import Path

ROOT=Path(os.environ['LOCALAPPDATA'])/'Tailect/R04'
TARGET=ROOT/'称呼辨听'/'回听.html'
DIGESTS={
    'validation-5916':'65ed7e6303bcb24dc6045ff8177bb8b0d99d55dc8da1057de94e38fca5ffe402',
    'validation-2627':'62e01432ac439b4b7bf27a43aa3460f4a5a3c48b02e4f4bcd5b94c5ca2f32515',
    'validation-655':'93e36bbc6dbf85ceedee598c3841323a016d40f584be76ac815b5e54c6bafca4',
    'long_train-149':'2cee93dfb5b0331a8676ae41485e973ff9ae35e139890c73cd811196648274b2',
}
PAIR='两段参考稿都写“爷爷”。语保开发题 W08 的参考义“公公”也有近“老易”的听感。这个近音不能单独确定亲属关系。'
CASES=[
    ('validation-5916',0,4,'开头近“我老易最近……”','老姨','爷爷',PAIR+' 这里是谁的什么人？'),
    ('validation-2627',0,2.94,'中间近“他老易”','老婆','爷爷',PAIR+' 请核对称呼前的代词和后面的语境。'),
    ('validation-655',5.6,11.2,'这里提到了哪些人？','姥姥姥爷','爷爷奶奶','请核对先后顺序。能判断是哪一边的长辈吗？如果只能听出两位老人，可以保留这一层意思。'),
    ('long_train-149',1,14,'两处听感近“老娘”','母亲','奶奶','分别听两处称呼。两次说的是同一人吗？能确定相对谁、隔了几代吗？这是训练来源的录音，只作辨义。')
]
def sha(b):return hashlib.sha256(b).hexdigest()

def wav_bytes(pcm):
    buf=io.BytesIO()
    with wave.open(buf,'wb') as w:
        w.setparams((1,2,16000,0,'NONE','NONE'))
        w.writeframes(pcm)
    return buf.getvalue()

def build():
    items=[]
    pcm=b''
    for name,start,end,clue,v51,f1,question in CASES:
        data=(ROOT/'实测原声'/(name+'.wav')).read_bytes()
        if sha(data)!=DIGESTS[name]:raise ValueError(name+' 原声指纹与本轮实测记录不符。')
        with wave.open(io.BytesIO(data)) as w:
            a,b=round(start*16000),round(end*16000)
            if w.getparams()[:3]!=(1,2,16000) or not 0<=a<b<=w.getnframes():
                raise ValueError(name+' 格式或时间范围不符。')
            w.setpos(a)
            clip=w.readframes(b-a)
        raw=wav_bytes(clip)
        items.append(dict(source=name,source_sha256=sha(data),source_start=start,source_end=end,
                          start=len(pcm)/32000,end=(len(pcm)+len(clip))/32000,
                          clue=clue,old=v51,f1=f1,question=question,clip_sha256=sha(raw),
                          wav=base64.b64encode(raw).decode('ascii')))
        pcm+=clip
    digest=sha(json.dumps(items,ensure_ascii=False,sort_keys=True).encode())
    meta=dict(scope='R04-kin',run='R04-kin-'+digest[:10],audio_sha256=sha(wav_bytes(pcm)),
              seconds=len(pcm)/32000,result_sha256=digest)
    html=Path(__file__).with_name('kin.html.in').read_text('utf8')
    html=html.replace('/*CLIPS*/',json.dumps([meta,items],ensure_ascii=False).replace('<','\\u003c'))
    TARGET.parent.mkdir(exist_ok=True,parents=True)
    TARGET.write_text(html,encoding='utf8')
    return TARGET

if __name__=='__main__':
    page=build()
    print(page)
    if '--no-open' not in sys.argv:os.startfile(page)
