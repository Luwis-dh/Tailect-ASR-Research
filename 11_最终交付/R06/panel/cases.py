"""Six deliberately chosen contrasts for error analysis. Never reuse as a score."""
from make import *
import soundfile as sf
import numpy as np
import io,base64
cases=[
 ('transfer',158,'validation-6161','手指头',11.2,'第一组 · 手指','他在操作手机，最后说全用上的是手机，还是手指头？','V5.1 把“所有的手指头”写成了“所有手机”。R06 保留了手指头，也保留了前面“按跳、按趴”的动作。'),
 ('transfer',37,'validation-3270','手指头',0,'第一组 · 手指','朋友少到可以用什么数过来？听听“手指头”在这里变成了什么。','V5.1 保留了用手指数朋友的说法。R06 写成“小石头都会数的”，动作的主语也跟着变了。'),
 ('transfer',403,'validation-6166','妻子',5.4,'第二组 · 妻子','诗句形容的是他和谁？接下来提到的是教师还是教学？','V5.1 保留了妻子，R06 写成了人名“玉珂”。两版又都把“对教师的赞美”写成“对教学的赞美”。这里仅按录音和参考稿复核。'),
 ('lock',148,'train-122017','妻子',5.0,'第二组 · 妻子','吉娜和朗朗是什么关系？再听一次前面另一位嘉宾的名字。','R06 用“老婆”表达了妻子这层关系。V5.1 写成了“玉哥”。两版都没写对参考中的张国立，分别出现了张立刚和张立国。'),
 ('transfer',307,'validation-5796','姐姐',1.3,'第三组 · 整句','姐姐是谁的姐姐？听清三个名字，尤其第二个更接近第一个还是第三个。','参考写的是“顾森西的姐姐”。R06 写成“顾森湘的姐姐”，V5.1 漏掉了这层关系。复听时第二次人名更像第一次的“顾森湘”，第三次才听到较清楚的“顾森西”。方音、说者口误和参考修订都有可能，请结合原声判断。只按“姐姐”命中无法核实关系。'),
 ('transfer',535,'validation-5537','今年',0,'第三组 · 整句','今年和去年分别在做什么？最后一段是谁发来什么请求？','R06 把“今年盖楼、去年叠猫猫”连同请求内容一起找回来了。V5.1 写成了两个人名，失去了两年活动的对照。')]
def build():
 a=[]
 for no,(part,i,idx,word,start,pair,question,remark) in enumerate(cases,1):
  gold=rows(P/(part+'.gold.jsonl'));inp=rows(P/(part+'.inputs.jsonl'))
  z=gold[i];u=inp[i]
  assert idx==z['id']==u['id'] and z['source']=='magic' and word in z['ref']
  x,s=sf.read(u['audio'],dtype='float32')
  assert s==16000 and 1<len(x)/s<18 and x.ndim==1
  f=io.BytesIO();sf.write(f,x,s,format='WAV',subtype='PCM_16')
  text=[next(z['text'] for z in rows(P.parent/f'{part}.{name}.jsonl') if z['id']==idx) for name in ['V51','R06']]
  tags=('确认集，未用本轮实训同稿。' if part=='lock' else '与原训练同稿。'+('本轮实训见过此人物标识。' if z['seen_learn'] else '本轮实训未见此人物标识。'))
  a.append(dict(id=idx,key=f'T{no:02d}',word=word,pair=pair,ref=z['ref'],text=text,start=start,question=question,remark=remark,tags=tags,wav=base64.b64encode(f.getvalue()).decode()))
 body=json.dumps(a,ensure_ascii=False).replace('<',r'\u003c')
 dest=P/'contrast.heard.html'
 dest.write_text((P/'contrast_template.html').read_text().replace('__PACK__',body))
 print(dest.name,len(a),dest.stat().st_size,sha(dest))
if __name__=='__main__':build()
