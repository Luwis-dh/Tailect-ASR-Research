"""Fixed on model-blind listening. Only existing text, audio and age of exposure were available."""
from make import *
# d=local form or compressed; r=more recognizably Mandarin-like; u=ambiguous; x=excluded
LOCK="""
0 奶奶 d nia-nia
4 爷爷 d lao-yi
6 奶奶 r nai-nai
19 爷爷 u lao-ta-gong称谓可能泛指长者
20 奶奶 r nai-nai
24 麻糍 d ching-mo-z青麻糍
25 老婆 d ny-ka
29 麻糍 d mo-z
32 天亮 u ti-liang语义不明
39 晓得 d xiao-le
44 爷爷 d lao-yi
48 晓得 d xiao-le
54 爷爷 d lao-yi
64 奶奶 d lao-nia
77 爷爷 d lao-yi
85 老公 d lao-gui
89 钞票 r cao-piao
95 晓得 d xiao-le
98 奶奶 d lao-nia
99 爷爷 d lao-yi
148 妻子 d ny-ka
150 奶奶 r nai-nai
153 爷爷 d lao-yi
160 老婆 x 敏感场景未回听
174 老公 d lao-gui
179 奶奶 d lao-nia
197 晓得 d xiao-le
198 老公 r lao-gong
202 女儿 d nu
209 爷爷 d lao-yi
222 钞票 r cao-piao
260 钞票 r cao-piao
275 爷爷 d lao-yi
283 麻糍 d ching-mo-z青麻糍
301 奶奶 d lao-nia
304 天亮 r ti-liang
311 帽子 d gui-mao尾字疑似省略
314 奶奶 r nai-nai
320 帽子 r mao-zi
325 天亮 u ti-lia天黑天亮用法不明
363 帽子 r mao-ze
371 钞票 r cao-piao
373 奶奶 r nai-nai
379 帽子 r mao-zi
389 爷爷 d lao-yi
405 钞票 r cao-piao
431 爷爷 d lao-yi
452 爷爷 r yi-yi
463 父亲 d ba-lai双人重叠
479 父亲 u fu-qin疑似官称梗
484 帽子 r mao-z
530 奶奶 r nai-nai
532 女儿 d nu
563 母亲 x 敏感场景未回听
571 奶奶 r nai-nai
580 钞票 r cao-piao
597 母亲 r mu-qin
608 父亲 x 敏感场景未回听
611 老公 r lao-gong
620 晓得 r xiao-te
621 钞票 r cao-piao
"""
TRANSFER="""
5 女儿 d nuo
35 女儿 d nuo
71 父亲 r fu-jin
72 老公 r lao-gong
100 老公 r lao-gong
215 女儿 d nu
216 老公 u lao-gu后段不全
220 女儿 r ny-er
399 老婆 d ny-cha
403 妻子 d ny-ka
519 女儿 d nuo
593 钞票 x 电话未回听
"""
def build():
 out=[]
 for part,data in [('lock',LOCK),('transfer',TRANSFER)]:
  g=rows(P/(part+'.gold.jsonl'))
  used=[]
  for s in data.strip().splitlines():
   idx,t,k,form=s.split()
   i=int(idx);z=g[i]
   assert t in z['keywords'] and z['kind']=='hard' and t in HARD,(i,t)
   used.append(i)
   out.append(dict(part=part,index=i,id=z['id'],word=t,rough=form,type=k,source=z['source'],group=z['group'],known=z['known']))
  assert set(used)=={i for i,z in enumerate(g) if z['kind']=='hard'}
  print(part,Counter(z['type'] for z in out if z['part']==part))
 lines('ear.jsonl',out);print(sha(P/'ear.jsonl'))
if __name__=='__main__':build()
