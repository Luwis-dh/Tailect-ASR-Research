"""Audit only the precomputed tutor vs V5.1 reserve changes. No training or primary score edits."""
from score_reserve import *
# Hearing of word and sentence, quality of lexical change, represented in the private player.
# match: f=close, p=partial. delta: g=genuine lexical gain, l=loss, a=both already conveyed the meaning.
DATA=[
 ('dev',37,'小孩','f','g','xia-la-ning / xia-la-niu','D01',0,'幼儿称呼','两处前三节很接近，句末鼻音有差别。小老肉、小老娘舅都不符合这里的称呼。'),
 ('dev',411,'去年','f','g','so-ni / zo-ni','D02',0,'时间词','这里拿上一年的表现作比较。前面的称呼和问话已剪去，末尾原声还可听到近“好”的音，原参考只写到“最”。'),
 ('reserve',21,'今天','f','l','ki-ning / ki-nien','R04',5,'今天变今年','两版的大部分文字一样，最后几个字改变了机会截止的时间。句中尾音介于两者之间，判定沿用参考。'),
 ('reserve',171,'爸爸','p','a','ba / ba-ma','',0,'父母','他爸妈和他的父母都包含父亲。两种说法不应当作失去爸爸词义，两版对其他人物的描述也都有误。'),
 ('reserve',177,'爸爸','p','a','ba / ba-ba ma-ma','',0,'父母','我们爸妈和我爸妈都指父母。改动的是代词，命中差来自规则收录了我爸。'),
 ('reserve',241,'干什么','p','l','zo-yu-go / zo-ya','R09',11,'过度改写','“没干啥”是说自己没做多少事。“学的也没啥用”却是对所学内容作出了价值判断。'),
 ('reserve',246,'回来','f','l','chü-lai / shou chü-la','',0,'动作','“收回来”听感上与目标后两节相近。变成“手转了”后动作丢失，整句其余部分仍不够清楚。'),
 ('reserve',266,'明天','f','g','ti-nia / ti-nia','',0,'时间词','开头时间从晚上改成明天，后面动作仍错，不能计作完整理解。'),
 ('reserve',273,'姐姐','f','g','da / da','R01',2.3,'邻居称谓','单音 da 在邻居后面。识别出姐姐后，后文也用了“她”。但“让我”与“我能”的意思还有差别。'),
 ('reserve',283,'太阳','f','g','nie-dau / nie-dau','R06',1.8,'错配也能对','“太阳晒得有点大”符合语境。把全部词义向量错位后仍然能识别，不能仅凭这一处判定词义向量起了作用。'),
 ('reserve',390,'明天','f','g','ti-nia / ti-nia','',0,'时间词','开头修正了时间，仍多出“上”字，主体和后面的动作没有说清。'),
 ('reserve',467,'今天','f','g','ki-ning / ki-ning','',0,'今天与明天','首词改对，错配也改对首词。错配把后面的明天误成了天亮。'),
 ('reserve',472,'今年','f','l','ki-ni / ki-ni','R05',.5,'今年变今天','先说每年，再说最后一年，中间应该是今年。新结果与全句的时间范围相冲突。'),
 ('reserve',474,'今天','f','g','ki-ning / gi-ning','R02',0,'只对了半句','前两个字恢复了今天。后两个字“刚好”却写成“讲好”，尚不能说整句正确。'),
 ('reserve',522,'去年','f','a','so-ni / so-ni','R07',0,'上年与去年','“上年”和“去年”在这里都指前一年。新增字面命中没有带来时间信息增量。后面的营地名称也应核对。'),
 ('reserve',586,'今年','f','g','ki-ni / ki-ni','R03',0,'今年与这几年','原录音只有半句。从“这几年”缩小到“今年”更贴近参考。错配情况下同样出现今年。'),
 ('reserve',611,'学校','f','l','ho-dao / ho-dao','R10',0,'凭空添加学段','原声和参考只提到在学校运动。换成“上大学”多了一层未经证实的学段信息。'),
 ('reserve',624,'味道','p','a','mi-dao / khi-dao','R08',.8,'气味与味道','句中的首音较接近 khi。气味与味道都能表达感官感受，但两版把海鲜分别写成了海蒜和海水。')]
def pending():
 return {p:[z for z in DATA if z[0]==p] for p in ('dev','reserve')}
def audit():
 a=json.load(open(P.parent/'reservefirst.json'))
 labels=a['models']['tutor']['keyword']['solo']
 changed={(u,w):k for k in ['gain','loss'] for u,w in labels[k]}
 got=set();out=[]
 for p,items in pending().items():
  gold=rows(P/(p+'.gold.jsonl'))
  pred={name:{z['id']:z['text'] for z in rows(P.parent/f'{p}.{name}.jsonl')} for name in ('V51','tutor','tutorrot')}
  for part,i,w,f,d,snd,show,cue,title,explain in items:
   z=gold[i];u=z['id'];assert w in z['keywords']
   scores={k:present(norm(r[u]),w,True) for k,r in pred.items()}
   assert scores['V51']!=scores['tutor']
   move='gain' if scores['tutor'] else 'loss'
   if p=='reserve':
    assert changed[(u,w)]==move
    got.add((u,w))
   assert d=='a' or (d=='g')==scores['tutor']
   out.append(dict(part=p,index=i,id=u,key=show,word=w,source=z['source'],rough=snd,match=f,delta=d,flags=scores,change=move,explain=explain))
 assert got==set(changed)
 for group,include in [('all',lambda z:True),('magic',lambda z:z['source']=='magic'),('other',lambda z:z['source']!='magic')]:
  x=[z for z in out if z['part']=='reserve' and include(z)]
  print(group,Counter(z['delta'] for z in x),Counter(z['change'] for z in x),Counter(z['delta'] for z in x if z['flags']['tutorrot']!=z['flags']['tutor']))
 lines('tutor_review.jsonl',out)
 print('hash',sha(P/'tutor_review.jsonl'))
if __name__=='__main__':audit()
