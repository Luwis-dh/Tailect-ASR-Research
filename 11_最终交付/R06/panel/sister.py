"""Private one-word comparison. No changes to other listening pages."""
from tutor_listen import pair
from score_reserve import *
import io,base64
import soundfile as sf
def wav(x):
 f=io.BytesIO();sf.write(f,x,16000,format='WAV',subtype='PCM_16')
 return base64.b64encode(f.getvalue()).decode()
def build():
 stats=json.load(open(P.parent/'cuestats.json'))
 g=rows(P/'reserve.gold.jsonl')
 aud,m,_=vocab()
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'));v=json.load(open(V/'validation_private.json'))
 sp=speakers({**aud,**{1000000+i:r['audio'] for i,r in enumerate(val,1)}},{**m,**{1000000+z[0]:z for z in v}})
 views=['reserve.V51.jsonl','cue.paired.jsonl','cue.wrong.jsonl','cue.absent.jsonl']
 pred=[rows(P.parent/f) for f in views]
 for r in pred:assert [z['id'] for z in g]==[z['id'] for z in r]
 refs=[z for z in rows(P.parent/'learn.jsonl') if z['id'] not in (93063,98279,82597)]
 assert [z['id'] for z in refs if '姐姐' in z['ref']]==[68261]
 assert sp[119380]!=sp[82548]
 assert {sp[119380],sp[82548]}.isdisjoint({sp[z['id']] for z in refs if z['id'] in sp})
 print('Distinct raw folder tags?',Path(aud[119380]).parent!=Path(aud[82548]).parent)
 sample=[]
 for i,desc,cue,note in [(273,'邻居的称呼',2.6,'听“邻居”后面短促的一声。指定词音和文字后，称呼从“大”变成“姐姐”，后面的代词也写成了“她”。后半句的动作仍有省略。'),(318,'说到一个人的姐姐',1.15,'听“他那”附近元音稍拖长的一声，接近 na-da。称呼从“大鞋”变为“姐姐”。参考中的两个人名在原声里不易分辨，不能据此说模型恢复了完整的人物关系。')]:
  q,x,k,z=pair('reserve',i,'姐姐')
  assert k==68261 and z['source']=='magic' and z['known'] and h(sp[int(z['id'].split('-')[1])])[:16]==z['group']
  assert pred[1][i]['pos']=='姐姐'
  assert [present(norm(r[i]['text']),'姐姐',True) for r in pred]==[False,True,False,False]
  text=[r[i]['text'] for r in pred]
  assert all(not re.search('身份证|电话号码|住址|[0-9]{6,}',s) for s in text+[z['ref']])
  sample.append(dict(id=z['id'],group=z['group'][:8],title=desc,start=cue,reading=note,other=pred[1][i]['neg'],ref=z['ref'],text=text,audio=wav(x)))
 qr=wav(q)
 rates={k:d['perword']['姐姐'] for k,d in stats.items()}
 assert rates==dict(V51=[1,4],paired=[3,4],wrong=[1,4],absent=[1,4])
 parts=dict(q=qr,sample=sample)
 body=json.dumps(parts,ensure_ascii=False).replace('<',r'\u003c')
 dest=P/'sister.html'
 content=(P/'sister_template.html').read_text().replace('__DATA__',body)
 if not dest.exists():dest.write_text(content)
 else:assert dest.read_text()==content
 print('hash',sha(dest),len(content))
if __name__=='__main__':build()
