"""Private post-hoc single-word replay with ablations. No modifications to any sealed score."""
from tutor_listen import pair
from score_reserve import *
from tutor_check import DATA
import io,base64,soundfile as sf
METHODS=['base','all','without','solo','wrong_audio','wrong_meaning','replicate']
OBS={
 'D01':'全开与只留小孩都能恢复这个称呼。删掉它、换声音或换词义都回到“小老娘舅”。同批关闭分支时的错误与首轮不同。',
 'D02':'只有声音和词义都保留时才写出去年，其他条件都写成昨天。',
 'R01':'只保留“姐姐”已能恢复称呼，删掉、换声音或换词义都回到“邻居大”。这是这一页中最清楚的称谓例子。',
 'R02':'同批对照显示恢复“今天”依赖这一条目的声音与词义。但没有哪一路把后半句“刚好”写对。',
 'R03':'只换词义仍能恢复今年。听起来像细节进步，单靠这条证据无法分开声音和句子上下文的作用。',
 'R04':'这条在首轮变坏，但同批关闭分支时也写成今年。不能直接把这个错误归给分支。',
 'R05':'删掉“今年”仍然错，反而只留“今年”恢复了。不能假设只要提高目标词权重就一定能解决冲突。',
 'R06':'把太阳的词义换掉也能写出太阳，换声音却不行。这条不能证明模型靠保存的词义写对。',
 'R07':'“上年”在这里也对。七路对照能说明输出的文字选择发生改变，无法证明多听懂了一层意思。',
 'R08':'删掉味道仍输出味道，只留它反而写成气味。判断关键还在于前面的食物名称是否听清。',
 'R09':'删掉“干什么”仍会改写，单独保留它时恢复原意。其他条目或多条共同作用值得排查。',
 'R10':'删掉“学校”仍然写成上大学，只留学校时恢复。在没有其他证据时，加入学段会改变事实。'}
def wav(x):
 f=io.BytesIO()
 sf.write(f,x,16000,format='WAV',subtype='PCM_16')
 return base64.b64encode(f.getvalue()).decode()
def control():
 a=json.load(open(P.parent/'knockout.json'))
 assert len(a)==27 and len({(z['id'],z['word']) for z in a})==27
 labels={z['id']:z for z in rows(P/'tutor_review.jsonl')}
 assert len(labels)==18
 out=[]
 for part in ('dev','reserve'):
  pred={name:{z['id']:z['text'] for z in rows(P.parent/f'{part}.{name}.jsonl')} for name in ('V51','tutor')}
  for r in a:
   if r['part']!=part:continue
   uid=r['id'];w=r['word']
   bits=''.join(str(int(present(norm(r[k]),w,True))) for k in METHODS)
   out.append(dict(part=part,id=uid,word=w,bits=bits,initial=r['initial'],same_all=r['all']==r['replicate'],same_tutor=norm(r['all'])==norm(pred['tutor'][uid]),same_v51=norm(r['base'])==norm(pred['V51'][uid]),delta=labels.get(uid,{}).get('delta')))
 for part in ('dev','reserve'):
  sel=[z for z in out if z['part']==part]
  print(part,len(sel),Counter(z['bits'] for z in sel),[sum(z[k] for z in sel) for k in ['same_all','same_tutor','same_v51']])
 lines('knock_labels.jsonl',out)
 print('knock_labels.jsonl',sha(P/'knock_labels.jsonl'))
 return {z['id']:z for z in a}
def build():
 controls=control()
 labels={z['id']:z for z in rows(P/'tutor_review.jsonl')}
 words=sorted(json.load(open(P.parent/'solo.json')))
 pred={p:{name:{z['id']:z['text'] for z in rows(P.parent/f'{p}.{name}.jsonl')} for name in ('V51','tutor','tutorrot')} for p in ('dev','reserve')}
 out=[]
 for p,i,w,f,d,snd,show,cue,title,explain in DATA:
  if not show:continue
  q,x,oid,z=pair(p,i,w)
  uid=z['id']
  assert labels[uid]['delta']==d and labels[uid]['key']==show and controls[uid]['word']==w
  assert z['source'] in {'magic','ttrjs','luyin','scene'}
  txt=[pred[p][n][uid] for n in ('V51','tutor','tutorrot')]
  seven=[controls[uid][n] for n in METHODS]
  ref=z['ref']
  if show=='D02':
   def suffix(t):
    m=re.search('(昨天|去年|今年|前天)你唱',t)
    assert m
    return t[m.start():]
   x=x[int(2.4*16000):]
   txt=list(map(suffix,txt));seven=list(map(suffix,seven));ref=suffix(ref)
  for t in [ref,*txt,*seven]:assert not re.search(r'[0-9〇一二两三四五六七八九零]{6,}|身份证|电话号码|住址',t)
  assert seven[1]==seven[-1]
  qform,sform=snd.split(' / ')
  out.append(dict(key=show,id=uid,orig=oid,part=p,word=w,other=words[words.index(w)-1],title=title,cue=cue,ref=ref,source=z['source'],text=txt,seven=seven,note=explain,obs=OBS[show],qform=qform,sform=sform,query=wav(q),sentence=wav(x),outcome=d))
 out.sort(key=lambda z:z['key'])
 assert len(out)==12 and set(OBS)==set(z['key'] for z in out)
 body=json.dumps(out,ensure_ascii=False).replace('<',r'\u003c')
 dest=P/'tutor_listen.html'
 html=(P/'tutor_template.html').read_text().replace('__PACK__',body)
 if dest.exists():assert dest.read_text()==html
 else:dest.write_text(html)
 print(dest.name,len(out),dest.stat().st_size,sha(dest))
if __name__=='__main__':build()
