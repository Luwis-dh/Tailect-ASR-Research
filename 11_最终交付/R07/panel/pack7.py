"""Package only the sealed non-call clips for private local playback. No predictions required."""
from pathlib import Path
import os,sys,json,csv,hashlib
ROOT=Path(__file__).resolve().parent
DEST=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R07'/'盲辨'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):
 path=DEST/name
 assert digest(path)+'  R07/panel/'+name in (ROOT/'lock7.sha256').read_text().splitlines()
 return [json.loads(line) for line in path.read_text('utf8').splitlines()]
def run():
 blind=read('blind7.private.jsonl');keys=read('blind7.key.jsonl')
 assert digest(ROOT/'ear7.tsv')+'  R07/panel/ear7.tsv' in (ROOT/'cold7.sha256').read_text().splitlines()
 notes=list(csv.DictReader((ROOT/'ear7.tsv').open(encoding='utf8'),delimiter='\t'))
 assert len(notes)==len(blind)==len(keys)==24
 predicts=None
 if len(sys.argv)>1:
  assert sys.argv[1]=='compare'
  predicts={r['id']:r['ab'] for r in map(json.loads,(DEST/'comparison7.private.jsonl').read_text('utf8').splitlines())}
  assert set(predicts)=={r['id'] for r in keys}
 out=[]
 for z,k,n in zip(blind,keys,notes,strict=True):
  assert z['number']==k['number']==n['clip'] and k['source'] in ('magic','scene','luyin','douyin','ttrjs')
  note={
   'sense':'这句说的是学校和上学期。字串相同，未必表示去上学。',
   'dtw':'由频谱和时间轨迹自动挑选的相似片段。题稿未出现登记词，机器相似不保证人听着也像。',
   'contrast':'题稿中的“'+str(k['lure'])+'”可能诱发近音或时间词混淆，需结合整句辨别。',
   'neighbor':'题稿含“'+str(k['lure'])+'”。两词是预先列出的干扰组合，未断定同音。',
   'nonmagic':'这一来源没有可确认的人物编号。注意词在句中的读法和教词时是否一致。',
   'unseen':'本轮实训中没有这个标记人物，旧面板听过该人物的其他录音。',
   'seen':'这个标记人物在本轮实训中另有录音，当前句是新稿。'
  }[k['cohort']]
  if k['number']=='H20':note+=' “太阳队”是球队名，不能直接等同于天上的太阳。'
  r=dict(**z,source=k['source'],ref=k['ref'],term=k['word'],note=note,ear=n['word_rough']+'。'+n['sentence_rough'])
  if predicts:r['ab']=predicts[k['id']]
  out.append(r)
 body=(ROOT/'listen7.html').read_text('utf8').replace('__DATA__',json.dumps(out,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
 fn=DEST/('compare24.html' if predicts else 'blind24.html')
 if fn.exists():assert fn.read_text('utf8')==body
 else:fn.write_text(body,encoding='utf8')
 print(fn,digest(fn))
if __name__=='__main__':run()
