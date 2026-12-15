"""Private playback with blinded V5.1/R07 order, revealing the explanation only after the vote."""
from pack7 import *
def rows7(name,hashes):
 p=DEST/name
 assert digest(p)==hashes[name],name
 return [json.loads(line) for line in p.read_text('utf8').splitlines()]
def make(ready=True):
 hashes=json.loads((ROOT/('listen_hashes7.json' if ready else 'listen_fresh7.json')).read_text('utf8'))
 cohorts=['fresh','extra']+(['foil'] if ready else [])
 records=[]
 notes={}
 for f in ['examples7.tsv']+(['examples7foil.tsv'] if ready else []):
  notes.update({z['clip']:z['note'] for z in csv.DictReader((ROOT/f).open(encoding='utf-8'),delimiter='\t')})
 listen={}
 for f in ['ear7fresh.tsv']+(['ear7foil.tsv'] if ready else []):
  listen.update({z['clip']:z['sound'] for z in csv.DictReader((ROOT/f).open(encoding='utf8'),delimiter='\t')})
 for part in cohorts:
  clips=rows7('post7.'+part+'.private.jsonl',hashes);keys=rows7('post7.'+part+'.key.jsonl',hashes)
  for z,k in zip(clips,keys,strict=True):
   assert z['number']==k['number'] and k['source'] in ('scene','magic','luyin','ttrjs','douyin')
   n=z['number'];note=notes[n]
   records.append(dict(**z,term=k['word'],ref=k['ref'],source=k['source'],note=note,ab=k['ab'],ear=listen.get(n,'看过两稿后选取并复听，此例的听感见上文。')))
 if ready:
  comparison={r['id']:r['ab'] for p in ('fresh','foil') for r in rows7('fixed7.'+p+'.private.jsonl',hashes)}
  blind=read('blind7.private.jsonl');keys=read('blind7.key.jsonl')
  ear=list(csv.DictReader((ROOT/'ear7.tsv').open(encoding='utf8'),delimiter='\t'))
  assert set(comparison)=={z['id'] for z in keys}
  for z,k,n in zip(blind,keys,ear,strict=True):
   assert z['number']==k['number']==n['clip']
   ab=comparison[k['id']]
   phrase={'sense':'题稿中“上学期”并不表示去上学。','dtw':'此句按机器声学相似度选出，未承诺人耳听来近似。','contrast':'预设干扰词为“'+str(k['lure'])+'”。','neighbor':'预设的相邻词为“'+str(k['lure'])+'”。'}.get(k['cohort'],'题稿中有登记词，仍需要判断具体意思。')
   if k['number']=='H20':phrase+='“太阳队”是球队名。'
   if ab[0]['text']==ab[1]['text']:phrase+='本例两稿完全相同。'
   records.append(dict(**z,term=k['word'],ref=k['ref'],source=k['source'],note=phrase,ab=ab,ear=n['word_rough']+'。'+n['sentence_rough']))
 if ready:
  traces={}
  for p in ('fresh','foil'):traces.update(json.loads((ROOT/('trace7.'+p+'.json')).read_text('utf8')))
  assert set(traces)=={z['number'] for z in records}
  for z in records:
   t=traces[z['number']]
   assert z['term']==t['word']
   used=t['used']
   z['note']+='　R07 记录中，'+('实际参与选字的词是“'+'、'.join(used)+'”。' if used else '没有登记词参与选字。')
   if used and z['term'] not in used:z['note']+='第二段录音仅用来对照变化，不能说明这个词触发了改写。'
 for r in records:assert {x['name'] for x in r['ab']}=={'V5.1','R07'}
 template=(ROOT/'listen7.html').read_text('utf8')
 template=template.replace('天台话 · 先听再判断','天台话 · V5.1 与 R07 原声盲比').replace('天台话 · R07','V5.1 与 R07 · 听辨').replace('这句话里，真说了这个词吗？','哪份识别更符合原话？')
 template=template.replace('先独立听一句，再对照教词原声。尽量分清“声音像”和“意思对得上”。','先听整句和登记词，再盲比两稿。A、B 顺序按句打乱，揭示后可看版本、题稿和听记。'+('F 和 C 是新句选例，N 是干扰组，H 是评测前封存的 24 组。' if ready else 'F 和 C 来自新句面板。')+'差异案例按结果选取，不能据此估算成功率。')
 template=template.replace('max="24"','max="'+str(len(records))+'"').replace('独立粗听　','听记　').replace('独立粗听是模型的主观记录','听记是模型的主观记录').replace('R07-听辨记录','R07-盲比记录')
 body=template.replace('__DATA__',json.dumps(records,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
 target=DEST/('review7.html' if ready else 'review7-fresh.html')
 if target.exists():assert target.read_text('utf8')==body
 else:target.write_text(body,encoding='utf8')
 print(target.name,len(records),digest(target))
 return target,len(records)
if __name__=='__main__':make('fresh' not in sys.argv)
