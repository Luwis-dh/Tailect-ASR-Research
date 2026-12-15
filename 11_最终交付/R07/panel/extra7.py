"""Selected after reading transcripts. These illustrative clips are not a new blind sample."""
from pick7 import *
def extra():
 g,plan,hy,state,layout,source=readset('fresh')
 assert json.load(open(D/'review7.fresh.json'))['files']=={k:sha(v) for k,v in layout.items()}
 audio={z['id']:z['audio'] for z in rows(D/'fresh.inputs.jsonl')}
 enrol={r['ref']:r['audio'] for r in rows(P.parent/'learn.jsonl') if r['kind']=='word' and r['ref'] in SOLO}
 by={z['id']:i for i,z in enumerate(g)}
 take=['C01','C17','C20','C30','C31','C34','C40']
 key=[];sounds=[]
 for t in rows(D/'qual7.fresh.private.jsonl'):
  n=t['number']
  if n not in take:continue
  i=by[t['id']];z=g[i];w=t['word']
  assert z['source']=='magic' and z['sec']<13 and not t['demo']
  assert all(not re.search('电话|号码|微信|身份证|地址|账号|小区|街道|联系|[零〇一二三四五六七八九幺0-9]{5}',x) for x in [z['ref']]+[a[i] for a in hy.values()])
  sounds.append(dict(number=n,word=pack(enrol[w]),utterance=pack(audio[z['id']])))
  key.append(dict(number=n,id=z['id'],part='fresh',word=w,cohort=z['cohort'],source=z['source'],lure=z['lure'],ref=z['ref'],category=t['event'],ab=pair7(z['id'],hy['V51'][i],hy['R07'][i]),r06=hy['R06'][i],delta=state['R07'][i]['err']-state['V51'][i]['err']))
 assert len(key)==len(take)
 for suffix,v in [('private',sounds),('key',key)]:
  n='post7.extra.'+suffix+'.jsonl';lines7(n,v)
  print(n,(D/n).stat().st_size,sha(D/n))
if __name__=='__main__':extra()
