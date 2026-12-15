"""Retrospective census of two promising terms and lexical foils. Restricted to allowed train and validation."""
from onecue6 import *
sys.path.insert(0,str(P))
from score import speakers,vocab,rows,norm,L
from collections import Counter
def pool2():
 audio,train,q=vocab()
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
 m=json.load(open('runs/R02_audit/validation_private.json'))
 v={**train,**{x[0]+1000000:x for x in m}}
 aud={**audio,**{1000000+i:z['audio'] for i,z in enumerate(val,1)}}
 actors=speakers(aud,v)
 learn={z['id'] for z in rows(D/'learn.jsonl') if z['id'] not in (82597,93063,98279)}
 used={actors[i] for i in learn if i in actors}
 allowed=set(map(int,open('runs/R02_audit/train.ids')))
 return [dict(id=i,source=s,audio=aud[i],group=actors.get(i),script=ref,sec=sec,pcm=pcm,new=bool(i in actors and actors[i] not in used),val=i>1000000) for i,(_,s,sec,pcm,ref,*_) in v.items() if (i in allowed or i>1000000) and i not in learn and 0<sec<=25 and not s.startswith('yubao') and ref]
def test(e,w,other,tab):
 alt={'帽子':['毛头','毛豆','矛头','冒头','冒着','馒头','木头','袜子','瓶子','帽','猫头','棒球','石头'],'姐姐':['鞋子','大鞋','大姐','姐','大街','结婚','借钱','大家','妹妹','小姐','大哥','姑娘']}[w]
 positives=[r for r in tab if w in r['script']]
 neg=sorted([r for r in tab if w not in r['script'] and any(k in r['script'] for k in alt)],key=lambda z:(min(j for j,k in enumerate(alt) if k in z['script']),hashlib.sha256(z['pcm'].encode()).hexdigest()))[:96]
 used=set();g=[]
 for r in sorted(positives+neg,key=lambda r:r['sec']):
  if r['pcm'] not in used:g.append(r);used.add(r['pcm'])
 print('[COLLECTION]',w,len(g),len(positives))
 audio={'姐姐':'Sister.wav','帽子':'Hat.wav'}
 for tag in ('V51','paired','wrong_audio','wrong_meaning'):
  d=None
  if tag!='V51':d,_=prompt(e,engine.read_audio(D/'demos'/audio[other if tag=='wrong_audio' else w]),other if tag=='wrong_meaning' else w)
  for j in range(0,len(g),16):
   a=g[j:j+16];v=e.recognize([engine.read_audio(r['audio']) for r in a])
   for r,z in zip(a,v):r[tag]=norm(z['hyp'])
  if d:d.remove()
  print('[PRED]',w,tag)
 def stats(sub):
  data=dict(n=len(sub),voices=len(set(r['group'] for r in sub if r['group'])),unknown=sum(r['group'] is None for r in sub),scripts=len(set(r['script'] for r in sub)))
  for tag in ['V51','paired','wrong_audio','wrong_meaning']:
   data[tag]=sum(w in r[tag] for r in sub)
  data['gain']=[r['id'] for r in sub if w in r['paired'] and w not in r['V51']]
  data['loss']=[r['id'] for r in sub if w not in r['paired'] and w in r['V51']]
  data['edit']=[sum(L.distance(r[tag],r['script']) for r in sub) for tag in ('V51','paired')]
  return data
 positive=[r for r in g if w in r['script']]
 z={k:stats(sub) for k,sub in [('all',positive),('magic',[r for r in positive if r['source']=='magic']),('other',[r for r in positive if r['source']!='magic']),('new',[r for r in positive if r['new']]),('validation',[r for r in positive if r['val']]),('foil',[r for r in g if w not in r['script']]),('mah',[r for r in g if '毛头' in r['script']])]}
 print(w,z['all'],z['foil'])
 with open(D/('census_'+audio[w]+'.json'),'x') as f:json.dump(g,f,ensure_ascii=False)
 return z
if __name__=='__main__':
 torch.set_num_threads(2)
 tab=pool2();e=old()
 out={w:test(e,w,b,tab) for w,b in [('帽子','姐姐'),('姐姐','帽子')]}
 with open(D/'census.json','x') as f:json.dump(out,f,ensure_ascii=False,indent=2)
