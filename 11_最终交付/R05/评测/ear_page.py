"""Illustrative contrasts after lock only. No outputs are training labels."""
from ear_score import *
import soundfile as sf
import io,base64
def order(seed,item):
 return hashlib.sha256((seed+'/'+str(item['id'])+'/'+item['word']).encode()).hexdigest()
def audio(path,trim=False):
 a,sr=sf.read(path,dtype='float32')
 assert a.ndim==1 and sr==16000
 if trim:
  p=np.sqrt((np.pad(a,(0,-len(a)%160)).reshape(-1,160)**2).mean(1))
  i=np.flatnonzero(p>max(.00001,np.percentile(p,99)*.04))
  if len(i):a=a[max(0,i[0]*160-4800):i[-1]*160+6400]
 f=io.BytesIO();sf.write(f,a/max(abs(a).max(),.01)*.88,sr,format='WAV')
 return 'data:audio/wav;base64,'+base64.b64encode(f.getvalue()).decode()
def choose(lab,neg):
 order_types=[('full',True),('full',False),('other',True),('other',False),('part',None),('boundary',None),('negative',True),('negative',False)]
 picked=[];used=set()
 for typ,hit in order_types:
  candidates=[z for z in lab+neg if z['type']==typ and (hit is None or z['hit']==hit) and z['id'] not in used and (typ not in ('full','other') or z['strict'])]
  if not candidates:continue
  z=min(candidates,key=lambda v:(v['word'] in {w['word'] for w in picked},v.get('dist',0),order('r05demo.51127',v)))
  picked.append(z);used.add(z['id'])
 return sorted(picked,key=lambda z:order('r05view.7919',z))
def build(summary,method,output):
 rows,q,lab=labels();inputs=load(D/'lock.inputs.jsonl')
 scores=json.loads(summary.read_text());models=scores['models']
 name,fn=method.split('=',1)
 model=models[name]
 p,sep,t=fn.partition('@');p=Path(p)
 assert model['sha256']==sha(p) and scores['labels']=={k:key for k,(f,key) in PROBES.items()}
 if sep:
  assert model['threshold']==float(t)
  hit=np.load(p,allow_pickle=False).astype(np.float64)>=float(t)
 else:
  hyp={int(x['id']):norm(x['text']) for x in load(p)}
  hit=np.array([[z['word'] in hyp[r['id']] for z in q] for r in rows])
 for v,m in zip(lab,model['items'],strict=True):
  assert (v['id'],v['word'])==(m['id'],m['word']) and bool(hit[v['i'],v['j']])==m['hit']
  v['hit']=m['hit']
 neg=[]
 for i,r in enumerate(rows):
  if r['words']:continue
  for j,w in enumerate(q):
   s=w['word']
   d=0 if r['reason'].startswith('contrast:'+s+':') else (1 if set(s)&set(r['ref']) else 2)
   neg.append(dict(type='negative',id=r['id'],word=s,i=i,j=j,hit=bool(hit[i,j]),dist=d))
 selected=choose(lab,neg)
 paired={}
 for k in ('both','speech','text'):
  f=D.parent/f'lock.{k}.npy'
  assert models[k]['sha256']==sha(f)
  paired[k]=np.load(f,allow_pickle=False).astype(np.float64)>=models[k]['threshold']
 for first,second in [(True,False),(False,True)]:
  extra=[z for z in lab if z['strict'] and z['id'] not in {v['id'] for v in selected} and paired['both'][z['i'],z['j']]==first and paired['speech'][z['i'],z['j']]==second]
  if extra:selected.append(min(extra,key=lambda v:order('r05disagree.51127',v)))
 # Post-freeze explanatory examples. Includes both true and apparent false alarms.
 extras={(59106,'妈妈'):'filler',(81192,'哥哥'):'exclamation',(87342,'妻子'):'synonym',(120366,'妈妈'):'short'}
 for v in neg:
  key=(v['id'],v['word'])
  if key in extras:
   v['type']=extras[key]
   if v not in selected:selected.append(v)
 # New exact matches absent in historical R04B. Both require a semantic check.
 for i,r in enumerate(rows):
  for ident,word,typ in [(72081,'帽子','hat'),(91316,'难过','unwell')]:
   if r['id']==ident:
    j=next(k for k,w in enumerate(q) if w['word']==word)
    assert word in r['words'] and (paired['both'][i,j] or paired['speech'][i,j])
    selected.append(dict(id=ident,word=word,i=i,j=j,type=typ))
 selected.sort(key=lambda z:order('r05view.7919',z))
 data=[]
 for v in selected:
  i,j=v['i'],v['j'];r=rows[i]
  data.append(dict(id=v['id'],word=v['word'],qid=q[j]['id'],kind=v['type'],hit={k:bool(m[i,j]) for k,m in paired.items()},ref=r['ref'],a=audio(q[j]['audio'],True),b=audio(inputs[i]['audio'])))
 payload=dict(model=name,cases=data,asr=not bool(sep),hash=sha(summary))
 template=(D/'ear_template.html').read_text()
 assert template.count('__DATA__')==1 and not output.exists()
 output.write_text(template.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('<',r'\u003c')))
 print(len(data),sha(output))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('summary',type=Path);p.add_argument('method')
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();build(a.summary,a.method,a.out)
