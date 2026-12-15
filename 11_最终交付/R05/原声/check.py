"""Local, standard library only. Recompute acoustic and semantic counts, strict-center hits and ranks."""
from pathlib import Path
import hashlib,json,collections,statistics
D=Path(__file__).resolve().parent
def load(f):return [json.loads(t) for t in (D/f).read_text('utf8').splitlines()]
def get(f):return json.loads((D/f).read_text('utf8'))
def ap(pairs):
 if not sum(y for v,y in pairs):return None
 hits=k=0;num=0
 for score in sorted(set(v for v,y in pairs),reverse=True):
  same=[y for v,y in pairs if v==score];k+=len(same);hits+=sum(same)
  num+=sum(same)*hits/k
 return num/hits
def main():
 rows=load('gold.jsonl');s=load('speech.audit.jsonl')
 r={t['id']:t for t in s}
 a=load('alias.audit.jsonl')
 print('training',collections.Counter((z['word'],z['label']) for z in a))
 p=get('probe.out.json');res=get('result.speech.json')
 cut=get('probe.cut.json')
 assert all(cut['predictions'][k]==p['predictions'][k] for k in ('auto12','auto38','seed','negative'))
 for k in ('manual23','manual24','shift24'):
  p['predictions']['recut_'+k]=cut['predictions'][k]
  for n,v in p['stats'].items():v['recut_'+k]=cut['stats'][n][k]
 assert p['freeze']==hashlib.sha256((D/'probe.py').read_bytes()).hexdigest()
 assert hashlib.sha256((D/'gold.jsonl').read_bytes()).hexdigest()=='34ece7a7e0d1afc42fc99fa24d9da42183d815fbb35080d773e6b5821a3764a8'
 q=sorted(set(z['q'] for z in rows))
 print('q01 with top 12 training templates',collections.Counter((y,k) for _,_,y,k in p['training_rank'][:12]))
 for target in ('form','semantic','joint'):
  test=[z for z in rows if z['id'] not in ('M055','M086') and not z['qseen'] and (target=='semantic' or not z['ambiguous'])]
  scores=[];strict=0;tol=0;calls=[]
  for j,k in enumerate(q):
   b=[]
   for z in test:
    if z['q']!=k:continue
    t=r[z['id']];v=t['scores'][j];b.append((v,z[target]))
    if v>=res['threshold']:calls.append((k,z['id'],z[target]))
    if z[target] and target!='semantic':
     l,h=z['span'];c=(sum(t['loc'][j])+1)/26
     strict+=l<=c<=h;tol+=l-.25<=c<=h+.25
   if ap(b)!=None:scores.append(ap(b))
  expected=res['groups']['primary'][target]['summary']
  assert (len(test),sum(z[target] for z in test),len(calls),sum(t[-1] for t in calls),tol)==tuple(expected[h] for h in ['n','positives','calls','tp','center'])
  assert abs(statistics.mean(scores)-expected['map'])<1.e-7
  print(target,'mAP',round(statistics.mean(scores),4),'strict/tolerant center',strict,tol,'calls',calls)
 b={z['id']:z for z in rows if z['q']=='q01' and z['id'] not in ('M055','M086') and not z['ambiguous']}
 for name,elig in [('primary',lambda z:True),('strict',lambda z:z['id'] not in ('M007','M015')),('unseen',lambda z:z['seen_sp']==False),('unknown',lambda z:z['seen_sp']==None)]:
  for key,pred in list(p['predictions'].items())+[('speech',[(t['scores'][0],t['loc'][0]) for t in s])]:
   vals=[];center=0
   for t,(v,ab) in zip(s,pred):
    z=b.get(t['id'])
    if not z or not elig(z):continue
    vals.append((v,z['form']))
    if z['form']:center+=z['span'][0]<=(sum(ab)+1)/26<=z['span'][1]
   m=round(ap(vals),4);h=sum(z for v,z in sorted(vals,reverse=True)[:10])
   if key!='speech':
    ref=p['stats'][name][key]
    assert (m,h,center)==(ref['ap'],ref['h10'],ref['center'])
   print(name,key,len(vals),sum(y for v,y in vals),m,h,center)
 cash=load('cashgold.v2.jsonl');pred=load('cashscores.jsonl')
 assert len(pred)==186 and len(cash)==27 and [t['id'] for t in cash]==[t['id'] for t in pred[:27]]
 assert {z['id'] for z in cash if z['form']}=={'C14','C21'}
 assert [sum(w in z['keys'] for z in cash) for w in ('零钱','找零','找钱')]==[23,4,1]
 for method,skip,expected in [('s','',(2,28)),('from14','C14',(4,58)),('from21','C21',(1,7)),('tail14','C14',(5,48))]:
  th=.1362571716308594 if method=='s' else 3.670998096466065
  nums=tuple(sum(t['id']!=skip and t[method]>=th for t in b) for b in [pred[:27],pred[27:]])
  assert nums==expected
  print('cash',method,*nums)
if __name__=='__main__':main()
