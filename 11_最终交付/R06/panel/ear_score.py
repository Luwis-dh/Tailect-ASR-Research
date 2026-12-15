"""Evaluate only the prespecified auditory strata. Never overwrite the frozen labels."""
from score import *
def score_part(part,methods,out):
 assert sha(P/'ear.jsonl')=='292036c99adb64a49ed73e2f17be4306764bf10eab411d0599a5da8427def4eb'
 heard=[z for z in rows(P/'ear.jsonl') if z['part']==part]
 gold=rows(P/(part+'.gold.jsonl'))
 result=dict(eligible=sum(z['type'] in ('d','r') for z in heard),audit=Counter(z['type'] for z in heard),models={})
 selected=[z for z in heard if z['type'] in ('d','r')]
 changes=[]
 for spec in methods:
  name,path=spec.split('=',1);pred=rows(Path(path))
  assert len(pred)==len(gold)
  lookup={z['id']:norm(z['text']) for z in pred}
  assert set(lookup)=={z['id'] for z in gold}
  rec=dict(sha256=sha(Path(path)),groups={});now=[]
  for z in selected:
   r=gold[z['index']];assert r['id']==z['id']
   t=lookup[z['id']];ref=r['ref']
   now.append(dict(id=z['id'],index=z['index'],word=z['word'],meaning=int(present(t,z['word'],True)),literal=int(present(t,z['word'])),err=L.distance(ref,t),digit=subset(t,DIG),neg=subset(t,NEG),hyp=t,ref=ref))
  if not result['models']:base=now;result['base']=name
  for key,include in [('all',lambda z:True),('dialect',lambda z:z['type']=='d'),('regular',lambda z:z['type']=='r'),('magic',lambda z:z['known']),('unknown_speaker',lambda z:not z['known']),('exclude_repeated_grandfather',lambda z:not(z['group']=='8f534ad3e2e78119' and z['word']=='爷爷')),('hat',lambda z:z['word']=='帽子')]:
   idx=[j for j,z in enumerate(selected) if include(z)]
   if not idx:continue
   bucket=defaultdict(list)
   for i in idx:bucket[(selected[i]['group'],selected[i]['word'])].append(now[i]['meaning'])
   n=len(idx);correct=sum(now[i]['meaning'] for i in idx)
   rec['groups'][key]=dict(n=n,meaning=correct,literal=sum(now[i]['literal'] for i in idx),rate=ratio(correct,n),groups=len(bucket),macro_group_word=round(float(np.mean([np.mean(v) for v in bucket.values()])),6),wins=sum(now[i]['meaning']>base[i]['meaning'] for i in idx),losses=sum(now[i]['meaning']<base[i]['meaning'] for i in idx),err=sum(now[i]['err'] for i in idx),changed=sum(now[i]['hyp']!=base[i]['hyp'] for i in idx),digit_move=sum(now[i]['digit']!=base[i]['digit'] for i in idx),neg_move=sum(now[i]['neg']!=base[i]['neg'] for i in idx))
  for old,new in zip(base,now):
   if old['hyp']!=new['hyp']:
    changes.append(dict(model=name,**new,old=old['hyp'],delta=new['meaning']-old['meaning'],letter_gap=new['err']-old['err']))
  result['models'][name]=rec
  print(name,[(k,v['meaning'],v['n'],v['macro_group_word']) for k,v in rec['groups'].items()])
 out.mkdir(exist_ok=False,parents=True)
 (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
 (out/'changes.jsonl').write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in changes))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('part',choices=['lock','transfer']);p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args()
 score_part(a.part,a.methods,a.out)
