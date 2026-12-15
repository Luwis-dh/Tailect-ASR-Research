from draw import *
def main():
 r=load(D/'cash.jsonl'); assert sha((D/'cash.jsonl').read_bytes())=='29497d66012e542d8c55bc7ea4b014c4401ce61d50a2038f578a75d145834d14'
 assert sha((D/'cash_pre.txt').read_bytes())=='8bf1ba5c4df4722e525285a749e6abb82397e60c8ca03777e5fa6a7516dbd2b1'
 a=json.load(open('runs/R02_audit/train_private.json'))
 panels={w:{t['id'] for t in load(D.parent/'panel'/(w+'.jsonl'))} for w in ['dev.gold','lock.gold','dev.alternate','lock.alternate']}
 ids=set(map(int,open(D.parent/'train.ids')))
 data=load(P/'train.jsonl')
 import sys
 sys.path.insert(0,str(D.parent/'panel'));import create
 audio,meta,qq=create.vocab()
 sp=create.speakers(audio,meta)
 speakers={sp[i] for i in ids if i in sp}
 out=[]
 for n,(z,p) in enumerate(zip(r,(D/'cash_pre.txt').read_text().splitlines()),1):
  assert n==int(p.split()[0]);i=z['i']
  bucket='wallet' if n in [2,3,4,5,8,10,11,15,16,18,19,23,24,25,26] else 'return_change' if n in [12,17,21,27] else 'pocket' if n==1 else 'cash'
  tel=[j for j in ids if a[j-1][4]==z['r']]
  obs=dict(id=z['id'],i=i,sp=z['sp'],sp_seen=sp[i] in speakers if i in sp else None,selected=z['selected'],old=z['old'],panel=[w for w in panels if i in panels[w]],same_train=[x for x in tel if x!=i],other_same_script=[t['id'] for t in r if t['r']==z['r'] and t!=z],start=round(z['start'],4),keys=[w for w in ('零钱','找零','找钱') if w in z['r']],pre=p.split()[1],type=bucket,form=n in (14,21),semantic=bucket=='cash' or n==21,joint=n in (14,21),span={14:[2.3,3.09],21:[11.64,12.24]}.get(n),uncertain=n in (1,6,7,12,21),verb=n==21)
  out.append(obs)
  if n in [14,21] or obs['panel']:print(obs)
 save(D/'cashinputs.jsonl',[dict(id=z['id'],audio=z['audio']) for z in r])
 save(D/'cashgold.jsonl',out)
 print('inputs',sha((D/'cashinputs.jsonl').read_bytes()),'gold',sha((D/'cashgold.jsonl').read_bytes()))
if __name__=='__main__':main()
