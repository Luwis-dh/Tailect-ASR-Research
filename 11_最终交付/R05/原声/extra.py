from draw import *
Q=[('q01','train',74942),('q02','validation',3079),('q03','train',75865),('q04','validation',3789),('q05','train',68159),('q06','validation',3172),('q07','validation',2988),('q08','validation',2906),('q09','train',69865),('q10','train',67424)]
def main():
 a=load(P/'train.jsonl');b=load(P/'validation.jsonl')
 queries=[dict(id=k,audio=(a if s=='train' else b)[i-1]['audio']) for k,s,i in Q]
 save(D/'queries.jsonl',queries)
 raw=load(D/'m0.jsonl')
 ids={z['id']:z['blind'] for z in raw}
 train=set(map(int,(D.parent/'train.ids').read_text().split()))
 print('R05 intersects',[(z['blind'],z['id']) for z in raw if z['id'].startswith('train-') and int(z['id'][6:]) in train])
 lock=load(D.parent/'panel'/'lock.gold.jsonl')
 overlap={z['id'] for z in lock+load(D.parent/'panel'/'dev.gold.jsonl')}
 print('exclude',[z['blind'] for z in raw if z['id'].startswith('train-') and int(z['id'][6:]) in overlap])
 extra=[]
 for z in lock:
  if not set(z['words']).intersection({'妻子','爷爷','母亲','爸爸'}) or 'train-'+str(z['id']) in ids:continue
  p=a[z['id']-1]['audio']
  assert '/magic/' in p
  d=z['sec']
  k=z['words'][0]
  center=(z['ref'].index(k)+len(k)/2)/len(z['ref'])*d
  start=round(max(0,min(d-4,center-2)),4)
  extra.append(dict(**z,start=start,end=min(d,start+4),audio=p))
 random.Random(351977).shuffle(extra)
 print('extra',len(extra))
 for j,z in enumerate(extra,1):z['blind']='L%03d'%j
 save(D/'extra.jsonl',extra)
if __name__=='__main__':main()
