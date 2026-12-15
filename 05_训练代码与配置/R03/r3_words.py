"""42 short reference items. Noncall, checked dev1 only. Train counts are lexical possibilities, not spoken confirmations."""
from r3_priority import prepare,ac,sp,m,P,hashname,safe
import os,sys,hashlib,json,re
from r3_witness_run import read_approved
from collections import Counter
def main(mode):
 assert __debug__ and mode in ('draw','reveal')
 os.umask(0o077)
 pred,ref,hashes=prepare(3)
 md=ac.read(ac.A/'validation_private.json')
 ids=sorted((i for i,r in ref.items()if r['group']=='yubao_sentence' and 1<=len(m.norm(r['ref']))<=4),key=m.alias)
 assert len(ids)==42
 cards=[];shown={};truth={};transfer={};blocked=[]
 used=['base','v51','vcontrol','r02','E3','EC0','F1','F2','E5']
 for n,i in enumerate(ids,1):
  x=ref[i];idx=int(i.split('-')[1])
  k='W%02d'%n
  assert '110_audio' not in x['a'] and md[idx-1][0]==idx and md[idx-1][1]=='yubao_sentence' and x['sec']<=21
  cards.append(dict(alias=k,seconds=round(x['sec'],5),pcm=md[idx-1][3],filename_sha=hashname(x['a'])))
  if not (safe(x['ref']) and all(safe(pred[t][i]['hyp']) for t in used)):
   blocked.append(k);continue
  shown[k]={t:pred[t][i]['hyp']for t in used}
  truth[k]=x['ref']
 out=P('runs/R03_Words');out.mkdir(mode=0o700,exist_ok=True)
 sp.bind(out/'draw.json',dict(scope='words',cards=cards,proof=dict(script=ac.digest(__file__),inputs=hashes)))
 if mode=='reveal':
  proof=ac.read('R03_words_observation.json')
  assert proof['draw']==ac.digest(out/'draw.json') and set(proof['records'])==set(x['alias']for x in cards)
  assert all(re.fullmatch('[0-9a-f]{64}',s) for s in proof['records'].values())
  train=Counter(m.norm(r[3])for r in read_approved(P.cwd(),'train'))
  assert sum(train.values())==125609
  for k,label in truth.items():
   v=m.norm(label)
   transfer[k]=dict(exact=int(train[v]),contains=sum(n for a,n in train.items()if v in a and v!=a))
  sp.bind(out/'panel.json',dict(blind=ac.digest('R03_words_observation.json'),display=shown,ref=truth,exposure=transfer,hidden=blocked))
 print('[WORDS]',mode,len(cards),len(blocked),ac.digest(out/'draw.json'))
if __name__=='__main__':main(sys.argv[1])
