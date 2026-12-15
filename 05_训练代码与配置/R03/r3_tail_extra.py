"""Targeted check on dev1 luyin. No generalizable estimates. Never returns audio paths."""
from pathlib import Path as P
import os,sys,json
import r3_listening as li
sp=li.sp
ac=li.ac
from r3_censor_audit import end
def main(mode):
 assert __debug__ and mode in ('draw','reveal')
 os.umask(0o077)
 root=P('runs/R03_tail_extra');root.mkdir(exist_ok=True,mode=0o700)
 rows=sp.subset('dev1')
 check=ac.read('runs/R03_audit/tails_E2.json')
 ids=check['mask_indices']['luyin_raw20']
 assert len(ids)==12
 meta=ac.read(ac.A/'validation_private.json')
 cards=[];sel={};excluded=[]
 for x in rows:
  i=int(x['id'].split('-')[1])
  if i not in ids:continue
  assert x['group']=='luyin' and len(x['ref'].strip())==20 and '110_audio' not in x['a']
  if li.safe(x['ref']):excluded.append(i);continue
  alias='X%02d'%(len(cards)+1)
  cards.append(dict(alias=alias,seconds=round(x['sec'],5),pcm=meta[i-1][3],filename_sha=li.hashname(x['a'])))
  sel[alias]=x
 assert len(cards)+len(excluded)==12
 sp.bind(root/'draw.json',dict(scope='extra',cards=cards,excluded=excluded))
 print('[TAILS]',len(cards),len(excluded),[k for k,v in sel.items() if int(v['id'].split('-')[1]) in (3267,4490,5517)])
 if mode=='draw':return
 # For the extra internal sample send only tail-presence scores and lengths. No references or outputs leave this process.
 doc={k:dict(index=int(x['id'].split('-')[1])) for k,x in sel.items()}
 paths={'base':'R02_mid/base.jsonl','v51':'R02_mid/v51.jsonl','r02':'R02_lastdev/release.jsonl','f0':'R03_c_dev1_R03_F0_1280/pred.jsonl',
        'e0':'R03_E0_dev_best/new.jsonl','e1':'R03_E1_dev_best/new.jsonl','e2':'R03_E2_dev_1280/new.jsonl'}
 for tag,name in paths.items():
  f=P('runs')/name
  assert ac.digest(f)==check['inputs'][tag]
  table={x['id']:x for x in map(json.loads,f.open())}
  for k,r in sel.items():
   t=table[r['id']]
   assert t['a']==r['a'] and t['ref']==r['ref']
   score=sp.m.score(t)
   doc[k][tag]={j:score[j] for j in ['chars','hyp_chars','delete','insert','errors','neg_miss','number_miss','uncertain']}
 sp.bind(root/'checks.json',doc)
if __name__=='__main__':main(sys.argv[1])