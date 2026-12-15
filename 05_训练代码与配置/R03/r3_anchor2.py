"""Dev1 directional review. Concept clues selected after internal listening; no names, places, transcripts."""
from pathlib import Path as P
import hashlib,json,sys,re
import R02_metrics as m
def read(f):return json.loads(f.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
R=P('runs')
markers={5842:['手工','礼品','负责','摊位','安排','商品','筛选'],6113:['培训','理念','提升','负责','实施','设施'],5517:['主题','负责','宣传','组织'],4490:['努力','试试','任务','神话','圆满','完成'],4846:['放弃','太迟','投入','透支'],3267:['要求','制作']}
def main(args):
 assert __debug__ and sha(R/'R03_partition/dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
 allowed=set(map(int,(R/'R03_partition/dev1.ids').read_text().split()))
 assert markers.keys()<=allowed
 core=read(R/'R03_audit/tails_E2.json')['inputs']
 files={t:(R/f,core[t])for t,f in {'base':'R02_mid/base.jsonl','v51':'R02_mid/v51.jsonl','r02':'R02_lastdev/release.jsonl'}.items()}
 for item in args:
  t,st=item.split('@')
  assert re.fullmatch(r'(E[PC]?|F)[0-9]+',t) and re.fullmatch('best|[0-9]+',st)
  folder=R/('R03_'+t+'_dev_'+st)
  path=folder/'new.jsonl' if t[0]!='F' else R/('R03_c_dev1_R03_'+t+'_'+st)/'pred.jsonl'
  files[t]=path,read(folder/'summary.json')['hashes']['new']
 out={i:{} for i in markers}
 for t,(p,digest) in files.items():
  assert sha(p)==digest
  g={int(x['id'].split('-')[1]):x for x in map(json.loads,p.open())}
  assert set(g)==allowed
  for i,tokens in markers.items():
   assert g[i]['group']=='luyin' and len(g[i]['ref'].strip())==20
   out[i][t]=[x for x in tokens if x in m.norm(g[i]['hyp'])]
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main(sys.argv[1:])