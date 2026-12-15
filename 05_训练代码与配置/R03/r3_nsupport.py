"""Count exact number interventions in training schedules. No validation/test data."""
import os,hashlib,json,re,collections,itertools
from pathlib import Path as P
from r3_witness_run import read_approved
import R02_metrics as m
def setup():
 meta=json.loads(P('runs/R02_audit/train_private.json').read_bytes())
 rows=read_approved(P.cwd(),'train')
 assert len(rows)==125609 and len(meta)==129270
 stats={};allowed={}
 for i,source,path,t in rows:
  nums,facts=m.numbers(t)
  x=meta[i-1]
  stats[i]=nums,facts
  if x[1]=='magic' and x[5] and 'unknown' not in x[5].lower() and 1.4<x[2]<=7.5 and 1.9<len(m.norm(t))/x[2]<6.35 and t.strip().endswith(('。','？','！','!','?')) and len(nums)==len(facts)==1:
   allowed[i]=(facts[0][0],facts[0][1])
 return stats,allowed,meta
def main():
 os.umask(0o077)
 stats,allowed,meta=setup()
 evidence={}
 for name in ('E3','E4','EC0','EP0','F2'):
  f=P('runs/R03_'+name+'/schedule.json')
  if not f.is_file():continue
  a=json.loads(f.read_bytes())
  counts=collections.Counter()
  seq=set(tuple(x[1])for x in a)
  assert all(i in stats for t in seq for i in t)
  for z in a:
   ids=z[1];whole=[stats[i]for i in ids]
   counts['n']+=1
   if len(ids)<2:continue
   counts['joined']+=1
   if sum(bool(nums)for nums,_ in whole)>=2:counts['two_numbers']+=1
   if sum(bool(facts)for _,facts in whole)>=2:counts['two_unit_numbers']+=1
   if ids[0]!=ids[-1] and tuple(reversed(ids))in seq:counts['reversed']+=1
   if ids[0]==ids[-1] and whole[0][0]:counts['real_repeat_numeric']+=1
   if ids[0]==ids[-1] and len(set(ids))==2 and whole[0][0] and whole[1][0]:counts['aba_numeric']+=1
  evidence[name]=dict(stats=dict(counts),plan=hashlib.sha256(f.read_bytes()).hexdigest())
 buckets=collections.defaultdict(list)
 for i in allowed:buckets[meta[i-1][5]].append(i)
 def pair(a,b):
  return allowed[a][0]!=allowed[b][0] and meta[a-1][4]!=meta[b-1][4] and 2*max(meta[a-1][2],meta[b-1][2])+min(meta[a-1][2],meta[b-1][2])<20
 candidate=[(a,b)for z in buckets.values() for a,b in itertools.combinations(z,2) if pair(a,b)]
 seen=set()
 for a,b in sorted(candidate,key=lambda ab:(int(allowed[ab[0]][1]!=allowed[ab[1]][1]),ab)):
  if a not in seen and b not in seen:seen.update([a,b])
 out=dict(history=evidence,single=len(allowed),speakers=len(buckets),texts=len(set(meta[i-1][4]for i in allowed)),
     same_voice_pairs=len(candidate),same_unit_pairs=sum(allowed[a][1]==allowed[b][1] for a,b in candidate),greedy_no_reuse=len(seen)//2)
 f=P('runs/R03_Nsupport');f.mkdir(mode=0o700)
 (f/'summary.json').write_text(json.dumps(out,sort_keys=True));print('[NUM SUPPORT]',len(allowed),len(seen)//2)
if __name__=='__main__':main()
