"""Retrospective diagnostic on R07's returned hit list only. No threshold selection; no model changes."""
from review7 import *
def run(part):
 g,plan,hy,state,layout,source=readset(part)
 files=json.load(open(D/('review7.'+part+'.json')))['files']
 assert all(files[k]==sha(p) for k,p in layout.items())
 reports={z['id']:z.get('hits',[]) for z in source['R07']}
 b=state['V51'];c=state['R07']
 table=defaultdict(Counter);why=Counter()
 for i,z in enumerate(g):
  raw=reports[z['id']];w={r['word'] for r in raw};used={r['word'] for r in raw if r.get('used')}
  eligible=plan[i]['eligible'];target=plan[i]['target']
  why.update(str(r.get('reason','?')) for r in raw)
  assert used<=w<=SOLO
  gain=c[i]['extended']-b[i]['extended'];loss=b[i]['extended']-c[i]['extended'];fp=c[i]['extra']-b[i]['extra']
  changed=hy['V51'][i]!=hy['R07'][i]
  groups=['all',z['cohort']]
  if z['target'] and z['lure']:groups+=['pair/'+z['target']+'←'+z['lure']]
  if z['cohort']=='contrast':groups+=['word/'+z['target']]
  if z['cohort']=='dtw':groups+=['dtw/'+z['target']]
  if z['cohort'] in ['contrast','neighbor','dtw']:groups+=['all_absent']
  for name in groups:
   r=table[name]
   r.update(dict(n=1,eligible=len(eligible),targetN=len(target),changed=int(changed),hits=len(w),hit_rows=int(bool(w)),used=len(used),used_rows=int(bool(used)),hit_pos=len(w&eligible),used_pos=len(used&eligible),hit_lure=len(target&w),used_lure=len(target&used),used_unmatched=len(used-plan[i]['allowed']),target_generated=len(c[i]['targeted']),before_target_generated=len(b[i]['targeted']),target_added=len(c[i]['targeted']-b[i]['targeted']),target_lost=len(b[i]['targeted']-c[i]['targeted']),gain=len(gain),gain_used=len(gain&used),gain_hit=len(gain&w),loss=len(loss),extra_new=len(fp),extra_used=len(fp&used),changed_unmarked=int(changed and not used),marked_unchanged=int(not changed and bool(used))))
 print(part,'all',dict(table['all']))
 print('reasons',why)
 for name in ['unseen','seen','control','nonmagic','all_absent','contrast','neighbor','dtw','sense']:
  if name in table:
   a=table[name];print(name,{k:a[k] for k in ('n','hit_rows','used_rows','changed','targetN','hit_lure','used_lure','target_generated','gain','gain_used','extra_new','extra_used')})
 if part=='foil':
  for name in sorted(k for k in table if k.startswith(('word/','pair/')) and (k.startswith('word/') or table[k]['hit_lure'])):
   a=table[name];print(name,*[a[k] for k in ('targetN','hit_lure','used_lure','before_target_generated','target_generated')])
 out=dict(files=files,reason=why,groups=table)
 json7('routeaudit7.'+part+'.json',out);print(sha(D/('routeaudit7.'+part+'.json')))
if __name__=='__main__':run(sys.argv[1])
