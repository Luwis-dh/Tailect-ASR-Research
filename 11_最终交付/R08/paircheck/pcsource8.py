"""Reconcile only existing non-call group keys. No names, source IDs, paths or keys are exported."""
from pcbase8 import *
from pcold8 import old
def bridge(g):
 h=lambda s:hashlib.sha256(s.encode()).hexdigest()
 # The recorded R08 representative always maps back within the authorized train manifest.
 # Verify both formats before comparing; their lengths and salts differ.
 choices={re.fullmatch(r'MagicData_CLAM_(S[0-9]+)(?:-(.+))?',Path(r['audio']).parent.name)[1] for r in g}
 short={h('R08people'+q)[:20]:h(q)[:16] for q in choices}
 out={r['group']:short[r['group']] for r in g}
 assert len(out)==len(set(out.values()))==93 and all(len(j)==20 and len(v)==16 for j,v in out.items())
 return out
def main():
 g,tr=train();conv=bridge(g)
 bg={conv[x] for x in tr};allgroups=set(conv.values())
 arr=np.load(D/'private_bg_old.npz',allow_pickle=False)
 assert {g[int(j)]['group'] for j in arr['ids']}==tr
 result={}
 for label in ['proxy','cold']:
  query,w,src,_,_=old(label)
  def counts(q):
   qs=[t for t in q if t.get('known',True) and t.get('group')]
   return dict(total=len(q),verified=len(qs),training=sum(t['group'] in allgroups for t in qs),
       in_background=sum(t['group'] in bg for t in qs),within=sum(t['group'] in allgroups-bg for t in qs))
  result[label]=dict(query=counts(query),teacher=counts(list(src.values())))
  print('[AUDIT]',label,result[label])
 commit('source8.json',dict(program=digest(Path(__file__)),pairs=digest(D/'bg_old.json'),result=result))
if __name__=='__main__':main()

