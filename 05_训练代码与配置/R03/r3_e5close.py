"""E5 custom backward logs the per-update exposure ledger instead of self.info.
Verify the actual artifacts independently; never synthesize a boundary file or rewrite an exit."""
import json,hashlib,socket,os,math
from pathlib import Path as P
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(P(p).read_bytes())
def main():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 os.umask(0o077)
 z=P('runs/R03_E5')
 receipt='state/R03_E5resume.receipt.json'
 d=get(receipt)
 assert d['exit']==0 and d['verified'] is False and int(P('state/R03_E5resume.rc').read_text())==3
 assert digest('logs/R03_E5resume.log')==d['log_hash']
 assert set(d['stage']['require'])-d['artifacts'].keys()=={str(z/'boundary_last_session.json')}
 assert all(digest(k)==v for k,v in d['artifacts'].items())
 corr=get(z/'correction.json')
 for a,b in [('base_code','r3_balance2.py'),('wrapper','r3_balresume.py'),('launcher','r3_balresume.sh'),('redesign','runs/R03_length/redesign.json')]:
  assert corr[a]==digest(b),a
 assert corr['steps']==[898,2342]
 replay=get(z/'replay.json')
 assert replay['n']==97 and replay['all_equal'] and replay['cleared898']
 plan=get(z/'schedule.json')
 assert len(plan)==128000 and digest(z/'schedule.json')==digest('runs/R03_E4/schedule.json')
 assert get(z/'config.json')['data']['root_adapter']=='381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec'
 pointer=get(z/'latest.json'); best=get(z/'best_proxy.json')
 assert all(best[k]==v for k,v in pointer.items()) and pointer['verified_reload'] and pointer['step']==4000
 assert pointer['signature']=='1bc24d7d89c43a13ebd3eacb378ca9f30f201b13e953cf0a2ff71ec34c076025'
 ck=z/pointer['path']
 assert get(ck/'checksums.json')==pointer['hashes'] and all(digest(ck/k)==v for k,v in pointer['hashes'].items())
 vals={}
 for step in range(0,4001,800):
  led=get(z/('shares_%08d.json'%step))
  st=led['cumulative'];groups=st['groups']
  assert st['updates']==step and sum(v['rows'] for v in groups.values())==32*step
  assert all(math.isfinite(v) for g in groups.values() for v in g.values())
  vals[step]=[sum(v['tokens']for v in groups.values()),groups['B']['rows']]
 assert led==get(z/'loss_shares.json') and vals[4000][1]==7748
 assert groups['A']['rows']==22721
 metrics=[json.loads(x.split('[METRIC] ',1)[1]) for x in P('logs/R03_E5resume.log').read_text().splitlines() if x.startswith('[METRIC] ')]
 assert metrics[-1]['event']=='target_steps' and metrics[-1]['step']==4000 and metrics[-1]['samples']==128000
 updates=[x for x in metrics if x.get('event')=='update']
 assert [x['step'] for x in updates]==list(range(801,4001))
 assert all(math.isfinite(x['loss']) and math.isfinite(x['grad_norm']) for x in updates)
 assert abs(metrics[-1]['val_body_loss']-best['val_body_loss'])<1e-7
 out=dict(step=4000,best=best,updates_since_resume=len(updates),balance_checks=vals,scheduled_joins=sum(len(x[1])-1 for x in plan),receipt=digest(receipt),verified_exit=d['exit'],original_rc=3,absent='boundary_last_session.json',ledger=digest(z/'loss_shares.json'),same_schedule=True,script=digest(__file__))
 file=z/'completion_audit.json'
 with file.open('x') as f:json.dump(out,f,sort_keys=True)
 print('[E5 VERIFIED]',digest(file))
if __name__=='__main__':main()
