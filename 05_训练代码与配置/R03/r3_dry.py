"""CPU-only inspection of data and supervision. No training checkpoints written."""
import json,sys,argparse
from pathlib import Path as P
import r3_censored as t,r3_dense as d
a=t.a
def dry(name,cls):
 out=P('runs')/name
 assert name.startswith('R03_')
 out.mkdir(mode=0o700)
 cfg=json.load(open('runs/R03_E0/config.json'))
 a.DUR={v[0]:v[2]for v in a.read_obj(P('runs/R02_audit/train_private.json'))}
 args=argparse.Namespace(**dict(cfg['args'],out=str(out),resume=None))
 study=cls('ce','R02_C1',3505)
 data,meta=study.make_data(args)
 assert len(data['train'])==40960
 print('[SCHEDULE]',name,len(data['train']),meta['schedule'],flush=True)
 a.atomic(out/'summary.json',meta)
if __name__=='__main__':
 dry('R03_E2_pre2',t.Censored)
 dry('R03_F0_pre2',d.Dense)
