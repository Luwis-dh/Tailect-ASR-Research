"""Record the development-only comparison before gridC has a chance to score any material."""
from cpre8 import *
data=dict(model='gridC',base='gridB',encoder='hearB',step=2000,seed=8139,batch=128,
   work='historical diagnostics only; never current test or R08 held-back panel',
   primary='R07 cold with prior admissibility and restricted aliases: top1 on 15 novel 2-character positives; and top1 on the three old misses',
   task_success='at least two additional correct firsts including at least one additional hit on a previously missed double; do not advertise blind success',
   guard='proxy AP drop no greater than 0.02 and no more than two additional false alarm rows on the 420 empty examples under the training 1% threshold',
   secondary='independent whole-prompt proxy; raw and training-background adjusted AP; all historical panels; weak position; confusable partial matches',
   calibration='secondary, apply equally to both models: raw minus 0.30 of template q98.5 (in deviation from median q98.5), minus 0.60 log(query_frames/median_background_frames) clipped at +/- 1.0; apply to background too',
   controls='probe altered registration boundaries using already encoded real exemplars, classify synthetic padding as stress only; no changes to service without main team decision',
   known='Support and scoring labels from previously opened panels. The initial numbers have already been seen when evaluating gridB.',
   files={u.name:digest(u) for u in (B/'gridB.pt',B/'gridnet8.py',B/'dialoggrid8.py',D/'hearB.pt',
                                  HERE/'cpre8.py',HERE/'confusers.pt',HERE/'ctrain8.py',Path(__file__))})
if __name__=='__main__':
    target=HERE/'design8.json'
    body=json.dumps(data,indent=1,sort_keys=True)+'\n'
    if target.exists():assert target.read_text()==body
    else:
        with target.open('x') as f:f.write(body)
    note('[DESIGN]',digest(target))
