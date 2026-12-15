"""Power under a simple independent paired-event model. This is not a replacement for clustered intervals."""
from group8 import *
from scipy.stats import binom
from functools import lru_cache
import math,traceback
DISCORD=(.05,.10,.20,.40)
GAIN=(.03,.05,.10)
@lru_cache(None)
def critical(n):
    # For D discordant pairs, conditional fair-coin tail <= .025.
    d=np.arange(n+1)
    lower=binom.ppf(.025,d,.5).astype(int)-1
    assert np.all(binom.cdf(lower,d,.5)<=.025+1e-10)
    assert np.all(binom.cdf(lower+1,d,.5)>.025-1e-10)
    return d,lower
def detect(n,p,delta):
    if not n or not 0<=delta<=p:return None
    d,c=critical(n)
    chance=.5+.5*delta/p
    prob=binom.cdf(c,d,chance)+binom.sf(d-c-1,d,chance)
    return float(binom.pmf(d,n,p)@prob)
def run(n,p):
    out={str(round(100*g)):round(detect(n,p,g),7) if g<=p else None for g in GAIN}
    x=detect(n,p,0)
    assert x<=.05+1.e-6
    mde=None
    if detect(n,p,p)>=.8:
        lo,hi=0,p
        for _ in range(24):
            mid=(lo+hi)/2
            if detect(n,p,mid)>=.8:hi=mid
            else:lo=mid
        mde=round(hi,7)
    return dict(chance_reject_under_null=round(x,7),gain_pp=out,mde80=mde)
def calculations(n):
    true=(n+3)//4
    return dict(n=n,step=round(1/n,7),net3=(3*n+99)//100,net5=(5*n+99)//100,hit25=true,
                max_fp_for75_when_hit25=true//3,
                upper_rate_zero_events_95=round(1-.05**(1/n),7),
                scenarios={str(round(100*p)):run(n,p) for p in DISCORD})
def power8():
    assert detect(5,.4,.4)==0 and abs(detect(6,.4,.4)-.4**6)<1e-10
    assert abs(detect(6,1,1)-1)<1e-10 and abs(detect(6,1,0)-1/32)<1e-10
    candidates=set()
    data=json.load(open(ROOT8/'strata8.json'))['panels']
    usage={}
    for part,p in data.items():
        n=p['n'];dur=p['seconds'];blocks=p['blocks']
        usage[part]=dict(rows=n,blocks=blocks,hours=round(dur/3600,6),max_added_per_100=n//100,
                         zero_fp_95_per_hour=round(-math.log(.05)*3600/dur,6),
                         zero_bad_row_95_upper=round(1-.05**(1/n),7),
                         zero_bad_block_95_upper=round(1-.05**(1/blocks),7))
        for k,v in p['denominators'].items():
            for key in ('events','positive_types','held','held_words','held_blocks','blocks'):
                if v[key]>0:candidates.add(v[key])
    for part,p in json.load(open(ROOT8/'catalog8.json')).items():
        for g,v in p['events'].items():
            for key in ('n','words','speaker_or_blocks'):
                if v[key]>0:candidates.add(v[key])
    table={str(n):calculations(n) for n in sorted(candidates)}
    grid=[25,50,75,100,125,150,175,200,225,250,300,350,400,450,500,600,700,800,900,1000,1100,1200,1300,1400,1500,1600,1800,2000,2200,2400,2600,2800,3000,3250,3500,3750,4000,4500,5000,5500,6000,6500,7000,7500,8000]
    plan={}
    for p in DISCORD:
        plan[str(round(p*100))]={str(round(g*100)):next((n for n in grid if detect(n,p,g)>=.80),None) if g<=p else None for g in GAIN}
    print('[PLAN]',plan)
    print('[POWER]',[(n,table[str(n)]['scenarios']['10']) for n in (13,31,44,84,118,140,182)])
    result=dict(independence_assumed=True,alpha_two_sided=.05,grid=grid,first_on_grid_with_80_percent=plan,absence=usage,by_n=table)
    print('[DONE]',json8('power8.json',result))
if __name__=='__main__':
    try:power8()
    except Exception as ex:
        print('[ERROR]',type(ex).__name__,[v.lineno for v in traceback.extract_tb(ex.__traceback__)])
        raise SystemExit(1)
