"""DA01. Aggregate audit of two authorized training sources, then optional independent dev1 comparison.
Default mode never opens development inputs. --dev1 requires a completed train-only report.
No CLI accepts a path, model, threshold or alternate corpus. All file reads are offline.
"""
from __future__ import annotations
import argparse
import bisect
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
import warnings

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import r3_lengthaudit as la

ROOT = la.ROOT/'tt_asr_R01'
A, B = '110_audio', 'audio/110_audio'
OUT = Path('runs/R03_DA01')
LA_SHA = 'bf2500cfefe329138481f4c33ae992eba4fb163a89be95cc82bc52866c4b4064'
LA_PATH = Path('runs/R03_LA01/summary.json')
SPLIT = Path('runs/R03_partition/dev1.ids')
DEV_SHA = '16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
METRIC_SHA = '2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c'
FILES = {
    'f0': ('R03_review_dev1_R03_F0_1280', 'd9d5d82bc7fa018138ffe1ee20f257f087e9a412e059c9c0756a70aa8c83e790'),
    'vcontrol': ('R03_same_dev1_vcontrol_best', '720bfb83d17e759d80b00e52c9bf9284ce97095d0c5838ca6b6eca7640fcf9c0'),
    'bcontrol': ('R03_same_dev1_bcontrol_best', 'a7405b1bf7da3897da80cfa9bf75dbfba97837005bb99fc8a85be2569a83a8fc'),
}
RISKS = ('narrow', 'low_dynamic', 'high_flat', 'low_activity', 'active_end')
STYLE = ('terminal', 'filler', 'repeat', 'arabic')
LOSS = ('body', 'gain', 'weak_supported')
KEYS = ('n', 'chars', 'errors', 'sub', 'delete', 'insert', 'drop6', 'neg_n', 'neg_miss',
        'neg_extra', 'number_n', 'number_miss', 'number_extra', 'uncertain', 'failed')
SEED = 591627
START = time.monotonic()
check, sha = la.check, la.sha


def report(phase, **counts):
    print('[DA01]', phase, round(time.monotonic()-START, 2), json.dumps(counts, sort_keys=True), flush=True)


def verified(path, expected=None):
    check(path.resolve(strict=True) == path.absolute() and path.is_file(), 'path_binding')
    if expected:
        check(sha(path) == expected, 'file_binding')


def group(x):
    return hashlib.sha256(('DA01-v1|' + x).encode()).digest()[0] % 2


def ratio(x, y):
    return x/y if y else None


def db(r):
    return 10 * math.log10(max(float(r), 1e-12))


def sound(w, sr, channels):
    """20 ms energy and power spectra. Relative frequency/level summaries, never voice features."""
    check(8000 <= sr <= 192000 and 0 < len(w) <= 30 * sr and np.isfinite(w).all(), 'signal')
    s = la.energy(w, sr)
    w = w.astype(np.float64, copy=False)
    width = round(sr / 50)
    n = len(w)//width
    active = ratio(s.active, s.sec) if s.active is not None else None
    z = dict(seconds=s.sec, mono=int(channels == 1), native_8k=int(sr == 8000),
             native_16k=int(sr == 16000), rms_db=db(np.mean(w**2)),
             near_full=float(np.mean(np.abs(w)>=.999)), zeros=float(np.mean(w==0)),
             duration_edge=int(s.sec >= 29.5), energy_unknown=int(active is None),
             active_sec=s.active, active_frac=active,
             active_end=int(s.at_end) if active is not None else None,
             low_activity=int(active<.55) if active is not None else None)
    extra = ('dynamic_db', 'low_dynamic', 'floor_db', 'quiet_frac', 'lead_sec', 'tail_sec',
             'inner_gap_sec', 'flat', 'high_flat', 'high_db', 'narrow', 'low_db', 'roll_hz')
    z.update(dict.fromkeys(extra))
    if n < 10:
        return z
    frames = w[:n*width].reshape(n,width)
    power = np.mean(frames**2,axis=1)
    lo,hi = np.percentile(power, (10,90))
    if hi < 1e-6:
        return z
    dynamic = db(hi)-db(max(lo,1e-10))
    quiet = power < max(1e-6,hi*.01)
    markers = np.flatnonzero(~quiet)
    if len(markers):
        gaps = np.diff(markers) - 1
        z.update(lead_sec=float(markers[0])*width/sr, tail_sec=float(n-1-markers[-1])*width/sr,
                 inner_gap_sec=float(max(gaps, default=0))*width/sr)
    z.update(dynamic_db=dynamic,low_dynamic=int(dynamic<12),floor_db=db(max(lo,1e-10)),
             quiet_frac=float(quiet.mean()))
    keep = np.flatnonzero(power >= max(1e-6,hi*.1))
    if len(keep)<3:
        return z
    if len(keep)>48:
        keep = keep[np.linspace(0,len(keep)-1,48,dtype=int)]
    y = frames[keep]
    y = (y-y.mean(axis=1,keepdims=True)) * np.hanning(width)
    bins = np.fft.rfftfreq(width, 1/sr)
    spec = abs(np.fft.rfft(y,axis=1))**2
    band = spec[:, (bins>=300)&(bins<3400)]
    mid = float(band.sum())
    if mid < max(1e-12, 1e-8*float(spec.sum())):
        return z
    # Mean ratio over the band is spectral flatness. A proxy, not measured SNR.
    v = band / np.maximum(band.mean(axis=1,keepdims=True), 1e-16)
    flat = float(np.median(np.exp(np.log(np.maximum(v, 1e-12)).mean(axis=1))))
    avg = spec.sum(axis=0)
    r = np.searchsorted(np.cumsum(avg), .95*avg.sum())
    z.update(flat=flat, high_flat=int(flat>=.20),
             low_db=db(avg[(bins>=50)&(bins<300)].sum()/mid), roll_hz=float(bins[min(r,len(bins)-1)]))
    if sr>=16000:
        high = db(avg[(bins>=4200)&(bins<7300)].sum()/mid)
        z.update(high_db=high,narrow=int(high < -32))
    elif sr==8000:
        z['narrow'] = 1
    return z


def read_sound(path):
    import soundfile as sf
    check(path.is_relative_to(la.DATA/'audio') and path.resolve(strict=True)==path and
          la.source(path) in (A,B), 'wave_path')
    with sf.SoundFile(path) as f:
        sr, channels = f.samplerate, f.channels
        check(8000 <= sr <= 192000 and 0<len(f)<=30*sr and channels>0, 'shape')
        wave = f.read(dtype='float32',always_2d=True).mean(axis=1)
        check(len(wave)==len(f), 'short_wave')
    return sound(wave, sr, channels)


def features(text, row, wave):
    t = unicodedata.normalize('NFKC',text)
    n = len(row.core)
    z = dict(raw=row.raw,core=n,terminal=int(row.terminal),digit_fraction=row.digits,
             digit=int(row.digits>0),arabic=int(bool(re.search(r'[0-9]', t))),
             raw_100=int(len(text)==100),punct_frac=ratio(sum(unicodedata.category(c).startswith('P') for c in t),len(t)),
             bracket=int(bool(re.search(r'[()【】\[\]]',t))), question=int('?' in t),
             comma=int(any(c in t for c in ',、')), spaces=int(any(c.isspace() for c in t)),
             filler=int(bool(re.search('[嗯呃啊唉哦噢哎喂诶]', t))),
             hesitation=int(bool(re.search(r'…|[.]{2,}|—{2,}',t))),
             mask_symbol=int(bool(re.search(r'[*×]{2,}', t))),
             repeat=int(bool(re.search(r'([\u4e00-\u9fff]{1,4})\1',t))),
             neg=int(bool(re.search('[不没未无别勿]',t))),
             chars_sec=ratio(n,wave['seconds']),chars_active=ratio(n,wave['active_sec']))
    z.update(wave)
    return z


def score_features(x, row, same, call):
    n = x[6]
    nll, gains = x[7], x[8]
    check(n>0 and n==len(nll)==len(gains) and all(math.isfinite(v) for v in (*x[2:6],*nll,*gains)), 's01_row')
    return dict(body=row.body,gain=row.gain,eos=row.eos,tokens=n,tokens_per_char=ratio(n,len(row.core)),
                token_tail_mean=sum(nll[-2:])/2 if n>=6 else None,
                tail_penalty=(sum(nll[-2:])-sum(nll[:2]))/2 if n>=6 else None,
                tail_gain=sum(gains[-2:])/2 if n>=6 else None, nll4_fraction=x[5],
                weak=int(row.weak),supported=int(row.supported),
                weak_supported=int(row.weak) if row.supported else None,wrong_wins=int(row.gain<0),
                donor_same=int(same),donor_call=int(call),gain_same_donor=row.gain if same else None)


def train_inputs():
    for fn, checksum in la.EXPECTED.items():
        verified(fn,checksum)
    verified(LA_PATH)
    prior = json.loads(LA_PATH.read_bytes())
    check(prior['script']==LA_SHA and prior['experiment']=='LA01' and
          [prior[k] for k in ('train','train_ids','s01')]==[la.EXPECTED[p] for p in (la.TRAIN,la.IDS,la.SCORES)],
          'la_origin')
    ids = set(map(int,la.IDS.read_text(encoding='utf-8-sig').split()))
    check(len(ids)==125609, 'allowlist')
    calls = {}
    with la.TRAIN.open('rb') as f:
        for i,raw in enumerate(f,1):
            if i not in ids or b'110_audio' not in raw:
                continue
            item = json.loads(raw)
            path = Path(item['audio'])
            src = la.source(path)
            if src not in (A,B):
                continue
            label = item['text']
            check(label.startswith(la.TAG) and label.count('<asr_text>')==1, 'text')
            calls[i] = src,path,label[len(la.TAG):].strip()
    check(i==129270 and Counter(q[0] for q in calls.values())=={k:la.SOURCE_N[k] for k in (A,B)},'call_coverage')
    done = set()
    full = {A:[], B:[]}
    with la.SCORES.open('rb') as f:
        for raw in f:
            key = re.match(rb'^\s*\[\s*(\d+)\s*,',raw)
            check(key is not None, 's01_schema')
            i = int(key[1])
            if i not in calls:
                continue
            x = json.loads(raw)
            check(len(x)==9 and x[0]==i and x[1] in ids and x[1]!=i and i not in done,'s01_binding')
            done.add(i)
            src,path,text = calls[i]
            r = la.make(i,path,text,x[2:5])
            check(len(r.core)>0,'empty_core')
            extra = score_features(x,r,x[1] in calls and calls[x[1]][0]==src, x[1] in calls)
            full[src].append((r,text,extra))
    check(done==set(calls),'s01_coverage')
    for k in (A,B):
        summary = la.profile([r for r,_,_ in full[k]])
        check(prior['sources'][k]['summary']['all']==summary,'la_replay')
    return full


def bins(v, edges):
    return -1 if v is None else bisect.bisect_right(edges,v)


def block(r, mode):
    k = (bins(r['seconds'],(1.5,2.5,4.,6.,10.)),)
    if mode in ('text','joint'):
        k += (bins(r['core'],(5,10,16,26)),r['digit'],r['terminal'])
    if mode in ('sound','joint'):
        k += (r['narrow'],bins(r['active_frac'],(.50,.80)),r['low_dynamic'])
    return k


def summary(rows):
    check(bool(rows),'no_rows')
    out={}
    for k in rows[0]:
        x = [r[k] for r in rows if r[k] is not None]
        out[k] = dict(n=len(x), mean=round(float(np.mean(x)),6) if len(x)>=12 else None,
                      p10_50_90=la.quant(x) if len(x)>=12 else None)
    return out


class Population:
    def __init__(self, rows, arms, halves):
        self.rows = rows
        self.y = np.array(arms,dtype=bool)
        self.split = np.array(halves,dtype=np.int8)
        self.cols = {k:np.array([r[k] for r in rows],dtype=np.float64) for k in rows[0]}
        self.keys = {}
        for mode in ('duration','text','sound','joint'):
            vocab={}
            self.keys[mode] = np.array([vocab.setdefault(block(r,mode),len(vocab)) for r in rows],dtype=int)

    def contrast(self, mode, keys, fold=None, risk=None):
        sel = np.ones(len(self.y),dtype=bool) if fold is None else self.split==fold
        assign = self.y
        if risk:
            sel &= self.y & np.isfinite(self.cols[risk])
            assign = self.cols[risk]==1
        strata = self.keys[mode]
        nbin = int(strata.max())+1
        sides = [sel & ~assign,sel & assign]
        result = {}
        for key in keys:
            values = self.cols[key]
            clean = np.isfinite(values)
            total, n = [], []
            for take in sides:
                ix = take & clean
                n.append(np.bincount(strata[ix],minlength=nbin))
                total.append(np.bincount(strata[ix],weights=values[ix],minlength=nbin))
            w=np.minimum(n[0],n[1])
            w[w<5]=0
            m=int(w.sum())
            z=dict(mass=m)
            if m>=12:
                low,high = [float(np.dot(t/np.maximum(nn,1),w)/m) for t,nn in zip(total,n)]
                z.update(low=round(low,6),high=round(high,6),delta=round(high-low,6))
            result[key]=z
        return result


def audit_half(p, fold):
    return dict(text=p.contrast('text', RISKS,fold),
                sound=p.contrast('sound', STYLE+('chars_active',)+LOSS,fold),
                joint=p.contrast('joint', LOSS,fold),
                risk={k:p.contrast('text', ('body','gain'),fold,k) for k in RISKS})


def ok(z,mass):
    return z['mass']>=mass and 'delta' in z


def gates(halves):
    def sound_pass(h, k):
        a=h['text'][k]
        b,c=h['risk'][k]['body'],h['risk'][k]['gain']
        return (ok(a,750) and ok(b,180) and ok(c,180) and a['delta']>=.12
                and b['delta']>=.20 and c['delta']<=-.20)
    def style_pass(h,k,d):
        z=h['sound'][k]
        return ok(z,750) and d*z['delta']>=.06
    def density_pass(h,d):
        z=h['sound']['chars_active']
        return ok(z,750) and z['low']>0 and d*z['delta']/z['low']>=.12
    def more_pass(h):
        n,g=h['joint']['body'],h['joint']['gain']
        return ok(n,500) and ok(g,500) and n['delta']>=.20 and g['high']>=3. and g['delta']>=-.20
    check(len(halves)==2,'two_folds')
    audio=[k for k in RISKS if all(sound_pass(h,k) for h in halves)]
    styles=[k for k in STYLE if any(all(style_pass(h,k,d) for h in halves) for d in (-1,1))]
    density=any(all(density_pass(h,d) for h in halves) for d in (-1,1))
    weak=[k for k,v in (('body',.15),('weak_supported',.03))
          if all(ok(h['sound'][k],750) and h['sound'][k]['delta']>=v for h in halves)]
    review=bool(len(styles)>=2 and weak and density)
    repeat=all(more_pass(h) for h in halves)
    return dict(audio_trial_signals=audio, style_shift=styles, density_shift=density, review_signals=weak,
                annotation_review=review, exposure_signal=repeat, exposure_trial=repeat and not review,
                next_action='annotation_review' if review else 'acoustic_trial' if audio else
                            'exposure_trial' if repeat else 'no_training_change')


def analyze(rows, arms, halves):
    p=Population(rows,arms,halves)
    blocks=[audit_half(p,j) for j in (0,1)]
    fields=('seconds','core','chars_sec','chars_active','tokens_per_char','digit','neg','terminal','filler',
            'repeat','arabic','punct_frac','low_db','high_db','flat','dynamic_db','active_frac','quiet_frac',
            'roll_hz','energy_unknown','active_end','body','eos','gain','gain_same_donor','tail_gain',
            'tail_penalty','weak_supported','supported','nll4_fraction','donor_same','donor_call',
            'narrow','low_dynamic','high_flat','low_activity')
    result={mode:p.contrast(mode,fields) for mode in ('duration','text','sound','joint')}
    result['halves']=blocks
    result['gates']=gates(blocks)
    return result


def train():
    inputs=train_inputs()
    log = {}
    rows,arms,halves=[],[],[]
    report('la_replay_pass')
    for src in (A,B):
        start=len(rows)
        for r, t, s in inputs[src]:
            f=features(t,r,read_sound(r.path))
            f.update(s)
            rows.append(f)
            arms.append(src==B)
            halves.append(group(r.core))
            if len(rows)%2000==0:
                report('train',n=len(rows),total=30469)
        part=rows[start:]
        log[src]=dict(n=len(part),seconds=round(sum(v['seconds'] for v in part),3),
                      tokens=sum(v['tokens'] for v in part),profiles=summary(part))
    diag=analyze(rows,arms,halves)
    return dict(scope='DA01_train_v1',inputs=dict(train=la.EXPECTED[la.TRAIN],allow=la.EXPECTED[la.IDS],
            s01=la.EXPECTED[la.SCORES],la01=sha(LA_PATH)),sources=log,analysis=diag)


def dev_rows(path, checksum, ids):
    verified(path,checksum)
    found={}
    with path.open('rb') as f:
        for line in f:
            if not re.search(rb'"group"\s*:\s*"audio/110_audio"',line):
                continue
            row=json.loads(line)
            key=row['id']
            check(row['group']==B and row['mode']=='batch' and key in ids and key not in found, 'dev_target')
            check(la.source(Path(row['a']))==B, 'dev_batch')
            found[key]=row
    check(len(found)==82,'dev_count')
    return found


def paired(rows):
    """Only counts. Intervals resample the 82 recordings, not inferred people."""
    def one(group):
        tab={k:{t:sum(score[k][t] for _,score in group) for t in KEYS} for k in FILES}
        num=np.array([score['f0']['chars'] for _,score in group],dtype=float)
        diff=np.array([score['f0']['errors']-score['vcontrol']['errors'] for _,score in group])
        check(num.min()>0,'dev_empty')
        n=len(diff)
        draws=np.random.default_rng(SEED).integers(n,size=(2000,n))
        ci=np.percentile(diff[draws].sum(axis=1)/num[draws].sum(axis=1),[2.5,97.5])
        trim=int(np.sort(diff)[2:-2].sum())
        return dict(n=n,models=tab,edited_delta=int(diff.sum()),delta_after_trimming_two_each_tail=trim,
                    improved=int((diff<0).sum()),regressed=int((diff>0).sum()),tied=int((diff==0).sum()),
                    cer_delta=round(float(diff.sum()/num.sum()),6),ci95_recording=[round(float(v),6) for v in ci])
    result={'all':one(rows)}
    for test in RISKS+('duration_4s','digit','filler','open','long_reference'):
        groups=[[x for x in rows if x[0][test]==v] for v in (0,1)]
        if min(map(len,groups))<12:
            continue
        for k,part in zip(('no','yes'),groups):
            result[test+'_'+k]=one(part)
    return result


def dev():
    check(not (OUT/'dev1.json').exists(), 'prior_dev')
    verified(OUT/'train.json')
    prev=json.loads((OUT/'train.json').read_bytes())
    check(prev['scope']=='DA01_train_v1' and prev['script']==sha(Path(__file__)), 'train_first')
    verified(SPLIT,DEV_SHA)
    verified(Path('R02_metrics.py'),METRIC_SHA)
    import R02_metrics as metric
    check(Path(metric.__file__).resolve()==ROOT/'R02_metrics.py','metric_path')
    ids={'validation-'+str(int(i)) for i in SPLIT.read_text().split()}
    check(len(ids)==487,'dev_ids')
    parents={k:dev_rows(Path('runs')/sub/'pred.jsonl',checksum,ids)
             for k,(sub,checksum) in FILES.items()}
    check(all(x.keys()==parents['f0'].keys() for x in parents.values()),'dev_pair')
    rows=[]
    for key, ref in parents['f0'].items():
        check(all(ref[k]==q[key][k] for q in parents.values() for k in ('ref','a','sec','group')), 'pair_match')
        path=Path(ref['a'])
        text=ref['ref'].strip()
        r=la.make(0,path,text,(0.,0.,0.))
        z=features(text,r,read_sound(path))
        check(abs(z['seconds']-ref['sec'])<.01,'dev_duration')
        z.update(duration_4s=int(z['seconds']>=4.),open=int(not z['terminal']),long_reference=int(z['core']>=16))
        rows.append((z,{k:metric.score(q[key]) for k,q in parents.items()}))
    result=paired(rows)
    for key,expect in [('f0',(1049,503,274,95,134)), ('vcontrol',(1049,482,263,93,126))]:
        check(tuple(result['all']['models'][key][t] for t in ('chars','errors','sub','delete','insert'))==expect,
              'published_counts')
    return dict(scope='DA01_dev1_B_only_v1',train_summary=sha(OUT/'train.json'),split=DEV_SHA,
                metric=METRIC_SHA,prediction_sha={k:v[1] for k,v in FILES.items()},
                descriptive_only=True,profiles=summary([r for r,_ in rows]),comparison=result)


def synthetic():
    sr=16000
    t=np.arange(sr)/sr
    tone=.14*np.sin(2*np.pi*770*t)
    quiet=np.zeros(sr)
    thin=np.r_[quiet,tone,quiet].astype(np.float32)
    a=sound(thin,sr,1)
    check(a['active_sec']==1. and a['low_activity']==1 and a['narrow']==1 and
          a['active_end']==0 and a['high_flat']==0,'tone')
    check(sound(tone[::2],8000,1)['narrow']==1,'native_narrow')
    check(sound(quiet,sr,1)['active_sec'] is None and sound(quiet,sr,1)['high_db'] is None,'quiet')
    wide=.08*np.random.default_rng(71).normal(size=sr)
    b=sound(np.r_[quiet,wide].astype(np.float32),sr,1)
    check(b['high_flat']==1 and b['narrow']==0 and b['active_end']==1,'noise')
    txt='嗯，合合七3。'
    r=la.make(1,Path('never-output'),txt,(1.,4.,.1))
    x=[1,2,1.,4.,.1,0,6,[1.]*6,[4.]*6]
    f=features(txt,r,a)
    f.update(score_features(x,r,True,True))
    check(f['terminal'] and f['repeat'] and f['arabic'] and f['filler'] and f['tail_penalty']==0,'text')
    rows=[];arms=[];folds=[]
    for fold in (0,1):
        for arm in (0,1):
            for i in range(1100):
                noisy=int(i < (770 if arm else 220))
                rows.append(dict(f,high_flat=noisy,body=1.+.4*noisy,gain=5.-.5*noisy))
                arms.append(arm)
                folds.append(fold)
    res=analyze(rows,arms,folds)
    check(res['gates']['audio_trial_signals']==['high_flat'],'audio_gate')
    for z in rows:
        z['body']=1.
    check(analyze(rows,arms,folds)['gates']['next_action']=='no_training_change','no_gain_gate')
    for z,arm in zip(rows,arms):
        z.update(body=1.+.3*arm,gain=4.,filler=arm,arabic=arm,chars_active=4.-arm)
    tab=analyze(rows,arms,folds)
    check(tab['gates']['annotation_review'] and not tab['gates']['exposure_trial'],'review_priority')
    for z in rows:
        z.update(filler=0,arabic=0,chars_active=4.)
    check(analyze(rows,arms,folds)['gates']['exposure_trial'],'exposure_gate')
    for z,arm in zip(rows,arms):
        z.update(seconds=20 if arm else 1)
    check(analyze(rows,arms,folds)['gates']['next_action']=='no_training_change','no_overlap')
    check(group('甲')==group('甲'),'stable_hash')
    def vals(n):
        return {k:1 if k=='n' else 12 if k=='chars' else n if k=='errors' else 0 for k in KEYS}
    q=dict(f,duration_4s=0,open=0,long_reference=0)
    pairs=[(dict(q,digit=int(i<40)),dict(f0=vals(5),vcontrol=vals(4),bcontrol=vals(8))) for i in range(82)]
    p=paired(pairs)
    check(p['all']['edited_delta']==82 and 'digit_yes' in p and 'filler_yes' not in p,'dev_groups')
    safe=json.dumps([summary(rows),p,res],ensure_ascii=False,allow_nan=False)
    check('never-output' not in safe and '合合' not in safe and '嗯' not in safe,'redaction')
    print('[DA01 PASS] wave, band, noise, script, overlap, gates, paired totals, redaction')


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--dev1',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    if args.self_test:
        synthetic()
        return
    import resource
    check(Path.cwd()==ROOT and ROOT.resolve()==ROOT and OUT.resolve()==OUT.absolute(), 'project')
    check(Path(la.__file__).resolve()==ROOT/'r3_lengthaudit.py' and sha(Path(la.__file__))==LA_SHA,'la_script')
    OUT.mkdir(mode=0o700,exist_ok=True)
    path=OUT/('dev1.json' if args.dev1 else 'train.json')
    check(not path.exists() and not path.is_symlink(),'new_output_only')
    result=dev() if args.dev1 else train()
    result.update(script=sha(Path(__file__)),la_script=LA_SHA,elapsed=round(time.monotonic()-START,3),
                  peak_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))
    text=json.dumps(result,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n'
    tmp=OUT/('.'+path.name+'.tmp')
    with tmp.open('x',encoding='utf8') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()
    if args.dev1:
        report('dev1_done',paired=result['comparison']['all']['n'])
    else:
        report('train_done',**result['analysis']['gates'])


if __name__=='__main__':
    warnings.filterwarnings('ignore')
    try:
        main()
    except Exception as exc:
        print('[DA01 BLOCKED]',type(exc).__name__,str(exc) if type(exc) is la.Check else 'check_stage',
              file=sys.stderr,flush=True)
        raise SystemExit(2)
