"""Private on-demand replay for the old cropped clips and matched full recordings.
The model is not called here. There is no external listener and no persistent user audio copy.
"""
import argparse,hashlib,importlib.util,io,json,os,random,secrets,sys,time,wave,webbrowser
from array import array
from pathlib import Path
from lessons import verify,TEACH
from sources import FULL,EXTRA,fingerprint
D=Path(__file__).resolve().parent
PREVIOUS=D.parent/'meaning'
SAMPLES=Path(os.environ.get('LOCALAPPDATA',''))/'Tailect'/'R08'/'实测原声'
HEAR='6fccc0702fb2e1f6c5a8093af12f28e2a5c4c07a2c15aa7fbbf5b271d3fecc66'
FULL_SIG='e219b48a77f07bdb626b8e0fcd85f1f181f9daedb08cfcdc7c51c3ab89ac2dcf'
EXTRA_SIG='f5a151a25f248a709b680e129dad9f633b7ed3eb58a7a8df74cd98a261974775'
OUT='40e4efd8be33094bcca603ac886a0a4aef183824042668a5bf19aae49cfa0e1a'
DETAILS='312447841cc16bd071d49a9b82425e2ab267e8b642ad519928c88987877e6457'
ORDER=[(0,1,2),(1,2,0),(2,0,1),(1,0,2),(0,2,1),(2,1,0)]
WINDOW_NOTES={'W01':'旧题按果品收录。','W02':'旧题按果品收录。曾有系统把这个名词写成油。',
              'W03':'旧题按果品收录。','W04':'旧题按果品收录。曾有系统把这个名词写成油。',
              'W05':'旧题按油收录。题目里的用法是人工对照，仍要对照原声。'}
def check(ok,msg='校验没有通过，请保留现有文件并核对版本。'):
    if not ok:raise ValueError(msg)
def read(p,h):
    raw=p.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==h)
    return raw
def previous():
    src=PREVIOUS/'hear.py'
    read(src,HEAR)
    read(PREVIOUS/'listening.tsv','f7e1f5913e8f0ccaa9bb73868bde66598833c2c70df7402722bf2705e7e31220')
    read(PREVIOUS/'catalog.jsonl','80d2e3b516ccf3161fb8d8e04d43f3d1fdc062ec23fc402806b03fb4ab8d7fb4')
    spec=importlib.util.spec_from_file_location('private_old_hearing',str(src))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def pcm(raw,mod):
    samples=array('h',mod.decode_wav(raw))
    if sys.byteorder!='little':samples.byteswap()
    f=array('f',(i/32768. for i in samples))
    if sys.byteorder!='little':f.byteswap()
    return hashlib.sha256(str((16000,(len(f),1))).encode()+f.tobytes()).hexdigest()
def material(mod,extra=True):
    prior=mod.create_cards(False)
    cards={v['answer']['tag']:dict(audio=v['sounds'][0],graph=v['graphs'][0],clip=v['answer']['clip'],
            note=v['answer']['note']) for v in prior}
    check(fingerprint({t:pcm(cards[t]['audio'],mod) for t in FULL})==FULL_SIG)
    if not extra:return cards
    name=SAMPLES/'samples.json'
    allowed=['Pomelo1.wav','Pomelo2.wav','Pomelo3.wav','Pomelo4.wav','Oil1.wav']
    if not name.is_file():return cards
    check(not name.is_symlink() and name.stat().st_size<=128*1024)
    catalog=json.loads(name.read_text(encoding='utf-8-sig'))
    whitelisted={t['name']:t.get('sha256') for t in catalog if t.get('name') in allowed and t.get('scene')}
    if set(whitelisted)!=set(allowed):return cards
    data={}
    for t,n in zip(EXTRA,allowed):
        p=SAMPLES/n
        if not p.is_file():return cards
        check(not p.is_symlink() and p.resolve().parent==SAMPLES.resolve() and p.stat().st_size<=12*1024*1024)
        raw=read(p,whitelisted[n])
        data[t]=dict(audio=raw,graph=mod.graph(raw),clip='历史整句',note=WINDOW_NOTES[t])
    check(fingerprint({t:pcm(data[t]['audio'],mod) for t in EXTRA})==EXTRA_SIG)
    cards.update(data)
    return cards
def deck(mod,extra=True,shuffle=True):
    survey=json.loads(read(D/'report.json',OUT))
    diagnose=json.loads(read(D/'challenge.json',DETAILS))
    init=verify()
    groups={v['id']:v for v in init}
    records={(r['tag'],r['group']):r for r in diagnose['windows']}
    recordings=material(mod,extra=extra)
    cards=[];unique=set()
    for item in survey['old']:
        tag=item['tag']
        if tag not in recordings:continue
        r=recordings[tag];g=groups[item['group']]
        detail=records[tag,g['id']]['out']
        check(all(v['decision']==item['answers'][key] for key,v in detail.items() if key in item['answers']))
        def attach(y,order):
            inv={v:k for k,v in enumerate(order)}
            return {'decision':inv[y['decision']],'two':inv[y['two']],'six':[inv[k] for k in y['six']],
                    'forms':[inv[k] for k in y['forms']]}
        order=[0,1,2]
        if shuffle:secrets.SystemRandom().shuffle(order)
        pos=order.index(item['label'])
        focus=g['words'][0][0]
        note=r['note']
        label='原声节选' if r['clip']!='历史整句' else '原声整句'
        key=hashlib.sha256(('card-'+tag).encode()).hexdigest()[:16]
        concept=dict(question=g['questions'],choices=[g['answers'][u] for u in order],cue=label,repeat=key)
        result=dict(tag=tag,grp=g['id'],reference=pos,word=focus,meaning=TEACH[focus],note=note,
                    top=item['top'],spelled=item['name'],abstain=order.index(2),detail={k:attach(z,order) for k,z in detail.items()},
                    order=[[order.index(x) for x in p] for p in ORDER])
        cards.append(dict(sounds=[r['audio']],graphs=[r['graph']],concept=concept,answer=result))
        unique.add(tag)
    check((len(cards),len(unique)) in ((22,20),(27,25)))
    if shuffle:
        rng=secrets.SystemRandom()
        for _ in range(20):
            rng.shuffle(cards)
            if all(x['answer']['tag']!=y['answer']['tag'] for x,y in zip(cards,cards[1:])):break
    return cards
def ready(extra=True,shuffle=True):
    mod=previous()
    cards=deck(mod,extra=extra,shuffle=shuffle)
    # Isolated process-local instance of the already validated loopback transport.
    # Only the in-memory template directory and count are bound to this independent task.
    mod.HERE=D
    mod.EARLY=list({c['answer']['tag'] for c in cards})
    return mod,cards
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--no-open',action='store_true')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    mod,cards=ready()
    print('旧档核对通过，共',len(mod.EARLY),'段录音、',len(cards),'道问题。')
    if args.check:return
    server,url=mod.make_server(cards)
    try:
        print('仅限本机。不会调用模型或发送听记。关闭本窗口会停止回听。',flush=True)
        print(url,flush=True)
        if not args.no_open:webbrowser.open(url,autoraise=True)
        while not server.closing and time.monotonic()-server.touched<360:server.handle_request()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
