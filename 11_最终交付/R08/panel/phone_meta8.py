"""On-host only. Strictly aggregate metadata. Never log, export or display words, IDs, paths or recordings."""
from group8 import *
CALLS={'110_audio','audio/110_audio'}
def shape(stem):
    return re.sub('[^.+_ X9Z-]','?',re.sub('[0-9]+','9',re.sub('[a-zA-Z]+','X',re.sub('[\u4e00-\u9fff]+','Z',stem))))[:40]
def callmeta():
    out={}
    for k in ('train','long_train','validation','long_validation'):
        md=json.load(open(V/(k+'_private.json')))
        lines=rows(Path('../tiantai_ready_1214/'+k+'.jsonl'))
        if k=='long_train':assert sha(Path('../tiantai_ready_1214/long_train.jsonl'))=='1f80868503d76e470f0c716f34e7d649544610e279a7ba685543eb6e6865ac14'
        assert len(md)==len(lines)
        data={i:[s,d,p,t,actor,flags,lines[i-1]['audio']] for i,s,d,p,t,actor,flags,*_ in md if s in CALLS}
        out[k]=data
    return out
def survey():
    a=callmeta()
    m,g,sp,learn,four,short,old,r05,r03=setup()
    for split,d in a.items():
        for src in sorted(CALLS):
            ids=[i for i in d if d[i][0]==src]
            if not ids:continue
            names=[Path(d[i][-1]) for i in ids]
            speakers={str(d[i][4]) for i in ids if str(d[i][4]) not in ('','None','UNK','unknown','未知')}
            frozen={z[3] for z in m.values() if '110' in z[1]}
            known={str(m[i][5]) for i in learn if '110' in m[i][1]}
            print('[METADATA]',split,src,len(ids),'parents',len({f.parent for f in names}),'shapes',Counter(shape(f.stem) for f in names).most_common(5),'digits',Counter(tuple(map(len,re.findall('[0-9]+',f.stem))) for f in names).most_common(5),'actors',len(speakers),'train actors',len(speakers&known),'pcm in authorized',sum(d[i][2] in frozen for i in ids),'new alone',sum(i not in r05 and i not in learn and i in m and i not in old for i in ids) if split=='train' else '-')
    lines=rows(Path('R04/natural/gold.jsonl'))
    assert {int(x['id'].split('-')[1]) for x in lines if x['id'].startswith('long_train-')}.isdisjoint(a['long_train'])
    print('[RECORDS] R04 omitted long calls',len(a['long_train']))
if __name__=='__main__':
    try:survey()
    except Exception as error:
        import traceback
        print('[ERROR]',type(error).__name__,[v.lineno for v in traceback.extract_tb(error.__traceback__)])
        raise SystemExit(1)
