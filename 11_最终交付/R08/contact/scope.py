"""Scope and identity checks for the tiny, old, non-telephone meaning diagnostic.
Only R07's 64 reference rows are resolved through R06. IDs, transcripts and paths stay local.
"""
import os,sys,json,hashlib,re
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
os.umask(0o077)
HERE=Path(__file__).resolve().parent
R=HERE.parent
ROOT=R.parent
M=R/'meaning'
BASE=ROOT.parent/'Qwen3-ASR-1.7B'
A=ROOT/'R07'/'auto'
G=R/'rival'/'grid8'
C=R/'core'
H=R/'models'
CACHE=R/'training/daily/meaning.v51.normal.before.jsonl'
sys.path[:0]=[str(x) for x in (M,C,G,A)]
def sha(file):
    with open(file,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    with open(path,encoding='utf-8') as f:return json.load(f)
def rows(path):
    with open(path,encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]
def fixed():
    assert HERE==Path('/root/autodl-tmp/tt_asr_R01/R08/contact') and not HERE.is_symlink()
    assert sha(M/'meaning.summary.json')=='ceb5012f3941cb1a357cb870930c56a6125b4806172f0f87f6866606bc3a2be9'
    assert sha(M/'bank.jsonl')=='3dc13235e7767b9ae15ff2284aa8840ad08d6abb855ab845137556c7fa9ca673'
    assert sha(M/'prepare.py')=='0665ebdef1224a8fa0dbff1efcd76a4c3931ea83dc2b218aebb1f2ebf6253558'
    import prepare as p
    for name,sig in read(M/'meaning.summary.json')['files'].items():
        assert '/' not in name and sha(M/name)==sig
    gold=rows(M/'meaning.gold.jsonl')
    inputs={r['id']:r['audio'] for r in rows(M/'meaning.inputs.jsonl')}
    daily={r['id']:r for r in rows(CACHE)}
    assert set(inputs)==set(daily)=={r['id'] for r in gold} and len(daily)==len(gold)==406
    ref=rows(M/'bank.jsonl')
    assert len({x['word'] for x in ref})==len(ref)==82
    ids={x['id']:x['word'] for x in read(ROOT/'R07/enrolled7.json')}
    assert len(ids)==64 and {'train-'+str(i):w for i,w in ids.items()}=={x['id']:x['word'] for x in ref if x['role']=='factory'}
    speech={x['id']:x['audio'] for x in rows(M/'meaning.refs.jsonl')}
    assert len(speech)==18
    # Resolve only the 64 R07 vocabulary identifiers. No new panel or general transcript lookup.
    with open(ROOT/'R06/learn.jsonl','rb') as f:
        for b in f:
            key=re.match(br'^\{"id":\s*(\d+),',b)
            if not key or int(key[1]) not in ids:continue
            assert b'110_audio' not in b
            v=json.loads(b);idx='train-'+str(v['id'])
            assert v['ref']==ids[v['id']] and idx not in speech
            speech[idx]=v['audio']
    assert set(speech)=={x['id'] for x in ref}
    for x in ref:
        x['path']=speech[x['id']]
        assert p.source(x['path']) and p.source(x['path']).startswith('yubao') and Path(x['path']).parent.name in ('vocabulary','word')
    tests=[]
    for z in gold:
        here=[c for c in z['checks'] if c['span']]
        if not here:continue
        assert len(here)==1 and not z['duplicate_pcm']
        key=z['id'];path=inputs[key]
        assert p.source(path)==z['source'] and z['source'] in {'magic','douyin','ttrjs'}
        assert abs(daily[key]['duration']-z['sec'])<1e-3
        assert 0<=here[0]['span'][0]<here[0]['span'][1]<=z['sec']+.001
        tests.append((here[0],path,z,daily[key]))
    assert len(tests)==69 and len({r[0]['tag'] for r in tests})==69
    return ref,tests
def sound(path,check):
    import soundfile as sf
    x,sr=sf.read(path,dtype='float32',always_2d=True)
    assert sr==16000 and x.shape[1]==1
    assert hashlib.sha256(str((sr,x.shape)).encode()+x.tobytes()).hexdigest()==check['pcm']
    return x[:,0].copy()
def write_once(path,value):
    s=json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n'
    if path.exists():assert path.read_text(encoding='utf8')==s
    else:
        with open(path,'x',encoding='utf8',newline='\n') as f:
            f.write(s);f.flush();os.fsync(f.fileno())
if __name__=='__main__':
    ref,tests=fixed()
    for z in ref:sound(z['path'],z)
    for c,p,g,d in tests:sound(p,g)
    print('[SCOPE] old supports, old clips, V5.1 digest',len(ref),len(tests),sha(CACHE))
