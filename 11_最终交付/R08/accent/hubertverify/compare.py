"""Check exact tensor values after a single FP32→FP16 cast. No GPU, inference or dataset access."""
import argparse,contextlib,hashlib,io,json,math,re,runpy,sys
from pathlib import Path
from collections import defaultdict,Counter
from tensor_manifest import emit,LOCK
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/'core'
APPROVED={'fp32':('fetchssl8.py','7627705b41cb2927e520cee0bdefb573b68794c292b80fa96766779604c0ad21'),
          'fp16':('fetchhalf8.py','1ad98fd4d749484b3f03114d5ddbc76f28c855221bf5ba678065119c6747f24c')}

def validate_lock(kind):
    script=SOURCE/APPROVED[kind][0]
    assert hashlib.sha256(script.read_bytes()).hexdigest()==APPROVED[kind][1]
    source=runpy.run_path(str(script))
    assert all(tuple(source['FILES'][k])==v for k,v in LOCK[kind].items())
    return source

def save(name,value):
    f=HERE/name
    if f.exists():
        assert json.loads(f.read_text(encoding='utf8'))==value,name+' changed'
    else:
        with f.open('x',encoding='utf8',newline='\n') as out:
            json.dump(value,out,sort_keys=True,ensure_ascii=True,separators=(',',':'))
            out.write('\n')

def manifest(kind):
    path=HERE/(kind+'.json')
    z=json.loads(path.read_text(encoding='utf8'))
    assert z['kind']==kind
    assert {k:tuple(v) for k,v in z['lock'].items()}==LOCK[kind]
    assert len(z['items'])==z['tensor_count']>0
    assert z['numel']==sum(v[3] for v in z['items'].values())
    total=hashlib.sha256()
    for k,(shape,raw,dtype,n,sha) in sorted(z['items'].items()):
        assert math.prod(shape)==n and re.fullmatch('[0-9a-f]{64}',sha)
        total.update((json.dumps([k,shape,dtype,n,sha],ensure_ascii=True,separators=(',',':'))+'\n').encode())
    assert total.hexdigest()==z['canonical']
    return z

def equivalent_key(k):
    for before,after in (('.parametrizations.weight.original0','.weight_g'),('.parametrizations.weight.original1','.weight_v')):
        if k.endswith(before):
            return k[:-len(before)]+after
    return k

def compare(full,half):
    x=full['items']
    y=half['items']
    shared=sorted(set(x)&set(y))
    only_original=sorted(set(x)-set(y))
    only_half=sorted(set(y)-set(x))
    def shape_key(t):
        return tuple(t[0]),t[2],t[3],t[4]
    renamed={}
    ambiguous={}
    for k in only_original:
        matches=[p for p in only_half if shape_key(y[p])==shape_key(x[k])]
        explicit=[p for p in matches if equivalent_key(k)==equivalent_key(p)]
        if len(explicit)==1:
            renamed[k]=explicit[0]
        elif matches:
            ambiguous[k]=matches
    shape_mismatches={k:[x[k][0],y[k][0]] for k in shared if x[k][0]!=y[k][0]}
    dtype_mismatches={k:[x[k][2],y[k][2]] for k in shared if x[k][2]!=y[k][2]}
    value_mismatches=[k for k in shared if x[k][4]!=y[k][4]]
    identical=[k for k in shared if shape_key(x[k])==shape_key(y[k])]
    cfg,other=full['config'],half['config']
    details={k:[cfg.get(k,'[absent]'),other.get(k,'[absent]')] for k in sorted(set(cfg)|set(other))
             if k not in cfg or k not in other or cfg[k]!=other[k]}
    result=dict(fp32_tensors=len(x),fp16_tensors=len(y),
                fp32_numel=full['numel'],fp16_numel=half['numel'],
                fp32_dtypes=dict(Counter(v[1] for v in x.values())),fp16_dtypes=dict(Counter(v[1] for v in y.values())),
                shared_names=len(shared),only_fp32=only_original,only_fp16=only_half,
                explicit_renames=renamed,unconfirmed_correspondences=ambiguous,
                same_shape_dtype_and_bytes=len(identical),identical_tensor_numel=sum(x[k][3] for k in identical),
                shape_mismatches=shape_mismatches,dtype_mismatches=dtype_mismatches,value_mismatches=value_mismatches,
                fp32_rounded_sha256=full['canonical'],fp16_sha256=half['canonical'],
                preprocessor_bytes_equal=full['lock']['preprocessor_config.json']==half['lock']['preprocessor_config.json'],
                config_differences=details,
                configuration_except_origin_dtype_and_version_equal=not(set(details)-{'_name_or_path','torch_dtype','transformers_version'}))
    result['exact_fp16_conversion']=(len(identical)==len(x)==len(y) and full['canonical']==half['canonical']
                                     and set(result['fp32_dtypes'])=={'torch.float32'}
                                     and set(result['fp16_dtypes'])=={'torch.float16'})
    return result

def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O for integrity checks')
    parser=argparse.ArgumentParser()
    parser.add_argument('--saved',action='store_true',help='Use saved digests. Does not load public weights or require torch.')
    args=parser.parse_args()
    source=validate_lock('fp32')
    validate_lock('fp16')
    if not args.saved:
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            emit('fp32')
        save('fp32.json',json.loads(out.getvalue()))
    z=compare(manifest('fp32'),manifest('fp16'))
    z['revision']=source['REV']
    z['repository']=source['REPO']
    save('comparison.json',z)
    print(json.dumps(z,ensure_ascii=True,indent=2,sort_keys=True))
    return 0 if z['exact_fp16_conversion'] else 2
if __name__=='__main__':
    sys.exit(main())
