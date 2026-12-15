"""Only read locked public weights. The output contains shapes and hashes, never tensor values."""
import os,sys,json,hashlib,zipfile,time
from pathlib import Path
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
LOCK={
 'fp32':{
   'pytorch_model.bin':(377552987,'2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8'),
   'config.json':(1380,'f6bd1bdef239518d022edcef31243acf344a2afa33d5428e16f221cac09cbcd0'),
   'preprocessor_config.json':(212,'dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b')},
 'fp16':{
   'pytorch_model.bin':(188811417,'24164f129c66499d1346e2aa55f183250c223161ec2770c0da3d3b08cf432d3c'),
   'config.json':(1449,'c3e5060a1277e0f078cc6be9da4528a605dba6ece93018981fe2c820e5c7b103'),
   'preprocessor_config.json':(212,'dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b')}}
def sha(f):
    with f.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()
def locked(f,kind):
    n,h=LOCK[kind][f.name]
    return f.is_file() and f.stat().st_size==n and sha(f)==h
def emit(kind):
    if not __debug__:
        raise RuntimeError('Use Python without -O for integrity checks')
    if kind=='fp32':
        d=Path(os.environ['LOCALAPPDATA'])/'Tailect/R08/chubert'
        file=d/'pytorch_model.bin'
        if not locked(file,kind):
            file=d/'ranges/hubertverify/pytorch_model.bin'
    else:
        assert kind=='fp16' and str(Path.cwd())=='/root/autodl-tmp/tt_asr_R01'
        d=Path.cwd()/'R08/external/chubert16'
        file=d/'pytorch_model.bin'
    if not locked(file,kind):
        raise ValueError('Whole-file size or SHA-256 mismatch')
    metadata={name:d/name for name in ('config.json','preprocessor_config.json')}
    if kind=='fp32':
        for name,p in list(metadata.items()):
            if not locked(p,kind):
                metadata[name]=d/'ranges/hubertverify'/name
    if not all(locked(p,kind) for p in metadata.values()):
        raise ValueError('Configuration lock mismatch')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=torch.load(file,map_location='cpu',weights_only=True,mmap=zipfile.is_zipfile(file))
    assert isinstance(model,dict) and model and all(isinstance(k,str) and isinstance(t,torch.Tensor) for k,t in model.items())
    def rawhash(t):
        return hashlib.sha256(memoryview(t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy())).hexdigest()
    tensors={}
    for k,t in sorted(model.items()):
        assert t.layout==torch.strided and t.device.type=='cpu'
        if not torch.isfinite(t).all().item():
            raise ValueError('non-finite tensor: '+k)
        v=t.half() if kind=='fp32' and t.is_floating_point() else t
        assert torch.isfinite(v).all().item()
        tensors[k]=[list(t.shape),str(t.dtype),str(v.dtype),t.numel(),rawhash(v)]
    canonical=hashlib.sha256()
    for k,(shape,source,dtype,count,h) in tensors.items():
        canonical.update((json.dumps([k,shape,dtype,count,h],ensure_ascii=True,separators=(',',':'))+'\n').encode())
    report={'kind':kind,'torch':str(torch.__version__),'lock':LOCK[kind],'config':json.loads(metadata['config.json'].read_text(encoding='utf8')),
            'preprocessor':json.loads(metadata['preprocessor_config.json'].read_text(encoding='utf8')),
            'tensor_count':len(tensors),'numel':sum(a[3] for a in tensors.values()),'canonical':canonical.hexdigest(),'items':tensors}
    if '_name_or_path' in report['config']:
        val=str(report['config']['_name_or_path'])
        report['config']['_name_or_path']='sha256:'+hashlib.sha256(val.encode()).hexdigest()
    print(json.dumps(report,ensure_ascii=True,sort_keys=True,separators=(',',':')))
if __name__=='__main__':
    emit(sys.argv[1])
