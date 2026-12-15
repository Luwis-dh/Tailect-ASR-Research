"""CPU-only independent re-encoding of development enrollment and training alternatives.
Load the audio tower alone, leaving all service state and caches untouched.
"""
from pcbase8 import *
from pcold8 import old
import resource
import soundfile as sf
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
Q=R.parents[1]/'Qwen3-ASR-1.7B'
ROOT=R.parents[1]/'Qwen3-ASR'
ARCH='model-00001-of-00002.safetensors'
def inputplan():
 assert digest(D/'private_extension.json')=='bb7218f4022bf6762a47e8bc956afa7a15c3c11c39c679d2b9a7dc91587d8f70'
 return json.loads((D/'private_extension.json').read_text())
def no_cuda():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
 assert torch.get_num_threads()==1
def arrayfile():
 g,_=train();q,w,src,d,m=old('proxy');rows8=inputplan()
 vids=[];waves=[]
 for t in w:
  r=src[t]
  x,sr=sf.read(r['audio'],dtype='float32')
  assert sr==16000 and x.ndim==1 and np.isfinite(x).all() and 3200<=len(x)<=160000
  waves.append(x);vids.append(0)
 for record in rows8:
  for typ,(j,i,l,r) in enumerate(record['info'],1):
   assert g[j]['kind']=='general'
   wave,sr=sf.read(g[j]['audio'],dtype='float32',always_2d=True)
   assert sr==16000 and wave.shape[1]==1
   assert hashlib.sha256(str((sr,wave.shape)).encode()+wave.tobytes()).hexdigest()==g[j]['sha']
   clip=wave[round(l*16000/13):round(r*16000/13),0].copy()
   assert len(clip)>=3200 and np.isfinite(clip).all()
   waves.append(clip);vids.append(typ)
 return waves,np.array(vids),w
def init():
 no_cuda()
 assert digest(Q/'config.json')=='2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f'
 assert digest(Q/'preprocessor_config.json')=='45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d'
 assert digest(Q/'model.safetensors.index.json')=='f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60'
 assert digest(ROOT/'qwen_asr/core/transformers_backend/modeling_qwen3_asr.py')=='2fb5d98da1933748f5117ee05ce4e7150c9ead8154fb8e25f7af3968b853adc7'
 from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoderConfig,Qwen3ASRAudioEncoder
 from transformers import WhisperFeatureExtractor
 from safetensors import safe_open
 from accelerate import init_empty_weights
 from listener8 import Speech
 assert 'cuda' not in str(torch.get_default_device())
 p=WhisperFeatureExtractor.from_pretrained(str(Q),local_files_only=True)
 cfg=Qwen3ASRAudioEncoderConfig(**json.loads((Q/'config.json').read_text())['thinker_config']['audio_config'])
 cfg._attn_implementation='eager'
 with init_empty_weights(include_buffers=False):
  m=Qwen3ASRAudioEncoder(cfg)
 prefix='thinker.audio_tower.'
 z={}
 rawhash=hashlib.sha256()
 with safe_open(Q/ARCH,framework='pt',device='cpu') as f:
  for k in sorted(f.keys()):
   if k.startswith(prefix):
    t=f.get_tensor(k)
    rawhash.update(k.encode());rawhash.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    z[k[len(prefix):]]=t.float()
 assert len(z)==397
 m.load_state_dict(z,strict=True,assign=True);m.requires_grad_(False).eval()
 assert all(v.device.type=='cpu' for v in (*m.parameters(),*m.buffers()))
 cfg2=load(checked('models/hearB.pt'))
 b=Speech(**cfg2['cfg'])
 b.load_state_dict(cfg2['net'],strict=True);b.requires_grad_(False).eval()
 return m,b,p,rawhash.hexdigest()
def apply(m,b,p,wave):
 from cache8 import engine,nets
 from listener8 import quantize
 from terms8 import resample
 batch=p([wave],sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
 length=batch.attention_mask.sum(1).long();n=int(length[0])
 assert n<1500
 Y=[]
 handles=[m.layers[j-1].register_forward_hook(lambda _,args,out:Y.append(out[0])) for j in (8,12,16,22)]
 try:out=m(batch.input_features[0,:,:n].float(),feature_lens=length).last_hidden_state
 finally:
  for handle in handles:handle.remove()
 assert len(Y)==4
 h=quantize(torch.cat(Y+[out],1)).float()/16.
 assert len(h)==n//100*13+(n%100+7)//8 and h.shape[1]==6144
 u=b(h[None],torch.ones(1,len(h),dtype=torch.bool))[0].half().float()
 a,t=nets.wordrange(wave)
 valid=not engine.silence_or_noise(wave) and t-a>=1280 and np.max(np.abs(wave))>=.001
 start=min(len(u)-1,int(a*13/16000));end=max(start+1,round(t*13/16000))
 return resample(u[start:end],16).half().float(),int(valid),len(wave)
@torch.inference_mode()
def run(mode):
 no_cuda()
 assert mode in ('quick','full')
 tic=time.monotonic();waves,vids,w=arrayfile()
 assert len(waves)==174
 print('[READY]',len(waves))
 m,b,p,sig=init()
 obj={z['word']:z for z in jsondata('banks/proxy.json')['config']['entries']}
 ref=torch.from_numpy(np.stack([np.frombuffer(base64.b64decode(obj[t]['sound8']),dtype='<f2').reshape(16,384) for t in w])).float()
 print('[ENCODER]',sig,round(time.monotonic()-tic,1))
 ids=range(len(waves)) if mode=='full' else [0,2,17,48,100,112,113]
 values=[];valid=[];dur=[]
 for i in ids:
  x,v,t=apply(m,b,p,waves[i])
  values.append(x);valid.append(v);dur.append(t)
  if i%20==0:print('[PROGRESS]',i,round(time.monotonic()-tic,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 x=torch.stack(values)
 count=min(len(ref),len(ids)-2)
 u=F.cosine_similarity(x[:count],ref[list(ids)[:count]],dim=-1).mean(1).numpy()
 print('[CHECK]',stats(u),float(u.min()),sum(valid),len(valid))
 if mode=='full':
  assert count==112 and u.mean()>.8
  f='private_cpu.npz'
  markwrite(f,dict(h=x.numpy().astype('<f2'),valid=np.array(valid),length=np.array(dur),kind=vids,cos=u))
  metrics={str(k):dict(n=int((vids==k).sum()),accepted=int(np.array(valid)[vids==k].sum()),duration=stats(np.array(dur)[vids==k]/16000.)) for k in (0,1,2)}
  commit('cpu8.json',dict(program=digest(Path(__file__)),input=digest(D/'private_extension.json'),encoder=sig,
      summary=metrics,score_cos=stats(u),min=float(u.min()),output=digest(D/f)))
 print('[DONE]',mode,round(time.monotonic()-tic,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':run(sys.argv[1])

