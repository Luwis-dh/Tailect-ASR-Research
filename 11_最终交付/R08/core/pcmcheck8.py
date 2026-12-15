"""Verify sample format and fingerprint all actual enrollment and evaluation files.
Only fixed-panel totals and concatenated, length-delimited group digests are released.
Does not load any model, read labels or open the protected reserve.
"""
import json,os,sys,hashlib,traceback
from collections import Counter
from pathlib import Path
import soundfile as sf,numpy as np
from intake8 import ROOT,in8
def inspect_stream(files,ref=False):
 import engine
 assert Path(engine.__file__).resolve().parent==(ROOT.parent/'R07/auto').resolve()
 count=Counter();proof=hashlib.sha256();sums=Counter();seconds=0.
 for path in files:
  f=Path(path);a=sf.info(f)
  assert a.frames>0 and a.samplerate>0
  k='/'.join(map(str,[a.format,a.samplerate,a.channels,a.subtype]));count[k]+=1
  n=a.frames/a.samplerate;seconds+=n
  v=engine.read_audio(path)
  # Equal to the stereo-fold and resample-free FFmpeg conversion for a mono s16 file.
  if a.samplerate==16000 and a.channels==1 and a.subtype=='PCM_16':
   y,sr=sf.read(path,dtype='int16',always_2d=False)
   assert sr==16000 and np.array_equal(v,np.asarray(y,np.float32)/32768)
   sums['pcm_identical']+=1
  else:sums['requires_conversion']+=1
  if ref and not .2<=n<=10:sums['reference_duration']+=1
  if not ref and not 0<n<=1800:sums['query_duration']+=1
  raw=f.stat().st_size
  proof.update(int(raw).to_bytes(8,'big'))
  with open(f,'rb') as handle:proof.update(hashlib.file_digest(handle,'sha256').digest())
  proof.update(len(v).to_bytes(8,'big'));proof.update(hashlib.sha256(np.asarray(v,dtype='<f4').tobytes()).digest())
  sums['files']+=1
 return dict(counts=dict(sums),formats=dict(count),seconds=round(seconds,4),group_sha=proof.hexdigest())
def fingerprint():
 from auxrefs8 import paths
 from ear8 import engine
 a={}
 for name in ['playback','core','cut','general','phone','wideA','wideB','spoken','gloss','meaning']:
  a[name]=inspect_stream([r['audio'] for r in in8(name)])
 for name in ['factory','core','cut','wideA','wideB','gloss','gloss.rival','meaning','natural','scarce']:
  a['ref_'+name]=inspect_stream([p for _,p in paths(name)],True)
 return a
def main():
 os.umask(0o077)
 d=fingerprint()
 dst=ROOT/'fixed/pcm8.json'
 if dst.is_file():assert json.loads(dst.read_text())==d
 else:
  with open(dst,'x') as out:json.dump(d,out,sort_keys=True,indent=1,allow_nan=False)
 for k,v in d.items():
  # The private groups are limited to aggregates.
  print('[PCM8]',k,v['counts'],{a:b for a,b in v['formats'].items() if b>=5})
if __name__=='__main__':
 try:main()
 except Exception as e:
  print('[FAILED-PCM8]',type(e).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(e.__traceback__)])
  sys.exit(1)
