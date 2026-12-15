"""Exactly six old non-telephone authorized teaching and challenge clips.
Package for the project owner's local 127.0.0.1 experience only. No revision of trial scores."""
import json,hashlib,zipfile,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
IDS={
 'PomeloTeaching.wav':('validation-3437','525032c9c5d93ac76af029c9f7b70a8ae6ce1648d00da225f6f64a5d9ba2f38b'),
 'Pomelo1.wav':('mc8dc366eacb9edc99dd4','cbf110b626dc9c9cdfe594a97e7284c0063f52f50e4cb8c984e0d323d455cbbd'),
 'Pomelo2.wav':('maf93c9d9323448acce2f','a85d8f6ac0680fa7438d8d69892216aa7b86dfae99331278431111c5e06095e7'),
 'Pomelo3.wav':('me9d539caabfdbd7a9d8e','56712449658aee7cf736620ab5387f1c6b4850d1f72f72724dd6716afec2b264'),
 'Pomelo4.wav':('m06164467b4ac8e7295ff','cb713b50b9d4b8e51f8bf3e99bd898343cf7ce7b561a5df7fb57c4d6e0e42a8e'),
 'Oil1.wav':('m7a60560451092747e04a','e6835e2cf288ce72d44b32a7e26d5eae6973eedf0e72a96f2c2f4e7445ef48ad')}
def digest(b):return hashlib.sha256(b).hexdigest()
def verify(z):
 with zipfile.ZipFile(z) as f:
  assert sorted(f.namelist())==sorted(IDS)
  for name,(_,h) in IDS.items():
   assert f.getinfo(name).file_size<=1024**2 and digest(f.read(name))==h
def build():
 assert ROOT==Path('/root/autodl-tmp/tt_asr_R01/R08')
 os.umask(0o077)
 paths={}
 for role in ['inputs','refs']:
  for line in open(ROOT/'meaning'/('meaning.'+role+'.jsonl')):
   d=json.loads(line)
   if d['id'] not in {k for k,v in IDS.values()}:continue
   if role=='refs':assert d['word']=='柚子'
   assert d['id'] not in paths
   paths[d['id']]=Path(d['audio'])
 p=ROOT/'tables/listen-old8.private.zip';p.parent.mkdir(mode=0o700,exist_ok=True)
 if not p.exists():
  tmp=p.with_suffix('.pending')
  with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED) as z:
   for file,(i,h) in IDS.items():
    data=paths[i].read_bytes()
    assert digest(data)==h
    z.writestr(file,data)
  tmp.replace(p)
 verify(p);print('[ARCHIVE]',len(IDS),p.stat().st_size,digest(p.read_bytes()))
if __name__=='__main__':build()
