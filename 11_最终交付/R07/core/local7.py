"""Check release sources, local listening links, archived A/B digests, fail on missing references."""
import os,hashlib,json,re,zipfile,ast
from pathlib import Path
D=Path(__file__).resolve().parents[1];R=D/'实测'
A=Path(os.environ['LOCALAPPDATA'])/'Tailect/R07'
def digest(x):return hashlib.sha256(x).hexdigest()
def main():
 expected={t[2:]:h for h,t in (s.split('  ',1) for s in (R/'release7.sha256').read_text(encoding='utf8').splitlines())}
 with zipfile.ZipFile(R/'auto-source.zip') as z:
  assert len(z.namelist())==23
  for name in z.namelist():assert expected[name]==digest(z.read(name))
 assert digest((R/'single.json').read_bytes())=='3d54f7374fad4ac0d8535c979cac2c4db3e741a97362d4708734ddb1694223f0'
 extra=json.loads((R/'single.json').read_bytes())
 for name,sha in extra['sha256'].items():
  if name.endswith('.jsonl'):continue
  path=(D/'core' if name.endswith('.py') else R)/name
  assert digest(path.read_bytes())==sha,path
 assert digest((R/'regenerable.json').read_bytes())=='4caaf356067d42504c153666bd4ffab5e433a438f8f0afa48fc6c99d637a2bb2'
 for file in D.rglob('*.py'):ast.parse(file.read_text(encoding='utf-8-sig'))
 found=set();errors=[];links=0
 for path in D.rglob('*.md'):
  for url in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8-sig')):
   links+=1
   if url.startswith('http://127.0.0.1:6027/#report='):
    found.add(url.split('=')[-1]);continue
   if url.startswith(('http://','https://','#')):continue
   if not (path.parent/url.split('#')[0]).exists():errors.append((path.name,url))
 print('links',links,'missing',errors)
 private=set()
 for row in (D/'体验服务/实测验收.jsonl').read_text(encoding='utf-8-sig').splitlines():
  if not row:continue
  x=json.loads(row)
  if x['kind']!='comparison':continue
  t=A/x['id']
  if not t.exists() and not x.get('copied'):continue
  assert (t/'回听.html').is_file()
  assert digest((t/'audio.wav').read_bytes())==x['audio_hash']
  assert digest((t/'result.json').read_bytes())==x['result_hash']
  private.add(x['id'])
 print('reports',len(private),'linked',len(found),'broken',found-private)
 assert not errors and not (found-private)
if __name__=='__main__':main()
