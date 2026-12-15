"""Read-only integrity check of this particular research snapshot."""
import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
base=p.parent
table=json.loads((p/'范围.json').read_bytes())
items={}
for row in (p/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
 sha,name=row.split('  ',1)
 f=base/name
 if f.is_symlink() or not f.resolve().is_relative_to(base) or name in items:raise SystemExit('invalid '+name)
 with f.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
 if checksum!=sha:raise SystemExit('mismatch '+name)
 items[name]=sha
if len(items)!=table['live_files']:raise SystemExit('count')
print('OK',len(items),'project files verified,',table['held_back'],'local-only fingerprints')
