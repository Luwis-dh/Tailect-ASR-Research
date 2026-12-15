"""Render an offline, dependency-free explanation from reviewed totals only."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parent
def build():
 src=(D/'review8.json').read_bytes()
 stamp=hashlib.sha256(src).hexdigest()
 assert stamp=='3f99c8c71c249d8eadfacbdf49d817c0344cd383224255ada7c37cef7d099a91'
 records=json.loads(src)['results']
 data={}
 for name,entry in records.items():
  data[name]={}
  for gate in ('full1','full10'):
   page=entry[gate]['tables']['all']
   for row in page.values():
    assert row['tie']==0
    assert row['wrong_alternative_hit']<=row['flagged_error'] and row['would_spoil']<=row['flagged_hit']
   data[name][gate]=page
 html=(D/'review8.template.html').read_text(encoding='utf8')
 return html.replace('@@DATA@@',json.dumps(data,sort_keys=True,separators=(',',':'))).replace('@@SHA@@',stamp[:16])
if __name__=='__main__':
 t=build().encode('utf8')
 out=D/'备选纠错.html'
 if out.exists():assert out.read_bytes()==t,'Output already exists and differs'
 else:out.write_bytes(t)
 print(out.name,hashlib.sha256(t).hexdigest(),len(t))
