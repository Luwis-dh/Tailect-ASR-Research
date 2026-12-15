"""Second view of the SAME teaching waveform. Nothing is inferred from the spelling."""
from pathlib import Path
import json,torch
from ear8 import sha,D,R
from evidence8 import permutation
def extra(config,label):
 # Only a single bank, selected for the complete experiment by the supervisor.
 # Keys include the full checksum of the corresponding original teaching example.
 db=R/'banks'/('unit.'+label+'.json')
 z=json.loads(db.read_text())
 assert z['origin']==sha(R/'banks'/(label+'.json')) and z['digest']==sha(D/'acoustics8.pt')
 return dict(config,entries=[dict(e,**z['data'][e['digest8']]) for e in config.get('entries',[])])
def side(project,entries,mode):
 stock=json.loads((R/'banks/unit.factory.json').read_text())
 assert stock['digest']==project.digest and stock['origin']==sha(R/'banks/factory.json')
 rows=[]
 for e in entries:
  more={'unit':e['unit'],'checksum':e['checksum']} if 'unit' in e else stock['data'].get(e['digest8'])
  if not more:raise ValueError('试验词条缺少第二组检音特征，请用保存的原声重新登记')
  rows.append(project.unpack(dict(e,**more)))
 idx=permutation([e['word'] for e in entries],mode)
 return torch.stack(rows)[idx].cuda()
def attach(teacher,entry,x):
 from audgrid8 import Project
 p=Project()
 feat=p.reference(teacher.encoder.w,x)
 new=dict(entry,**p.pack(entry,feat))
 assert torch.equal(feat.cpu(),p.unpack(new))
 return new

