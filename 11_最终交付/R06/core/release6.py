"""Final build uses the frozen export recipe, with non-circular temporal shift for single streams."""
from export6 import *
def emit():
 cfg=json.load(open(D/'choice.json'))
 build('release',cfg)
 if cfg['branch']=='ordered':
  r=D/'release'
  src=(D/'order6.py').read_text().split("if __name__==")[0]
  original='(ids!=ids.roll(k))[:,None]'
  assert original in src
  # In a one-item batch torch.roll would let the last few frames leak into the start.
  src=src.replace(original,'((ids!=ids.roll(k)) | ((torch.arange(len(v),device=v.device)-k).div(len(v),rounding_mode="floor")!=0))[:,None]')
  (r/'order6.py').write_text(src)
  f=r/'runtime6.py'
  src=f.read_text()
  original="cls=WordDialect if config['branch']=='lexical' else Dialect"
  assert original in src
  f.write_text(src.replace(original,'from order6 import Ordered\n   cls=Ordered') .replace('config[\'gain\']).install()',"""config['gain']).install()
   self.branch.level=config['level']"""))
  assert 'self.branch.level=' in f.read_text()
 print('[READY]',cfg)
if __name__=='__main__':emit()
