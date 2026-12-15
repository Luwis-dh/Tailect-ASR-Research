"""Standalone R06 entry point. No fallback decoder, no special vocabulary postprocessing."""
from pathlib import Path
import json
from engine import Engine as Base, read_audio, bounds, SR
from lexical import WordDialect
from fusion import Dialect
ROOT=Path(__file__).resolve().parent
class Engine(Base):
 def __init__(self):
  config=json.loads((ROOT/'model6.json').read_text())
  super().__init__(ROOT/'model')
  self.cfg['pauses']=False
  self.version=config['name']
  self.branch=None
  if config['branch']:
   cls=WordDialect if config['branch']=='lexical' else Dialect
   self.branch=cls(self,ROOT/'dialect.pt',config['gain']).install()
def load():return Engine()
