"""Always use the reloaded artifact when generating final results."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parent/'release'
sys.path.insert(0,str(R))
import runtime6,engine
assert runtime6.ROOT==R and Path(engine.__file__).parent==R
from bench import evaluate,torch
if __name__=='__main__':
 torch.set_num_threads(2)
 e=runtime6.Engine()
 for part in sys.argv[1:] or ['lock','transfer','general','dev','memory','short']:
  evaluate(e,'R06',part,e.branch)
 print('[DONE]')
