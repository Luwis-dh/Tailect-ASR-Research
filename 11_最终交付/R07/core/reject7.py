"""Post-freeze cost of vetoing a proposed change. For analysis only, no modification to C."""
from caution7 import *
def main():
 torch.set_num_threads(2)
 e=Engine();attach(e)
 for p in sys.argv[1:]:
  e.configure(json.loads((R/'cold.bank.json').read_text()) if p=='cold' else {})
  run(e,p,'veto')
if __name__=='__main__':main()
