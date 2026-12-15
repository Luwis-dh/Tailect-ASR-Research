"""Independent real conversation check with archived long recordings. 64 shared + 7 archived."""
from bench7 import *
from suite7 import round7
def main():
 torch.set_num_threads(2)
 folder=R/'field'
 data=folder/'field.inputs.jsonl';link=R/'panel/field.inputs.jsonl'
 if link.exists():assert data.read_bytes()==link.read_bytes()
 else:link.write_bytes(data.read_bytes())
 t=engine.Engine(BASE/'model');t.cfg['pauses']=False
 run(t,'field','V51')
 del t
 e=Engine()
 config={'entries':[e.teach(z['word'],z['audio']) for z in rows(folder/'field.refs.jsonl')]}
 (R/'field.bank.json').write_text(json.dumps(config,ensure_ascii=False))
 assert len(config['entries'])==7
 for mode in ['only64','R07','wrong']:
  round7(e,mode,'field',config if mode!='only64' else None)
if __name__=='__main__':main()
