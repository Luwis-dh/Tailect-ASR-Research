"""Fresh Tiantai ASR baseline using R02's checked LoRA training code and only R08 allowlists."""
from native8 import *
def once(p,s):
 if p.exists():assert p.read_text()==s
 else:
  with open(p,'x') as f:f.write(s)
def generate():
 g,_=select(['learn','augment']);assert len(g)==55801 and linesha(v['id'] for v in g)=='be31397980ea27bcb83160a3930037a17a69efa9fb0e58396bf0e2d8f1270232'
 a=sorted({z['id'] for z in g})
 val=sorted({int(z['id'][1:]) for z in getpart('practice')});assert len(val)==615
 for name,data in [('cleantrain',a),('cleandev',val)]:
  p=R/'sets'/(name+'.ids')
  once(p,''.join(str(i)+'\n' for i in data))
  print('[OUTPUT]',name,len(data),digest(p))
def train(end):
 assert digest(R.parent/'adapt.py')=='582eb99ce38ac53941bc7b3ed71a0274381f94f18f32bb3408498dc83af59e9a'
 sys.path.insert(0,str(R.parent))
 import adapt
 out='R08/voice'
 torch.cuda.set_per_process_memory_fraction(.52)
 torch.set_num_threads(3)
 sys.argv=['adapt.py','--out',out,'--train-ids','R08/sets/cleantrain.ids','--val-ids','R08/sets/cleandev.ids','--allow-110','--language','Tiantai','--rank','16','--layers','28','--batch','16','--accum','2','--lr','0.000155','--warmup','100','--steps','3300','--eval-every','550','--save-every','275','--val-batch','10','--patience','3','--seed','8812']
 if end<3300:sys.argv+=['--pause-at',str(end)]
 if (Path(out)/'latest.json').exists():sys.argv+=['--resume','latest']
 sys.exit(adapt.main())
if __name__=='__main__':
 generate()
 if len(sys.argv)>1:train(int(sys.argv[1]))

