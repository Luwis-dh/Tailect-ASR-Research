"""Accept explicit empty outputs as failures. Retain original statuses and denominators."""
def enable(m):
 assert m.STATUSES in (('ok','timeout','cap','repeat','error'),('ok','timeout','cap','repeat','error','empty','silent'))
 m.STATUSES= ('ok','timeout','cap','repeat','error','empty','silent')
if __name__=='__main__':
 import r3_eval4 as d
 enable(d.m)
 assert d.sys.argv[1:]==['--scope','dev1','--tag','vcontrol','--ref','bcontrol','--out','runs/R03_Controls']
 for tag in ('vcontrol','bcontrol'):
  folder=d.P('runs')/('R03_same_dev1_'+tag+'_best')
  assert d.ac.read(folder/'completed.json')['sha256']==d.ac.digest(folder/'pred.jsonl')
 d.cand.factory=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError("No decoding"))
 d.main()
