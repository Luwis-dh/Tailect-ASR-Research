"""Return a single approved non-sensitive test clip from the local copy by decoded PCM hash. No playback."""
import pathlib,json,base64,soundfile as sf,hashlib,sys,io
d=pathlib.Path(r'E:\浙江省方言内网数据交付_20261101\浙江省\台州市\天台方言')
freeze=pathlib.Path(__file__).resolve().parent.parent/'09_运行状态与恢复/R02_frozen.json'
if hashlib.sha256(freeze.read_bytes()).hexdigest()!='4ff98edf85ce5b162b7e02fc562443ef58ef44302fd785977b8919ea6891cbc1':raise RuntimeError('locked')
target=sys.argv[1]
for l in (d/'test.jsonl').open(encoding='utf8'):
 if '110_audio' in l: continue
 x=json.loads(l);a=d/x['audio']
 if not {'magic','luyin','yubao_sentence','scene','douyin','ttrjs'}.intersection(a.parts) or not a.is_file() or not a.resolve().is_relative_to(d):continue
 if abs(sf.info(a).duration-float(sys.argv[2]))>1.e-4:continue
 y,s=sf.read(a,dtype='float32',always_2d=True)
 if hashlib.sha256(str((s,y.shape)).encode()+y.tobytes()).hexdigest()!=target:continue
 b=io.BytesIO()
 sf.write(b,y[:4*s],s,format='WAV',subtype='PCM_16')
 print(base64.b64encode(b.getvalue()).decode())
 break
else:raise LookupError('not found')
