"""本机由短正弦波模拟多个输入，检查解码、拒绝超长、拒绝损坏输入。"""
from pathlib import Path
import subprocess
import tempfile
import wave
from listen import decode

with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    for ext in ['wav','m4a','flac','mp3','ogg','webm','wma','aiff','aac']:
        fn=d/('本机 a & !.'+ext)
        subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i','sine=d=0.2',str(fn)],
                       capture_output=True,check=True)
        dest=d/(ext+'.wav')
        assert .15<decode(fn,dest)<.25
        with wave.open(str(dest)) as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
    fn=d/'long.wav'
    with wave.open(str(fn),'wb') as f:
        f.setparams((1,2,8000,0,'NONE','NONE'))
        f.writeframes(bytes(16000*1801))
    bad=d/'bad.wav'
    bad.write_bytes(bytes(512))
    for source in [fn,bad]:
        try:decode(source,d/('out_'+source.name))
        except ValueError:pass
        else:raise RuntimeError('未拒绝无效输入')
    print('DECODE PASS')
