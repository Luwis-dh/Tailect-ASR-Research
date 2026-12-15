"""本地恢复历史六条开发录音。仅匹配 R03 已绑定的音频指纹。"""
import base64
import json
import tempfile
import wave
from pathlib import Path
import soundfile as sf
from listen import ARCHIVE,BASE,HOST,PROJECT,ad,render,sha

ROOT=PROJECT/'06_实验记录/R03/blind_words'
DEST=ARCHIVE/'语保六条'
SAMPLES=['W24','W22','W28','W10','W33','W37']
def read(name):return json.loads((ROOT/name).read_bytes())
paths=read('private_paths.json')
cards={x['alias']:x for x in read('draw.json')['cards']}
panel=read('panel.json')
def verify(wav,n):
    x,s=sf.read(wav,dtype='float32',always_2d=True)
    if sha(str((s,x.shape)).encode()+x.tobytes())!=cards[n]['pcm']:
        raise ValueError(f'{n} PCM 与 R03 不匹配')
    return x,s

def restore():
    DEST.mkdir(exist_ok=True,parents=True)
    needs=[n for n in SAMPLES if not (DEST/(n+'.wav')).is_file()]
    if needs:
        source=[f'set -e\ntest "$(hostname)" = "{HOST}"\ntest "$(pwd)" = "{BASE}"']
        for n in needs:
            path=Path(paths[n])
            assert not path.is_absolute() and '..' not in path.parts
            assert 'yubao_sentence' in path.parts and path.suffix=='.wav'
            code=base64.b64encode(path.as_posix().encode('utf-8')).decode()
            source.extend([f'p="../tiantai_ready_1214/$(echo {code} | base64 -d)"',
                           'test -f "$p"', 'test "$(stat -c%s "$p")" -lt 1000000',
                           f'echo "{n} $(sha256sum "$p" | cut -c1-64)"','base64 -w 0 "$p"','echo'])
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"read.sh"
            f.write_bytes(('\n'.join(source)+'\n').encode('ascii'))
            lines=ad("script",f.as_posix()).splitlines()
            assert len(lines)==2*len(needs)
            for i,n in enumerate(needs):
                b=base64.b64decode(lines[2*i+1],validate=True)
                assert lines[2*i].decode()==n+' '+sha(b)
                temp=Path(d)/(n+'.wav')
                temp.write_bytes(b)
                verify(temp,n)
                with (DEST/temp.name).open('xb') as out:out.write(b)
    for n in SAMPLES:
        wav=DEST/(n+'.wav')
        x,s=verify(wav,n)
        print(wav,s,x.shape,sf.info(wav).subtype)


def generate():
    answers={
        'W24':('近“细钞票”','说的是钱的种类，还是挣钱、省钱的动作？这两份初稿都改了意思。'),
        'W22':('近“老基娘”','请辨认称谓和亲属关系。两稿都没有交代继母这层关系。'),
        'W28':('近“讨……卡”','请核对是否说了“娶”这个动作。“讨老婆”可表达同义，单写“老婆”会丢掉动作。'),
        'W10':('近单音 lö','两份盲听近似。六个方言版本都写成“乱”。脱离上下文能否区分水果和形容词？'),
        'W33':('近“倒姑娘”','请辨别说的是哪种身份。现有两稿可能把宗教身份误作亲属或年轻女性。'),
        'W37':('近 so-guo','请核对是否在发问。旧版保留了问义，F1 给出带疑问标记的“雪”。')
    }
    proof=json.loads((PROJECT/'08_可视化看板/R03/words_provenance.json').read_bytes())
    assert sha((ROOT/'panel.json').read_bytes())==proof['panel']
    assert sha((ROOT/'draw.json').read_bytes())==proof['draw']
    rows=[]; cursor=0
    with tempfile.TemporaryDirectory(dir=DEST) as t:
        t=Path(t)
        with wave.open(str(t/'audio.wav'),'wb') as w:
            w.setparams((1,2,16000,0,'NONE','NONE'))
            for n in SAMPLES:
                if rows:
                    w.writeframes(bytes(16000))
                    cursor+=8000
                path=DEST/(n+'.wav')
                verify(path,n)
                with wave.open(str(path)) as f:
                    assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
                    frames=f.readframes(f.getnframes())
                a=cursor
                cursor+=len(frames)//2
                w.writeframes(frames)
                h=panel["display"][n]
                label,reason=answers[n]
                rows.append(dict(alias=n,start=a/16000,end=cursor/16000,hyp=panel["ref"][n],
                    old_hyp=h['v51'],f1_hyp=h['F1'],pcm=cards[n]['pcm'],
                    notes=[dict(word=label,meaning="听感记录，非本字或音标",reason=reason,
                                source=f"R03《土话回听》{n} · 语保 validation · blind_words/panel.json")]))
        data=dict(scope='historical',complete=True,segments=rows)
        raw=json.dumps(data,ensure_ascii=False,indent=2).encode('utf-8')
        (t/'result.json').write_bytes(raw)
        meta=dict(audio_sha256=sha((t/'audio.wav').read_bytes()),seconds=cursor/16000,
                  result_sha256=sha(raw),scope="R03-dev",name='语保六条 · 先听再辨意',run='R03-dev6',elapsed=0)
        (t/'record.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),'utf-8')
        page=render(t)
        for f in t.iterdir():f.replace(DEST/f.name)
    print(DEST/page.name)

if __name__=='__main__':
    restore()
    generate()
