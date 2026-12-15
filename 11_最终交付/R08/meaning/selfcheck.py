"""Offline contract tests. All artificial material stays in a temporary subdirectory.
Real query statements, ASR output, private audio and new task panels are never read.
"""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json, os
import prepare as p

def contract():
    import numpy as np
    import soundfile as sf
    with TemporaryDirectory(dir=p.HERE) as d:
        root=Path(d).resolve()
        data=root/"demo-data"
        data.mkdir()
        (root/"R07/panel").mkdir(parents=True)
        (root/"R05/mine").mkdir(parents=True)
        (root/"R06").mkdir()
        (root/"R08/panel").mkdir(parents=True)
        u="p"+p.sha(b"7U12")[:20]
        rows=[
            dict(id="s1",record="train-10",src="magic",checks=[dict(tag="A03",crop=[.04,.20],span=None)]),
            dict(id="s2",record="train-11",src="magic",checks=[]),
            dict(id="s3",record="foil:"+u,src="magic",checks=[]),
        ]
        def write(path,r):
            path.write_text("".join(p.dump(x)+"\n" for x in r),encoding='utf-8')
        def audio(i,folder,text):
            path=root/folder/(str(i)+".wav")
            path.parent.mkdir(parents=True,exist_ok=True)
            x=np.arange(16000,dtype=np.float32).reshape(-1,1)/16000/(i+1)
            sf.write(path,x,16000,subtype="FLOAT")
            h=p.sha(str((16000,x.shape)).encode()+x.tobytes())
            return dict(id=i,src=Path(folder).parts[0],sha=h,audio=str(path),text="<asr_text>"+text,ref=text)
        a=audio(10,"magic/MagicData_CLAM_S001-a","测试一下录音")
        b=audio(11,"magic/MagicData_CLAM_S002-a","测试一下录音")
        c=audio(12,"magic/MagicData_CLAM_S003","测试一下录制")
        v=audio(1,"yubao_sentence/vocabulary","例词")
        bank=[dict(id="validation-1",word="例词",role="add",pcm=v["sha"])]
        write(data/"train.jsonl",[{}]*9+[a,b,c])
        write(data/"validation.jsonl",[v])
        write(root/"R07/panel/foil.gold.jsonl",[dict(id=u,origin=12,source="magic",pcm=c["sha"])])
        write(root/"R05/mine/alias.jsonl",[dict(id="A03",i=10,start=.1,end=.45)])
        with patch.multiple(p,ROOT=root,DATA=data,TRAIN_HASH=p.digest(data/"train.jsonl")):
            p.oldkeys(rows)
            assert rows[0]["checks"][0]["span"]==[.14,.3]
            try:p.collect(rows,bank,{10,11})
            except ValueError:pass
            else:raise AssertionError("rejected ID not caught")
            field=p.collect(rows,bank,{10,11,12})
            fake=bank+[dict(id="train-"+str(i),role="factory") for i in range(60001,60065)]
            corpus=set(range(1,55802))|p.EXCLUDE|set(range(60001,60065))
            def line(i):
                return a if i==10 else dict(id=i,sha=p.sha(str(i).encode()),src="skipped")
            write(root/"R06/learn.jsonl",(line(i) for i in sorted(corpus-set(range(15132,55802)))))
            write(root/"R08/panel/augment.jsonl",(line(i) for i in range(15132,55802)))
            train=p.training(fake,corpus)
            del train["train-11"],train["train-12"]
            stats,files=p.bundle(rows,bank,field,train)
            assert stats["queries"]["n"]==3 and stats["queries"]["id_seen"]==1
            assert stats["queries"]["speaker_seen"]==2 and stats["queries"]["similar"]==1
            assert stats["queries"]["script_seen"]==2 and stats["queries"]["pcm_seen"]==1
            assert stats["queries"]["same_script_here"]==2
            p.write(root,files)
            p.write(root,files)
            for z in p.rows(root/"meaning.inputs.jsonl"):
                assert set(z)=={"id","audio"}
            for z in p.rows(root/"meaning.refs.jsonl"):
                assert set(z)=={"id","audio","word"}
            try:p.write(root,{"meaning.gold.jsonl":"x"})
            except ValueError:pass
            else:raise AssertionError("overwrite permitted")
    print("offline prepare contract OK")

def inventory():
    catalog=list(p.rows(p.HERE/"catalog.jsonl"))
    bank=list(p.rows(p.HERE/"bank.jsonl"))
    assert len(catalog)==406 and len(bank)==82
    assert len({r['id'] for r in catalog})==len(catalog)
    assert len({r['tag'] for a in catalog for r in a['checks']})==440
    assert {r['word'] for r in bank if r['role']=="add"}==set(
        '公公 出去 后悔 唱歌 天亮 女孩 奶奶 妈妈 妻子 娶妻子 婆婆 柚子 爷爷 继母 胡子 记得 零钱 高兴'.split())
    m=[z for z in p.rows(p.HERE/"r05-m-appendix.jsonl") if z["role"]=="m_main"]
    assert len(m)==612 and sum(z["meaning"] for z in m)==39
    m=[z for z in m if not z["uncertain"]]
    assert len(m)==595 and sum(z["form"] for z in m)==15 and sum(z["form"] and z["meaning"] for z in m)==13
    print("historical inventory OK")

if __name__=="__main__":
    inventory()
    contract()

