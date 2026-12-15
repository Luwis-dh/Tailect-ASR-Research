"""CPU only, from local code and synthetic data. No workers, weights, files of audio, or network.

The checks assert the inspected R02 behavior, including risks. If a behavior is
fixed a failed assertion requests review; it does not demand restoring the bug.
"""
import ast
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
DEP=HERE.parents[1]/"11_最终交付"/"R02"


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


eng=module("_local_engine",DEP/"engine.py")
cli=module("_local_cli",DEP/"transcribe.py")
sess=module("_local_session",DEP/"session.py")
rt=module("_local_runtimecheck",HERE/"r3_runtimecheck.py")
policy=json.loads((DEP/"policy.json").read_text(encoding="utf8"))
SR=eng.SR


def need(value,reason):
    if not value:
        raise AssertionError(reason)


def tone(sec):
    return (.06*np.sin(np.arange(round(SR*sec))*.078)).astype("float32")


def silence(sec):
    return np.zeros(round(SR*sec),dtype="float32")


def packet(text,status="ok"):
    return dict(hyp=text,status=status,tokens=sum(c.isalnum() for c in text),empty=text=="[听不清]")


class Synthetic(eng.Engine):
    def __init__(self,batches):
        self.cfg=policy.copy()
        self.calls=[]
        self.batches=list(batches)

    def batch(self,xs,diagnostic=False):
        self.calls.append(len(xs))
        if self.batches:
            out=self.batches.pop(0)
            need(len(xs)==len(out),"fixture_shape")
            return [dict(r) for r in out]
        return [packet("模拟完整响应") for _ in xs]


def pause_cases():
    x=np.r_[silence(7),tone(3)]
    model=Synthetic([[packet("[听不清]")],[packet("后面有话")]])
    result=model.transcribe(x)
    r=result["segments"][0]
    need(model.calls==[1,1] and r.get("check_incomplete") and result["complete"]
         and "后面" not in result["text"] and "[不确定]" in result["text"],"silent_plus_speech")
    audit=rt.describe("fake",result,.05,10.,"latency")[0]
    need(audit["passed"] and not audit["chars"] and audit["segments"][0]["pause_incomplete"],
         "runtime_blank")
    y=np.r_[tone(2.7),silence(1.3),tone(2.7)]
    model=Synthetic([[packet("明天去买东西")],[packet("明天不去"),packet("买东西")]])
    short=model.transcribe(y)
    need(model.calls==[1,2] and "不" not in short["text"] and "[" not in short["text"]
         and short["complete"],"one_negative_disagreement")
    seq=[[packet("我不去")],[packet("我去公园了"),packet("明天还来")]]
    model=Synthetic(seq)
    r=model.transcribe(y)["segments"][0]
    need(r["used_parts"] and r["hyp"].startswith("[不确定]") and "我不去" not in r["hyp"]
         and "whole_hyp" not in r and r["tokens"]<r["check_tokens"],"longer_override")
    diagnostic=Synthetic(seq).recognize([y],diagnostic=True)[0]
    need(diagnostic["whole_hyp"]=="我不去","paired_diagnostic")
    z=np.r_[y,silence(1.3),tone(2.7)]
    model=Synthetic([[packet("开头")],[packet("开头"),packet("中间","timeout"),packet("最后一句")]])
    mixed=model.transcribe(z)
    need(model.calls==[1,3] and mixed["complete"] and "最后" not in mixed["text"]
         and mixed["segments"][0]["check_incomplete"],"failed_middle_discarded_suffix")
    return dict(silent_piece_discards_voiced_tail=True,pause_probe_timeout_keeps_status_ok=True,
                blank_latency_describe_passes=audit["passed"],one_negative_change_unmarked=True,
                longer_repair_can_lose_negation=True,original_only_in_diagnostic=True)


def segmentation():
    # Extract only the actual two pure function bodies. Do not initialize accept's project readers.
    path=HERE.parent/"R02"/"accept.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("parts","runbatch")]
    need(len(body)==2,"accept_functions")
    x=tone(26.5)
    native=[]
    def decoder(model,xs):
        native.extend(len(v) for v in xs)
        return [packet("模拟自动") for _ in xs]
    scope=dict(bounds=eng.bounds,Engine=eng.Engine,read_audio=lambda _:x,decode=decoder)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),"exec"),scope)
    a=Synthetic([])
    b=Synthetic([])
    bench=scope["runbatch"](a,[{"a":None}])[0]
    served=b.transcribe(x)
    scope["runbatch"](object(),[{"a":None}])
    need(a.calls==[2] and b.calls==[1,1] and native==[len(x)],"one_request_vs_group")
    need(bench["hyp"]==served["text"] and served["segments"][0]["boundary_end"]
         and served["segments"][1]["boundary_start"],"unsafe_boundary_marks")
    need("boundary_end" not in bench["pieces"][0],"boundary_not_on_diagnostic_piece")
    guarded=Synthetic([[packet("[听不清]","cap")],[packet("后段仍继续")]]).transcribe(x)
    need(not guarded["complete"] and "后段仍继续" in guarded["text"],"soft_cap_continues")
    return dict(duration=26.5,accept_engine_batch_sizes=a.calls,service_batch_sizes=b.calls,
                historical_auto_batch_lengths_s=[n/SR for n in native],soft_cap_continues_next_part=True)


def repetition():
    # Real Engine._batch and its nested Guard, with CPU-only generated token fixture.
    import torch
    torch.set_num_threads(1)
    class Enc(dict):
        def __getattr__(self,k):
            return self[k]
        def to(self,*args):
            return self
    class Proc:
        tokenizer=NS(decode=lambda seq,**kw:"".join("一" if t==7 else "尾" for t in seq))
        def __call__(self,**kw):
            return Enc(input_ids=torch.ones((1,2),dtype=torch.long))
    class Model:
        device="cpu"
        dtype=torch.float32
        thinker=NS(lm_head=torch.nn.Identity())
        def generate(self,input_ids,stopping_criteria,**kw):
            logits=torch.zeros((1,1,12))
            for v in [7]*12+[8]:
                logits.fill_(0)
                logits[0,0,v]=10
                self.thinker.lm_head(logits)
                input_ids=torch.cat((input_ids,torch.tensor([[v]])),1)
                if bool(stopping_criteria[0](input_ids,None)[0]):
                    break
            return NS(sequences=input_ids)
    obj=eng.Engine.__new__(eng.Engine)
    obj.cfg=policy
    obj.w=NS(model=Model(),processor=Proc(),_build_text_prompt=lambda *_:"")
    mock=NS(StoppingCriteria=object,StoppingCriteriaList=list)
    r=obj._batch([tone(4)],True,torch,mock)[0]
    need(r["status"]=="repeat" and r["raw"]=="一"*12 and r["hyp"].endswith("[听不清]")
         and "尾" not in r["hyp"],"repeat_guard")
    return dict(status=r["status"],retained_tokens=r["tokens"],following_token_missing=True)


class Pipe:
    def __init__(self,items):
        self.items=list(items)
        self.waits=[]
    def poll(self,s):
        self.waits.append(s)
        return bool(self.items)
    def recv(self):
        v=self.items.pop(0)
        if isinstance(v,BaseException):
            raise v
        return v
    def send(self,*args): pass
    def close(self): pass


def supervision():
    sequence=[("begin",0,3,0.,4.),("result",dict(packet("首段"),start=0.,end=4.)),("begin",1,3,4.,8.)]
    fake=NS(start=lambda:None,join=lambda t:None,is_alive=lambda:False)
    def supervise(events):
        p=Pipe([("loaded",)]+events)
        ctx=NS(Pipe=lambda duplex:(p,p),Process=lambda **kw:fake)
        with patch.object(cli.mp,"get_context",return_value=ctx),redirect_stderr(io.StringIO()):
            return cli.supervise("no_audio"),p.waits
    c,waits=supervise(sequence)
    need(waits==[90,45,20,20,20],"cli_deadlines")
    def session(events):
        session=sess.Session()
        session.pipe=Pipe(events)
        session.start=lambda:None
        session.close=lambda:None
        # Existence check on this script only. Transport and worker are inert.
        return session.transcribe(__file__),session.pipe.waits
    d,waits=session(sequence)
    need(waits==[45,20,20,20],"session_deadlines")
    for result in (c,d):
        need(not result["complete"] and result["segments"][1]["status"]=="timeout"
             and result["segments"][1]["end"]==8. and "首段" in result["text"]
             and len(result["segments"])==2,"partial_timeout")
    try:
        supervise(sequence+[OSError("fixture")])
    except OSError:
        cli_lost=True
    else:
        cli_lost=False
    recovered,_=session(sequence+[OSError("fixture")])
    need(cli_lost and recovered["error"]=="OSError" and "首段" in recovered["text"],"broken_transport")
    return dict(cli_error=c["error"],session_error=d["error"],completed_first_kept=True,
                later_unattempted=True,cli_receive_oserror_propagates=cli_lost,session_keeps_prefix_on_oserror=True)


def main():
    result=dict(pause=pause_cases(),splitting=segmentation(),repeat=repetition(),supervisor=supervision())
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
