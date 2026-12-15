"""Private local hearing desk. Only the previously authorized private R05-R07 copies are streamed.
No Internet request, retention of answers on the server or new audio files.
"""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from array import array
from urllib.parse import urlsplit
import argparse, base64, hashlib, io, json, os, re, secrets, sys, threading, time, wave, webbrowser

HERE=Path(__file__).resolve().parent
OLD=Path(os.environ.get("LOCALAPPDATA",""))/"Tailect"
PACKS={"H":"blind7","F":"post7.fresh","N":"post7.foil"}
AUDIO={
 "L002":("R05","107909","wife"),
 "Y08":("R05","87342","wife"),
 "E31":("R05","116164","daughter"),
 "U273":("R06","Neighbor","Sister"),
 "X06":("R06","Sister2","Sister"),
 "X01":("R06","Hat2","Hat"),
}
TIER={"pre":"预先听记","post":"事后复盘","legacy":"历史训练候选"}
KIND={"support":"原注倾向目标义","shared":"须分词界或用法","foil":"另一种含义","review":"仍有争议"}
FORM={"near":"听来接近","part":"部分接近","far":"读法不同","uncertain":"音形存疑",
      "boundary":"需辨词界","absent":"未确认同读"}
EARLY=["M045.q01","M068.q01","C14","C22","C26","C21","C09","M074.q04","U273","H11",
       "N08","H01","H20","F04","Y01","X01","M013.q03","M080.q03"]

def checked(a,msg):
    if not a:raise ValueError(msg)

def digest(d):return hashlib.sha256(d).hexdigest()

def local_sources():
    raw=(HERE/"listen.sources.json").read_bytes()
    checked(digest(raw)=="e15e86a9a6498e57f41e3955978bc9bba8ec8a73c7dd2872875c8d1016c28335","回听清单变化")
    files={}
    for name,key in json.loads(raw.decode("utf-8-sig")).items():
        path=OLD/name
        checked(path.is_file(),"找不到本机旧档 "+name)
        b=path.read_bytes()
        checked(key==digest(b),"原声包摘要不符 "+name)
        files[name]=b
    return files

def decode_wav(blob):
    with wave.open(io.BytesIO(blob),"rb") as w:
        checked((w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2),"原声规格有变")
        data=w.readframes(w.getnframes())
    checked(data,"空录音")
    return data

def clip(blob,a,b):
    raw=decode_wav(blob)
    lo,hi=round(a*16000),round(b*16000)
    checked(0<=lo<hi<=len(raw)//2,"时窗越界")
    bio=io.BytesIO()
    with wave.open(bio,"wb") as w:
        w.setparams((1,2,16000,0,"NONE","not compressed"))
        w.writeframes(raw[lo*2:hi*2])
    return bio.getvalue()

def graph(wav):
    a=array("h",decode_wav(wav))
    if sys.byteorder=="big":a.byteswap()
    n=len(a)
    top=max(1,max(map(abs,a)))
    return dict(sec=round(n/16000,4),peaks=[round(100*(max(map(abs,a[i*n//180:(i+1)*n//180]))/top)**.68)
                                              for i in range(180)])

def create_cards(shuffle=True):
    files=local_sources()
    catalog={}
    spans={}
    for s in (HERE/"catalog.jsonl").read_text(encoding="utf-8").splitlines():
        r=json.loads(s)
        for item in r["checks"]:
            catalog[item["tag"]]=(r["record"],item)
    decks={}
    for tag,key in PACKS.items():
        z=[json.loads(s) for s in files["R07/盲辨/"+key+".private.jsonl"].decode("utf-8-sig").splitlines()]
        for a in z:
            checked(set(a)=={"number","word","utterance"} and a["number"][0]==tag,"旧包字段不符")
            decks[a["number"]]=(base64.b64decode(a["utterance"],validate=True),base64.b64decode(a["word"],validate=True))
    checked(len(decks)==44,"旧听记条数变化")
    def crop(key,topic="main"):
        if topic=="main":path,book="audition.wav","bounds.json"
        else:path,book="零钱对照2.wav","零钱边界2.json"
        f=files["R05/盲辨/"+path]
        bounds=json.loads(files["R05/盲辨/"+book])
        checked(bounds["hash"]==digest(f),"旧时窗不对应")
        return clip(f,*bounds["windows"][key])
    def read(round_id,name):return files[round_id+"/实测原声/"+name+".wav"]
    cards={}
    for line in (HERE/"listening.tsv").read_text(encoding="utf-8-sig").splitlines():
        tag,note,next_tag=line.split("\t")
        origin,c=catalog[tag]
        how="历史整句"
        if tag in decks:
            original,isolated=decks[tag]
        elif tag in AUDIO:
            year,a,b=AUDIO[tag]
            original,isolated=read(year,a),read(year,b)
        elif tag=="Y01":
            original,isolated=read("R05","72081"),read("R06","Hat")
        elif tag.startswith("C"):
            original=read("R05",tag) if tag in ("C14","C21") else crop(tag,"cash")
            if tag not in ("C14","C21"):how="原专题片段"
            isolated=read("R05","q04")
        else:
            i,q=tag.split(".")
            original=read("R05",i) if i in ("M040","M068") else crop(i)
            if i not in ("M040","M068"):how="旧盲听片段"
            isolated=read("R05","wife") if q=="q01" else read("R05","q04") if q=="q04" else crop(q)
        extra=[]
        if tag in ("C14","C21"):
            extra=[("听记位置",crop(tag+"_h","cash")),("对照短片",crop(tag+("_t" if tag=="C14" else "_p"),"cash"))]
        sequence=[original,isolated]+[x for _,x in extra]
        graph_data=[graph(w) for w in sequence]
        checked(tag not in cards,"重复")
        cards[tag]=dict(sounds=sequence,graphs=graph_data,next=next_tag,
                        concept=c["word"],answer=dict(tag=tag,record=origin,word=c["word"],
                        note=note,heard=c["heard"],reference=c["ref_sound"],tier=TIER[c["tier"]],
                        kind=KIND[c["kind"]],form=FORM[c["form"]],clip=how,
                        extra=[x for x,_ in extra],sha=digest(original)))
    checked(len(cards)==69 and set(EARLY)<set(cards),"旧卡片清单变化")
    order=list(cards)
    if shuffle:
        part=EARLY[:]
        rest=[t for t in order if t not in part]
        secrets.SystemRandom().shuffle(part)
        secrets.SystemRandom().shuffle(rest)
        order=part+rest
    for c in cards.values():
        c["answer"]["next"]=order.index(c["next"])
    return [cards[k] for k in order]

def make_server(cards):
    key=secrets.token_urlsafe(24)
    nonce=secrets.token_urlsafe(24)
    base="/"+key+"/"
    html=(HERE/"hearing.html").read_text(encoding="utf-8-sig").replace("__NONCE__",nonce).encode("utf-8")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send_blob(self,data,mime="application/json; charset=utf-8",code=200):
            self.send_response(code)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Content-Security-Policy","default-src 'none'; media-src blob:; style-src 'unsafe-inline'; "
              "script-src 'nonce-"+nonce+"'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            try:self.wfile.write(data)
            except (ConnectionResetError,BrokenPipeError,ConnectionAbortedError):pass
        def reply(self,obj):
            return self.send_blob(json.dumps(obj,ensure_ascii=False).encode("utf-8"))
        def valid(self):
            return (self.headers.get("Host","")==host and self.path.startswith(base)
                    and self.headers.get("Origin",origin)==origin
                    and self.headers.get("Sec-Fetch-Site","none") in ("none","same-origin"))
        def reject(self):return self.send_blob(b"","text/plain",404)
        def do_GET(self):
            if not self.valid():return self.reject()
            self.server.touched=time.monotonic()
            part=self.path[len(base):]
            if not part:return self.send_blob(html,"text/html; charset=utf-8")
            if part=="pulse":return self.reply(True)
            if part=="deck":return self.reply(dict(total=len(cards),first=len(EARLY)))
            m=re.fullmatch(r"(wave|audio|concept|answer)/(\d{1,3})(?:/([0-3]))?",part)
            if not m or not 0<=int(m[2])<len(cards):return self.reject()
            card=cards[int(m[2])]
            if m[1]=="concept":return self.reply(card["concept"])
            if m[1]=="answer":return self.reply(card["answer"])
            pos=int(m[3] or "0")
            if pos>=len(card["sounds"]):return self.reject()
            if m[1]=="audio":return self.send_blob(card["sounds"][pos],"audio/wav")
            return self.reply(card["graphs"][pos])
        def do_POST(self):
            if not self.valid() or self.path!=base+"stop":return self.reject()
            self.reply(True)
            self.server.closing=True
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    server.timeout=.6
    server.closing=False
    server.touched=time.monotonic()
    host="127.0.0.1:"+str(server.server_port)
    origin="http://"+host
    return server,origin+base

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--no-open",action="store_true")
    args=parser.parse_args()
    cards=create_cards()
    if args.check:
        print("本机旧档校验通过",len(cards),"组")
        return
    server,url=make_server(cards)
    try:
        print("仅限本机自查，监听范围为 127.0.0.1。关闭此窗口会结束回听。")
        print(url,flush=True)
        if not args.no_open:webbrowser.open(url,autoraise=True)
        while not server.closing and time.monotonic()-server.touched<360:
            server.handle_request()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=="__main__":
    main()

