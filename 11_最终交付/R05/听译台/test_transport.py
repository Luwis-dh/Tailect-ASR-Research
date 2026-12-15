from listen import *
with tempfile.TemporaryDirectory() as d:
    raw = Path(d)/"probe.wav"
    wav = Path(d)/"audio.wav"
    with wave.open(str(raw), "wb") as f:
        f.setparams((1,2,16000,0,"NONE","NONE"))
        f.writeframes(bytes(range(256))*500)
    assert decode(raw,wav)==4
    assert exchange(wav,probe=True)==wav.read_bytes()
    assert exchange(wav,probe=True,reference=wav,meaning='零钱',form='近“细钞票”')==wav.read_bytes()
    print("ROUNDTRIP PASS")
