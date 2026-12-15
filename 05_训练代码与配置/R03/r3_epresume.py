"""Keep the original source and checkpoint signatures. Canonicalize tuple pairs as JSON."""
import json
import r3_probehead as ep
original=ep.bind
def rebind(path,data):
    if path.name=='diagnostic_private.json' and path.exists():
        stored=ep.a.read_obj(path)
        assert ep.stamp(data)==ep.stamp(stored)
        data=json.loads(ep.a.encode(data))
        print('[EP] matched regenerated JSON diagnostic',ep.stamp(data),flush=True)
    return original(path,data)
ep.bind=rebind
if __name__=='__main__':raise SystemExit(ep.main())
