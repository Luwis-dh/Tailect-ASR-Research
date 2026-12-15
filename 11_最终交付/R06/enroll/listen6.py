"""Apply optional sidecars in memory and transcribe a local recording."""
import argparse
import json
from pathlib import Path
import sys
import torch
from cold6 import install


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--extra", type=Path, action="append", required=True)
    p.add_argument("--compare", action="store_true", help="Also run the unmodified model once")
    args = p.parse_args()
    torch.set_num_threads(2)
    sys.path.insert(0, str(args.release.resolve()))
    from runtime6 import Engine, read_audio
    engine = Engine()
    x = read_audio(args.audio)
    output = {}
    if args.compare:
        output["original"] = engine.transcribe(x)
    patch = install(engine, *args.extra)
    try:
        output["registered"] = engine.transcribe(x)
        output["registered_encoder_calls"] = patch.calls
    finally:
        patch.remove()
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
