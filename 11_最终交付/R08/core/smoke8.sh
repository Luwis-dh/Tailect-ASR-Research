#!/usr/bin/env bash
# A minimum of six already-opened development cases. Lock released after every model.
set -eu
plan=$1; tag=$2; shift 2
for name in "$@"; do
  echo "[TRY8]" "$name" "$tag"
  spec=$(python -B -c 'import json,sys;print(json.dumps(json.load(open(sys.argv[1]))["models"][sys.argv[2]],sort_keys=True))' "$plan" "$name")
  flock R06/gpu.lock python -uB R08/core/run8.py cold "$name" --dev "$tag" --spec "$spec" --limit 6
done

