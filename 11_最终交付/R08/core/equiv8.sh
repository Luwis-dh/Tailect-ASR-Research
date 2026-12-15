#!/usr/bin/env bash
set -euo pipefail
tag=$1
[[ "$tag" =~ ^[a-zA-Z0-9]+$ ]]
for k in V51 R07 R08; do
 spec=$(python -B -c 'import sys,json;print(json.dumps(json.load(open("R08/recipe.json"))["models"][sys.argv[1]]))' "$k")
 flock R06/gpu.lock python -uB R08/core/run8.py cold "$k" --dev "$tag" --spec "$spec" --limit 12
done
flock R06/gpu.lock python -uB R08/core/equivalent8.py "$tag"
