#!/usr/bin/env bash
set -euo pipefail
name=$1
n=$2
case "$name" in
 B|C|D) opts="" ;;
 Reader|ReadB|ReadC|ReadD) opts="--reader" ;;
 *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
f=R08/models/edit$name.json
if ! test -s "$f";then
 python -B -u R08/core/fitforest8.py "edit$name" "$n" $opts
fi
if ! test -s "R08/logs/policy$name.json";then
 python -B -u R08/core/replaydev8.py "policy$name" cold proxy meaning --gate "edit$name" --keep learned0.0 mixed0.0 tied0.0 union0.0 manual0.0
fi

