#!/usr/bin/env bash
set -eo pipefail
umask 077
a=R08/rival/grid8
bash "$a/gridrun8.sh" traceB traces8.py
bash "$a/gridrun8.sh" locationB localproof8.py gridB
bash "$a/gridrun8.sh" legacyB legacygrid8.py gridB
bash "$a/gridrun8.sh" growthB growth8.py gridB
bash "$a/gridrun8.sh" checkmute occlude8.py check
bash "$a/gridrun8.sh" timeB_cpu gridtime8.py gridB cpu
