#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
arg=${1:---check}
case "$arg" in
   --check|--rebuild) ;;
   *) echo 'Usage: sh v6/reproduce.sh [--check|--rebuild]' >&2; exit 2 ;;
esac
shasum -a 256 -c reports/v6/research.sha256 > /dev/null
shasum -a 256 -c reports/v5/research.sha256 > /dev/null
"$py" v5/retrieve.py
"$py" v6/remote6.py verify
"$py" v5/execution.py --self-test --check
"$py" v6/friction.py
"$py" v6/portfolio6.py --smoke
if [ "$arg" = --rebuild ]; then
    "$py" v6/signals6.py
    "$py" v6/portfolio6.py
    "$py" v6/timing.py --run
    "$py" v6/timing_stress.py --run
    "$py" v6/candidates.py --run
else
    "$py" v6/timing.py
    "$py" v6/timing_stress.py
    "$py" v6/candidates.py
fi
"$py" v6/study.py
"$py" v6/robust.py
"$py" v6/check.py
"$py" v6/plot.py
echo 'PASS: V6 historical research workflow'
