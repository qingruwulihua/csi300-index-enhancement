#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
case "${1:---check}" in
  --check|--rebuild) ;;
  *) echo 'Usage: sh v5/reproduce.sh [--check|--rebuild]' >&2; exit 2 ;;
esac
"$py" v5/retrieve.py
"$py" v5/execution.py --self-test --check
if [ "${1:-}" = --rebuild ]; then
  "$py" v5/signals.py
  "$py" v5/simulation.py
  "$py" v5/review.py
  "$py" v5/overlay.py
  "$py" v5/audit_overlay.py --replay
  "$py" v5/lot_check.py --run
  "$py" v5/stress.py --run
else
  "$py" v5/audit_overlay.py
  "$py" v5/lot_check.py
  "$py" v5/stress.py
fi
"$py" v5/validate.py
"$py" v5/final_checks.py
"$py" v5/export.py
"$py" v5/plot.py
echo 'PASS: V5 offline workflow'
