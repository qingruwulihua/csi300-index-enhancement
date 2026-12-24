#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
arg=${1:---check}
case "$arg" in
    --check|--summarize) ;;
    *) echo 'Usage: sh v7/reproduce.sh [--check|--summarize]' >&2; exit 2;;
esac
for version in v5 v6 v7; do
    shasum -a 256 -c "reports/$version/research.sha256" > /dev/null
    echo "PASS: $version frozen inputs and code"
done
"$py" v5/execution.py --self-test --check
"$py" v6/remote6.py verify
if [ "$arg" = --summarize ]; then
    for script in evaluate exposure risk7 stress7 inference7 plot7; do
        "$py" "v7/$script.py"
    done
fi
"$py" v7/check7.py
"$py" v7/forward.py --self-test
"$py" v7/audit7.py
