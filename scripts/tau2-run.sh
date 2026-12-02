#!/bin/sh
set -eu
entry=$(readlink -f "$0")
directory=$(dirname "$entry")
plan="$directory/../preregistration.json"
if [ ! -r "$plan" ]; then
    echo "Use the frozen package's run.sh or freeze it with scripts/tau2-prereg.py --freeze." >&2
    exit 2
fi
runner=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["tau_python"])' "$plan")
exec "$runner" -B "$directory/tau2-prereg.py" "$@"
