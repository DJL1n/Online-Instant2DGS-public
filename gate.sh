#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1

if (( $# > 1 )) || [[ $# == 1 && $1 != --memcheck ]]; then
    echo "Usage: bash gate.sh [--memcheck]" >&2
    exit 2
fi

make -j3
# tests.gate also runs the resource, cutoff, lifecycle, rotation,
# large-box and bounds tests on synthetic inputs.
if [[ ${1:-} == --memcheck ]]; then
    exec compute-sanitizer --tool memcheck --error-exitcode 81 python -m tests.gate
fi
exec python -m tests.gate
