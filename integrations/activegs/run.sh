#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
UP=$(cd "${ACTIVEGS_ROOT:?Set ACTIVEGS_ROOT to your active-gs checkout}" && pwd)
export UP
if [[ ! -f "$UP/main.py" || ! -f "$UP/data/replica_v1/office_0/mesh.ply" ]]; then
    echo "Check ACTIVEGS_ROOT and install the ActiveGS office0 data." >&2
    exit 1
fi
if [[ ${1:-} == replay || "${1:-} ${2:-}" == "mission v3" ]]; then
    test -f "$root/build/activegs/build/libdisc.so" || {
        echo "Run bash integrations/activegs/build.sh first." >&2
        exit 1
    }
fi
export PYTHONPATH="$here:$root/build/activegs:$UP${PYTHONPATH:+:$PYTHONPATH}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
export SMOOTH=1 NORMAL=0.05 RATE=1 GEOM=1 SCALE=0.1
work=${ACTIVEGS_OUT:-"$root/outputs/activegs"}
mkdir -p "$work"
cd "$work"
for d in data dataset; do
    if [[ ! -e $d && ! -L $d ]]; then ln -s "$UP/$d" "$d"; fi
    if [[ -e $d && ! $d -ef "$UP/$d" ]]; then
        echo "Choose a new ACTIVEGS_OUT for this dataset." >&2
        exit 1
    fi
done
opts=(planner=confidence scene=replica/office0)
case "${1:-} ${2:-}" in
    "mission native"|"mission v3")
        export TAG=$2
        mkdir -p runs
        test ! -e "experiments/$TAG" || { echo "Set ACTIVEGS_OUT to a fresh directory." >&2; exit 1; }
        mkdir "runs/$TAG"
        exec python -u "$here/mission.py" "${opts[@]}" experiment.exp_id="$TAG" use_gui=false experiment.budget=300 ;;
    "replay ")
        exec python -u "$here/replay.py" ;;
    "eval native"|"eval v3"|"eval fixed")
        opts+=(experiment.exp_id="$2")
        test -s "experiments/$2/replica/office0/confidence/0/map/record_info.txt"
        test -s dataset/replica/office0/traj.txt
        python -u "$UP/mesh_generation.py" "${opts[@]}" use_gui=false
        exec python -u "$here/evaluate.py" "${opts[@]}" eval_mode=complete test_folder=dataset/replica/office0 ;;
    *) echo 'Usage: bash run.sh {mission native|mission v3|replay|eval native|eval v3|eval fixed}' >&2; exit 2 ;;
esac
