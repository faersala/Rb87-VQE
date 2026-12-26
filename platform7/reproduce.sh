#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source platform7/env.sh
if [[ -z "${PYTHON:-}" ]]; then
    if [[ ! -x platform7/.venv/bin/python ]]; then
        python3.12 -m venv platform7/.venv
    fi
    PYTHON=platform7/.venv/bin/python
    "$PYTHON" -m pip install -r platform7/requirements.txt
fi
out="${1:-platform7/outputs/$(date -u +%Y%m%d-%H%M%S)}"
if [[ -e "$out" ]]; then echo "Use a new output directory" >&2; exit 2; fi
mkdir -p "$out"
exec > >(tee "$out/reproduction.log") 2>&1
"$PYTHON" -V
"$PYTHON" -m pip check
"$PYTHON" -m pytest -q platform7/tests
PYTHONPATH=. "$PYTHON" platform7/hardware/motion.py
"$PYTHON" -m platform7.hardware.calibrate
ref=platform7/experiments
for molecule in H2 LiH; do
    if [[ "${FULL:-0}" == 1 ]]; then
        "$PYTHON" -m platform7.verification.study "$molecule" "$out/search-$molecule"
        "$PYTHON" -m platform7.verification.replay "$out" "search-$molecule"
    fi
    "$PYTHON" -m platform7.verification.run "$molecule" "$out/$molecule" --replay "$ref/$molecule/lock.json"
    "$PYTHON" -m platform7.verification.secondary "$out/$molecule"
    "$PYTHON" -m platform7.verification.replay "$out" "$molecule"
done
if [[ "${FULL:-0}" == 1 ]]; then
    for molecule in H2 LiH; do
        "$PYTHON" -m platform7.verification.controls "$out" "$molecule"
        "$PYTHON" -m platform7.verification.replay "$out" "controls-$molecule"
    done
    "$PYTHON" -m platform7.verification.controls "$out" join
    for study in scale basis; do
        "$PYTHON" -m platform7.verification."$study" > "$out/$study.json"
        cmp "$out/$study.json" "$ref/$study.json"
    done
else
    cp "$ref"/{controls,scale,basis}.json "$out/"
fi
"$PYTHON" -m platform7.verification.bounds "$out"
cmp "$ref/bounds.json" "$out/bounds.json"
"$PYTHON" -m platform7.verification.short "$out"
"$PYTHON" -m platform7.verification.replay "$out" short
"$PYTHON" -m platform7.verification.plots "$out"
diff -rq "$ref/figures" "$out/figures"
echo "Replay complete $out"
