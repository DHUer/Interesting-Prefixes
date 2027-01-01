#!/usr/bin/env bash
set -euo pipefail
device=${1:?specify mps or cuda}
out=${2:?specify a fresh or matching run directory}
local_model=()
if [[ $# == 3 ]]; then local_model=(--local "$3"); fi
python run.py --device "$device" --out "$out" "${local_model[@]}"
python report.py "$out" | tee "$out/summary.txt"
python horizon.py "$out" "${@:3}"
python sensitivity.py "$out" "${@:3}"
python distance.py "$out" "${@:3}"
