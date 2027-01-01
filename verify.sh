#!/usr/bin/env bash
# Recompute the CPU-only analyses in a temporary copy. No model or dataset download.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python -m unittest test_schedule test_audit
for name in emotions-mac emotions-3b-mac; do
    cp -R "results/$name" "$tmp/$name"
    python packing.py "$tmp/$name"
    diff "results/$name/packing.csv" "$tmp/$name/packing.csv"
    python heldout_report.py "$tmp/$name" | diff "results/$name/heldout.txt" -
done
python batch_report.py "$tmp/emotions-mac" | diff results/emotions-mac/batch.txt -
python fused_report.py "$tmp/emotions-mac" | diff results/emotions-mac/fused.txt -
python audit_report.py results/audit-mac "$tmp/emotions-mac" | diff results/audit-mac/summary.txt -
python routing_report.py "$tmp/emotions-mac" | diff results/emotions-mac/routing.txt -
python model_report.py results/emotions-mac results/emotions-3b-mac
python -m unittest test_cost
cp -R results/survival-mac "$tmp/survival-mac"
cp -R results/transfer-mac "$tmp/transfer-mac"
python survival_report.py "$tmp/survival-mac" "$tmp/emotions-mac"
python transfer_report.py "$tmp/transfer-mac" "$tmp/emotions-mac" "$tmp/survival-mac"
for study in survival-mac transfer-mac; do
    diff "results/$study/summary.csv" "$tmp/$study/summary.csv"
done
