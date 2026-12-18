#!/usr/bin/env bash
# Parity checks against the values published in the manuscript.
# Run from the analysis/ directory.
set -u
export PYTHONHASHSEED=0
fail=0
for m in protocol_and_sensitivity fat1_analysis; do
  echo "== $m --check"
  python "$m.py" --check || fail=1
  echo
done
if [ "$fail" -eq 0 ]; then echo "all parity checks passed"; else echo "PARITY CHECK FAILED"; fi
exit "$fail"
