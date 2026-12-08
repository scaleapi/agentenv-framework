#!/usr/bin/env bash
# N fresh cold boots; one CSV row each, then p50/p95/max of boot_completed.
set -uo pipefail
N="${1:-20}"; GPU="${2:-swiftshader_indirect}"
OUT=/opt/a0a/results/cold_boots-$GPU.csv
echo "run,adb_visible_s,boot_completed_s,bootanim_stopped_s" > "$OUT"
for i in $(seq 1 "$N"); do
  line=$(bash /opt/a0a/scripts/cold_boot.sh "$GPU" | grep '^gpu=')
  [ -n "$line" ] || { echo "$i,FAIL,FAIL,FAIL" >> "$OUT"; continue; }
  eval "$(echo "$line" | tr ' ' '\n' | grep _s=)"
  echo "$i,$adb_visible_s,$boot_completed_s,$bootanim_stopped_s" | tee -a "$OUT"
done
python3 - "$OUT" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
ok = sorted(float(r["boot_completed_s"]) for r in rows if r["boot_completed_s"] != "FAIL")
fails = len(rows) - len(ok)
q = statistics.quantiles(ok, n=20, method="inclusive")
print(f"n={len(rows)} ok={len(ok)} fail={fails} boot_completed p50={statistics.median(ok):.1f}s p95={q[18]:.1f}s min={ok[0]:.1f}s max={ok[-1]:.1f}s")
PY
cat "$OUT"
