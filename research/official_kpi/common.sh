# Shared paths for the v4c official-test KPI (prereg/PREREG_v4c_actuarial_official_kpi.md @ 06ec4d44).
K=/home/ubuntu/dope/.agent/reports/v3-train/kpi-stage/v3-bin/dope_kpi
# Local NVMe: emit-cli _work dirs race on the FUSE archive mount. The archive build is copied here (COPIED_FROM_ARCHIVE.sha256).
E=${V4C_OFFICIAL_KPI_ROOT:-/home/ubuntu/dope_v4/v4c_official_kpi}
ARENA=$E/arena_train_test
PANELS="official_decision_v1_2 official_descriptive_v1_1"
DEC=official_decision_v1_2
CHECK=/home/ubuntu/dope_v4/eval/check_decision_rule.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
sched(){ echo "$E/$1/schedule-$1.jsonl"; }
# busy% of all CPUs over 5 s
cpu_busy(){ read -r _ a b c d e f g h _ < /proc/stat; t1=$((a+b+c+d+e+f+g+h)); i1=$((d+e)); sleep 5
  read -r _ a b c d e f g h _ < /proc/stat; t2=$((a+b+c+d+e+f+g+h)); i2=$((d+e)); echo $(( (100*((t2-t1)-(i2-i1)))/(t2-t1) )); }
# wait until busy% + this job's share stays <= 85% on two checks a minute apart
cpu_gate(){ local need=$(( ($1*100 + $(nproc) - 1) / $(nproc) )) ok=0
  while [ $ok -lt 2 ]; do b=$(cpu_busy); if [ $((b+need)) -le 85 ]; then ok=$((ok+1)); else ok=0; log "cpu gate: busy ${b}% + ${need}% > 85%, waiting"; fi; [ $ok -lt 2 ] && sleep 60; done; }
# emit + score + guards of one arm on one panel (emit retried with --resume; a stale _work dir is moved aside, never deleted)
score_arm(){ local P=$1 ARMS=$2 AID=$3 T=$4 RD=$E/$1 S; S=$(sched $1)
  for attempt in 1 2 3; do
    "$K" emit-cli --arena "$ARENA" --schedule "$S" --out "$RD" --arm-file "$ARMS" --arm "$AID" --threads "$T" --timeout-s 600 --resume && break
    [ $attempt = 3 ] && { log "emit-cli failed 3 times for $AID on $P"; return 1; }
    [ -d "$RD/$AID/_work" ] && mv "$RD/$AID/_work" "$RD/${AID}.work_stale_$(date -u +%H%M%S)_$attempt"
    sleep 5
  done
  "$K" score --arena "$ARENA" --schedule "$S" --realref "$RD/realref.jsonl" --emit-dir "$RD" --arm "$AID" --out "$RD/score/$AID" --budget-bytes 2048 --threads "$T"
  "$K" guards --run-dir "$RD" --arm "$AID" --threads "$T"
}
