#!/bin/bash
# Model-independent part of the v4c official-test KPI: auditor reference fits on real rows (realref) and the
# signed v3.0.0 control arms (auto-v8 = control, v8-analytic = diagnostic baseline) on both panels.
# Usage: run_v3_control.sh [THREADS]
set -euo pipefail
. "$(dirname "$0")/common.sh"
T=${1:-32}
ARMS=$E/arms_v3_baseline.json
[ -f $ARMS ] || cp /home/ubuntu/dope_v4/eval/arms_v3_baseline.json $ARMS
sha256sum $ARMS /home/ubuntu/dope_v4/bin/dope-v3.0.0 > $E/arms_v3_baseline.sha256
for P in $PANELS; do
  RD=$E/$P
  [ -s $RD/realref.jsonl ] || { log "real-ref $P"; "$K" real-ref --arena "$ARENA" --schedule "$(sched $P)" --out $RD/realref.jsonl --threads $T; }
  for AID in dope-v3.0.0-auto-v8 dope-v3.0.0-v8-analytic; do log "score $AID on $P"; score_arm $P $ARMS $AID $T; done
  "$K" primary --run-dir $RD --schedule "$(sched $P)" --arm dope-v3.0.0-auto-v8 --arm dope-v3.0.0-v8-analytic --out $RD/primary-v3-control.json
  date -u +%FT%TZ > $RD/V3_CONTROL_DONE
done
log "v3 control done"
