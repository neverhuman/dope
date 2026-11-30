#!/bin/bash
# Score a 3-seed DOPE v4 candidate on the official-test panels against the v3.0.0 control (and optionally
# against an already scored comparator, e.g. v4b2-k10000), with the decision_rule_v1.2 statistics.
# Usage: score_candidate.sh NAME DOPE_BIN W0 W1 W2 THREADS [COMPARATOR_NAME]
set -euo pipefail
. "$(dirname "$0")/common.sh"
NAME=$1 BIN=$2 W0=$3 W1=$4 W2=$5 T=$6 VS=${7:-}
for P in $PANELS; do [ -f $E/$P/V3_CONTROL_DONE ] || { log "v3 control missing on $P"; exit 2; }; done
ARMS=$E/arms_$NAME.json
python3 - "$ARMS" "$NAME" "$BIN" "$(sha256sum "$BIN" | cut -d' ' -f1)" "$W0" "$W1" "$W2" <<'PY'
import json, sys
out, name, dbin, bsha, *ws = sys.argv[1:]
arms = []
for idx, wp in enumerate(ws):
    for fmt, tag in (("auto-v8", "auto-v8"), ("v8", "v8-direct")):
        arms.append({"arm_id": f"{name}-s{idx}-{tag}", "note": f"DOPE v4 candidate {name} seed {idx} ({fmt}) weights={wp}",
                     "artifact_class": "source_free", "io": "csv", "binary": dbin, "binary_sha256": bsha, "budget_bytes": 2048,
                     "fit": ["{bin}", "fit", "{fit_rows}", "--target", "target", "--task", "{task2}", "--format", fmt, "--v8-weights", wp,
                             "--budget", "2048", "--seed", "{fit_seed}", "--threads", "1", "-q", "-o", "{packet}"],
                     "sample": ["{bin}", "sample", "{packet}", "-n", "{rows}", "--seed", "{seed}", "--v8-weights", wp, "--threads", "1", "-o", "{out}"]})
open(out, "w").write(json.dumps({"schema": "dope.kpi-ext-arms/v1", "arms": arms}, indent=2) + "\n")
PY
sha256sum "$BIN" "$W0" "$W1" "$W2" > $E/arms_$NAME.inputs.sha256
SG="$NAME=$NAME-s0-auto-v8,$NAME-s1-auto-v8,$NAME-s2-auto-v8"
for P in $PANELS; do
  RD=$E/$P; S=$(sched $P)
  for s in 0 1 2; do for tag in auto-v8 v8-direct; do log "score $NAME-s$s-$tag on $P"; score_arm $P $ARMS $NAME-s$s-$tag $T; done; done
  "$K" primary --run-dir $RD --schedule $S --arm $NAME-s0-auto-v8 --arm $NAME-s1-auto-v8 --arm $NAME-s2-auto-v8 --arm dope-v3.0.0-auto-v8 --out $RD/primary_$NAME.json
  "$K" compare --run-dir $RD --schedule $S --baseline dope-v3.0.0-auto-v8 --seed-group "$SG" --out $RD/compare_${NAME}_vs_v3.json
  "$K" compare --run-dir $RD --schedule $S --baseline dope-v3.0.0-v8-analytic \
     --seed-group "$NAME-v8=$NAME-s0-v8-direct,$NAME-s1-v8-direct,$NAME-s2-v8-direct" --out $RD/compare_${NAME}_v8direct_vs_analytic.json
  if [ -n "$VS" ]; then for s in 0 1 2; do
    "$K" compare --run-dir $RD --schedule $S --baseline $VS-s$s-auto-v8 --seed-group "$SG" --out $RD/compare_${NAME}_vs_${VS}-s$s.json; done; fi
  if [ $P = $DEC ]; then
    "$K" null --run-dir $RD --schedule $S --baseline dope-v3.0.0-auto-v8 --candidate $NAME-s0-auto-v8 --replicates 2000 --null-seed 20261124 --out $RD/null_${NAME}_s0_vs_v3.json || true
    NF=(); [ -f $RD/null_${NAME}_s0_vs_v3.json ] && NF=(--null-json $RD/null_${NAME}_s0_vs_v3.json)
    python3 $CHECK --panel-name A_P2_v4c_Official_Test_Actuarial_v1_2 --compare-json $RD/compare_${NAME}_vs_v3.json "${NF[@]}" \
      --base-rows $RD/score/dope-v3.0.0-auto-v8/rows.jsonl \
      --cand-rows $RD/score/$NAME-s0-auto-v8/rows.jsonl $RD/score/$NAME-s1-auto-v8/rows.jsonl $RD/score/$NAME-s2-auto-v8/rows.jsonl \
      --actuarial --out $RD/decision_$NAME.json || true
  fi
done
date -u +%FT%TZ > $E/DONE_$NAME
log "done $NAME"
