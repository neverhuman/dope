#!/bin/bash
# Armed: score v4b2-k10000 on the official-test panels once the existing v4b2 eval watcher has copied and hashed
# the three final EMA weights (v4b2_eval/weights/k10000.sha256). Runs at nice 15 behind the scheduled DEV/actuarial
# eval and only while busy% + its own share stays <= 85%.
. "$(dirname "$0")/common.sh"
D=/mnt/jope-archive/dope_v4/v4b2_eval/weights; T=${1:-24}
log "armed v4b2 official-test scoring (threads $T)"
until [ -f $D/k10000.sha256 ] && [ $(grep -c safetensors $D/k10000.sha256) = 3 ]; do sleep 120; done
(cd $D && sha256sum -c k10000.sha256) || { log "v4b2 weights do not match k10000.sha256"; exit 1; }
for P in $PANELS; do until [ -f $E/$P/V3_CONTROL_DONE ]; do sleep 120; done; done
cpu_gate $T
log "start v4b2-k10000"
nice -n 15 bash "$(dirname "$0")/score_candidate.sh" v4b2-k10000 /home/ubuntu/dope_v4/bin/dope-v4eval \
  $D/v4b2-s1-k10000.safetensors $D/v4b2-s2-k10000.safetensors $D/v4b2-s3-k10000.safetensors $T
