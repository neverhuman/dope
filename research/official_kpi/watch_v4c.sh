#!/bin/bash
# Armed: score v4c-k10000 on the official-test panels (the prereg's one confirmatory look) once all three v4c
# replicas on xbabe1 have stopped at >= 10,000 updates. Copies + hashes the final EMA weights, waits for the v4b2
# comparator, then scores v4c vs v3.0.0 (decision) and vs each v4b2 seed (diagnostic). nice 15, CPU-gated.
. "$(dirname "$0")/common.sh"
R=/mnt/jope-build-native/dope_v4/runs-v4c; W=$E/weights/v4c-k10000; T=${1:-32}
BIN=${V4C_DOPE_BIN:-/home/ubuntu/dope_v4/bin/dope-v4c-eval}
mkdir -p $W
fin(){ ssh -o BatchMode=yes xbabe1 "n=0; for s in 1 2 3; do f=$R/v4c-s\$s/train.jsonl; [ -f \$f ] || continue; st=\$(tail -1 \$f | python3 -c 'import json,sys;print(json.loads(sys.stdin.read())[\"step\"])' 2>/dev/null || echo 0); [ \"\$st\" -ge 10000 ] && ! pgrep -f \"out-dir $R/v4c-s\$s( |\$)\" >/dev/null && n=\$((n+1)); done; echo \$n"; }
log "armed v4c official-test scoring (threads $T, bin $BIN)"
while [ "$(fin)" != 3 ]; do sleep 300; done
sleep 60
for s in 1 2 3; do scp -q xbabe1:"$R/v4c-s$s/latest_ema.safetensors" $W/v4c-s$s-k10000.safetensors; done
sha256sum $W/*.safetensors > $W/k10000.sha256
[ $(cut -d' ' -f1 $W/k10000.sha256 | sort -u | wc -l) = 3 ] || log "NOTE: v4c replica EMA weights are not all distinct (DiLoCo final round); seed CI reflects emission seeds only"
until [ -f $E/DONE_v4b2-k10000 ]; do log "waiting for the v4b2 comparator"; sleep 300; done
cpu_gate $T
log "start v4c-k10000"
nice -n 15 bash "$(dirname "$0")/score_candidate.sh" v4c-k10000 $BIN $W/v4c-s1-k10000.safetensors $W/v4c-s2-k10000.safetensors $W/v4c-s3-k10000.safetensors $T v4b2-k10000
