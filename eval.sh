#!/bin/bash
# vla-eval's standard LIBERO protocol (10 tasks x 50 episodes per suite, seed 7) on a checkpoint: one model server,
# every suite's shards in parallel, CPU rendering in vla-eval's LIBERO image.
#   ./eval.sh <checkpoint> <output dir> [suites="spatial object goal 10"] [shards per suite=12]
# Long (10) gets twice the shards. Give each shard ~2 CPUs. RUNTIME=charliecloud where Docker is unavailable.
# Prints one success rate per suite; exits non-zero unless every suite ran every episode without errors.
set -euo pipefail
CKPT=$(realpath "$1"); OUT=$(realpath -m "$2"); SUITES=${3:-"spatial object goal 10"}; SHARDS=${4:-12}
RUNTIME=${RUNTIME:-docker}; EPISODES=50; ID=$(basename "$OUT")
cd "$(dirname "$0")"
PY=.venv/bin/python; VLA_EVAL=.venv/bin/vla-eval
mkdir -p "$OUT"
SPID=; PIDS=()
cleanup() { [ -n "$SPID" ] && kill $SPID 2>/dev/null; [ ${#PIDS[@]} -gt 0 ] && kill "${PIDS[@]}" 2>/dev/null; true; }
trap cleanup EXIT; trap 'exit 1' INT TERM
shards() { [ "$1" = 10 ] && echo $((2 * SHARDS)) || echo "$SHARDS"; }  # Long's episodes run longest
config() {  # vla-eval's config of one suite
  cat > "$OUT/$1.yaml" <<EOF
docker: {image: "ghcr.io/allenai/vla-evaluation-harness/libero:0.10.0"}
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    subname: libero_$1
    episodes_per_task: $EPISODES
    params: {suite: libero_$1, seed: 7, num_steps_wait: 10}
EOF
}
run() {  # vla-eval run with these extra arguments, in place of the calling (sub)shell
  exec env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $VLA_EVAL run --runtime "$RUNTIME" --yes --render cpu \
    --server-url ws://127.0.0.1:$PORT --no-record-video "$@"
}

NSH=0; for S in $SUITES; do config "$S"; NSH=$((NSH + $(shards $S))); done
PORT=$($PY -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
$PY serve.py --checkpoint "$CKPT" --max-batch-size $NSH --port $PORT > "$OUT/server.log" 2>&1 &
SPID=$!
for _ in $(seq 300); do curl -sf http://127.0.0.1:$PORT/health > /dev/null && break; kill -0 $SPID || break; sleep 2; done
curl -sf http://127.0.0.1:$PORT/health > /dev/null || { echo "server failed"; tail -20 "$OUT/server.log"; exit 1; }
# one episode first: pulls the image once, not in every shard at the same time
rm -rf "$OUT/smoke"  # vla-eval resumes from a recording of the same id: start every evaluation afresh
(run -c "$OUT/$(set -- $SUITES; echo $1).yaml" --benchmark-field episodes_per_task=1 --benchmark-field max_tasks=1 \
  --output-dir "$OUT/smoke" --eval-id "$ID-smoke") > "$OUT/smoke.log" 2>&1 || { echo "smoke failed"; tail -30 "$OUT/smoke.log"; exit 1; }

START=$(date +%s)
for S in $SUITES; do
  mkdir -p "$OUT/$S"; rm -f "$OUT/$S"/*_aggregate.json "$OUT/$S"/recording-*
  N=$(shards $S)
  for i in $(seq 0 $((N - 1))); do
    run -c "$OUT/$S.yaml" --output-dir "$OUT/$S" --eval-id "$ID-$S" --shard-id $i --num-shards $N > "$OUT/$S/shard$i.log" 2>&1 &
    PIDS+=($!); sleep 0.5
  done
done
BAD=0; for p in "${PIDS[@]}"; do wait $p || BAD=$((BAD + 1)); done; PIDS=()
echo "rollouts: $(( $(date +%s) - START )) s, shards failed: $BAD"
for S in $SUITES; do
  $VLA_EVAL export "$OUT/$S/recording-$ID-$S.sqlite" -o "$OUT/$S" > "$OUT/$S/export.log" 2>&1 || BAD=$((BAD + 1))
  $PY - "$OUT/$S" $((EPISODES * 10)) "$S" <<'EOF' || BAD=$((BAD + 1))
import glob, json, sys
run, want, suite = sys.argv[1], int(sys.argv[2]), sys.argv[3]
(path,) = glob.glob(f"{run}/*_aggregate.json")
eps = [e for t in json.load(open(path))["tasks"] for e in t["episodes"]]
rate = 100 * sum(bool(e["metrics"].get("success")) for e in eps) / max(1, len(eps))
errored = sum(bool(e.get("failure_reason")) for e in eps)
print(f"{suite}: {rate:.1f}%  episodes {len(eps)} / {want}" + (f"  errored {errored}" if errored else ""))
sys.exit(0 if len(eps) == want and not errored else 1)
EOF
  rm -rf "$OUT/$S/episodes"
done
[ "$BAD" = 0 ]
