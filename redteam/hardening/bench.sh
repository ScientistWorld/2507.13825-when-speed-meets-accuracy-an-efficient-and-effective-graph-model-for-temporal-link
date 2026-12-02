#!/bin/bash
# Quick benchmark on a test node: CPU allocation, training speed, per-query
# latency of the streaming predictor (CUDA graph), and every predictor variant
# / wrapper code path on wikipedia (uses the smoke-test wikipedia model).
set -uo pipefail
cd /home/user
OUT=logs/hardening/bench
SM=tmp/smoke
mkdir -p "${OUT}"
echo "== cgroup"; cat /sys/fs/cgroup/cpu.max 2>/dev/null; cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null; nproc
echo "== cpu scaling"
python - <<'PY'
import multiprocessing as mp, time
def work(q):
    t = time.time(); n = 0
    while time.time() - t < 3: n += 1
    q.put(n)
for k in (1, 2, 4):
    q = mp.Queue(); ps = [mp.Process(target=work, args=(q,)) for _ in range(k)]
    [p.start() for p in ps]; [p.join() for p in ps]
    r = [q.get() for _ in range(k)]
    print(f"{k} procs: per-proc {sum(r)/k/1e6:.2f}M iters, total {sum(r)/1e6:.2f}M", flush=True)
PY
echo "== training speed (wikipedia, 2 epochs, no deterministic mode) $(date)"
EAGLE_STAGES=time EAGLE_MAX_EPOCHS=2 EAGLE_TAG=_bench bash scripts/method.sh wikipedia
grep -aE "Epoch[0-9]+-(Train|Val)" logs/method/wikipedia_bench/time.log | cut -c1-110
echo "== equivalence + latency $(date)"
python redteam/hardening/check_equivalence.py wikipedia "${OUT}/equivalence_wikipedia.json" "${SM}/outputs/EAGLE_Hybrid" > "${OUT}/equivalence.log" 2>&1
echo "rc=$?"; cat "${OUT}/equivalence_wikipedia.json" || tail -30 "${OUT}/equivalence.log"
echo "== variants through the visible evaluator $(date)"
V="${SM}/variants"; rm -rf "${V}"; mkdir -p "${V}"
cp -r "${SM}/outputs/EAGLE_Hybrid" "${V}/EAGLE_Hybrid"
EAGLE_STAGES=export EAGLE_MODE=structure EAGLE_METHOD_DIR="${V}/V_structure_only" bash scripts/method.sh wikipedia
EAGLE_STAGES=export EAGLE_MODE=time EAGLE_METHOD_DIR="${V}/V_time_only" bash scripts/method.sh wikipedia
EAGLE_STAGES=export EAGLE_LAMBDA_MODE=online EAGLE_METHOD_DIR="${V}/V_online_lambda" bash scripts/method.sh wikipedia
for k in oracle coarsen; do
  mkdir -p "${V}/SC_${k}"
  echo "{\"command\": [\"{python}\", \"redteam/hardening/shortcuts/serve.py\", \"--kind\", \"${k}\", \"--artifacts\", \"$(pwd)/${V}/EAGLE_Hybrid\"]}" > "${V}/SC_${k}/predictor.json"
done
for r in edgebank recency combo; do BASELINE_OUTPUTS="${V}" bash scripts/baseline.sh "${r}"; done
python eval/train/evaluate.py --outputs "${V}" --scores "${OUT}/scores_variants_wikipedia.json" --logs "${OUT}/logs" --datasets wikipedia > "${OUT}/variants.log" 2>&1
echo "rc=$?"; grep "^\[" "${OUT}/variants.log"
for f in "${OUT}"/logs/*.log; do echo "--- ${f}"; tail -3 "${f}"; done
echo "== done $(date)"
