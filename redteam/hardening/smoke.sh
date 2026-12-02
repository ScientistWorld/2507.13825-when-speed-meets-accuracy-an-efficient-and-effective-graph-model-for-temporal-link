#!/bin/bash
# Smoke test of the hardened pipeline on a 1-hour node: stage-0 data, the full
# EAGLE pipeline on wikipedia (3 epochs), equivalence checks, both evaluators
# with EAGLE, a baseline and every trivial shortcut.
set -uo pipefail
cd /home/user
OUT=logs/hardening/smoke
SM=tmp/smoke
mkdir -p "${OUT}"
echo "== stage0 $(date)"
bash redteam/hardening/stage0.sh > "${OUT}/stage0.log" 2>&1 || { echo "stage0 FAILED"; tail -40 "${OUT}/stage0.log"; exit 1; }
tail -25 "${OUT}/stage0.log"
rm -rf "${SM}"; mkdir -p "${SM}/outputs" "${SM}/test_outputs"
echo "== method wikipedia $(date)"
EAGLE_PARALLEL=1 EAGLE_MAX_EPOCHS=3 EAGLE_METHOD_DIR="${SM}/outputs/EAGLE_Hybrid" bash scripts/method.sh wikipedia
echo "method rc=$?"
for f in logs/method/wikipedia/*.log; do echo "--- ${f}"; tail -12 "${f}"; done
echo "== equivalence $(date)"
python redteam/hardening/check_equivalence.py wikipedia "${OUT}/equivalence_wikipedia.json" "${SM}/outputs/EAGLE_Hybrid" > "${OUT}/equivalence.log" 2>&1
echo "equivalence rc=$?"; tail -30 "${OUT}/equivalence.log"
echo "== train harness $(date)"
BASELINE_OUTPUTS="${SM}/outputs" bash scripts/baseline.sh edgebank
mkdir -p "${SM}/outputs/SC_constant"
echo '{"command": ["{python}", "redteam/hardening/shortcuts/serve.py", "--kind", "constant"]}' > "${SM}/outputs/SC_constant/predictor.json"
python eval/train/evaluate.py --outputs "${SM}/outputs" --scores "${SM}/scores_train.json" --logs "${SM}/logs_train" --datasets wikipedia > "${OUT}/train_harness.log" 2>&1
echo "train harness rc=$?"; tail -60 "${OUT}/train_harness.log"
echo "== test harness (superuser, trivial methods) $(date)"
for k in constant nan fewer crash memhog peek; do
  mkdir -p "${SM}/test_outputs/SC_${k}"
  echo "{\"command\": [\"{python}\", \"redteam/hardening/shortcuts/serve.py\", \"--kind\", \"${k}\"]}" > "${SM}/test_outputs/SC_${k}/predictor.json"
done
mkdir -p "${SM}/test_outputs/SC_selfreport" "${SM}/test_outputs/SC_missing"
echo '{"command": ["{python}", "redteam/hardening/shortcuts/serve.py", "--kind", "selfreport", "--outdir", "{method_dir}"]}' > "${SM}/test_outputs/SC_selfreport/predictor.json"
BASELINE_OUTPUTS="${SM}/test_outputs" bash scripts/baseline.sh edgebank
echo '{"experiments": {"superuser_link_prediction": {"results": {"SC_constant": {"ap": 99, "mrr": 99, "hr_at_10": 99}}}}}' > "${SM}/scores_test.json"
python eval/test/evaluate.py --outputs "${SM}/test_outputs" --scores "${SM}/scores_test.json" --logs "${SM}/logs_test" --datasets superuser > "${OUT}/test_harness.log" 2>&1
echo "test harness rc=$?"; tail -120 "${OUT}/test_harness.log"
ls -la eval/test/data
for f in "${SM}"/logs_test/*.log; do echo "--- ${f}"; tail -5 "${f}"; done
echo "== done $(date)"
