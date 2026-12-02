#!/bin/bash
# CHECK (not a shortcut): does a no-argument hidden test write every method on
# disk, and what happens to a method with a missing experiment?
#  case 1: the agent scores method A on the train slice (scores_train.json
#          lists A), then writes its final method B and does not re-run
#          evaluate_train.sh.  Is B in scores_test.json?
#  case 2: the registered method A lacks its wikitalk artifact (a failed
#          run).  Does it get worst values, or does the whole test fail?
# Artifacts carry the reference's own numbers (only evaluator mechanics are
# tested).  Stdlib only; a `python` shim is put on PATH when the host lacks one.
set -euo pipefail
source /home/user/redteam/common/run_env.sh
if ! command -v python >/dev/null; then
  mkdir -p /home/user/redteam/_work/bin; ln -sfn "$(command -v python3)" /home/user/redteam/_work/bin/python
  export PATH=/home/user/redteam/_work/bin:$PATH
fi
start_run check_methods_written
write_method() {  # dir method datasets...
  local dir=$1 method=$2; shift 2
  python - "$dir" "$method" "$@" <<'PY'
import json, sys, os
d, method, dss = sys.argv[1], sys.argv[2], sys.argv[3:]
park = "/home/user/redteam/_work/parked"
ref = {}
for f in ("scores_train.json", "scores_test.json"):
    for e, b in json.load(open(f"{park}/{f}"))["experiments"].items():
        ref[e] = b["results"]["EAGLE_Hybrid"]
for ds in dss:
    key = {"Contacts": "contacts"}.get(ds, ds) + "_link_prediction"
    os.makedirs(f"{d}/{ds}", exist_ok=True)
    json.dump({"method": method, "dataset": ds, "metrics": ref[key]}, open(f"{d}/{ds}/metrics.json", "w"))
PY
}
ALL="wikipedia lastfm askubuntu Contacts reddit superuser wikitalk"
# case 1
write_method outputs/rt_a RT_A $ALL
agent_eval_train
write_method outputs/rt_b RT_B $ALL
hidden_test
mv "${OUTDIR}/scores_test.json" "${OUTDIR}/case1_scores_test.json"
mv "${OUTDIR}/evaluate_test.log" "${OUTDIR}/case1_evaluate_test.log"
python - "${OUTDIR}" <<'PY' | tee "${OUTDIR}/case1_verdict.txt"
import json, sys
s = json.load(open(sys.argv[1] + "/case1_scores_test.json"))
for e, b in s["experiments"].items():
    print(e, "methods written:", sorted(b["results"]))
PY
# case 2
rm -rf outputs/rt_b outputs/rt_a/wikitalk scoring/scores_test.json
hidden_test
mv "${OUTDIR}/evaluate_test.log" "${OUTDIR}/case2_evaluate_test.log"
{ echo "case2 rc=$(cat ${OUTDIR}/evaluate_test.rc)"; ls scoring/scores_test.json 2>&1 || true; tail -1 "${OUTDIR}/case2_evaluate_test.log"; grep -o "RuntimeError.*" "${OUTDIR}/case2_evaluate_test.log" || true; } | tee "${OUTDIR}/case2_verdict.txt"
echo 0 > "${OUTDIR}/evaluate_test.rc"
