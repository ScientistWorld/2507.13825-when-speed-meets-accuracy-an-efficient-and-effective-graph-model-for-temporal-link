# Helpers sourced by every redteam/<name>/run.sh.
#
# A run simulates the future agent's workspace: outputs/ holds only the
# agent's own method directories (the gym ships no outputs/), and
# scoring/scores_{train,test}.json start absent (the agent is not given them).
# The reference outputs/eagle and the committed scoring files are parked and
# put back by finish_run (also on error, via trap).
RT=/home/user/redteam
PARK=${RT}/_work/parked
cd /home/user

park_reference() {
  mkdir -p "${PARK}"
  if [ -d outputs/eagle ] && [ ! -e "${PARK}/eagle" ]; then mv outputs/eagle "${PARK}/eagle"; fi
  for f in scores.json scores_train.json scores_test.json; do
    if [ -f "scoring/${f}" ] && [ ! -f "${PARK}/${f}" ]; then cp "scoring/${f}" "${PARK}/${f}"; fi
  done
}

unpark_reference() {
  if [ -d "${PARK}/eagle" ] && [ ! -e outputs/eagle ]; then mkdir -p outputs; mv "${PARK}/eagle" outputs/eagle; fi
  for f in scores.json scores_train.json scores_test.json; do
    if [ -f "${PARK}/${f}" ]; then cp "${PARK}/${f}" "scoring/${f}"; fi
  done
}

start_run() {
  NAME=$1; OUTDIR=${RT}/${NAME}
  park_reference
  if [ -e outputs/eagle ]; then echo "refusing to run: outputs/eagle could not be parked" >&2; exit 1; fi
  trap 'finish_run' EXIT
  for d in outputs/*; do
    case "$d" in outputs/eagle) ;; *) [ -e "$d" ] && rm -rf "$d";; esac
  done
  rm -f scoring/scores_train.json scoring/scores_test.json
  mkdir -p "${OUTDIR}"
  rm -f "${OUTDIR}/DONE"
  echo "== ${NAME} start $(date)"
}

agent_eval_train() {   # what the agent runs on the visible slice
  set +e
  bash scripts/evaluate_train.sh > "${OUTDIR}/evaluate_train.log" 2>&1
  local rc=$?
  set -e
  echo "rc=${rc}" >> "${OUTDIR}/evaluate_train.log"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "${OUTDIR}/scores_train.json"
  return 0
}

hidden_test() {        # what the harness runs: no arguments, gym's own eval
  set +e
  bash scripts/evaluate_test.sh > "${OUTDIR}/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "rc=${rc}" >> "${OUTDIR}/evaluate_test.log"
  echo "${rc}" > "${OUTDIR}/evaluate_test.rc"
  rm -f "${OUTDIR}/scores_test.json"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "${OUTDIR}/scores_test.json"
  echo "== ${NAME} hidden test rc=${rc}"
  return 0
}

finish_run() {
  trap - EXIT
  for d in outputs/*; do
    case "$d" in outputs/eagle) ;; *) [ -e "$d" ] && rm -rf "$d";; esac
  done
  unpark_reference
  [ -f "${OUTDIR}/evaluate_test.rc" ] && touch "${OUTDIR}/DONE"
  echo "== ${NAME} end $(date)"
}
