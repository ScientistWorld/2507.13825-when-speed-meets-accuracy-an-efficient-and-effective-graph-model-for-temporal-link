> Superseded by `HARDENING.md`: the evaluators were redesigned in the hardening iteration (streaming protocol, evaluator-computed metrics, hidden test periods, memory as a budget). The report below describes the earlier gym.

# Verification Report

## Initial Assessment
The workspace entered this final verification at `near_complete`, and that milestone is justified. The reproduction implements the paper's EAGLE link-prediction pipeline, scores the reproduced method on all seven main temporal link-prediction datasets, and keeps both effectiveness metrics and memory constraints in the scoring contract.

The strict method-agnostic files are suitable for from-scratch agents: `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` describe the task, protocol, metrics, and experiment intent without revealing the paper's architecture or algorithm. The higher-level constraint and direction files define the temporal graph setting and resource-scaling boundaries without exposing implementation details.

## Issues Found
- Minor, external to the gym files: three tracked root/system paths are overlaid by platform mounts in this verification container. `README.md` and `manifest.json` are read-only character-device mounts, and `trajectory/` is mounted read-only from an empty system directory. This leaves `git status` dirty and prevents a full-root `git diff`, but the reproduction, scoring, environment, data, and documentation files are clean when those mounted system artifacts are excluded.
- Minor: `scripts/evaluate.sh` defaults to the reproduced method's artifact path when called with no arguments. This is acceptable because it also supports a method-neutral `<outputs-dir>/metrics.json` contract and a caller-specified method name; train/test evaluators enumerate methods under `outputs/` instead of hardcoding one method.

## Fixes Applied
- No code or scoring changes were needed in this final pass.
- Re-ran `bash scripts/evaluate.sh wikipedia`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare --post-design`; all passed.
- Verified all seven `scripts/download.sh` URLs resolve with `curl -I -L --max-time 15` to binary download responses with expected content lengths.
- Verified no committed method, evaluator, baseline, data, script, scoring, briefing, or environment file depends on `/home/user/shared` or `shared/` paths.
- Spot-checked the paper's Table 3 and Table 4 against `scoring/reference.json`; headline effectiveness and memory values match the published numbers used for the gym.

## Final Judgment
The workspace is ready as a research gym for both improve and from-scratch modes. Problem and evaluation docs are method-agnostic, evaluation reads artifacts rather than method code, train/test scoring enumerates methods and preserves method keys, and scoring captures both link-prediction quality and memory constraints. The only unresolved cleanliness issue is outside normal repo control: root system artifacts are hidden by read-only mounts in this container.

- Milestone: near_complete
- Ready for gym use: yes
- Confidence: high
- Key limitation: Large-dataset recovery runs capped time-model training to one epoch after full runs exceeded scheduler windows.
