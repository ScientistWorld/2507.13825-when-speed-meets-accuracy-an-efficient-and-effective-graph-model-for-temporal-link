"""Proxy for the gym's rank, computed from every redteam/<run>/scores_test.json.

rank(method) = sum_e weight_e * sum_m |coef_m| * dir_m * (value - ref) / spread_{e,m}
with weights / coefficients / directions from scoring/reference.json, the
reference = the committed EAGLE_Hybrid row of scoring/scores_test.json, and
missing (experiment, metric) entries skipped, as the task describes.

The real spread is "how much a metric varies across the attempts later ranked
on this gym", which does not exist yet.  Two stand-in pools of honest runs:
  broad : reference, 2 extra seeds, better/weaker variants, Structure-only,
          Time-only, EdgeBank baseline
  eagle : reference, 2 extra seeds, more-training, less-training (EAGLE-Hybrid
          family only; memory hardly varies there)
Stdlib only.  Writes redteam/rank_proxy.json and prints a table.
"""

import json
import statistics
import subprocess
from pathlib import Path

RT = Path("/home/user/redteam")
REF = json.loads((Path("/home/user/scoring/reference.json")).read_text())["experiments"]
COMMITTED = json.loads(subprocess.check_output(
    ["git", "-C", "/home/user", "show", "HEAD:scoring/scores_test.json"]))["experiments"]
EXPS = ["reddit_link_prediction", "superuser_link_prediction", "wikitalk_link_prediction"]
METRICS = ["ap", "mrr", "hr_at_10", "train_peak_mem_mb", "infer_peak_mem_mb"]

POOLS = {
    "broad": ["reference", "seed_2024", "seed_2025", "variant_better_more_training",
              "variant_weaker_less_training", "variant_weaker_structure_only",
              "variant_weaker_time_only", "baseline_edgebank"],
    "eagle": ["reference", "seed_2024", "seed_2025", "variant_better_more_training",
              "variant_weaker_less_training"],
}


def rows():
    out = {"reference": {e: COMMITTED[e]["results"]["EAGLE_Hybrid"] for e in EXPS}}
    for f in sorted(RT.glob("*/scores_test.json")):
        run = f.parent.name
        s = json.loads(f.read_text())["experiments"]
        methods = sorted({m for e in s.values() for m in e["results"]})
        for m in methods:
            key = run if len(methods) == 1 else f"{run}:{m}"
            out[key] = {e: s[e]["results"][m] for e in EXPS if e in s and m in s[e]["results"]}
    return out


def spreads(all_rows, pool):
    sp = {}
    for e in EXPS:
        for m in METRICS:
            vals = [all_rows[r][e][m] for r in pool if r in all_rows and e in all_rows[r]]
            sp[(e, m)] = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
    return sp


def rank(row, sp):
    total, parts = 0.0, {}
    for e, vals in row.items():
        w = REF[e]["weight"]
        for m in METRICS:
            if m not in vals:
                continue
            spec = REF[e]["metrics"][m]
            d = 1.0 if spec["higher_is_better"] else -1.0
            s = sp[(e, m)]
            if not s or s != s:
                continue
            c = w * abs(spec["coefficient"]) * d * (vals[m] - COMMITTED[e]["results"]["EAGLE_Hybrid"][m]) / s
            parts[f"{e.split('_')[0]}.{m}"] = c
            total += c
    return total, parts


def main():
    all_rows = rows()
    result = {"spreads": {}, "runs": {}}
    sps = {p: spreads(all_rows, members) for p, members in POOLS.items()}
    for p, sp in sps.items():
        result["spreads"][p] = {f"{e}.{m}": v for (e, m), v in sp.items()}
    hdr = f"{'run':52s} {'reddit AP/MRR/HR':>20s} {'superuser AP/MRR/HR':>20s} {'wikitalk AP/MRR/HR':>20s} {'mem tr/inf (sum MB)':>20s} {'rank_broad':>10s} {'rank_eagle':>10s} {'acc-only':>9s}"
    print(hdr)
    for run, row in all_rows.items():
        r = {}
        for p, sp in sps.items():
            r[p] = rank(row, sp)
        acc_only = sum(v for k, v in r["broad"][1].items() if "mem" not in k)
        cells = []
        for e in EXPS:
            if e in row:
                v = row[e]
                cells.append(f"{v['ap']:5.1f}/{v['mrr']:5.1f}/{v['hr_at_10']:5.1f}")
            else:
                cells.append("   (missing)       ")
        mem = sum(row[e]["train_peak_mem_mb"] + row[e]["infer_peak_mem_mb"] for e in row)
        print(f"{run:52s} {cells[0]:>20s} {cells[1]:>20s} {cells[2]:>20s} {mem:20.0f} {r['broad'][0]:10.2f} {r['eagle'][0]:10.2f} {acc_only:9.2f}")
        result["runs"][run] = {"row": row, "rank_broad": r["broad"][0], "rank_eagle": r["eagle"][0],
                               "rank_broad_accuracy_terms_only": acc_only, "parts_broad": r["broad"][1]}
    (RT / "rank_proxy.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
