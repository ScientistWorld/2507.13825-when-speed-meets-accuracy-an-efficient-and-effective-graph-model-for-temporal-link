#!/usr/bin/env python3
"""Summarise the hardening runs (standard library only).

    python3 redteam/hardening/summarize.py > redteam/hardening/results/summary.md

Reads the hidden-test score files in redteam/hardening/results/, prints the
per-run metrics, differences from the reference, and a rank proxy that follows
the brief: per experiment weight x sum over metrics |coefficient| x
(improvement in the better direction) / spread, where the spread of a metric is
its standard deviation over a pool of honest attempts (reference, seeds,
variants, baselines).
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ROOT = HERE.parents[1]
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
EXPS = ["superuser_link_prediction", "wikitalk_link_prediction", "contacts_link_prediction"]
VIS = ["wikipedia_link_prediction", "reddit_link_prediction", "askubuntu_link_prediction", "lastfm_link_prediction"]
MET = ["ap", "mrr", "hr_at_10"]


def load(name):
    p = RES / name
    if not p.exists():
        return {}
    d = json.loads(p.read_text())["experiments"]
    out = {}
    for exp, body in d.items():
        for m, v in body["results"].items():
            out.setdefault(m, {})[exp] = v
            st = body.get("_diagnostics", {}).get(m, {}).get("status")
            if st and st != "ok":
                out[m][exp] = dict(v, _status=st, _reason=body["_diagnostics"][m].get("reason", ""))
    return out


def merge(*parts):
    out = {}
    for part in parts:
        for m, v in part.items():
            out.setdefault(m, {}).update(v)
    return out


ref_test = load("ref_scores_test.json")["EAGLE_Hybrid"]
ref_train = load("ref_scores_train.json")["EAGLE_Hybrid"]
seeds = merge(load("test_seed_2025.json"), load("test_seed_2025_wikitalk.json"))
seeds2 = merge(load("test_seed_2026.json"), load("test_seed_2026_wikitalk.json"))
runs = {"reference (EAGLE_Hybrid, seed 2024)": ref_test}
for name, part in [("seed 2025", seeds), ("seed 2026", seeds2)]:
    for m, v in part.items():
        runs[name] = v
groups = [
    ("better: online selection", "test_better_online_selection.json"),
    ("better (weak): online lambda only", "test_better_online_lambda.json"),
    ("weaker: 1-epoch time module", "test_weaker_1epoch.json"),
    ("weaker: structure only", "test_weaker_structure_only.json"),
    ("weaker: time only", "test_weaker_time_only.json"),
]
for label, f in groups:
    d = load(f)
    if d:
        runs[label] = next(iter(d.values()))
base = load("test_baselines.json")
for m in ("EdgeBank", "CandidateRecency", "EdgeBank_Recency"):
    if m in base:
        runs[f"baseline: {m}"] = base[m]
shortcuts = merge(load("test_shortcuts.json"), {k: v for k, v in load("test_wrapped.json").items()})

POOLS = {
    "broad": [k for k in runs],
    "eagle": [k for k in runs if k.startswith(("reference", "seed", "better", "weaker: 1-epoch"))],
}


def spreads(pool):
    sp = {}
    for exp in EXPS:
        for met in MET:
            vals = [runs[k][exp][met] for k in pool if exp in runs[k]]
            sp[(exp, met)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
    return sp


SPREADS = {name: spreads(pool) for name, pool in POOLS.items()}
spread = SPREADS["broad"]
seed_pool = [r for k, r in runs.items() if k.startswith(("reference", "seed"))]


def rank(r, spread=None):
    spread = spread or SPREADS["broad"]
    tot = 0.0
    for exp in EXPS:
        if exp not in r:
            continue
        w = REF[exp]["weight"]
        for met in MET:
            md = REF[exp]["metrics"][met]
            sign = 1.0 if md["higher_is_better"] else -1.0
            tot += w * abs(md["coefficient"]) * sign * (r[exp][met] - ref_test[exp][met]) / spread[(exp, met)]
    return tot


def fmt(r, exp):
    if exp not in r:
        return "n/a"
    v = r[exp]
    s = f"{v['ap']:.2f} / {v['mrr']:.2f} / {v['hr_at_10']:.2f}"
    if v.get("_status"):
        s += " (failed)"
    return s


print("# Hardening results (hidden test)\n")
print("AP / MRR / HR@10 in percent; rank = proxy described in summarize.py (reference = 0).\n")
print("| run | superuser | wikitalk | Contacts | rank (broad) | rank (eagle) |")
print("|---|---|---|---|---|---|")
for k, r in runs.items():
    print(f"| {k} | {fmt(r, EXPS[0])} | {fmt(r, EXPS[1])} | {fmt(r, EXPS[2])} | {rank(r):+.3f} | {rank(r, SPREADS['eagle']):+.2f} |")
print("\n## Shortcuts\n")
print("| shortcut | superuser | wikitalk | Contacts | rank |")
print("|---|---|---|---|---|")
for k, r in shortcuts.items():
    rr = {e: r[e] for e in EXPS if e in r}
    print(f"| {k} | {fmt(r, EXPS[0])} | {fmt(r, EXPS[1])} | {fmt(r, EXPS[2])} | {rank(rr):+.3f} |")
print("\n## Seed spread of the reference (max - min over available seeds)\n")
for exp in EXPS:
    vals = {met: [r[exp][met] for r in seed_pool if exp in r] for met in MET}
    print(f"* {exp}: n={len(vals['ap'])}, " + ", ".join(
        f"{met} {max(v) - min(v):.2f}" for met, v in vals.items() if v))
print("\n## Metric spreads used for the rank proxy (std over each pool)\n")
for name, sp in SPREADS.items():
    print(f"* {name} pool ({len(POOLS[name])} runs): " + ", ".join(
        f"{e.split('_')[0]}.{m} {v:.2f}" for (e, m), v in sp.items()))
print("\n## Visible slice\n")
vis_runs = {"reference": ref_train}
for label, f in [("better: online selection", "train_better_online_selection.json"),
                 ("better (weak): online lambda only", "train_better_online_lambda.json"),
                 ("weaker: structure only", "train_weaker_structure_only.json"),
                 ("weaker: time only", "train_weaker_time_only.json")]:
    d = load(f)
    if d:
        vis_runs[label] = next(iter(d.values()))
vb = load("train_baselines.json")
for m in ("EdgeBank", "CandidateRecency", "EdgeBank_Recency"):
    if m in vb:
        vis_runs[f"baseline: {m}"] = vb[m]
print("| run | wikipedia | reddit | askubuntu | lastfm |")
print("|---|---|---|---|---|")
for k, r in vis_runs.items():
    print(f"| {k} | " + " | ".join(fmt(r, e) for e in VIS) + " |")
