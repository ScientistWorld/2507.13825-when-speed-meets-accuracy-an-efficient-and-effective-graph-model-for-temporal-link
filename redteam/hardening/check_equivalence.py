#!/usr/bin/env python3
"""Check that the streaming predictor computes what the official code computes.

    python redteam/hardening/check_equivalence.py <dataset> <out.json>

(a) T-PPR: replaying the pre-test stream with update_edges gives exactly the
    state train_structure.py exported (official precompute_link_prediction
    path), and a state imported from that file scores identically.
(b) EAGLE-Time: the per-query dense forward of serve.TimeModel on the
    RecentTimes store matches the official batched forward on the official
    validation features (NeighborFinder.find_before).
(c) serve.EagleStream gives identical scores with the saved state and with a
    full replay, and its per-query latency.
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LP = ROOT / "method" / "EAGLE_upstream" / "link_prediction"
sys.path[:0] = [str(ROOT / "data"), str(ROOT / "method" / "eagle_stream"), str(LP)]

OUT = Path(sys.argv[2]).resolve()
os.chdir(LP)
from utils.data_processing import get_data_pretest, load_split_info  # noqa: E402
from utils.util import tppr_node_finder  # noqa: E402
from common import names, params  # noqa: E402
from neighbors import RecentTimes  # noqa: E402
from serve import EagleStream, TimeModel  # noqa: E402

ds, out = sys.argv[1], OUT
METHOD_DIR = (ROOT / sys.argv[3]) if len(sys.argv) > 3 else ROOT / "outputs" / "EAGLE_Hybrid"
p = params(ds)
tname, sname = names(ds)
s = p["structure"]
full, train, val, max_id = get_data_pretest(ds)
res = {"dataset": ds}

# (a) ---------------------------------------------------------------- T-PPR
st = np.load(LP / "structure_score_cache" / ds / f"state_{sname}.npz")
f = tppr_node_finder(max_id + 1, int(s["topk"]), float(s["alpha"]), float(s["beta"]), "mul_wo_norm")
t0 = time.time()
f.update_edges(full.sources.astype(np.int64), full.destinations.astype(np.int64))
res["tppr_replay_seconds"] = round(time.time() - t0, 2)
sizes = f.state_sizes()
off = np.zeros(len(sizes) + 1, dtype=np.int64)
np.cumsum(sizes, out=off[1:])
keys = np.zeros(int(off[-1]), dtype=np.int64)
vals = np.zeros(int(off[-1]), dtype=np.float64)
f.export_state(off, keys, vals)
res["tppr_replay_equals_exported_state"] = bool(
    np.array_equal(off, st["offsets"]) and np.array_equal(keys, st["keys"])
    and np.array_equal(vals, st["vals"]) and np.array_equal(np.asarray(f.norm_list[0]), st["norm"]))
g = tppr_node_finder(max_id + 1, int(s["topk"]), float(s["alpha"]), float(s["beta"]), "mul_wo_norm")
g.import_state(st["offsets"], st["keys"], st["vals"], st["norm"])
rng = np.random.default_rng(0)
pool = np.unique(full.destinations)
md = 0.0
for _ in range(300):
    a = int(rng.choice(full.sources))
    c = rng.choice(pool, 100).astype(np.int64)
    md = max(md, float(np.abs(f.score_candidates(a, c) - g.score_candidates(a, c)).max()))
res["tppr_imported_vs_replayed_max_score_diff"] = md

# (b) ----------------------------------------------------------- EAGLE-Time
import torch  # noqa: E402

topk, flag, bs = int(p["time"]["topk"]), p["time"]["topk_sample_flag"], int(p["time"]["bs"])
tm = TimeModel(LP / "saved_time_models" / "learn_time" / ds / f"{tname}.pth", topk)
with open(LP / "time_processed_data" / ds / f"Val_topk_{topk}_flag_{flag}_bs_{bs}_numneg_1.pkl", "rb") as fh:
    _, dts_l, inds_l, bsz_l = pickle.load(fh)
negs = np.load(LP / "data" / "batchneg" / ds / f"Val_neg1_bs{bs}_matrix.npy")
rt = RecentTimes(max_id + 1, capacity=2 * full.n_interactions + 16)
rt.add(full.sources, full.destinations, full.timestamps)
diffs = []
for b in range(min(5, len(bsz_l))):
    B = bsz_l[b] // 3
    with torch.no_grad():
        pos, neg = tm.model(dts_l[b].to(tm.dev), inds_l[b].to(tm.dev), bsz_l[b], 1)
    for i in range(B):
        q = b * bs + i
        nodes = np.array([val.sources[q], val.destinations[q], negs[q, 0]], dtype=np.int64)
        dt, cnt = rt.recent(nodes, float(val.timestamps[q]), topk)
        lg = tm.logits(dt, cnt)
        diffs += [abs(lg[0] - pos[i].item()), abs(lg[1] - neg[i].item())]
res["time_dense_vs_official_max_abs_logit_diff"] = float(max(diffs))
tg = TimeModel(LP / "saved_time_models" / "learn_time" / ds / f"{tname}.pth", topk, nodes_per_query=101)
gd = 0.0
for _ in range(50):
    nodes = rng.choice(pool, 101).astype(np.int64)
    dt, cnt = rt.recent(nodes, float(val.timestamps[-1]) + 1.0, topk)
    gd = max(gd, float(np.abs(tg.logits(dt, cnt) - tg.logits(dt, cnt, eager=True)).max()))
res["time_cuda_graph"] = tg.graph is not None
res["time_graph_vs_eager_max_abs_logit_diff"] = gd
res["time_checked_pairs"] = len(diffs)

# (c) ------------------------------------------------------- full predictor
info_sp = load_split_info(ds)
import pandas as pd  # noqa: E402
df = pd.read_csv(ROOT / "data" / "downloads" / ds / f"ml_{ds}.csv")
n_pre = int(info_sp["n_train"]) + int(info_sp["n_val"])
H = {k: df[c].values[:n_pre] for k, c in (("src", "u"), ("dst", "i"), ("ts", "ts"), ("idx", "idx"))}
T = {k: df[c].values[n_pre:n_pre + 2000] for k, c in (("src", "u"), ("dst", "i"), ("ts", "ts"), ("idx", "idx"))}
cands = []
for i in range(len(T["src"])):
    c = rng.choice(np.unique(df.i.values), 100).astype(np.int64)
    c[int(rng.integers(0, 100))] = T["dst"][i]
    cands.append(c)


def drive(force):
    if force:
        os.environ["EAGLE_FORCE_REPLAY"] = "1"
    else:
        os.environ.pop("EAGLE_FORCE_REPLAY", None)
    h = EagleStream(METHOD_DIR)
    h.start({"dataset": ds, "num_candidates": 100, "max_node_id": int(info_sp["max_node_id"]),
             "n_history": n_pre, "n_queries": len(T["src"])})
    h.history(H["src"].astype(np.int64), H["dst"].astype(np.int64), H["ts"].astype(np.float64), H["idx"].astype(np.int64))
    outs = []
    t1 = None
    for i in range(len(T["src"])):
        if i:
            h.observe(int(T["src"][i - 1]), int(T["dst"][i - 1]), float(T["ts"][i - 1]), int(T["idx"][i - 1]))
        if i == 10:
            t1 = time.time()
        outs.append(h.score(int(T["src"][i]), float(T["ts"][i]), cands[i]))
    lat = (time.time() - t1) / (len(T["src"]) - 10)
    return np.array(outs), lat


a_sc, lat = drive(False)
b_sc, _ = drive(True)
res["stream_saved_state_vs_replay_max_diff"] = float(np.abs(a_sc - b_sc).max())
res["stream_ms_per_query"] = round(1000 * lat, 3)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
