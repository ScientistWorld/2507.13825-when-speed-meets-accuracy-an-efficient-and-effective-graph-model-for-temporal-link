#!/usr/bin/env python3
"""EAGLE streaming predictor for the gym's link-prediction protocol.

Launched by the evaluators once per dataset (see outputs/<Method>/predictor.json):

    python method/eagle_stream/serve.py --artifacts outputs/EAGLE_Hybrid

For each query (source v, time t, 100 candidates u) it returns the paper's
scores computed from everything revealed so far:

  * structure (EAGLE-Struc., Eq. 8-10): official T-PPR state, continued from
    the state saved at the end of the pre-test stream (or rebuilt from the
    history when the saved state does not match it), updated with every
    revealed event exactly as the official precompute_link_prediction does;
  * time (EAGLE-Time, Eq. 6-7): the trained official MLP-Mixer on the
    intervals to each node's k_r most recent interactions before t;
  * hybrid (Eq. 11): lambda * (exp(-t_v) + exp(-t_u)) / 2 * s_ta + s_sa with
    the validation-selected lambda and the causal interval normalisation of
    common.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "method" / "EAGLE_upstream" / "link_prediction"))

from stream_client import serve  # noqa: E402
from common import IntervalWindow  # noqa: E402
from neighbors import RecentTimes  # noqa: E402


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class TimeModel:
    """Official EAGLE-Time network, evaluated for one query at a time.

    Same computation as Mixer_per_node.forward; the per-node neighbour slots
    are given as a dense [nodes, k_r] block with missing slots masked to
    zero (the official code scatters the encodings into a zero tensor).
    """

    def __init__(self, path: Path, topk: int):
        import torch
        from utils.model import Mixer_per_node

        self.torch = torch
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(2)
        mixer_configs = {"per_graph_size": topk, "time_channels": 100, "num_layers": 1,
                         "use_single_layer": False, "device": self.dev}
        self.model = Mixer_per_node(mixer_configs, {"dim": 100}).to(self.dev)
        self.model.load_state_dict(torch.load(path, map_location=self.dev))
        self.model.eval()
        self.topk = topk
        self.ar = torch.arange(topk, device=self.dev, dtype=torch.float32)

    def logits(self, dt: np.ndarray, cnt: np.ndarray) -> np.ndarray:
        torch = self.torch
        G, K = dt.shape
        packed = np.empty((G, K + 1), dtype=np.float32)
        packed[:, :K] = dt
        packed[:, K] = cnt
        with torch.no_grad():
            x_in = torch.from_numpy(packed).to(self.dev, non_blocking=False)
            t = x_in[:, :K].reshape(-1, 1)
            mask = (self.ar[None, :] < x_in[:, K:K + 1]).reshape(-1, 1).float()
            bm = self.model.base_model
            enc = bm.feat_encoder(bm.time_encoder(t))
            x = (enc * mask).view(G, K, -1)
            for blk in bm.mixer_blocks:
                x = blk(x)
            x = bm.mlp_head(bm.layernorm(x).mean(dim=1))
            ep = self.model.edge_predictor
            h = ep.out_fc(torch.relu(ep.src_fc(x[:1]) + ep.dst_fc(x[1:]))).reshape(-1)
            return h.double().cpu().numpy()


class EagleStream:
    def __init__(self, artifacts: Path):
        self.artifacts = artifacts

    # ------------------------------------------------------------------ setup
    def start(self, info: dict):
        self.t0 = time.time()
        self.ds = info["dataset"]
        d = self.artifacts / self.ds
        self.cfg = cfg = json.loads((d / "config.json").read_text())
        self.mode = cfg["mode"]
        self.need_struct = self.mode in ("hybrid", "structure")
        self.need_time = self.mode in ("hybrid", "time")
        self.topk = int(cfg["time"]["topk"])
        self.num_nodes = int(info["max_node_id"]) + 1
        cap = 2 * (int(info.get("n_history", 0)) + int(info.get("n_queries", 0))) + 16
        self.recent = RecentTimes(self.num_nodes, capacity=cap)
        self.rng = np.random.default_rng(int(cfg.get("noise_seed", 2024)))
        self.fp = {"n": 0, "sum_src": 0, "sum_dst": 0, "sum_ts": 0.0, "last_ts": None}
        self.hist = []
        self.ready = False

        if self.need_struct:
            from utils.util import tppr_node_finder
            s = cfg["structure"]
            self.state_path = Path(cfg["tppr_state"])
            if not self.state_path.is_absolute():
                self.state_path = d / self.state_path
            self.tppr = tppr_node_finder(self.num_nodes, int(s["topk"]), float(s["alpha"]),
                                         float(s["beta"]), "mul_wo_norm")
        if self.need_time:
            mp = Path(cfg["time"]["model"])
            self.time = TimeModel(mp if mp.is_absolute() else d / mp, self.topk)
        if self.mode == "hybrid":
            self.yita = float(cfg["yita"])
            self.window = IntervalWindow(self.topk)
            self.online = cfg.get("lambda_mode", "fixed") == "online"
            if self.online:
                o = cfg["online"]
                self.grid = np.asarray(cfg["yita_grid"], dtype=np.float64)
                self.W, self.every = int(o["window"]), int(o["every"])
                C = int(info["num_candidates"])
                self.b_sig = np.zeros((self.W, C))
                self.b_st = np.zeros((self.W, C))
                self.b_e0 = np.zeros(self.W)
                self.b_ec = np.zeros((self.W, C))
                self.b_cand = np.zeros((self.W, C), dtype=np.int64)
                self.b_pos = np.full(self.W, -1, dtype=np.int64)
                self.n_scored = 0
                self.n_revealed = 0
                self.last_slot = -1
                self.yita_trace = []
        self.n_q = 0
        log(f"[{self.ds}] start mode={self.mode} topk={self.topk} nodes={self.num_nodes} "
            f"({time.time() - self.t0:.1f}s)")

    def history(self, src, dst, ts, idx):
        self.recent.add(src, dst, ts)
        if self.need_struct:
            self.hist.append((np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)))
        self.fp["n"] += len(src)
        self.fp["sum_src"] += int(np.asarray(src, dtype=np.int64).sum())
        self.fp["sum_dst"] += int(np.asarray(dst, dtype=np.int64).sum())
        self.fp["sum_ts"] += float(np.asarray(ts, dtype=np.float64).sum())
        if len(ts):
            self.fp["last_ts"] = float(ts[-1])

    def _finalize(self):
        if self.need_struct:
            st = np.load(self.state_path)
            saved = json.loads(str(st["fingerprint"]))
            ok = (saved["n"] == self.fp["n"] and saved["sum_src"] == self.fp["sum_src"]
                  and saved["sum_dst"] == self.fp["sum_dst"] and saved["last_ts"] == self.fp["last_ts"]
                  and abs(saved["sum_ts"] - self.fp["sum_ts"]) <= 1e-9 * max(1.0, abs(saved["sum_ts"]))
                  and int(st["num_nodes"]) == self.num_nodes)
            ok = ok and not os.environ.get("EAGLE_FORCE_REPLAY")
            t1 = time.time()
            if ok:
                self.tppr.import_state(st["offsets"], st["keys"], st["vals"], st["norm"])
                log(f"[{self.ds}] T-PPR state loaded ({len(st['keys'])} entries, {time.time() - t1:.1f}s)")
            else:
                log(f"[{self.ds}] saved T-PPR state does not match the history; replaying {self.fp['n']} events")
                for s, d in self.hist:
                    self.tppr.update_edges(s, d)
                log(f"[{self.ds}] T-PPR replay done ({time.time() - t1:.1f}s)")
        self.hist = None
        self.ready = True

    # --------------------------------------------------------------- stream
    def observe(self, src, dst, ts, idx):
        if not self.ready:
            self._finalize()
        self.recent.add(np.array([src]), np.array([dst]), np.array([ts]))
        if self.need_struct:
            self.tppr.update_edge_index(0, src, dst)
        if self.mode == "hybrid" and self.online and self.last_slot >= 0:
            hit = np.nonzero(self.b_cand[self.last_slot] == dst)[0]
            self.b_pos[self.last_slot] = hit[0] if len(hit) else -1
            self.last_slot = -1
            self.n_revealed += 1
            if self.n_revealed % self.every == 0:
                self._reselect()

    def _reselect(self):
        ok = self.b_pos >= 0
        if ok.sum() < self.every:
            return
        sig, st, e0, ec, pos = self.b_sig[ok], self.b_st[ok], self.b_e0[ok], self.b_ec[ok], self.b_pos[ok]
        w = (e0[:, None] + ec) / 2 * sig
        r = np.arange(len(pos))
        best, best_y = -1.0, self.yita
        for y in self.grid:
            S = y * w + st
            sp = S[r, pos]
            gt = (S > sp[:, None]).sum(1)
            eq = (S == sp[:, None]).sum(1) - 1
            mrr = float(np.mean(1.0 / (1.0 + gt + 0.5 * eq)))
            if mrr > best:
                best, best_y = mrr, float(y)
        self.yita = best_y
        self.yita_trace.append(best_y)

    def score(self, src, ts, cand):
        if not self.ready:
            self._finalize()
        self.n_q += 1
        if self.n_q % 100000 == 0:
            log(f"[{self.ds}] {self.n_q} queries ({time.time() - self.t0:.0f}s)")
        cand = np.asarray(cand, dtype=np.int64)
        if self.need_struct:
            st = self.tppr.score_candidates(src, cand)
            zero = st == 0.0
            if zero.any():
                st[zero] += self.rng.uniform(0.0, 1e-8, size=int(zero.sum()))
            if self.mode == "structure":
                return st
        nodes = np.empty(len(cand) + 1, dtype=np.int64)
        nodes[0] = src
        nodes[1:] = cand
        dt, cnt = self.recent.recent(nodes, ts, self.topk)
        sig = 1.0 / (1.0 + np.exp(-self.time.logits(dt, cnt)))
        if self.mode == "time":
            return sig
        qmax = float(dt.max()) if cnt.sum() > 0 else -np.inf
        e = self.window.weights(dt.sum(axis=1), cnt.astype(np.float64), qmax)
        if self.online:
            slot = self.n_scored % self.W
            self.b_sig[slot], self.b_st[slot] = sig, st
            self.b_e0[slot], self.b_ec[slot] = e[0], e[1:]
            self.b_cand[slot], self.b_pos[slot] = cand, -1
            self.last_slot = slot
            self.n_scored += 1
        return self.yita * (e[0] + e[1:]) / 2.0 * sig + st

    def end(self):
        msg = f"[{self.ds}] done: {self.n_q} queries in {time.time() - self.t0:.0f}s"
        if self.mode == "hybrid" and self.online and self.yita_trace:
            vals, counts = np.unique(self.yita_trace, return_counts=True)
            msg += f"; online lambda choices {dict(zip(vals.tolist(), counts.tolist()))}"
        log(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    a = ap.parse_args()
    art = Path(a.artifacts)
    if not art.is_absolute():
        art = ROOT / art
    serve(EagleStream(art))


if __name__ == "__main__":
    main()
