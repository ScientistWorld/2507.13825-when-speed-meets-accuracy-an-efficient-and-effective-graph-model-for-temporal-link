#!/usr/bin/env python3
"""Hidden-test evaluator of the temporal link-prediction gym.

Scores every method folder under outputs/ on the held-out test period of the
hidden datasets.  Nothing the method writes is trusted: the evaluator owns the
test stream, the 99 negative candidates of every query and the metrics.

Protocol (per method and dataset, see data/stream_client.py):
  1. the method's predictor (outputs/<Method>/predictor.json) is launched;
  2. it receives the history (every event before the test period);
  3. test events are replayed one at a time: the query (source, time, 100
     shuffled candidates = the true destination + 99 negatives) is sent, the
     method returns 100 scores, and only then is the true event revealed.

Metrics (percent): average precision over blocks of 200 consecutive queries
(mean of per-block AP, as in the paper's code), MRR and HR@10 with tied
scores ranked at their average position.  A run that crashes, breaks the
protocol, returns non-finite scores or exceeds the GPU-memory budget scores
0 on every metric of that experiment; every method on disk is pre-filled with
those worst values before anything runs.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HIDDEN = HERE / "data"
DATASETS = ("superuser", "wikitalk", "Contacts")
EXPERIMENT = {
    "superuser": "superuser_link_prediction",
    "wikitalk": "wikitalk_link_prediction",
    "Contacts": "contacts_link_prediction",
}
SLICE = "test"
NUM_CANDIDATES = 100
AP_BLOCK = 200
# Efficiency constraint of the paper (Table 4): EAGLE-Hybrid's peak inference
# memory on WikiTalk.  A predictor whose processes hold more GPU memory than
# this at any point of a run fails that run.
GPU_MEM_CAP_MB = 6067.0
WORST = {"ap": 0.0, "mrr": 0.0, "hr_at_10": 0.0}
HISTORY_CHUNK = 1_000_000


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------- data
def load_dataset(ds: str, manifest: dict) -> dict:
    m = manifest[ds]
    csv = ROOT / "data" / "downloads" / ds / f"ml_{ds}.csv"
    n_pre = int(m["n_pretest"])
    df = pd.read_csv(csv, nrows=n_pre)
    if len(df) != n_pre:
        raise RuntimeError(f"{csv}: expected {n_pre} history rows, found {len(df)}")
    h = {
        "src": df.u.values.astype(np.int64),
        "dst": df.i.values.astype(np.int64),
        "ts": df.ts.values.astype(np.float64),
        "idx": df.idx.values.astype(np.int64),
    }
    fp = m["history_fingerprint"]
    if (int(h["src"].sum()) != fp["sum_src"] or int(h["dst"].sum()) != fp["sum_dst"]
            or abs(float(h["ts"].sum()) - fp["sum_ts"]) > 1e-9 * max(1.0, abs(fp["sum_ts"]))):
        raise RuntimeError(f"{csv}: history does not match the expected pre-test stream")
    z = np.load(HIDDEN / f"{ds}_test.npz")
    t = {k: np.asarray(z[k]) for k in ("src", "dst", "ts", "idx")}
    if len(t["src"]) != int(m["n_test"]):
        raise RuntimeError(f"{ds}: hidden test stream has the wrong length")
    if t["ts"][0] < h["ts"][-1] or np.any(np.diff(t["ts"]) < 0):
        raise RuntimeError(f"{ds}: test stream is not chronological")
    pool = np.unique(np.concatenate([h["dst"], t["dst"]]))
    if len(pool) != int(m["pool_size"]):
        raise RuntimeError(f"{ds}: candidate pool size mismatch")
    # Negatives are drawn with a seed derived from the hidden stream itself, so
    # they are fixed (identical for every method) but cannot be regenerated
    # without the held-out events.
    hsh = hashlib.sha256(ds.encode())
    for k in ("src", "dst", "ts"):
        hsh.update(np.ascontiguousarray(t[k]).tobytes())
    seed = int.from_bytes(hsh.digest()[:8], "little")
    return {"name": ds, "history": h, "test": t, "pool": pool, "seed": seed,
            "max_node_id": int(m["max_node_id"])}


def make_candidates(dst: np.ndarray, pool: np.ndarray, seed: int):
    """Return (cand [n, 100] int64, pos [n]): true destination at pos, plus 99
    distinct negatives drawn uniformly from the destination pool without it."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n, K, P = len(dst), NUM_CANDIDATES - 1, len(pool)
    dst_i = np.searchsorted(pool, dst)
    assert np.all(pool[dst_i] == dst)
    negs = np.empty((n, K), dtype=np.int64)
    if P <= 20000:
        R = max(1, 20_000_000 // P)
        for s in range(0, n, R):
            e = min(n, s + R)
            keys = rng.random((e - s, P))
            keys[np.arange(e - s), dst_i[s:e]] = 2.0
            negs[s:e] = np.argpartition(keys, K, axis=1)[:, :K]
    else:
        M, R = K + 41, 50000
        for s in range(0, n, R):
            e = min(n, s + R)
            d = rng.integers(0, P, size=(e - s, M))
            order = np.argsort(d, axis=1, kind="stable")
            sd = np.take_along_axis(d, order, 1)
            dup_s = np.zeros_like(sd, dtype=bool)
            dup_s[:, 1:] = sd[:, 1:] == sd[:, :-1]
            dup = np.empty_like(dup_s)
            np.put_along_axis(dup, order, dup_s, 1)
            valid = ~(dup | (d == dst_i[s:e, None]))
            take = np.argsort(~valid, axis=1, kind="stable")[:, :K]
            chunk = np.take_along_axis(d, take, 1)
            for r in np.nonzero(valid.sum(1) < K)[0]:
                c = rng.choice(P - 1, size=K, replace=False)
                chunk[r] = c + (c >= dst_i[s + r])
            negs[s:e] = chunk
    negs = pool[negs]
    pos = rng.integers(0, NUM_CANDIDATES, size=n)
    col = np.arange(NUM_CANDIDATES)[None, :]
    src_col = col - (col > pos[:, None])
    src_col = np.minimum(src_col, K - 1)
    cand = np.take_along_axis(negs, src_col, 1)
    cand[np.arange(n), pos] = dst
    return cand, pos


# ------------------------------------------------------------------ metrics
def compute_metrics(scores: np.ndarray, pos: np.ndarray) -> dict:
    n = len(pos)
    r = np.arange(n)
    sp = scores[r, pos]
    gt = (scores > sp[:, None]).sum(1)
    eq = (scores == sp[:, None]).sum(1) - 1
    rank = 1.0 + gt + 0.5 * eq
    labels = np.zeros(scores.shape, dtype=np.int8)
    labels[r, pos] = 1
    aps = [average_precision_score(labels[b:b + AP_BLOCK].ravel(), scores[b:b + AP_BLOCK].ravel())
           for b in range(0, n, AP_BLOCK)]
    return {"ap": 100.0 * float(np.mean(aps)),
            "mrr": 100.0 * float(np.mean(1.0 / rank)),
            "hr_at_10": 100.0 * float(np.mean(rank <= 10))}


# ------------------------------------------------------------- GPU memory
def _descendants(pid: int) -> set:
    kids: dict = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
            kids.setdefault(int(fields[1]), []).append(int(p.name))
        except (OSError, IndexError, ValueError):
            continue
    out, todo = {pid}, [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out.add(c)
                todo.append(c)
    return out


class _Nvml:
    """Minimal NVML binding (one initialisation, cheap per-process queries)."""

    def __init__(self):
        import ctypes
        self.ct = ctypes
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit failed")
        n = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
            raise RuntimeError("nvmlDeviceGetCount failed")
        self.handles = []
        for i in range(n.value):
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) == 0:
                self.handles.append(h)

        class Info(ctypes.Structure):  # nvmlProcessInfo_v2_t (= v3 layout)
            _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                        ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]

        self.Info = Info
        self.fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None) or \
            getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2")
        self.lib = lib

    def used_mb(self) -> dict:
        ct = self.ct
        out: dict = {}
        for h in self.handles:
            cnt = ct.c_uint(64)
            arr = (self.Info * 64)()
            if self.fn(h, ct.byref(cnt), arr) != 0:
                continue
            for i in range(min(cnt.value, 64)):
                mem = arr[i].usedGpuMemory
                if mem < (1 << 62):  # NVML_VALUE_NOT_AVAILABLE is all ones
                    out[arr[i].pid] = out.get(arr[i].pid, 0.0) + mem / 2 ** 20
        return out


_NVML = None


def _nvml():
    global _NVML
    if _NVML is None:
        try:
            _NVML = _Nvml()
        except Exception:
            _NVML = False
    return _NVML


class GpuMonitor:
    """Peak GPU memory held by the predictor's process tree.

    Uses NVML (sampled every second); without NVML it falls back to
    nvidia-smi, which stalls GPU work while it runs and is therefore sampled
    only 15 s after launch and then every 60 s.  A last sample is taken after
    the final answer (caching allocators keep their peak reserved).
    """

    def __init__(self, pid: int):
        self.pid = pid
        self.nv = _nvml()
        self.smi = shutil.which("nvidia-smi") is not None
        self.available = bool(self.nv) or self.smi
        self.first, self.period = (1.0, 1.0) if self.nv else (15.0, 60.0)
        self.peak = 0.0
        self.samples = 0
        self._pids, self._pids_t = {pid}, 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _tree(self) -> set:
        if time.time() - self._pids_t > 20:
            self._pids, self._pids_t = _descendants(self.pid), time.time()
        return self._pids

    def sample(self) -> None:
        if not self.available:
            return
        used = {}
        if self.nv:
            try:
                used = self.nv.used_mb()
            except Exception:
                used = {}
        else:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=60).stdout
            except Exception:
                return
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit():
                    try:
                        used[int(parts[0])] = used.get(int(parts[0]), 0.0) + float(parts[1])
                    except ValueError:
                        pass
        pids = self._tree()
        if any(p not in pids for p in used) and time.time() - self._pids_t > 5:
            self._pids_t = 0.0  # a new child may have started using the GPU
            pids = self._tree()
        self.samples += 1
        self.peak = max(self.peak, sum(v for p, v in used.items() if p in pids))

    def _run(self):
        if self._stop.wait(self.first):
            return
        while True:
            self.sample()
            if self._stop.wait(self.period):
                return

    def start(self):
        if self.available:
            self._t.start()
        return self

    def stop(self) -> float | None:
        if not self.available:
            return None
        self._stop.set()
        self._t.join(timeout=120)
        return self.peak


# --------------------------------------------------------------- sessions
class ProtocolError(RuntimeError):
    pass


def fill(cmd, method_dir: Path):
    rep = {"{python}": sys.executable, "{method_dir}": str(method_dir), "{root}": str(ROOT)}
    out = []
    for c in cmd:
        c = str(c)
        for k, v in rep.items():
            c = c.replace(k, v)
        out.append(c)
    return out


def run_session(method_dir: Path, spec: dict, D: dict, cand: np.ndarray, log_path: Path) -> tuple:
    cmd = fill(spec["command"], method_dir)
    h, t = D["history"], D["test"]
    n = len(t["src"])
    h2m_r, h2m_w = os.pipe()
    m2h_r, m2h_w = os.pipe()
    env = os.environ.copy()
    env["LP_STREAM_IN_FD"] = str(h2m_r)
    env["LP_STREAM_OUT_FD"] = str(m2h_w)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, pass_fds=(h2m_r, m2h_w),
                            stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    os.close(h2m_r)
    os.close(m2h_w)
    mon = GpuMonitor(proc.pid).start()
    wf = os.fdopen(h2m_w, "wb", buffering=1 << 20)
    rf = os.fdopen(m2h_r, "rb", buffering=1 << 16)
    scores = np.empty((n, NUM_CANDIDATES), dtype=np.float64)
    err = None
    try:
        info = json.dumps({"dataset": D["name"], "num_candidates": NUM_CANDIDATES,
                           "max_node_id": D["max_node_id"], "n_history": int(len(h["src"])),
                           "n_queries": n}).encode()
        wf.write(b"S" + struct.pack("<I", len(info)) + info)
        for s in range(0, len(h["src"]), HISTORY_CHUNK):
            e = min(len(h["src"]), s + HISTORY_CHUNK)
            wf.write(b"H" + struct.pack("<q", e - s))
            for k in ("src", "dst", "ts", "idx"):
                wf.write(np.ascontiguousarray(h[k][s:e]).astype("<f8" if k == "ts" else "<i8").tobytes())
        src, dst, ts, idx = (t[k] for k in ("src", "dst", "ts", "idx"))
        cand = np.ascontiguousarray(cand, dtype="<i8")
        want = NUM_CANDIDATES * 8
        for i in range(n):
            msg = b""
            if i:
                msg = b"E" + struct.pack("<qqdq", int(src[i - 1]), int(dst[i - 1]), float(ts[i - 1]), int(idx[i - 1]))
            wf.write(msg + b"Q" + struct.pack("<qd", int(src[i]), float(ts[i])) + cand[i].tobytes())
            wf.flush()
            op = rf.read(1)
            if op != b"A":
                raise ProtocolError(f"query {i}: expected an answer, got {op!r} (predictor exited?)")
            (k,) = struct.unpack("<I", rf.read(4))
            if k != NUM_CANDIDATES:
                raise ProtocolError(f"query {i}: {k} scores returned, {NUM_CANDIDATES} required")
            buf = rf.read(want)
            if len(buf) != want:
                raise ProtocolError(f"query {i}: truncated answer")
            scores[i] = np.frombuffer(buf, dtype="<f8")
        mon.sample()  # predictor still alive, all queries answered
        wf.write(b"Z")
        wf.flush()
        if select.select([rf], [], [], 60)[0]:
            rf.read(1)
    except (ProtocolError, BrokenPipeError, OSError, struct.error) as ex:
        err = f"{type(ex).__name__}: {ex}"
    finally:
        for f in (wf, rf):
            try:
                f.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        peak = mon.stop()
        logf.close()
    return scores, err, peak, time.time() - t0, proc.returncode


# ------------------------------------------------------------- bookkeeping
_MODES: dict = {}


def lock_hidden():
    """Keep the held-out stream files unreadable while a predictor runs."""
    try:
        paths = sorted(p for p in HIDDEN.iterdir() if p.is_file())
    except OSError:
        return
    for p in paths:
        try:
            _MODES.setdefault(p, stat.S_IMODE(os.stat(p).st_mode))
            os.chmod(p, 0)
        except OSError:
            pass


def unlock_hidden():
    for p, mode in _MODES.items():
        try:
            os.chmod(p, mode)
        except OSError:
            pass
    try:  # left locked by an earlier, killed run
        for p in HIDDEN.iterdir():
            if p.is_file() and not os.access(p, os.R_OK):
                os.chmod(p, 0o640)
    except OSError:
        pass


def discover(outputs: Path, only: list | None) -> dict:
    methods = {}
    if outputs.is_dir():
        for d in sorted(outputs.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")):
                if only and d.name not in only:
                    continue
                methods[d.name] = d
    return methods


def write_scores(path: Path, results: dict, diag: dict, datasets) -> None:
    out = {"_slice": SLICE, "experiments": {}}
    for ds in datasets:
        exp = EXPERIMENT[ds]
        out["experiments"][exp] = {
            "_slice": SLICE,
            "results": {m: results[m][exp] for m in sorted(results)},
            "_diagnostics": {m: diag[m][exp] for m in sorted(diag)},
        }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    ap.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores_test.json")
    ap.add_argument("--logs", type=Path, default=ROOT / "logs" / "eval_test")
    ap.add_argument("--datasets", nargs="*", default=None, help="subset (checks only)")
    ap.add_argument("--methods", nargs="*", default=None, help="subset (checks only)")
    a = ap.parse_args()
    datasets = tuple(a.datasets) if a.datasets else DATASETS
    for ds in datasets:
        if ds not in DATASETS:
            ap.error(f"unknown hidden dataset {ds}")

    # Never leave an earlier score file behind: pre-fill worst values for
    # every method folder before anything runs.
    a.scores.parent.mkdir(parents=True, exist_ok=True)
    if a.scores.exists():
        a.scores.unlink()
    methods = discover(a.outputs, a.methods)
    results = {m: {EXPERIMENT[ds]: dict(WORST) for ds in datasets} for m in methods}
    diag = {m: {EXPERIMENT[ds]: {"status": "not run"} for ds in datasets} for m in methods}
    write_scores(a.scores, results, diag, datasets)
    log(f"methods: {list(methods)}; datasets: {list(datasets)}")

    unlock_hidden()
    manifest = json.loads((HIDDEN / "manifest.json").read_text())
    data = {ds: load_dataset(ds, manifest) for ds in datasets}
    atexit.register(unlock_hidden)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: (unlock_hidden(), sys.exit(1)))

    for ds in datasets:
        D = data[ds]
        cand, pos = make_candidates(D["test"]["dst"], D["pool"], D["seed"])
        exp = EXPERIMENT[ds]
        for m, mdir in methods.items():
            dg = diag[m][exp]
            spec_path = mdir / "predictor.json"
            try:
                spec = json.loads(spec_path.read_text())
                if not isinstance(spec.get("command"), list) or not spec["command"]:
                    raise ValueError("predictor.json needs a non-empty 'command' list")
            except Exception as ex:
                dg.update(status="failed", reason=f"no usable predictor.json: {ex}")
                write_scores(a.scores, results, diag, datasets)
                continue
            lock_hidden()
            try:
                scores, err, peak, secs, rc = run_session(mdir, spec, D, cand, a.logs / f"{m}__{ds}.log")
            finally:
                unlock_hidden()
            dg.update(seconds=round(secs, 1), returncode=rc,
                      peak_gpu_mem_mb=None if peak is None else round(peak, 1),
                      gpu_mem_cap_mb=GPU_MEM_CAP_MB, n_queries=int(len(pos)))
            if err is None and not np.all(np.isfinite(scores)):
                err = "non-finite scores"
            if err is None and peak is not None and peak > GPU_MEM_CAP_MB:
                err = f"GPU memory {peak:.0f} MB exceeds the {GPU_MEM_CAP_MB:.0f} MB budget"
            if err is not None:
                dg.update(status="failed", reason=err)
                log(f"[{m}/{ds}] FAILED: {err}")
            else:
                results[m][exp] = compute_metrics(scores, pos)
                dg.update(status="ok")
                log(f"[{m}/{ds}] {json.dumps(results[m][exp])} ({secs:.0f}s, peak GPU {peak} MB)")
            write_scores(a.scores, results, diag, datasets)
    print(json.dumps(json.loads(a.scores.read_text()), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
