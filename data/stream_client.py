"""Client side of the gym's streaming link-prediction protocol.

The evaluators (scripts/evaluate_train.sh, scripts/evaluate_test.sh) launch a
method's predictor once per dataset and talk to it over two pipes whose file
descriptors are passed in the environment (LP_STREAM_IN_FD: evaluator ->
method, LP_STREAM_OUT_FD: method -> evaluator).  stdout / stderr are free for
logging.  A predictor only has to implement the handler below and call
``serve(handler)``.  The wire format is documented in briefing/evaluation.md;
everything is little-endian.

    evaluator -> method
      b"S" uint32 n, n bytes JSON      start: dataset, num_candidates,
                                       max_node_id, n_history, n_queries
      b"H" int64 n, src[n] int64, dst[n] int64, ts[n] float64, idx[n] int64
                                       a chunk of the history (all events
                                       before the evaluated period, in order)
      b"E" int64 src, int64 dst, float64 ts, int64 idx
                                       the true event of the previous query
      b"Q" int64 src, float64 ts, candidates[num_candidates] int64
                                       score every candidate as the
                                       destination of src's next event at ts
      b"Z"                             end of stream
    method -> evaluator
      b"A" uint32 n, n float64         scores for the last query (n must equal
                                       num_candidates; higher = more likely)
      b"Z"                             acknowledges the end

Order: S, H..., then alternately (E,) Q -> A, finally Z -> Z.  Events
are revealed only after the query they answer has been scored.
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np


class StreamHandler:
    """Interface; subclass or duck-type."""

    def start(self, info: dict) -> None:
        pass

    def history(self, src, dst, ts, idx) -> None:
        pass

    def observe(self, src: int, dst: int, ts: float, idx: int) -> None:
        pass

    def score(self, src: int, ts: float, candidates: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def end(self) -> None:
        pass


def serve(handler) -> None:
    in_fd = int(os.environ["LP_STREAM_IN_FD"])
    out_fd = int(os.environ["LP_STREAM_OUT_FD"])
    rf = os.fdopen(in_fd, "rb", buffering=1 << 20)
    wf = os.fdopen(out_fd, "wb", buffering=1 << 16)

    def read(n: int) -> bytes:
        b = rf.read(n)
        if len(b) != n:
            raise EOFError("evaluator closed the stream")
        return b

    n_cand = None
    while True:
        op = rf.read(1)
        if not op:
            return
        if op == b"E":
            s, d, t, i = struct.unpack("<qqdq", read(32))
            handler.observe(s, d, t, i)
        elif op == b"Q":
            s, t = struct.unpack("<qd", read(16))
            cand = np.frombuffer(read(8 * n_cand), dtype="<i8")
            out = np.ascontiguousarray(np.asarray(handler.score(s, t, cand), dtype="<f8").reshape(-1))
            wf.write(b"A" + struct.pack("<I", out.size) + out.tobytes())
            wf.flush()
        elif op == b"H":
            (n,) = struct.unpack("<q", read(8))
            src = np.frombuffer(read(8 * n), dtype="<i8")
            dst = np.frombuffer(read(8 * n), dtype="<i8")
            ts = np.frombuffer(read(8 * n), dtype="<f8")
            idx = np.frombuffer(read(8 * n), dtype="<i8")
            handler.history(src, dst, ts, idx)
        elif op == b"S":
            (n,) = struct.unpack("<I", read(4))
            info = json.loads(read(n).decode())
            n_cand = int(info["num_candidates"])
            handler.start(info)
        elif op == b"Z":
            handler.end()
            wf.write(b"Z")
            wf.flush()
            return
        else:
            raise RuntimeError(f"unknown message {op!r}")
