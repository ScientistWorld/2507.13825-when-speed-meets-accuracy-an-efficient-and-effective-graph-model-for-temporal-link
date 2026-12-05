#!/usr/bin/env python3
"""Package one trained EAGLE run as a streaming-predictor method folder.

    outputs/<Method>/predictor.json          command the evaluators launch
    outputs/<Method>/<dataset>/config.json   mode, lambda, module settings
    outputs/<Method>/<dataset>/time_model.pth
    outputs/<Method>/<dataset>/tppr_state.npz  T-PPR state after the pre-test stream
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from common import LP, ROOT, names, params


def place(src: Path, dst: Path, link: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method-dir", required=True)
    ap.add_argument("--tag", default="", help="time-model tag (seed / variant runs)")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "structure", "time"])
    ap.add_argument("--lambda-mode", default="fixed", choices=["fixed", "online", "online_select"])
    ap.add_argument("--lambda-json", default=None)
    ap.add_argument("--state-from", default=None,
                    help="reuse another method folder's T-PPR state instead of copying it")
    a = ap.parse_args()

    ds = a.dataset
    mdir = Path(a.method_dir)
    if not mdir.is_absolute():
        mdir = ROOT / mdir
    out = mdir / ds
    out.mkdir(parents=True, exist_ok=True)
    p = params(ds)
    tname, sname = names(ds)

    cfg = {
        "dataset": ds,
        "mode": a.mode,
        "lambda_mode": a.lambda_mode,
        "structure": p["structure"],
        "time": {"topk": int(p["time"]["topk"]), "topk_sample_flag": p["time"]["topk_sample_flag"]},
        "noise_seed": 2024,
    }
    if a.mode != "structure":
        place(LP / "saved_time_models" / "learn_time" / ds / f"{tname}{a.tag}.pth", out / "time_model.pth", link=False)
        cfg["time"]["model"] = "time_model.pth"
    if a.mode != "time":
        if a.state_from:
            cfg["tppr_state"] = str((Path(a.state_from) if Path(a.state_from).is_absolute() else ROOT / a.state_from) / ds / "tppr_state.npz")
        else:
            place(LP / "structure_score_cache" / ds / f"state_{sname}.npz", out / "tppr_state.npz", link=True)
            cfg["tppr_state"] = "tppr_state.npz"
    if a.mode == "hybrid":
        lj = Path(a.lambda_json) if a.lambda_json else LP / "hybrid_best_param" / "selected" / f"{ds}{a.tag}.json"
        sel = json.loads(lj.read_text())
        cfg["yita"] = float(sel["yita"])
        cfg["val_ap_at_yita"] = sel.get("val_ap")
        cfg["yita_grid"] = sel["grid"]
        if a.lambda_mode in ("online", "online_select"):
            cfg["lambda_mode"] = "online"
            cfg["online"] = {"window": 5000, "every": 1000, "criterion": "mrr",
                             "components": a.lambda_mode == "online_select"}
    summ = LP / "log_learn_time" / ds / f"{tname}{a.tag}.summary.json"
    if a.mode != "structure" and summ.exists():
        cfg["time_training"] = json.loads(summ.read_text())
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    pred = mdir / "predictor.json"
    if not pred.exists():
        pred.write_text(json.dumps({
            "command": ["{python}", "method/eagle_stream/serve.py", "--artifacts", "{method_dir}"],
            "description": "EAGLE streaming predictor (official structure / time modules, hybrid score).",
        }, indent=2) + "\n")
    print(f"exported {ds} -> {out} ({a.mode}, lambda_mode={a.lambda_mode})")


if __name__ == "__main__":
    main()
