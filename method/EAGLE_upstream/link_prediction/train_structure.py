import argparse
import os
import sys
import time
import math
import pickle
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import average_precision_score
from tqdm import tqdm

import json

from utils.util import set_random_seed, compute_metrics, tppr_node_finder, NegEdgeSampler, load_or_build_negatives
from utils.data_processing import get_data_pretest

import warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser("Training EAGLE-Structure.")
parser.add_argument(
    "--dataset_name",
    type=str,
    default="wikipedia",
    choices=["Contacts", "lastfm", "wikipedia", "reddit", "superuser", "askubuntu", "wikitalk"]
)
parser.add_argument("--batch_size", type=int, default=200)
parser.add_argument("--topk", type=int, default=100)
parser.add_argument(
    "--alpha",
    type=float,
    default=0.9
)
parser.add_argument(
    "--beta",
    type=float,
    default=0.8,
)
parser.add_argument(
    "--sim",
    type=str,
    default="mul_wo_norm",
)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=2024)

args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}")
set_random_seed(args.seed)
DATA = args.dataset_name

train_bs = args.batch_size
val_bs = args.batch_size
test_bs = args.batch_size

filename = (
    "topk_"
    + str(args.topk)
    + "_alpha_"
    + str(args.alpha)
    + "_beta_"
    + str(args.beta)
)

Path(f"log_learn_structure/{DATA}").mkdir(parents=True, exist_ok=True)
filepath = f"log_learn_structure/{DATA}/{filename}"
Path(f"structure_score_cache/{DATA}").mkdir(parents=True, exist_ok=True)


def move_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    elif isinstance(obj, list):
        return [move_to_cpu(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: move_to_cpu(v) for k, v in obj.items()}
    else:
        return obj


def cal_tppr_stats(mode, tppr_finder, data, negatives_matrix, filepath, DATA, bs, num_neg):
    # Gym: negatives are the split's cached matrix (load_or_build_negatives),
    # identical to the ones the time module trains / validates on.
    sources_all = data.sources
    destinations_all = data.destinations
    timestamps_all = data.timestamps

    torch.cuda.reset_max_memory_allocated()

    negatives_all = negatives_matrix.T.reshape(-1)

    source_nodes = np.concatenate(
        [sources_all, destinations_all, negatives_all], dtype=np.int32
    )

    t1 = time.time()
    scores = tppr_finder.precompute_link_prediction(
        source_nodes, num_neg
    ) # concat[pos_score*SIZE, neg_score_1*SIZE, ..., neg_score_num_neg*SIZE]
    t_cal_tppr_score = time.time() - t1
    allocated_memory = torch.cuda.max_memory_allocated() / (1024**2) # /MB

    noise4zeros = np.random.uniform(0, 1e-8, scores.shape)
    scores[scores == 0.0] += noise4zeros[scores == 0.0]

    data = source_nodes, timestamps_all, scores, t_cal_tppr_score, allocated_memory

    data = move_to_cpu(data)

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(data, f)

    print(f"{mode} TPPR data has been saved at {filepath}")

    return data, t_cal_tppr_score, allocated_memory


def get_scores(data, tppr_stats, cached_neg_samples):
    tppr_scores = tppr_stats[2]
    num_instance = data.n_interactions
    sample_inds = np.array(list(range(0, num_instance)))

    neg_sample_inds = np.concatenate(
        [sample_inds + i * num_instance for i in range(1, 1 + cached_neg_samples)]
    )
    pos_score_structure = tppr_scores[sample_inds]
    neg_score_structure = tppr_scores[neg_sample_inds]
    pos_score_structure = (
        torch.from_numpy(pos_score_structure).unsqueeze(-1).type(torch.float)
    )
    neg_score_structure = (
        torch.from_numpy(neg_score_structure).unsqueeze(-1).type(torch.float)
    )

    return pos_score_structure, neg_score_structure


# --------------------------------------------------------------------------
# Gym flow: only the pre-test stream (train + validation) is processed here.
# The T-PPR state reached at the end of validation is exported, so the
# streaming predictor can continue from it on the held-out test period.
# --------------------------------------------------------------------------
full_data, train_data, val_data, max_node_id = get_data_pretest(DATA)
n_train = train_data.n_interactions
n_val = val_data.n_interactions
print(f"#Edge: train {n_train}, val {n_val}")

train_neg_edge_sampler = NegEdgeSampler(
    destinations=train_data.destinations,
    full_destinations=train_data.destinations,
    num_neg=1,
    device=device,
    seed=2024,
)
val_neg_edge_sampler = NegEdgeSampler(
    destinations=val_data.destinations,
    full_destinations=full_data.destinations,
    num_neg=1,
    device=device,
    seed=2025,
)
train_negs = load_or_build_negatives(DATA, "Train", train_data, train_neg_edge_sampler, train_bs, 1)
val_negs = load_or_build_negatives(DATA, "Val", val_data, val_neg_edge_sampler, val_bs, 1)

tppr_finder = tppr_node_finder(
    max_node_id + 1, args.topk, args.alpha, args.beta, args.sim
)
tppr_finder.reset_tppr()

cache_filename = (
    "topk_"
    + str(args.topk)
    + "_alpha_"
    + str(args.alpha)
    + "_beta_"
    + str(args.beta)
    + "_"
    + args.sim
)

train_file = f"structure_score_cache/{DATA}/train_{cache_filename}"
val_file = f"structure_score_cache/{DATA}/val_{cache_filename}"
state_file = f"structure_score_cache/{DATA}/state_{cache_filename}.npz"

# The T-PPR state is sequential: train and validation are always recomputed
# together (the official code could resume validation from an empty state
# when only the train cache existed).
t0 = time.time()
train_stats, t_train, mem_train = cal_tppr_stats(
    "Train", tppr_finder, train_data, train_negs, train_file, DATA, train_bs, num_neg=1
)
val_stats, t_val, mem_val = cal_tppr_stats(
    "Val", tppr_finder, val_data, val_negs, val_file, DATA, val_bs, num_neg=1
)
print(f"T-PPR over the pre-test stream: {time.time() - t0:.1f}s")

# Export the state after the last pre-test event, with a fingerprint of the
# stream it summarises (checked by the streaming predictor before reuse).
sizes = tppr_finder.state_sizes()
offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
np.cumsum(sizes, out=offsets[1:])
keys = np.zeros(int(offsets[-1]), dtype=np.int64)
vals = np.zeros(int(offsets[-1]), dtype=np.float64)
tppr_finder.export_state(offsets, keys, vals)
fingerprint = {
    "n": int(full_data.n_interactions),
    "sum_src": int(np.asarray(full_data.sources, dtype=np.int64).sum()),
    "sum_dst": int(np.asarray(full_data.destinations, dtype=np.int64).sum()),
    "sum_ts": float(np.asarray(full_data.timestamps, dtype=np.float64).sum()),
    "last_ts": float(full_data.timestamps[-1]),
}
tmp_state = state_file + f".tmp{os.getpid()}.npz"
np.savez(tmp_state, offsets=offsets, keys=keys, vals=vals,
         norm=np.asarray(tppr_finder.norm_list[0]).copy(),
         num_nodes=np.int64(max_node_id + 1),
         fingerprint=json.dumps(fingerprint))
os.replace(tmp_state, state_file)
print(f"T-PPR state ({int(offsets[-1])} entries) saved at {state_file}")

with torch.no_grad():
    pos_score_val, neg_score_val = get_scores(
        val_data, val_stats, cached_neg_samples=1
    )
    y_pred = torch.cat([pos_score_val, neg_score_val], dim=0).cpu().detach()
    y_true = torch.cat(
        [torch.ones_like(pos_score_val), torch.zeros_like(neg_score_val)], dim=0
    ).cpu().detach()
    val_ap = average_precision_score(y_true, y_pred)
print(f"Val: ap: {val_ap:.4f}")
sys.stdout.flush()

with open(filepath, "a") as log_file:
    log_file.write(f"Val ap = {val_ap:.4f}\n")
