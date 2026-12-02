"""Build the cached train / validation negative matrices for one dataset.

Run once before the structure and time stages so both read identical
negatives (and can then run concurrently).  Same samplers and seeds as the
two stages: train negatives from the train destinations (seed 2024),
validation negatives from all pre-test destinations (seed 2025).
"""
import argparse

import torch

from utils.data_processing import get_data_pretest
from utils.util import NegEdgeSampler, load_or_build_negatives

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", required=True)
parser.add_argument("--batch_size", type=int, default=200)
parser.add_argument("--gpu", type=int, default=0)
args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
full_data, train_data, val_data, _ = get_data_pretest(args.dataset_name)
tr = NegEdgeSampler(train_data.destinations, train_data.destinations, 1, device=device, seed=2024)
va = NegEdgeSampler(val_data.destinations, full_data.destinations, 1, device=device, seed=2025)
a = load_or_build_negatives(args.dataset_name, "Train", train_data, tr, args.batch_size, 1)
b = load_or_build_negatives(args.dataset_name, "Val", val_data, va, args.batch_size, 1)
print(f"{args.dataset_name}: negatives train {a.shape}, val {b.shape}")
