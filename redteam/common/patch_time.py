"""Patch a private copy of the official EAGLE-Time code in a red-team work dir.

Always: replace utils.util.compute_metrics with a vectorised equivalent (it
only feeds the time-only test log line; the per-edge Python loop of the
original takes ~1 h on WikiTalk).  Ranks use 1 + #(neg > pos), i.e. the
positive wins ties, which build_cache.py checks against the original.

seedfix: re-seed torch with --seed right before the model is built.  In the
official script the three NegEdgeSampler constructors call
torch.manual_seed(2024/2025/2026) after set_random_seed(args.seed), so the
model initialisation is always seeded with 2026 and --seed has no effect.

lazy: keep the preprocessed recent-interval tensors in host memory and move
one batch at a time to the GPU (same computation, smaller GPU footprint).
"""

import sys
from pathlib import Path

lp = Path(sys.argv[1])
modes = set((sys.argv[2] if len(sys.argv) > 2 else "plain").split(","))

FAST = '''

# --- red-team patch: vectorised compute_metrics (same outputs, positive wins ties)
def compute_metrics(pred_pos, pred_neg, device, k_list=[5, 10, 20, 30, 40, 50, 60, 70, 80]):
    with torch.no_grad():
        pp = pred_pos.reshape(-1).float().cpu()
        pn = pred_neg.reshape(-1).float().cpu()
        y_pred = torch.cat([pp, pn]).numpy()
        y_true = np.concatenate([np.ones(pp.shape[0]), np.zeros(pn.shape[0])])
        ap = average_precision_score(y_true, y_pred)
        n = pp.shape[0]
        k = pn.shape[0] // n
        neg = pn.view(k, n).T
        rank = 1 + (neg > pp[:, None]).sum(1)
        mrr = (1.0 / rank.double()).mean().item()
        hr_list = [(rank <= kk).double().mean().item() for kk in k_list]
        return ap, mrr, hr_list
'''

util = lp / "utils" / "util.py"
text = util.read_text()
if "red-team patch" not in text:
    util.write_text(text + FAST)

if "lazy" in modes:
    tt = lp / "train_time.py"
    src = tt.read_text()
    a = "        all_inds_list = [tensor.to(device) for tensor in all_inds_list]\n        delta_times_list = [tensor.to(device) for tensor in delta_times_list]\n"
    assert src.count(a) == 2, "unexpected train_time.py layout"
    src = src.replace(a, "        # red-team lazy: tensors stay in host memory\n")
    b = """            pos_score, neg_score = model(
                delta_times_list[batch_idx],
                all_inds_list[batch_idx],"""
    assert src.count(b) == 1
    src = src.replace(b, """            pos_score, neg_score = model(
                delta_times_list[batch_idx].to(device, non_blocking=True),
                all_inds_list[batch_idx].to(device, non_blocking=True),""")
    tt.write_text(src)
if "seedfix" in modes:
    tt = lp / "train_time.py"
    src = tt.read_text()
    c = "model = Mixer_per_node(mixer_configs, edge_predictor_configs).to(device)\n"
    assert src.count(c) == 1
    src = src.replace(c, "torch.manual_seed(args.seed)  # red-team seedfix\ntorch.cuda.manual_seed_all(args.seed)\n" + c)
    tt.write_text(src)
print(f"patched {lp} modes={sorted(modes)}")
