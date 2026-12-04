"""Sweep block size / seed bits on an MNIST MLP and record bits-per-weight vs accuracy."""
import argparse
import time

from common import cached_model, write_csv, write_json
from subbit.data import load_mnist
from subbit.nn import MLP, train, compress, bit_report, finetune_scales

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--ft-steps", type=int, default=600)
args = ap.parse_args()

Xtr, ytr, Xte, yte, dname = load_mnist()
model = MLP([Xtr.shape[1], 256, 128, 10])
p = cached_model(f"mlp_{dname}", model,
                 lambda: train(model, model.init(0), Xtr, ytr, steps=3000, batch=128, lr=1e-3))
fp = model.evaluate(p, Xte, yte)
nparams = sum(v.size for v in p.values())
print(f"{dname}: fp32 MLP {nparams} params, test acc {fp['acc']:.4f}", flush=True)

# (block, seed_bits, scale_bits, stages, search)
grid = [
    (8, 12, 4, 1, True), (8, 16, 4, 1, True),
    (16, 12, 4, 1, True), (16, 16, 4, 1, True),
    (32, 12, 4, 1, True), (32, 16, 4, 1, True),
    (64, 8, 4, 1, True), (64, 12, 4, 1, True), (64, 16, 4, 1, True),
    (128, 12, 4, 1, True), (128, 16, 4, 1, True),
    (256, 12, 4, 1, True), (256, 16, 4, 1, True),
    (512, 15, 4, 1, True),
    (1024, 14, 4, 1, True),
    (4096, 12, 4, 1, True),
    (64, 16, 1, 1, True), (256, 16, 1, 1, True),
    (32, 16, 4, 2, True), (64, 16, 4, 2, True),
    # ablation: same scales, seeds NOT searched (block i uses candidate i), 0 seed bits
    (16, 16, 4, 1, False), (64, 16, 4, 1, False), (256, 16, 4, 1, False),
    (1024, 8, 4, 1, False), (4096, 8, 4, 1, False),
    # one scale per whole tensor + fp16 biases: a random net whose biases are trained
    (262144, 0, 4, 1, False),
]
if args.quick:
    grid = grid[6:9]

rows = [{"block": "-", "seed_bits": "-", "scale_bits": "-", "stages": "-", "searched": "-",
         "bits_per_weight": 32.0, "stored_bits": 32 * nparams, "acc_post": fp["acc"],
         "acc_finetuned": fp["acc"], "secs": 0}]
for block, sb, qb, st, search in grid:
    t = time.time()
    codes, q = compress(model, p, block, sb, qb, st, search=search)
    rep = bit_report(model, p, codes)
    post = model.evaluate(q, Xte, yte)["acc"]
    _, q2 = finetune_scales(model, p, codes, Xtr, ytr, steps=args.ft_steps, lr=3e-3)
    ft = model.evaluate(q2, Xte, yte)["acc"]
    row = {"block": block, "seed_bits": sb, "scale_bits": qb, "stages": st, "searched": search,
           "bits_per_weight": round(rep["bits_per_weight"], 5), "stored_bits": rep["stored_bits"],
           "acc_post": post, "acc_finetuned": ft, "secs": round(time.time() - t, 1)}
    rows.append(row)
    print(row, flush=True)

write_csv(f"{dname}_sweep", rows)
write_json(f"{dname}_meta", {"params": int(nparams), "fp32_acc": fp["acc"],
                              "arch": model.sizes, "ft_steps": args.ft_steps})
