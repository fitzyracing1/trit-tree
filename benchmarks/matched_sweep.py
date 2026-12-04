"""Tree vs flat at matched bits/weight.

For each target rate and each method we pick the block size whose *exact* predicted
bits/weight is closest to the target (skipped if no block gets within 25%), encode,
fine-tune only scales and biases, and record quality. Repeated over several codec seeds.
"""
import argparse
import time

import numpy as np

from common import cached_model, write_csv
from subbit import nn as flat
from subbit import tree
from subbit.data import load_mnist, load_shakespeare

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["mnist", "charlm"], required=True)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--ft-steps", type=int, default=600)
ap.add_argument("--targets", default="0.03,0.05,0.1,0.15,0.3,0.5")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
targets = [float(t) for t in args.targets.split(",")]

if args.task == "mnist":
    Xtr, ytr, Xte, yte, dname = load_mnist()
    model = flat.MLP([Xtr.shape[1], 256, 128, 10])
    p = cached_model(f"mlp_{dname}", model, lambda: None)
    metric, higher = "acc", True
    ev = lambda q: model.evaluate(q, Xte, yte)["acc"]  # noqa: E731
else:
    Xtr, ytr, Xva, yva, V = load_shakespeare(ctx=8)
    Xva, yva = Xva[:50000], yva[:50000]
    model = flat.CharMLP(V, ctx=8, emb=24, hidden=512)
    p = cached_model("charmlp", model, lambda: None)
    metric, higher = "ppl", False
    ev = lambda q: model.evaluate(q, Xva, yva)["ppl"]  # noqa: E731
names = model.weight_names
fp = ev(p)
print(f"{args.task}: fp32 {metric} = {fp:.4f}", flush=True)

GRID = sorted({int(round(2 ** (k / 4))) for k in range(8, 73)})  # 4 .. 262144
# name -> (predictor(block) -> bits/weight, runner(block, seed) -> (codes, q), finetune)
M = {
    "flat-noseed": dict(
        pred=lambda b: tree.predict_bits_flat(p, names, b, 12, 4, 1, False),
        enc=lambda b, s: flat.compress(model, p, b, 12, 4, 1, s, search=False), kind="flat"),
    "flat-search12": dict(
        pred=lambda b: tree.predict_bits_flat(p, names, b, 12, 4, 1, True),
        enc=lambda b, s: flat.compress(model, p, b, 12, 4, 1, s, search=True), kind="flat"),
}
for nm, (mode, sb, lv) in {
    "tree-trit": ("trit", 0, None),
    "tree-trit+2b": ("trit_scale", 2, None),
    "tree-scale4": ("scale", 4, None),
    "tree-scale4-L2": ("scale", 4, 2),
}.items():
    M[nm] = dict(
        pred=lambda b, mode=mode, sb=sb, lv=lv: tree.predict_bits_tree(p, names, b, mode, sb, lv),
        enc=lambda b, s, mode=mode, sb=sb, lv=lv: tree.compress(model, p, b, mode, sb, lv, s),
        kind="tree")

rows = []
for tgt in targets:
    for nm, m in M.items():
        bpw = [(abs(m["pred"](b) - tgt) / tgt, b) for b in GRID]
        err, blk = min(bpw)
        if err > 0.25:
            floor = min(m["pred"](b) for b in GRID)
            print(f"{tgt} {nm}: infeasible (lowest reachable {floor:.4f})", flush=True)
            rows.append(dict(task=args.task, target=tgt, method=nm, block="", seed="", bits_per_weight="",
                             bits_info="", post="", finetuned="", note=f"infeasible, floor {floor:.4f}"))
            continue
        for s in range(args.seeds):
            t = time.time()
            codes, q = m["enc"](blk, s)
            post = ev(q)
            if m["kind"] == "flat":
                rep = flat.bit_report(model, p, codes)
                info = rep["bits_per_weight"]
                _, q2 = flat.finetune_scales(model, p, codes, Xtr, ytr, steps=args.ft_steps, lr=3e-3, seed=s)
            else:
                rep = tree.bit_report(p, codes)
                info = rep["bits_per_weight_info"]
                _, q2 = tree.finetune_scales(model, p, codes, Xtr, ytr, steps=args.ft_steps, lr=3e-3, seed=s)
            ft = ev(q2)
            r = dict(task=args.task, target=tgt, method=nm, block=blk, seed=s,
                     bits_per_weight=round(rep["bits_per_weight"], 5), bits_info=round(info, 5),
                     post=round(post, 4), finetuned=round(ft, 4), note="")
            rows.append(r)
            print(r, f"{time.time() - t:.1f}s", flush=True)
    write_csv(f"matched_{args.task}", rows)
