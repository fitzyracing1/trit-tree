"""Aggregate matched_*.csv into markdown tables and results/tree_vs_flat.png."""
import csv
import json
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS  # noqa: E402

METHODS = ["flat-noseed", "flat-search12", "tree-trit", "tree-trit+2b", "tree-scale4", "tree-scale4-L2"]


def load(task):
    agg = defaultdict(list)
    info = {}
    for r in csv.DictReader(open(RESULTS / f"matched_{task}.csv")):
        key = (float(r["target"]), r["method"])
        if r["finetuned"] == "":
            info[key] = r["note"]
            continue
        agg[key].append((float(r["finetuned"]), float(r["bits_per_weight"]), int(r["block"]), float(r["post"])))
        info[key] = None
    return agg, info


def cell(task, agg, info, tgt, m):
    v = agg.get((tgt, m))
    if not v:
        return "n/a", None
    f = np.array([x[0] for x in v])
    bpw = v[0][1]
    fmt = (lambda x: f"{100 * x:.1f}") if task == "mnist" else (lambda x: f"{x:.2f}")
    return f"{fmt(f.mean())} ± {fmt(f.std())} ({bpw:.3f}, b={v[0][2]})", f.mean()


out = []
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, task, unit in zip(axs, ["mnist", "charlm"], ["test accuracy %", "perplexity (lower = better)"]):
    agg, info = load(task)
    targets = sorted({k[0] for k in agg} | {k[0] for k in info})
    out.append(f"\n**{task}** (mean ± std over seeds of the fine-tuned metric; in brackets the exact "
               f"bits/weight and the block size)\n")
    out.append("| target | " + " | ".join(METHODS) + " | best tree vs best flat |")
    out.append("|---|" + "---|" * (len(METHODS) + 1))
    skipped = []
    for t in targets:
        cells, scores = [], {}
        for m in METHODS:
            c, s = cell(task, agg, info, t, m)
            cells.append(c)
            scores[m] = s
        if all(s is None for s in scores.values()):
            skipped.append(t)
            continue
        fl = [scores[m] for m in METHODS[:2] if scores[m] is not None]
        tr = [scores[m] for m in METHODS[2:] if scores[m] is not None]
        verdict = "n/a"
        if fl and tr:
            bf, bt = (max(fl), max(tr)) if task == "mnist" else (min(fl), min(tr))
            d = bt - bf if task == "mnist" else bf - bt
            verdict = ("tree " if d > 0 else "flat ") + (f"+{abs(100 * d):.1f} pts" if task == "mnist" else f"{abs(d):.2f} ppl")
        out.append(f"| {t} | " + " | ".join(cells) + f" | {verdict} |")
    if skipped:
        out.append(f"Targets {skipped} are infeasible on this model: fp16 biases alone "
                   "set a floor of about 0.073 bits/weight (see the README).")
    for m, mk in zip(METHODS, ["s", "D", "o", "v", "^", "P"]):
        pts = sorted((v[0][1], np.mean([x[0] for x in v])) for (t, mm), v in agg.items() if mm == m)
        if pts:
            ax.plot(*zip(*pts), mk + ("--" if m.startswith("flat") else "-"), label=m)
    ax.set_xscale("log"); ax.set_xlabel("bits per weight (exact, all params)"); ax.set_ylabel(unit)
    ax.set_title("MNIST MLP 784-256-128-10" if task == "mnist" else "char-level MLP LM, tiny-shakespeare")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(RESULTS / "tree_vs_flat.png", dpi=120)
print("\n".join(out))
