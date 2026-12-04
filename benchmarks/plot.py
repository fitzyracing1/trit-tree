"""Draw results/bits_vs_quality.png from the sweep CSVs."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS  # noqa: E402


def rows(name):
    with open(RESULTS / f"{name}.csv") as f:
        return [r for r in csv.DictReader(f) if r["block"] != "-"]


fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
m = json.loads((RESULTS / "mnist_meta.json").read_text())
R = rows("mnist_sweep")
for searched, mk, lab in [("True", "o", "seeds searched"), ("False", "s", "seeds not searched (ablation)")]:
    pts = sorted((float(r["bits_per_weight"]), float(r["acc_finetuned"])) for r in R
                 if r["searched"] == searched and r["stages"] == "1" and r["scale_bits"] == "4")
    ax[0].plot(*zip(*pts), mk + "-", label=lab + ", scales fine-tuned")
pts = sorted((float(r["bits_per_weight"]), float(r["acc_post"])) for r in R if r["searched"] == "True")
ax[0].plot(*zip(*pts), "x", color="gray", label="seeds searched, no fine-tune")
try:
    ex = json.loads((RESULTS / "extreme.json").read_text())
    pts = [(r["bits_per_weight"], r["test_acc"]) for r in ex["A_whole_mlp_one_seed"]
           if r["bits_per_weight"] > 0]
    ax[0].plot(*zip(*pts), "^", color="red", label="whole net from one seed")
    b = ex["B_eight_billionths"]
    ax[0].plot([b["bits_per_weight"]], [b["test_acc_1000"]], "*", ms=14, color="darkred",
               label="501M-weight net, 4-bit seed")
except FileNotFoundError:
    pass
ax[0].axhline(m["fp32_acc"], ls="--", color="k", lw=0.8, label="fp32 (32 bits/weight)")
ax[0].axhline(0.1, ls=":", color="k", lw=0.8, label="chance")
ax[0].set_xscale("log"); ax[0].set_xlabel("bits per weight (all params, exact)")
ax[0].set_ylabel("MNIST test accuracy"); ax[0].set_title("MLP 784-256-128-10")
ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)

c = json.loads((RESULTS / "charlm_meta.json").read_text())
R = rows("charlm_sweep")
for searched, mk, lab in [("True", "o", "seeds searched"), ("False", "s", "seeds not searched (ablation)")]:
    pts = sorted((float(r["bits_per_weight"]), float(r["ppl_finetuned"])) for r in R
                 if r["searched"] == searched and r["stages"] == "1")
    ax[1].plot(*zip(*pts), mk + "-", label=lab + ", scales fine-tuned")
ax[1].axhline(c["fp32_ppl"], ls="--", color="k", lw=0.8, label="fp32")
ax[1].axhline(c["unigram_ppl"], ls=":", color="k", lw=0.8, label="unigram (letter frequencies only)")
ax[1].set_xscale("log"); ax[1].set_xlabel("bits per weight (all params, exact)")
ax[1].set_ylabel("validation perplexity (lower is better)"); ax[1].set_title("char-level LM, tiny-shakespeare")
ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "bits_vs_quality.png", dpi=120)
print("wrote", RESULTS / "bits_vs_quality.png")
