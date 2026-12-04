"""Same sweep on a tiny character-level language model (tiny-shakespeare), reporting perplexity."""
import argparse
import time

import numpy as np

from common import cached_model, write_csv, write_json
from subbit.data import load_shakespeare
from subbit.nn import CharMLP, train, compress, bit_report, finetune_scales

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--ft-steps", type=int, default=600)
args = ap.parse_args()

Xtr, ytr, Xva, yva, V = load_shakespeare(ctx=8)
Xva, yva = Xva[:50000], yva[:50000]
model = CharMLP(V, ctx=8, emb=24, hidden=512)
p = cached_model("charmlp", model,
                 lambda: train(model, model.init(0), Xtr, ytr, steps=6000, batch=256, lr=2e-3))
fp = model.evaluate(p, Xva, yva)
nparams = sum(v.size for v in p.values())
freq = np.bincount(ytr, minlength=V) / len(ytr)
unigram_ppl = float(np.exp(-np.log(freq[yva] + 1e-12).mean()))
print(f"char-MLP {nparams} params, val ppl {fp['ppl']:.3f} (unigram {unigram_ppl:.2f}, uniform {V})",
      flush=True)

grid = [
    (8, 12, 4, 1, True), (16, 12, 4, 1, True), (16, 16, 4, 1, True),
    (32, 16, 4, 1, True), (64, 12, 4, 1, True), (64, 16, 4, 1, True),
    (128, 16, 4, 1, True), (256, 16, 4, 1, True), (1024, 14, 4, 1, True),
    (32, 16, 4, 2, True), (64, 16, 4, 2, True),
    (16, 16, 4, 1, False), (64, 16, 4, 1, False), (256, 16, 4, 1, False),
    (1024, 8, 4, 1, False), (262144, 0, 4, 1, False),
]
if args.quick:
    grid = grid[4:6]

rows = [{"block": "-", "seed_bits": "-", "scale_bits": "-", "stages": "-", "searched": "-",
         "bits_per_weight": 32.0, "stored_bits": 32 * nparams, "ppl_post": fp["ppl"],
         "ppl_finetuned": fp["ppl"], "secs": 0}]
for block, sb, qb, st, search in grid:
    t = time.time()
    codes, q = compress(model, p, block, sb, qb, st, search=search)
    rep = bit_report(model, p, codes)
    post = model.evaluate(q, Xva, yva)["ppl"]
    _, q2 = finetune_scales(model, p, codes, Xtr, ytr, steps=args.ft_steps, lr=3e-3)
    ft = model.evaluate(q2, Xva, yva)["ppl"]
    row = {"block": block, "seed_bits": sb, "scale_bits": qb, "stages": st, "searched": search,
           "bits_per_weight": round(rep["bits_per_weight"], 5), "stored_bits": rep["stored_bits"],
           "ppl_post": round(post, 3), "ppl_finetuned": round(ft, 3), "secs": round(time.time() - t, 1)}
    rows.append(row)
    print(row, flush=True)

write_csv("charlm_sweep", rows)
write_json("charlm_meta", {"params": int(nparams), "fp32_ppl": fp["ppl"], "unigram_ppl": unigram_ppl,
                           "uniform_ppl": V, "ft_steps": args.ft_steps})
