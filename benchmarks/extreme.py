"""Push toward billionths of a bit per weight: whole networks from a single seed.

A: MNIST MLP (784-256-128-10) where *every* weight comes from one S-bit seed.
   We try all 2**S seeds, keep the one with the best accuracy on 1,000 training
   images, and report its test accuracy. Stored bits = S.
B: "8 billionths of a bit": a ~500M-weight MLP (784-22000-22000-10) generated
   from a 4-bit seed (16 candidates). 4 bits / 501.5M weights = 8.0e-9 bits/weight.
C: The same single-seed search on a trivial task (digit 0 vs digit 1).
D: The 501M-weight, 4-bit-seed net again, on the trivial 0-vs-1 task.
"""
import argparse
import time

import numpy as np

import json

from common import RESULTS, write_json
from subbit.data import load_mnist


def net_from_seed(seed, sizes):
    rng = np.random.Generator(np.random.PCG64([12345, seed]))
    return [(rng.standard_normal((a, b), dtype=np.float32) * np.float32(np.sqrt(2.0 / a)))
            for a, b in zip(sizes[:-1], sizes[1:])]


def forward(Ws, X):
    h = X
    for i, W in enumerate(Ws):
        h = h @ W
        if i < len(Ws) - 1:
            h = np.maximum(h, 0)
    return h


def seed_search(S, sizes, Xs, ys, Xt, yt, classes):
    best, best_acc = 0, -1.0
    for s in range(2 ** S):
        acc = (forward(net_from_seed(s, sizes), Xs).argmax(1) == ys).mean()
        if acc > best_acc:
            best, best_acc = s, acc
    test = float((forward(net_from_seed(best, sizes), Xt).argmax(1) == yt).mean())
    return best, float(best_acc), test


def big_forward(seed, X, h1, h2, out, chunk=2000):
    """Generate the 500M-weight net in column chunks so memory stays small."""
    rng = np.random.Generator(np.random.PCG64([999, seed]))
    W0 = rng.standard_normal((X.shape[1], h1), dtype=np.float32) * np.float32(np.sqrt(2.0 / X.shape[1]))
    a1 = np.maximum(X @ W0, 0)
    del W0
    a2 = np.empty((len(X), h2), np.float32)
    for s in range(0, h2, chunk):
        n = min(chunk, h2 - s)
        W1 = rng.standard_normal((h1, n), dtype=np.float32) * np.float32(np.sqrt(2.0 / h1))
        a2[:, s:s + n] = np.maximum(a1 @ W1, 0)
    W2 = rng.standard_normal((h2, out), dtype=np.float32) * np.float32(np.sqrt(2.0 / h2))
    return a2 @ W2


ap = argparse.ArgumentParser()
ap.add_argument("--max-S", type=int, default=14)
ap.add_argument("--big-width", type=int, default=22000)
ap.add_argument("--big-seed-bits", type=int, default=4)
ap.add_argument("--parts", default="ABCD")
args = ap.parse_args()

Xtr, ytr, Xte, yte, dname = load_mnist()
rng = np.random.default_rng(0)
sel = rng.choice(len(Xtr), 1000, replace=False)
Xs, ys = Xtr[sel], ytr[sel]
out = {"dataset": dname}
prev = RESULTS / "extreme.json"
if prev.exists():
    out.update(json.loads(prev.read_text()))
H = args.big_width
nB = 784 * H + H * H + H * 10
m01 = np.isin(ytr, [0, 1]); t01 = np.isin(yte, [0, 1])
X01, y01 = Xtr[m01][:1000], ytr[m01][:1000]

# A
sizes = [784, 256, 128, 10]
n = sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))
rowsA = []
for S in ([] if "A" not in args.parts else [0, 2, 4, 6, 8, 10, 12, args.max_S]):
    t = time.time()
    best, tr, te = seed_search(S, sizes, Xs, ys, Xte, yte, 10)
    r = {"seed_bits": S, "weights": n, "bits_per_weight": S / n, "best_seed": best,
         "search_acc": tr, "test_acc": te, "secs": round(time.time() - t, 1)}
    rowsA.append(r)
    print("A", r, flush=True)
if rowsA:
    out["A_whole_mlp_one_seed"] = rowsA

# C (trivial task)
sizes2 = [784, 256, 2]
n2 = 784 * 256 + 256 * 2
rowsC = []
for S in ([0, 4, 8, 12] if "C" in args.parts else []):
    best, tr, te = seed_search(S, sizes2, X01, y01, Xte[t01], yte[t01], 2)
    r = {"seed_bits": S, "weights": n2, "bits_per_weight": S / n2, "best_seed": best,
         "search_acc": tr, "test_acc": te}
    rowsC.append(r)
    print("C", r, flush=True)
if rowsC:
    out["C_trivial_0_vs_1"] = rowsC


def big(tag, Xsel, ysel, Xev, yev, nout):
    t = time.time()
    cands = []
    for s in range(2 ** args.big_seed_bits):
        acc = float((big_forward(s, Xsel, H, H, nout).argmax(1) == ysel).mean())
        cands.append(acc)
        print(f"{tag} seed {s}: search acc {acc:.3f} ({time.time() - t:.0f}s)", flush=True)
    best = int(np.argmax(cands))
    test = float((big_forward(best, Xev, H, H, nout).argmax(1) == yev).mean())
    r = {"weights": 784 * H + H * H + H * nout, "seed_bits": args.big_seed_bits,
         "bits_per_weight": args.big_seed_bits / (784 * H + H * H + H * nout), "best_seed": best,
         "search_accs": cands, "test_acc_1000": test, "eval_images": int(len(Xev)),
         "secs": round(time.time() - t, 1)}
    print(tag, r, flush=True)
    return r


# B (8 billionths, real 10-class MNIST)
if "B" in args.parts:
    out["B_eight_billionths"] = big("B", Xs[:500], ys[:500], Xte[:1000], yte[:1000], 10)
# D (8 billionths, trivial 0-vs-1)
if "D" in args.parts:
    out["D_eight_billionths_0_vs_1"] = big("D", X01[:500], y01[:500], Xte[t01][:1000],
                                           yte[t01][:1000], 2)
write_json("extreme", out)
