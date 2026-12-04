"""Extreme demo: whole networks from a handful of trits.

small: the 235K-weight MNIST MLP, tree with a growing number of trits, against
       subbit's flat "one seed for the whole net" search at the same number of bits.
big:   a ~1e9-weight MLP from 9 trits (16 bits packed) = 1.6e-8 bits/weight
       = 2 billionths of a byte per weight.
"""
import argparse
import json
import time

import numpy as np

from common import RESULTS
from subbit.data import load_mnist
from subbit.treenet import SeedTreeNet, coordinate_search

ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="small,big")
ap.add_argument("--big-n", type=float, default=1e9)
ap.add_argument("--big-blocks", type=int, default=6)
ap.add_argument("--big-restarts", type=int, default=6)
ap.add_argument("--big-sweeps", type=int, default=1)
ap.add_argument("--big-search-images", type=int, default=256)
ap.add_argument("--big-test-images", type=int, default=1000)
args = ap.parse_args()

Xtr, ytr, Xte, yte, dname = load_mnist()
path = RESULTS / "extreme_tree.json"
out = json.loads(path.read_text()) if path.exists() else {}


def save():
    path.write_text(json.dumps(out, indent=1))


def task_data(task):
    if task == "mnist":
        return Xtr, ytr, Xte, yte, 10
    m, mt = np.isin(ytr, [0, 1]), np.isin(yte, [0, 1])
    return Xtr[m], ytr[m], Xte[mt], yte[mt], 2


# ------------------------------------------------------------------ flat control
def flat_seed_search(S, sizes, Xs, ys, Xt, yt):
    def net(seed):
        rng = np.random.Generator(np.random.PCG64([12345, seed]))
        return [rng.standard_normal((a, b), dtype=np.float32) * np.float32(np.sqrt(2.0 / a))
                for a, b in zip(sizes[:-1], sizes[1:])]

    def fwd(Ws, X):
        h = X
        for i, W in enumerate(Ws):
            h = h @ W
            if i < len(Ws) - 1:
                h = np.maximum(h, 0)
        return h

    best, ba = 0, -1.0
    for s in range(2 ** S):
        a = (fwd(net(s), Xs).argmax(1) == ys).mean()
        if a > ba:
            best, ba = s, a
    return best, float(ba), float((fwd(net(best), Xt).argmax(1) == yt).mean())


if "small" in args.parts:
    res = []
    for task in ["mnist", "01"]:
        X, y, Xt, yt, nout = task_data(task)
        sizes = [784, 256, 128, 10] if nout == 10 else [784, 256, 2]
        rng = np.random.default_rng(0)
        sel = rng.choice(len(X), 1000, replace=False)
        Xs, ys = X[sel], y[sel]
        for nb in [1, 3, 6, 27, 81]:
            net = SeedTreeNet(sizes, n_blocks=nb, chunk=1024, workers=4)
            t = time.time()
            tr, a, ev = coordinate_search(net, Xs, ys, restarts=30, sweeps=3, seed=1, log=lambda *_: None)
            test = net.accuracy(tr, Xt, yt)
            r = dict(task=task, kind="tree", blocks=net.nblocks, trits=net.ntrits,
                     stored_bits=net.stored_bits(), weights=net.N,
                     bits_per_weight=net.bits_per_weight(), search_acc=a, test_acc=test,
                     evals=ev, secs=round(time.time() - t, 1))
            res.append(r)
            print(r, flush=True)
            out["small"] = res
            save()
        for S in [8, 12, 16]:
            t = time.time()
            best, a, test = flat_seed_search(S, sizes, Xs, ys, Xt, yt)
            r = dict(task=task, kind="flat-one-seed", stored_bits=S, weights=sum(a_ * b_ for a_, b_ in zip(sizes[:-1], sizes[1:])),
                     bits_per_weight=S / sum(a_ * b_ for a_, b_ in zip(sizes[:-1], sizes[1:])),
                     search_acc=a, test_acc=test, evals=2 ** S, secs=round(time.time() - t, 1))
            res.append(r)
            print(r, flush=True)
            out["small"] = res
            save()

if "big" in args.parts:
    for task in ["mnist", "01"]:
        X, y, Xt, yt, nout = task_data(task)
        # width H so that N is as close to big-n as possible
        a, b = 784 + nout, 1.0
        H = int(round((-(784 + nout) + np.sqrt((784 + nout) ** 2 + 4 * args.big_n)) / 2))
        sizes = [784, H, H, nout]
        net = SeedTreeNet(sizes, n_blocks=args.big_blocks, chunk=1 << 21, workers=8)
        print(f"{task}: sizes {sizes} N={net.N:,} trits={net.ntrits} bits={net.stored_bits()} "
              f"rate={net.bits_per_weight():.3e}", flush=True)
        rng = np.random.default_rng(0)
        sel = rng.choice(len(X), args.big_search_images, replace=False)
        t = time.time()
        tr, acc, ev = coordinate_search(net, X[sel], y[sel], restarts=args.big_restarts,
                                        sweeps=args.big_sweeps, seed=2,
                                        log=lambda m: print(f"  {task} {m}", flush=True))
        test = net.accuracy(tr, Xt[: args.big_test_images], yt[: args.big_test_images])
        r = dict(task=task, sizes=sizes, weights=net.N, blocks=net.nblocks, trits=net.ntrits,
                 stored_bits_packed=net.stored_bits(), info_bits=net.info_bits(),
                 bits_per_weight=net.bits_per_weight(), bits_per_weight_info=net.info_bits() / net.N,
                 bytes_per_weight=net.bits_per_weight() / 8,
                 trits_found=[t.tolist() for t in tr], search_acc=acc,
                 search_images=args.big_search_images, test_acc=test,
                 test_images=int(min(args.big_test_images, len(Xt))), evals=ev,
                 secs=round(time.time() - t, 1))
        print("BIG", r, flush=True)
        out.setdefault("big", {})[task] = r
        save()
