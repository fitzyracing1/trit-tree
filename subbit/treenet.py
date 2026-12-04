"""A whole MLP generated from a handful of trits (extreme demo, any size).

All weights of the network are one flat vector of N numbers, cut into chunks of
``chunk`` numbers. Chunks are grouped into ``n_blocks`` blocks, and the blocks are the
leaves of a ternary tree (same ``layout`` as the codec). Node ``(level, j)`` holds one
trit. The weights of chunk ``o`` of block ``b`` are

    sum over levels  t[level][b // span] * sigma * g(level, b // span, o)

with ``g`` drawn from ``PCG64([base_seed, level_from_leaf, node, o])``. Nothing is
stored but the trits, so the whole network costs ``ceil(ntrits / 5) * 8`` bits packed.
Weights are never held all at once: layers are streamed chunk by chunk, so a
network of a billion weights needs only a few hundred MB of RAM.

What is *not* counted: the decoder program, ``base_seed``, ``sigma`` and the per-layer
He factors ``sqrt(2 / fan_in)``. They are constants of the program (as a zip file's size
does not include unzip), and no model-specific information lives in them.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .tree import layout, LOG2_3


class SeedTreeNet:
    def __init__(self, sizes, n_blocks=6, chunk=1 << 21, base_seed=0, levels=None, workers=8):
        self.sizes = list(sizes)
        self.shapes = list(zip(self.sizes[:-1], self.sizes[1:]))
        self.sz = [a * b for a, b in self.shapes]
        self.starts = np.concatenate([[0], np.cumsum(self.sz)]).astype(np.int64)
        self.N = int(self.starts[-1])
        self.C = int(chunk)
        self.base_seed = base_seed
        self.workers = workers
        nchunks = -(-self.N // self.C)
        self.m = -(-nchunks // n_blocks)            # chunks per block
        self.nblocks = -(-nchunks // self.m)
        self.spans, self.counts = layout(self.nblocks, levels)
        self.nl = len(self.spans)
        self.sigma = 1.0 / np.sqrt(self.nl)

    @property
    def ntrits(self):
        return int(sum(self.counts))

    def stored_bits(self):
        return -(-self.ntrits // 5) * 8

    def info_bits(self):
        return self.ntrits * LOG2_3

    def bits_per_weight(self):
        return self.stored_bits() / self.N

    def random_trits(self, rng):
        return [rng.integers(-1, 2, c).astype(np.int8) for c in self.counts]

    def _chunk(self, k, trits):
        b, o = divmod(k, self.m)
        out = np.zeros(self.C, np.float32)
        for i, span in enumerate(self.spans):
            j = b // span
            t = int(trits[i][j])
            if t == 0:
                continue
            rng = np.random.Generator(np.random.PCG64([self.base_seed, self.nl - 1 - i, j, o]))
            g = rng.standard_normal(self.C, dtype=np.float32)
            out += np.float32(t * self.sigma) * g
        return out

    def iter_flat(self, start, stop, trits):
        """Yield consecutive pieces of the flat weight vector [start, stop)."""
        C = self.C
        k0, k1 = start // C, (stop - 1) // C
        dq = deque()

        def cut(k, fut):
            a = max(start, k * C) - k * C
            b = min(stop, (k + 1) * C) - k * C
            return fut.result()[a:b]

        with ThreadPoolExecutor(self.workers) as ex:
            for k in range(k0, k1 + 1):
                dq.append((k, ex.submit(self._chunk, k, trits)))
                if len(dq) >= 2 * self.workers:
                    yield cut(*dq.popleft())
            while dq:
                yield cut(*dq.popleft())

    def layer_apply(self, h, li, trits):
        """h @ W_li, streaming W_li row by row (no ReLU)."""
        a, b = self.shapes[li]
        out = np.zeros((h.shape[0], b), np.float32)
        buf = np.zeros(0, np.float32)
        r = 0
        for piece in self.iter_flat(int(self.starts[li]), int(self.starts[li + 1]), trits):
            buf = np.concatenate([buf, piece]) if buf.size else piece
            nfull = buf.size // b
            if nfull:
                M = buf[: nfull * b].reshape(nfull, b)
                out += h[:, r:r + nfull] @ M
                r += nfull
                buf = buf[nfull * b:]
        return out * np.float32(np.sqrt(2.0 / a))

    def forward(self, X, trits):
        h = X.astype(np.float32)
        L = len(self.shapes)
        for li in range(L):
            h = self.layer_apply(h, li, trits)
            if li < L - 1:
                h = np.maximum(h, 0)
        return h

    def accuracy(self, trits, X, y):
        return float((self.forward(X, trits).argmax(1) == y).mean())

    def materialize(self, trits):
        """Full weight matrices (small nets only; used by tests)."""
        Ws = []
        for li, (a, b) in enumerate(self.shapes):
            flat = np.concatenate(list(self.iter_flat(int(self.starts[li]), int(self.starts[li + 1]), trits)))
            Ws.append(flat.reshape(a, b) * np.float32(np.sqrt(2.0 / a)))
        return Ws


def coordinate_search(net, X, y, restarts=8, sweeps=2, seed=0, log=print, time_budget=None):
    """Pick trits by random restarts, then one-trit-at-a-time hill climbing."""
    import time
    rng = np.random.default_rng(seed)
    t0 = time.time()
    evals = 0

    def score(tr):
        nonlocal evals
        evals += 1
        return net.accuracy(tr, X, y)

    best, best_acc = None, -1.0
    for r in range(restarts):
        tr = net.random_trits(rng)
        a = score(tr)
        log(f"restart {r}: acc {a:.3f} ({time.time() - t0:.0f}s)")
        if a > best_acc:
            best, best_acc = [t.copy() for t in tr], a
    for sw in range(sweeps):
        improved = False
        for i in range(len(best)):
            for j in range(len(best[i])):
                orig = best[i][j]
                for v in (-1, 0, 1):
                    if v == orig:
                        continue
                    best[i][j] = v
                    a = score(best)
                    if a > best_acc:
                        best_acc, orig, improved = a, v, True
                        log(f"sweep {sw} level {i} node {j} -> {v}: acc {a:.3f} ({time.time() - t0:.0f}s)")
                    best[i][j] = orig
                if time_budget and time.time() - t0 > time_budget:
                    return best, best_acc, evals
        if not improved:
            break
    return best, best_acc, evals
