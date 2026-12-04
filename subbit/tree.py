"""Ternary-tree weight codec.

Design (every choice is documented here, nothing is hidden)
-----------------------------------------------------------
The flattened tensor is cut into ``n`` blocks of ``block`` weights. The blocks are
the leaves of a ternary tree: node ``j`` at a level that groups ``span`` blocks
covers blocks ``j*span .. (j+1)*span - 1``. ``levels`` is how many tree levels are
kept (``None`` = a full tree down from a single root; ``levels=1`` = leaves only).

* Every node ``(level, j)`` owns a random vector ``g`` of length ``block``. It is
  regenerated from a PRNG stream seeded by ``(base_seed, tensor salt, level counted
  from the leaves)``; row ``j`` of that stream *is* the node's vector. Because ``j``
  is the node's base-3 path from the root, the vector is "derived from its path".
* Every node stores one **trit** ``t`` in {-1, 0, +1}. That node adds
  ``t * scale * g`` to **every leaf block below it**, so children share all of
  their ancestors' choices, and a trit of 0 switches a whole subtree's contribution off.
* A block's weights are the sum of the contributions of its ancestors and itself.
* Scales: levels above the leaves use one shared fp16 scale per level. The leaf
  level has three modes:

  ``trit``        leaf nodes carry a trit too, shared fp16 scale per level
  ``trit_scale``  leaf trit plus a per-leaf ``scale_bits``-bit unsigned magnitude
  ``scale``       leaves carry no trit; a signed per-leaf ``scale_bits``-bit scale
                  (this is the "no-search" flat codec of subbit, plus tree levels above it)

Encoding is greedy and top-down. At each node we project the mean of the blocks'
current residual onto ``g``, fit the shared level scale that minimises the error of
ternarising those projections, round to a trit, subtract, and move down a level.

Bit accounting is exact. **Trits are counted packed, five per byte (8 bits per 5
trits, i.e. 1.6 bits per trit), per tensor.** ``info_bits`` also reports the
information-theoretic count of ``log2(3) = 1.585`` bits per trit. Everything else is
counted as stored: 16 bits per shared level scale, ``scale_bits`` per leaf scale plus
32 bits for its range, and a per-tensor header of 64 (base seed) + 32 per dimension +
32 (config). fp16 biases are added by the model-level report.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .codec import _blocks, quantize_alpha, dequantize_alpha
from .nn import Adam, OTHER_PARAM_BITS

LOG2_3 = math.log2(3)
MODES = ("trit", "trit_scale", "scale")


def layout(nblocks: int, levels: int | None = None):
    """(spans, counts) from the top kept level down to the leaves (span 1)."""
    depth = 0
    while 3 ** depth < nblocks:
        depth += 1
    nl = depth + 1 if levels is None else max(1, min(int(levels), depth + 1))
    spans = [3 ** (nl - 1 - i) for i in range(nl)]
    counts = [-(-nblocks // s) for s in spans]
    return spans, counts


def tree_account(counts, mode, scale_bits, ndim, nblocks, fixed_scales=False):
    """Exact stored bits for one tensor. Returns a dict."""
    trit_levels = counts if mode != "scale" else counts[:-1]
    ntrits = int(sum(trit_levels))
    n_shared = len(trit_levels) - (1 if mode == "trit_scale" else 0)
    shared_bits = 0 if fixed_scales else 16 * n_shared
    leaf_bits = 0
    if mode != "trit":
        leaf_bits = nblocks * scale_bits + 32
    header = 64 + 32 * ndim + 32
    packed = -(-ntrits // 5) * 8
    return {"ntrits": ntrits, "trit_bits_packed": packed, "trit_bits_info": ntrits * LOG2_3,
            "shared_bits": shared_bits, "leaf_bits": leaf_bits, "header": header,
            "stored_bits": packed + shared_bits + leaf_bits + header,
            "info_bits": ntrits * LOG2_3 + shared_bits + leaf_bits + header}


def _check(mode, scale_bits):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "trit" and scale_bits != 0:
        raise ValueError("mode 'trit' has no per-leaf scale: use scale_bits=0")
    if mode != "trit" and scale_bits < 1:
        raise ValueError("this mode needs scale_bits >= 1")


def _uquant(a, bits):
    """Unsigned uniform quantiser on [0, amax] with 2**bits levels."""
    a = np.asarray(a, np.float32)
    amax = np.float32(a.max()) if a.size else np.float32(0)
    L = 2 ** bits
    if amax <= 0:
        return np.zeros(a.shape, np.int32), amax
    return np.clip(np.rint(a / amax * (L - 1)), 0, L - 1).astype(np.int32), amax


def _udequant(q, amax, bits):
    return (np.asarray(q, np.float32) * amax / (2 ** bits - 1)).astype(np.float32)


def _fp16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def _group_sum(a, span, count):
    n, B = a.shape
    pad = np.zeros((count * span, B), a.dtype)
    pad[:n] = a
    return pad.reshape(count, span, B).sum(1)


def _fit_ternary_scale(p, w):
    """Scale s minimising sum w*(p - s*clip(round(p/s), -1, 1))^2."""
    m = float(np.abs(p).mean())
    if m == 0:
        return np.float32(1e-8)
    best, best_s = None, m
    for s in m * np.geomspace(0.25, 4.0, 56):
        e = float((w * (p - s * np.clip(np.rint(p / s), -1, 1)) ** 2).sum())
        if best is None or e < best:
            best, best_s = e, s
    return np.float32(_fp16(best_s))


@dataclass
class TreeCode:
    shape: tuple
    block: int
    mode: str
    scale_bits: int
    base_seed: int
    salt: int
    nblocks: int
    spans: list
    counts: list
    trits: list               # int8 arrays, one per trit-bearing level (top -> leaves)
    shared: np.ndarray        # fp16-exact shared scale per trit-bearing level
    leaf_q: np.ndarray | None = None
    leaf_amax: float = 0.0
    fixed_scales: bool = False
    _G: list = field(default=None, repr=False, compare=False)

    @property
    def numel(self):
        return int(np.prod(self.shape))

    @property
    def nlevels(self):
        return len(self.counts)

    def account(self):
        return tree_account(self.counts, self.mode, self.scale_bits, len(self.shape),
                            self.nblocks, self.fixed_scales)

    def stored_bits(self):          # trits packed 5 per byte
        return self.account()["stored_bits"]

    def info_bits(self):            # trits at log2(3) bits
        return self.account()["info_bits"]

    def bits_per_weight(self):
        return self.stored_bits() / self.numel

    def bits_per_weight_info(self):
        return self.info_bits() / self.numel

    def vectors(self):
        """Regenerate every node's random vector from its path-derived seed."""
        if self._G is None:
            nl = self.nlevels
            self._G = []
            for i, count in enumerate(self.counts):
                rng = np.random.Generator(np.random.PCG64([self.base_seed, self.salt, nl - 1 - i]))
                self._G.append(rng.standard_normal((count, self.block), dtype=np.float32))
        return self._G

    def leaf_scale(self):
        if self.mode == "trit_scale":
            return _udequant(self.leaf_q, self.leaf_amax, self.scale_bits)
        if self.mode == "scale":
            return dequantize_alpha(self.leaf_q, self.leaf_amax, self.scale_bits)
        return None

    def coeffs(self, shared=None, leaf_a=None):
        """Per-level node coefficients (trit * scale)."""
        shared = self.shared if shared is None else shared
        out = []
        for i, c in enumerate(self.counts):
            leaf = i == self.nlevels - 1
            if leaf and self.mode == "scale":
                a = self.leaf_scale() if leaf_a is None else leaf_a
                out.append(np.asarray(a, np.float32))
            elif leaf and self.mode == "trit_scale":
                a = self.leaf_scale() if leaf_a is None else leaf_a
                out.append(self.trits[i].astype(np.float32) * a)
            else:
                out.append(self.trits[i].astype(np.float32) * np.float32(shared[i]))
        return out


def decode_blocks(code: TreeCode, coeffs=None):
    coeffs = code.coeffs() if coeffs is None else coeffs
    G = code.vectors()
    out = np.zeros((code.nblocks, code.block), np.float32)
    for i in range(code.nlevels):
        out += np.repeat(coeffs[i][:, None] * G[i], code.spans[i], axis=0)[: code.nblocks]
    return out


def decode(code: TreeCode, coeffs=None):
    return decode_blocks(code, coeffs).reshape(-1)[: code.numel].reshape(code.shape)


def encode(w, block=64, mode="trit", scale_bits=0, levels=None, base_seed=0, salt=0):
    """Greedy top-down ternary-tree encoding of ``w``."""
    _check(mode, scale_bits)
    resid = _blocks(w, block)
    n = resid.shape[0]
    spans, counts = layout(n, levels)
    nl = len(spans)
    code = TreeCode(tuple(np.shape(w)), block, mode, scale_bits, int(base_seed), int(salt), n,
                    spans, counts, [], np.zeros(nl, np.float32))
    G = code.vectors()
    for i, (span, count) in enumerate(zip(spans, counts)):
        leaf = i == nl - 1
        cnt = np.minimum(span, n - np.arange(count) * span).astype(np.float32)
        g = G[i]
        g2 = (g * g).sum(1)
        p = (_group_sum(resid, span, count) / cnt[:, None] * g).sum(1) / g2
        if leaf and mode == "scale":
            q, amax = quantize_alpha(p, scale_bits)
            code.leaf_q, code.leaf_amax = q, float(amax)
            c = dequantize_alpha(q, amax, scale_bits)
        else:
            s = _fit_ternary_scale(p, cnt * g2)
            t = np.clip(np.rint(p / s), -1, 1).astype(np.int8)
            code.trits.append(t)
            if leaf and mode == "trit_scale":
                q, amax = _uquant(np.abs(p) * (t != 0), scale_bits)
                code.leaf_q, code.leaf_amax = q, float(amax)
                c = t * _udequant(q, amax, scale_bits)
            else:
                code.shared[i] = s
                c = t.astype(np.float32) * s
        resid -= np.repeat(c[:, None] * g, span, axis=0)[:n]
    code.shared = code.shared[: len(code.trits)]
    return code


def relative_error(w, w_hat):
    w = np.asarray(w, np.float64)
    return float(np.linalg.norm(w - w_hat) / (np.linalg.norm(w) + 1e-12))


# ---------------------------------------------------------------- model level


def compress(model, p, block=64, mode="trit", scale_bits=0, levels=None, base_seed=0):
    codes, q = {}, dict(p)
    for j, name in enumerate(model.weight_names):
        codes[name] = encode(p[name], block, mode, scale_bits, levels, base_seed, salt=j)
        q[name] = decode(codes[name])
    for k in q:
        if k not in codes:
            q[k] = q[k].astype(np.float16).astype(np.float32)
    return codes, q


def bit_report(p, codes):
    total = sum(int(v.size) for v in p.values())
    coded_params = sum(c.numel for c in codes.values())
    other = (total - coded_params) * OTHER_PARAM_BITS
    packed = sum(c.stored_bits() for c in codes.values()) + other
    info = sum(c.info_bits() for c in codes.values()) + other
    return {"params": total, "stored_bits": packed, "bits_per_weight": packed / total,
            "bits_per_weight_info": info / total,
            "trits": sum(c.account()["ntrits"] for c in codes.values())}


def predict_bits_tree(p, names, block, mode, scale_bits, levels=None):
    """bits/weight of ``compress`` without running it (matches ``bit_report`` exactly)."""
    total = sum(int(v.size) for v in p.values())
    bits = 0
    coded = 0
    for nme in names:
        nb = -(-p[nme].size // block)
        _, counts = layout(nb, levels)
        bits += tree_account(counts, mode, scale_bits, p[nme].ndim, nb)["stored_bits"]
        coded += p[nme].size
    return (bits + (total - coded) * OTHER_PARAM_BITS) / total


def predict_bits_flat(p, names, block, seed_bits, scale_bits, stages=1, search=True):
    """bits/weight of subbit's flat codec (``subbit.nn.compress``) without running it."""
    total = sum(int(v.size) for v in p.values())
    bits = 0
    coded = 0
    for nme in names:
        nb = -(-p[nme].size // block)
        payload = stages * nb * ((seed_bits if search else 0) + scale_bits)
        bits += payload + 64 + 32 * stages + 32 * p[nme].ndim + 32
        coded += p[nme].size
    return (bits + (total - coded) * OTHER_PARAM_BITS) / total


def finetune_scales(model, p_fp, codes, X, y, steps=600, batch=256, lr=3e-3, seed=0):
    """Trits and seeds frozen; tune per-level scales, leaf scales and biases.

    Straight-through: forward uses fp16 shared scales and quantised leaf scales,
    updates go to continuous copies. Storage cost is unchanged.
    """
    rng = np.random.default_rng(seed)
    sh = {n: c.shared.copy() for n, c in codes.items()}
    la = {n: (c.leaf_scale().copy() if c.mode != "trit" else None) for n, c in codes.items()}
    other = {k: v.copy() for k, v in p_fp.items() if k not in codes}
    opt = Adam(lr)

    def quant_leaf(c, a):
        if c.mode == "scale":
            q, amax = quantize_alpha(a, c.scale_bits)
            return q, float(amax), dequantize_alpha(q, amax, c.scale_bits)
        q, amax = _uquant(a, c.scale_bits)
        return q, float(amax), _udequant(q, amax, c.scale_bits)

    def current():
        cur = {}
        for n, c in codes.items():
            leaf_q, amax, leaf_a = c.leaf_q, c.leaf_amax, None
            if la[n] is not None:
                leaf_q, amax, leaf_a = quant_leaf(c, la[n])
            new = TreeCode(c.shape, c.block, c.mode, c.scale_bits, c.base_seed, c.salt, c.nblocks,
                           c.spans, c.counts, c.trits, _fp16(sh[n]), leaf_q, amax, c.fixed_scales, c._G)
            cur[n] = new
        return cur

    for _ in range(steps):
        cur = current()
        q = dict(other)
        for n, c in cur.items():
            q[n] = decode(c)
        i = rng.integers(0, len(X), batch)
        _, g = model.loss_grads(q, X[i], y[i])
        upd, state = {}, {}
        for n, c in cur.items():
            GB = _blocks(g[n], c.block)
            G = c.vectors()
            gs = np.zeros_like(sh[n])
            for lv in range(c.nlevels):
                S = _group_sum(GB, c.spans[lv], c.counts[lv])
                dc = (S * G[lv]).sum(1)
                leaf = lv == c.nlevels - 1
                if leaf and c.mode == "scale":
                    upd[f"la:{n}"] = dc
                elif leaf and c.mode == "trit_scale":
                    upd[f"la:{n}"] = dc * c.trits[lv]
                else:
                    gs[lv] = float((c.trits[lv] * dc).sum())
            if len(gs):
                upd[f"sh:{n}"] = gs
                state[f"sh:{n}"] = sh[n]
            if la[n] is not None:
                state[f"la:{n}"] = la[n]
        upd.update({k: g[k] for k in other})
        state.update(other)
        opt.step(state, upd)
        for n in codes:
            if f"sh:{n}" in state:
                sh[n] = state[f"sh:{n}"]
            if la[n] is not None:
                la[n] = state[f"la:{n}"]
        for k in other:
            other[k] = state[k]
    cur = current()
    q = {k: v.astype(np.float16).astype(np.float32) for k, v in other.items()}
    for n, c in cur.items():
        q[n] = decode(c)
    return cur, q
