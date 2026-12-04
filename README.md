# trit-tree

**A clone of [fitzyracing1/subbit](https://github.com/fitzyracing1/subbit) whose new codec stores each weight matrix as a ternary tree of seeded vectors.**

subbit cuts a matrix into flat blocks and stores a PRNG seed plus a scale per block. trit-tree keeps that codec and adds a tree: the blocks are the leaves, every internal node stores one trit (− / 0 / +) that is added to every block beneath it, and a leaf can also carry a short scale. Children share their parents' choices, so a trit high in the tree moves a whole subtree with one ternary decision.

This is a **new public repo**. Nothing here was pushed back to subbit.

MIT licensed, same copyright holder. See `LICENSE`.

## How the tree works

The flattened tensor is cut into `n` blocks of `block` weights, and those blocks are the leaves of a complete ternary tree (the top may be slightly ragged if `n` is not a power of 3).

- Node `(level, j)` owns a random vector `g` of length `block`, regenerated from
  `PCG64([base_seed, tensor_salt, level_from_leaf])` row `j`. Because `j` is the
  node's base-3 path from the root, the vector is derived from its path.
- The node stores one **trit** `t ∈ {−1, 0, +1}`. It adds `t · scale · g` to
  **every leaf block under it**. A trit of 0 switches that whole contribution off.
  A block's weights are the sum of the contributions of its ancestors and itself.
- **Scales.** Levels above the leaves share one fp16 scale per level. At the
  leaves there are three modes, which the benchmarks sweep:

  | mode | leaf payload | what it is |
  |---|---|---|
  | `trit` | a trit, shared fp16 scale | a pure tree of switches |
  | `trit_scale` | a trit plus a per-leaf `scale_bits`-bit magnitude | tree + cheap per-block gain |
  | `scale` | no leaf trit; a signed per-leaf `scale_bits`-bit scale | subbit's no-search flat codec, with optional parent trits on top (`levels=1` is exactly the flat ablation) |

Encoding is greedy and top-down: at each node we project the mean residual of the
blocks below onto `g`, fit the shared scale, round to a trit, subtract, and move
down a level. After encoding, **trits and seeds stay frozen** and only the scales
and the fp16 biases are fine-tuned on the training set, same as in subbit. Storage
does not change.

```python
from subbit import tree

code = tree.encode(W, block=64, mode="scale", scale_bits=4)   # full tree
W_hat = tree.decode(code)
print(code.bits_per_weight(), code.bits_per_weight_info())
```

## Exact bits per weight

Every number in this README is

```
(all stored bits of every tensor, plus 16-bit biases)
/ (every parameter in the model, weights and biases)
```

**Trits are packed five per byte: 8 bits per 5 trits, i.e. 1.6 bits per trit.**
`code.info_bits()` and `bits_per_weight_info` also report the information-theoretic
count of `log2(3) ≈ 1.585` bits per trit; the two differ by about 1%. Also counted,
exactly: 16 bits per shared level scale, `scale_bits` per leaf scale plus 32 bits
for its range, and a per-tensor header of 64 (base seed) + 32 per dimension + 32
(config). The decoder program itself (numpy's PCG64 plus this library) is not
counted, the same way a zip file's size does not include unzip.

`tree.predict_bits_tree(...)` and `tree.predict_bits_flat(...)` give the same
ratio without running an encode, and the tests check that they match the stored
codes bit for bit.

## Results: tree vs flat, at matched bits/weight

CPU-only numpy, 5 random codec seeds, 600 steps of scale-and-bias fine-tuning.
For each target rate and each method we pick the block size whose *exact*
predicted bits/weight is closest to the target (accepted if within 25%). The
best flat method on both tasks is almost always **flat-noseed** (block `i` just
uses random vector `i`, no search, every bit goes to a 4-bit scale) — the same
finding as in subbit.

Mean ± std of the fine-tuned metric, with the exact bits/weight in brackets.

![tree vs flat](results/tree_vs_flat.png)

### MNIST, MLP 784-256-128-10 (235,146 params, fp32 accuracy 97.86%, chance 10%)

Accuracy % after fine-tuning.

| target | flat, no seed search | flat, 12-bit seed search | tree, trits only | tree, trit + 2-bit scale | tree, signed 4-bit leaf scale | tree, 4-bit leaf scale + 1 parent level | best tree vs best flat |
|---|---|---|---|---|---|---|---|
| 0.03 | 67.6 ± 3.8 (0.030) | 64.8 ± 3.6 (0.030) | 67.3 ± 2.2 (0.030) | 66.0 ± 3.0 (0.030) | 67.5 ± 4.2 (0.030) | **68.7 ± 2.5** (0.030) | tree +1.2 pts (inside the noise) |
| 0.05 | **88.3 ± 0.8** (0.051) | 75.6 ± 1.6 (0.051) | 65.1 ± 2.7 (0.049) | 69.7 ± 2.8 (0.051) | 86.1 ± 0.6 (0.049) | 87.1 ± 0.4 (0.051) | flat +1.2 pts |
| 0.10 | **93.0 ± 0.4** (0.103) | 86.6 ± 0.8 (0.104) | 72.5 ± 2.8 (0.105) | 82.7 ± 1.5 (0.099) | 92.5 ± 0.6 (0.105) | 92.5 ± 0.4 (0.100) | flat +0.5 pts |
| 0.15 | **94.3 ± 0.2** (0.154) | 89.9 ± 0.5 (0.154) | 72.1 ± 3.2 (0.157) | 86.8 ± 0.9 (0.146) | 93.4 ± 0.4 (0.157) | 94.1 ± 0.3 (0.149) | flat +0.2 pts |
| 0.30 | 95.2 ± 0.1 (0.279) | 93.1 ± 1.2 (0.279) | 77.3 ± 1.7 (0.270) | 90.9 ± 0.9 (0.305) | 95.3 ± 0.4 (0.283) | **95.5 ± 0.3** (0.312) | tree +0.3 pts (and 12% more bits) |
| 0.50 | 96.3 ± 0.1 (0.528) | **96.4 ± 0.3** (0.528) | 83.4 ± 1.5 (0.510) | 92.1 ± 0.4 (0.470) | 95.7 ± 0.2 (0.510) | 96.0 ± 0.1 (0.482) | flat +0.4 pts |

### Character-level language model, tiny-shakespeare (133,721 params)

A Bengio-style MLP (8 characters of context, 512-unit hidden layer), not a
transformer. Perplexity, lower is better. fp32 gets **5.54**; letter frequencies
alone get 28.2; guessing blindly gets 65.

| target | flat, no seed search | flat, 12-bit seed search | tree, trits only | tree, trit + 2-bit scale | tree, signed 4-bit leaf scale | tree, 4-bit leaf scale + 1 parent level | best tree vs best flat |
|---|---|---|---|---|---|---|---|
| 0.03 | infeasible | infeasible | infeasible | infeasible | infeasible | infeasible | — |
| 0.05 | infeasible | infeasible | infeasible | infeasible | infeasible | infeasible | — |
| 0.10 | **16.68 ± 0.40** (0.100) | 19.63 ± 0.55 (0.100) | 25.07 ± 1.05 (0.101) | 20.22 ± 0.49 (0.099) | 16.81 ± 0.19 (0.101) | 17.17 ± 0.24 (0.099) | flat by 0.13 ppl |
| 0.15 | **13.47 ± 0.22** (0.147) | 17.10 ± 0.60 (0.148) | 23.75 ± 0.71 (0.150) | 18.82 ± 0.62 (0.144) | 14.19 ± 0.40 (0.150) | 14.29 ± 0.18 (0.144) | flat by 0.72 ppl |
| 0.30 | 11.42 ± 0.09 (0.283) | 13.83 ± 0.14 (0.283) | 22.39 ± 1.45 (0.293) | 16.15 ± 0.14 (0.306) | 12.03 ± 0.21 (0.284) | **11.41 ± 0.35** (0.311) | tree by 0.01 ppl (a tie, and 10% more bits) |
| 0.50 | **10.37 ± 0.20** (0.472) | 12.05 ± 0.07 (0.493) | 21.95 ± 0.84 (0.474) | 14.32 ± 0.46 (0.514) | 10.82 ± 0.07 (0.511) | 10.47 ± 0.18 (0.484) | flat by 0.09 ppl |

**0.03 and 0.05 bits/weight are unreachable on this language model.** The 577
fp16 biases alone cost 9,232 bits, which is already 0.069 bits per parameter, and
headers plus a few scales push the floor to about **0.073**. At that floor the
model is a random net with trained biases (perplexity 28.0 in the inherited
subbit whole-tensor ablation): no better than using letter frequencies. Hitting
0.03 would mean also compressing the biases, which this codec, like subbit,
does not do.

### Verdict

**The ternary tree does not beat subbit's flat blocks.** At a matched budget the
best tree (usually a 4-bit leaf scale plus at most one parent trit level) ties
the best flat method or loses by a fraction of a point. The two "tree wins"
(+1.2 pts at 0.03 on MNIST, +0.3 pts at 0.30) sit inside the seed-to-seed noise
or spend slightly more bits. A pure tree of trits, with no per-leaf scale, is
clearly worse. Once you are allowed to tune a scale per block, an extra trit on
the parent does not buy much — the same lesson as in subbit, where searching for
a better seed was a worse use of the bits than spending them on scales.

## Extreme demo: 2 billionths of a byte per weight

`benchmarks/extreme_tree.py` drops the scales entirely. The whole network is
regenerated from a handful of trits: 9 trits pack into 16 bits (two bytes).
Aimed at **2 billionths of a byte per weight**, which is `2e-9 × 8 = 1.6e-8`
bits/weight, that means a network of about `16 / 1.6e-8 = 1e9` weights. We
search the 3^9 = 19,683 possible trit assignments by random restarts plus
one-trit-at-a-time hill climbing, on a few hundred training images, and test
on 1,000 unseen images. The big net is generated in 2 MiB chunks, so a
billion weights never sit in RAM at once.

Hit rate: **1.600 × 10^{-8} bits/weight**, which is **2.000 × 10^{-9} bytes/weight**
— exactly the 2 billionths of a byte we aimed at. 9 trits packed into 16 bits
drive a 999,983,016-weight MLP (784-31228-31228-10 for MNIST, 784-31232-31232-2
for 0-vs-1). Information-theoretic cost is 14.26 bits, or 1.426 × 10^{-8}
bits/weight.

| task | weights | packed bits | bits/weight | bytes/weight | search acc (256 imgs) | **test acc (1,000 imgs)** | chance |
|---|---|---|---|---|---|---|---|
| 10-class MNIST | 999,983,016 | 16 | 1.600e-8 | 2.000e-9 | 17.2% | **13.2%** | 10% |
| trivial 0 vs 1 | 999,986,176 | 16 | 1.600e-8 | 2.000e-9 | 91.0% | **86.3%** | ~53% |

On real 10-digit MNIST this is **essentially chance**. 13.2% on 1,000 images is
about 3 standard errors above 10%, and the winning trit assignment scored 17.2%
on the 256-image search set, then fell back. Sixteen bits cannot encode what
MNIST takes (thousands to tens of thousands of bits, from the tables above).
On the **trivial** task — is it a 0 or a 1, which mostly comes down to how much
ink there is — the same 16 bits work: 86.3%. That is the Shannon limit in
practice: a 16-bit model can hold a 16-bit idea, and not a 10-class classifier.

On the small 235K-weight MNIST MLP, the same no-scale tree, searched the same
way, and compared to subbit's "one integer seed for the whole net":

| setup | stored bits | bits/weight | search acc | test acc |
|---|---|---|---|---|
| tree, 1 trit | 8 (packed) | 3.4e-5 | 13.6% | 14.0% |
| tree, 9 trits | 16 | 6.8e-5 | 20.5% | 19.6% |
| tree, 39 trits | 64 | 2.7e-4 | 19.9% | 17.7% |
| tree, 116 trits | 192 | 8.2e-4 | 24.8% | 22.7% |
| flat, 1 of 256 seeds | 8 | 3.4e-5 | 17.0% | 16.7% |
| flat, 1 of 4,096 seeds | 12 | 5.1e-5 | 20.3% | 19.5% |
| flat, 1 of 65,536 seeds | 16 | 6.8e-5 | 23.6% | 23.2% |

Chance is 10%. A few dozen trits get you into the high teens / low twenties —
the same region as a 12- or 16-bit flat seed, and still far from a usable
classifier. Hill-climbing more trits on 1,000 images overfits slightly (search
acc falls on the test set). Exhaustively trying 65,536 flat seeds (20 minutes
of CPU) does a little better than hill-climbing 9–116 trits, as you'd expect
from the much larger search.

On the trivial 0-vs-1 task the small net is easy: 9 trits reach 85.3% test
accuracy, 38 trits reach 99.3%, and a 16-bit flat seed reaches 98.4%. A
handful of bits is enough when the task only needs a handful of bits.

## Why billionths of a bit cannot hold a real model (the Shannon limit)

Bits per weight is the wrong thing to stare at. What matters is the **total
information the model has to hold**. A tree of *T* trits can pick between at
most 3^T different networks, so it can carry at most `T · log2(3)` bits of what
was learned, however many weights those trits expand into. A billion-weight
network from 9 trits is still a 14-bit model (or 16 bits as packed).

The matched-budget tables put a rough price on that: a decent MNIST classifier
needs thousands to tens of thousands of stored bits in total (93% accuracy at
about 24,000 bits, 88% at about 12,000). A real language model learned vastly
more, so it needs vastly more. Spread across 314B weights that is a fraction of
a bit per weight at best, never billionths. You can make the *ratio* as small
as you like by making the network bigger, but the *total* cannot go below what
the model actually knows. Shannon's source-coding theorem sets that floor, and
no encoding — flat seeds, ternary trees, or anything else — gets past it.

## Use it

```bash
pip install -e ".[bench,test]"
pytest -q
```

The original flat codec is unchanged:

```python
import numpy as np, subbit
w = np.random.randn(256, 256).astype(np.float32)
code = subbit.encode(w, block=64, seed_bits=12, scale_bits=4)
print(code.bits_per_weight(), subbit.relative_error(w, subbit.decode(code)))
```

The tree lives under `subbit.tree` (and the seed-only extreme net under
`subbit.treenet`):

```python
from subbit import tree
code = tree.encode(w, block=64, mode="scale", scale_bits=4, levels=2)
w_hat = tree.decode(code)
print(code.account())          # packed bits, info bits, trits, header
```

For whole models, `tree.compress(model, params, ...)` encodes every weight
matrix, `tree.finetune_scales(...)` tunes scales and biases with the trits
frozen, and `tree.bit_report(...)` gives the exact accounting.

### Reproduce

Datasets are reused from `~/.cache/subbit` (MNIST, 11 MB; tiny-shakespeare, 1 MB)
and are not stored in the repo.

```bash
cd benchmarks
python matched_sweep.py --task mnist     # ~20 min on 8 cores, 5 seeds
python matched_sweep.py --task charlm    # ~20 min
python extreme_tree.py                   # small nets are minutes; the two ~1e9-weight nets took ~5 and ~5 minutes
python summarize.py
```

Raw numbers: `results/matched_mnist.csv`, `results/matched_charlm.csv`,
`results/extreme_tree.json`. The plot is `results/tree_vs_flat.png`.

## Caveats

- Small models only (134K–235K params, plus the seed-only billion-weight net).
  Results at larger trained scale, and on real transformers, are untested.
- Fine-tuning uses the training data. Trits are picked from the weights alone,
  then scales and biases are fitted to data.
- Decoding regenerates random vectors, which is slower than loading weights.
  This is a storage experiment, not a speed one.
- The extreme-demo test accuracies on 1,000 images carry about ±1–1.5 points of
  noise.
- Matched rates can land a few percent off the target (the closest block size
  is used). A couple of the "tree wins" spend slightly more bits than the flat
  baseline at the same nominal target.

## Layout

- `subbit/codec.py`, `subbit/nn.py`, `subbit/data.py` — the original subbit flat
  codec, numpy models, and loaders, kept so the comparison is on equal terms.
- `subbit/tree.py` — the ternary-tree codec, bit accounting, compress / fine-tune.
- `subbit/treenet.py` — a whole MLP streamed from a handful of trits (extreme demo).
- `benchmarks/` — matched-budget sweep, extreme demo, plot and table scripts.
- `tests/test_tree.py` — layout, packing, predict-vs-actual bits, subtree sharing,
  fine-tune, streaming decoder.

This repo's `main` was seeded from [fitzyracing1/subbit](https://github.com/fitzyracing1/subbit)
at commit `0897ba2` (fresh history). The tree work is on a feature branch, opened
as a PR, and is not merged until the owner says yes.
