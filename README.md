# subbit

**Neural-network weights stored as random-number seeds, well under 1 bit per weight.**

Normally every weight in a network is stored as a 16- or 32-bit number. subbit stores
almost none of them. It cuts each weight matrix into blocks, and for each block it keeps:

- a **seed**: which one of `K = 2^seed_bits` random vectors to use. The vectors come from
  a fixed random-number generator, so the seed alone is enough to rebuild the vector.
- a **scale**: a few bits (default 4) saying how big that vector should be, and its sign.

To load the model you regenerate every block from its seed and multiply by its scale.
Biases are kept as ordinary fp16 numbers, and they are counted in every number below.

```
bits per weight = (every stored bit: seeds + scales + per-tensor headers + fp16 biases)
                  / (every parameter in the model)
```

That count is exact. The one thing not counted is the decoder program itself (numpy's
PCG64 generator plus this library), the same way a zip file's size doesn't include unzip.

## Results

All runs are CPU-only numpy, about 25 minutes for everything on an 8-core box.
"Fine-tuned" means that after the seeds are chosen, the seeds are frozen and **only the
per-block scales and biases** are tuned for 600 steps on the training set. That doesn't
change the storage cost.

![bits per weight vs quality](results/bits_vs_quality.png)

### MNIST, MLP 784-256-128-10 (235,146 params, fp32 test accuracy 97.86%, chance 10%)

| block | seed bits | scale bits | stages | seeds searched? | **bits / weight** | accuracy, no fine-tune | **accuracy, fine-tuned** |
|---|---|---|---|---|---|---|---|
| fp32 | – | – | – | – | 32 | 97.86% | 97.86% |
| 8 | 12 | 4 | 1 | yes | 2.03 | 96.43% | 97.26% |
| 16 | 12 | 4 | 1 | yes | 1.03 | 84.27% | 97.15% |
| 32 | 16 | 4 | 2 | yes | 1.28 | 93.51% | 97.30% |
| 32 | 12 | 4 | 1 | yes | 0.53 | 55.73% | 96.03% |
| 64 | 16 | 4 | 2 | yes | 0.65 | 78.43% | 96.60% |
| 64 | 16 | 4 | 1 | yes | 0.34 | 40.56% | 94.55% |
| 64 | 12 | 4 | 1 | yes | 0.28 | 17.46% | 90.97% |
| 64 | 8 | 4 | 1 | yes | 0.22 | 12.11% | 92.78% |
| 128 | 12 | 4 | 1 | yes | 0.154 | 12.19% | 90.12% |
| 256 | 12 | 4 | 1 | yes | 0.092 | 8.89% | 84.81% |
| 512 | 15 | 4 | 1 | yes | 0.066 | 9.01% | 80.18% |
| 1024 | 14 | 4 | 1 | yes | 0.047 | 8.15% | 74.44% |
| 4096 | 12 | 4 | 1 | yes | 0.033 | 8.92% | 65.58% |
| 64 | 16 | 1 (sign only) | 1 | yes | 0.29 | 35.28% | 83.13% |
| *ablation:* 16 | – | 4 | 1 | **no** | 0.28 | 12.75% | **94.95%** |
| *ablation:* 64 | – | 4 | 1 | **no** | 0.092 | 9.88% | **91.96%** |
| *ablation:* 256 | – | 4 | 1 | **no** | 0.045 | 8.92% | 85.81% |
| *ablation:* 4096 | – | 4 | 1 | **no** | 0.030 | 8.92% | 75.38% |
| *ablation:* whole tensor | – | 4 | 1 | **no** | 0.029 | 8.92% | 67.10% |

### Tiny character-level language model, tiny-shakespeare (133,721 params)

Next-character perplexity on held-out text (lower is better). fp32 gets **5.54**. Knowing only
how common each letter is gets 28.2, and guessing blindly gets 65.

| block | seed bits | stages | seeds searched? | **bits / weight** | perplexity, no fine-tune | **perplexity, fine-tuned** |
|---|---|---|---|---|---|---|
| fp32 | – | – | – | 32 | 5.54 | 5.54 |
| 8 | 12 | 1 | yes | 2.06 | 10.43 | 7.72 |
| 16 | 16 | 1 | yes | 1.32 | 14.90 | 8.73 |
| 32 | 16 | 2 | yes | 1.32 | 16.01 | 8.61 |
| 16 | 12 | 1 | yes | 1.07 | 22.65 | 9.40 |
| 64 | 16 | 2 | yes | 0.70 | 34.70 | 10.85 |
| 32 | 16 | 1 | yes | 0.70 | 33.09 | 11.29 |
| 64 | 16 | 1 | yes | 0.38 | 49.36 | 13.39 |
| 128 | 16 | 1 | yes | 0.23 | 58.12 | 15.81 |
| 256 | 16 | 1 | yes | 0.15 | 60.98 | 17.86 |
| 1024 | 14 | 1 | yes | 0.091 | 61.04 | 20.73 |
| *ablation:* 16 | – | 1 | **no** | 0.32 | 61.21 | **11.36** |
| *ablation:* 64 | – | 1 | **no** | 0.136 | 61.07 | 14.21 |
| *ablation:* 1024 | – | 1 | **no** | 0.077 | 61.02 | 20.46 |
| *ablation:* whole tensor | – | 1 | **no** | 0.073 | 61.01 | 28.00 |

The language model is a small Bengio-style MLP (8 characters of context, then a 512-unit
hidden layer), not a transformer. A tiny transformer or a GPT-2 layer would need torch and a
large download, and this box was short on disk.

### What the tables say

1. **Well under 1 bit per weight works.** The MNIST MLP keeps 96% accuracy at 0.53 bits
   per weight (60x smaller than fp32), 91–95% at about 0.3, and 90% at 0.15. The language
   model is more fragile: under 1 bit its perplexity roughly doubles or worse.
2. **The scales do most of the work.** Without fine-tuning, anything under about 0.5 bits
   per weight is close to useless. Tuning just the scales and biases brings it back.
3. **An honest surprise: searching for good seeds isn't the best use of the bits.** In the
   ablation rows, block *i* just uses random vector *i*, with no search and no seed bits, and
   every bit goes to more scales instead. At the same storage, that wins on both tasks
   (94.95% vs 90.97% at 0.28 bits, and 91.96% vs 84.81% at 0.09 bits). Seed search does
   make the untuned weights much closer to the originals (see "no fine-tune"), but once
   you're allowed to tune, extra free scales help more than a better pick of random vector.
   This matches research on training networks inside a random subspace.
4. **Lowest point that's still clearly better than chance with a usable model:** about
   **0.03 bits per weight → 66–75% on MNIST** (chance 10%). At that point most of the
   remaining bits are the 266 fp16 biases (4,256 of the 6,892 bits). It's essentially a
   random network whose biases and a few scales were trained.

## The extreme demo: toward billionths of a bit

`benchmarks/extreme.py` drops even the scales. **Every weight in the network comes from
one seed**, and the only thing stored is which seed. We try every seed, keep the one that
does best on 1,000 training images (500 for the big net), and test it on unseen images.

| what | weights | stored bits | **bits / weight** | test accuracy | chance |
|---|---|---|---|---|---|
| MNIST MLP, 1 seed out of 4 | 234,752 | 2 | 8.5e-6 | 13.9% | 10% |
| MNIST MLP, 1 seed out of 4,096 | 234,752 | 12 | 5.1e-5 | 19.5% | 10% |
| MNIST MLP, 1 seed out of 16,384 | 234,752 | 14 | 6.0e-5 | 19.5% (same seed won) | 10% |
| **501M-weight MLP (784-22000-22000-10), 1 seed out of 16** | 501,468,000 | 4 | **8.0e-9** | **12.3%** (1,000 images) | 10% |
| *trivial task* (0 vs 1), MLP 784-256-2, 1 seed out of 4,096 | 201,216 | 12 | 6.0e-5 | **97.6%** | 53.7% |
| *trivial task* (0 vs 1), **501M-weight MLP, 1 seed out of 16** | 501,292,000 | 4 | **8.0e-9** | **69.4%** (1,000 images) | ~53% |

So yes, we built **8 billionths of a bit per weight**: a half-billion-weight network
stored in 4 bits. And it breaks exactly where information theory says it should:

- On real 10-digit MNIST it's at **chance**. 12.3% on 1,000 images is within about 2.5
  standard errors of 10%, and the winning seed scored 15.8% during the search, then fell
  back on new images. Picking 1 of 16 random networks can't encode what MNIST takes.
- On a **trivial task** (is it a 0 or a 1, which mostly comes down to how much ink there
  is), it works: 69% from 4 bits for 501M weights, and 97.6% from 12 bits for a 200K-weight
  net. A trivial task needs only a few bits of information, and a lucky seed can supply them.

## Why you can't get billionths of a bit for a real model (the Shannon limit)

Bits per weight is the wrong thing to stare at. What matters is the **total information the
model has to hold**. A seed with *S* bits can only pick between 2^S different networks, so
it can carry at most *S* bits of what was learned, however many weights it expands into. A
500M-weight network from a 4-bit seed is still a 4-bit model.

Our numbers put a rough price on that: a decent MNIST classifier needs thousands to tens of
thousands of stored bits in total (92% accuracy at about 21,500 bits, 75% at about 7,100). A real language model like
Grok-1 learned vastly more, so it needs vastly more. Spread across 314B weights, that's a
fraction of a bit per weight at best, never billionths. You can make the *ratio* as small as
you like by making the network bigger, but the *total* can't go below what the model actually
knows. Shannon's source-coding theorem sets that floor, and no encoding gets past it.

## Idea: a sub-bit draft model for grok-1-stopsigns

[fitzyracing1/grok-1-stopsigns](https://github.com/fitzyracing1/grok-1-stopsigns) has a
small draft model write tokens and the full model check them at "stop signs". With greedy
checking the output is **identical** to the big model running alone, however bad the drafter
is. A bad drafter only means more rejected drafts and less speed-up.

A sub-bit, seed-coded drafter fits that well: tiny to store and ship, and it can't hurt the
answer because the big model has the final word. That hasn't been tested, and the numbers
above suggest a sub-bit drafter would be weak (perplexity roughly doubles), so expect a low
acceptance rate unless it sits around 1 bit per weight or uses several stages.

## Use it

```bash
pip install -e ".[bench,test]"
pytest -q
```

```python
import numpy as np
import subbit

w = np.random.randn(256, 256).astype(np.float32)
code = subbit.encode(w, block=64, seed_bits=12, scale_bits=4)  # 0.25 bits/weight + header
w_hat = subbit.decode(code)                                   # regenerated from seeds
print(code.bits_per_weight(), subbit.relative_error(w, w_hat))
# ~0.25 bits/weight, ~0.89 relative error: pure noise has nothing to compress.
# On trained weights, tuning the scales afterwards is what recovers accuracy.
```

For whole models, `subbit.nn.compress(model, params, ...)` encodes every weight matrix,
`subbit.nn.finetune_scales(...)` tunes scales and biases with the seeds frozen, and
`subbit.nn.bit_report(...)` gives the exact accounting.

### Reproduce

```bash
cd benchmarks
python mnist_sweep.py     # downloads MNIST (11 MB) to ~/.cache/subbit, falls back to sklearn digits
python charlm_sweep.py    # downloads tiny-shakespeare (1 MB)
python extreme.py         # ~7 min; the 501M-weight nets are generated in chunks, peak RAM under 1 GB
python plot.py && python table.py
```

Raw numbers are in `results/*.csv` and `results/extreme.json`.

## Caveats

- Small models only (135K–235K params, plus the seed-only 501M net). Results at larger
  scale, and on real transformers, are untested.
- Fine-tuning uses the training data. The seeds are picked from the weights alone, but the
  scales and biases are then fitted to data.
- Decoding regenerates random vectors, which is slower than loading weights. This is a
  storage experiment, not a speed one.
- The extreme-demo test accuracies on 1,000 images carry about ±1–1.5 points of noise.

## How it works (one paragraph)

`encode` flattens a tensor into blocks of `block` weights. For stage *m* it draws a fixed
`K × block` Gaussian matrix from `PCG64([base_seed, m, block])`. Row *c* is candidate *c*,
so a seed is just a row index. For each block it picks the row with the largest |cosine|
to the block and sets the least-squares scale, then quantizes all the scales of the tensor
onto a `2^scale_bits` symmetric grid. With `stages > 1` it repeats on what's left over.
`decode` regenerates the rows and adds them up. See `subbit/codec.py`.

MIT licensed.
