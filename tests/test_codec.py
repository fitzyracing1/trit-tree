import numpy as np
import pytest

from subbit import encode, decode, relative_error, quantize_alpha, dequantize_alpha, codebook
from subbit.nn import MLP, train, compress, bit_report, finetune_scales


def test_roundtrip_shape_and_determinism():
    w = np.random.default_rng(0).standard_normal((37, 19)).astype(np.float32)
    c = encode(w, block=16, seed_bits=8, scale_bits=4)
    a, b = decode(c), decode(c)
    assert a.shape == w.shape
    assert np.array_equal(a, b)


def test_codebook_regenerates_identically():
    a, _ = codebook(7, 0, 32, 10)
    from subbit.codec import _codebook_cached
    _codebook_cached.cache_clear()
    b, _ = codebook(7, 0, 32, 10)
    assert np.array_equal(a, b)


def test_exact_bit_accounting():
    w = np.zeros((100, 64), np.float32) + 1
    c = encode(w, block=64, seed_bits=12, scale_bits=4, stages=2)
    assert c.nblocks == 100
    assert c.payload_bits() == 2 * 100 * (12 + 4)
    assert c.header_bits() == 64 + 32 * 2 + 32 * 2 + 32
    assert c.bits_per_weight() == pytest.approx(c.stored_bits() / 6400)
    assert c.bits_per_weight() < 1.0


def test_unsearched_ablation_costs_no_seed_bits():
    w = np.random.default_rng(1).standard_normal(1024).astype(np.float32)
    c = encode(w, block=64, seed_bits=12, scale_bits=4, search=False)
    assert c.payload_bits() == 16 * 4


def test_more_seeds_and_stages_reduce_error():
    w = np.random.default_rng(2).standard_normal(8192).astype(np.float32)
    e = [relative_error(w, decode(encode(w, 32, sb, 6))) for sb in (2, 8, 12)]
    assert e[0] > e[1] > e[2]
    e1 = relative_error(w, decode(encode(w, 32, 10, 6, stages=1)))
    e3 = relative_error(w, decode(encode(w, 32, 10, 6, stages=3)))
    assert e3 < e1
    # search beats picking candidates blindly
    eb = relative_error(w, decode(encode(w, 32, 10, 6, search=False)))
    assert e1 < eb


def test_block_of_one_with_many_bits_is_near_exact():
    w = np.random.default_rng(3).standard_normal(500).astype(np.float32)
    assert relative_error(w, decode(encode(w, 1, 2, 12))) < 0.01


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_scale_quantization_roundtrip(bits):
    a = np.linspace(-2, 3, 101).astype(np.float32)
    q, amax = quantize_alpha(a, bits)
    d = dequantize_alpha(q, amax, bits)
    assert q.min() >= 0 and q.max() < 2 ** bits
    assert np.all(np.sign(d) == np.where(a >= 0, 1, -1)) or bits > 1


def test_finetune_recovers_accuracy_on_toy_task():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 32)).astype(np.float32)
    y = (X[:, :4].sum(1) > 0).astype(np.int64) + 2 * (X[:, 4:8].sum(1) > 0)
    m = MLP([32, 64, 4])
    p = train(m, m.init(0), X[:1500], y[:1500], steps=800, batch=128, lr=3e-3)
    base = m.evaluate(p, X[1500:], y[1500:])["acc"]
    codes, q = compress(m, p, block=32, seed_bits=10, scale_bits=4)
    rep = bit_report(m, p, codes)
    assert rep["bits_per_weight_matrices_only"] < 0.7
    _, q2 = finetune_scales(m, p, codes, X[:1500], y[:1500], steps=300, lr=5e-3)
    ft = m.evaluate(q2, X[1500:], y[1500:])["acc"]
    assert base > 0.8
    assert ft > 0.5  # 4 classes, chance = 0.25
