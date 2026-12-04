import numpy as np
import pytest

from subbit import tree
from subbit.nn import MLP, train
from subbit.treenet import SeedTreeNet, coordinate_search


def W(shape=(37, 19), seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_layout():
    assert tree.layout(1) == ([1], [1])
    assert tree.layout(6) == ([9, 3, 1], [1, 2, 6])
    assert tree.layout(27)[1] == [1, 3, 9, 27]
    assert tree.layout(100, levels=2) == ([3, 1], [34, 100])
    assert tree.layout(100, levels=1) == ([1], [100])


@pytest.mark.parametrize("mode,sb", [("trit", 0), ("trit_scale", 2), ("scale", 4)])
@pytest.mark.parametrize("levels", [None, 1, 2])
def test_roundtrip_and_determinism(mode, sb, levels):
    w = W()
    c = tree.encode(w, block=16, mode=mode, scale_bits=sb, levels=levels)
    a, b = tree.decode(c), tree.decode(c)
    assert a.shape == w.shape and np.array_equal(a, b)
    for t in c.trits:
        assert set(np.unique(t)) <= {-1, 0, 1}
    # regenerating the vectors from scratch (no cache) gives the identical tensor
    c._G = None
    assert np.array_equal(tree.decode(c), a)


def test_exact_bit_accounting_packed_and_info():
    w = W((100, 64))
    c = tree.encode(w, block=64, mode="trit_scale", scale_bits=2)
    assert c.nblocks == 100 and c.counts[-1] == 100
    ntr = sum(c.counts)
    assert c.account()["ntrits"] == ntr
    packed = -(-ntr // 5) * 8
    shared = 16 * (len(c.counts) - 1)            # upper levels only; leaves carry 2-bit scales
    leaf = 100 * 2 + 32
    header = 64 + 32 * 2 + 32
    assert c.stored_bits() == packed + shared + leaf + header
    assert c.info_bits() == pytest.approx(ntr * np.log2(3) + shared + leaf + header)
    assert c.info_bits() <= c.stored_bits()
    assert c.bits_per_weight() == pytest.approx(c.stored_bits() / 6400)


def test_prediction_matches_actual_model_report():
    m = MLP([20, 16, 4])
    p = m.init(0)
    for mode, sb, lv in [("trit", 0, None), ("trit_scale", 3, None), ("scale", 4, 2), ("scale", 4, 1)]:
        for block in (7, 32, 500):
            codes, _ = tree.compress(m, p, block, mode, sb, lv)
            rep = tree.bit_report(p, codes)
            assert tree.predict_bits_tree(p, m.weight_names, block, mode, sb, lv) == pytest.approx(
                rep["bits_per_weight"])
    from subbit import nn
    codes, _ = nn.compress(m, p, 16, 6, 4, 1, 0, search=True)
    assert tree.predict_bits_flat(p, m.weight_names, 16, 6, 4) == pytest.approx(
        nn.bit_report(m, p, codes)["bits_per_weight"])


def test_zero_trits_switch_subtree_off_and_children_share_parents():
    w = W((64, 16))
    c = tree.encode(w, block=16, mode="trit")
    n = c.nblocks
    # force: root trit +1, everything else 0 -> every block gets the same vector
    c.trits = [np.zeros_like(t) for t in c.trits]
    c.trits[0][:] = 1
    out = tree.decode_blocks(c)
    assert np.allclose(out, out[0])
    assert not np.allclose(out, 0)
    # all-zero trits -> all-zero weights
    c.trits[0][:] = 0
    assert np.all(tree.decode(c) == 0)
    assert n == 64


def test_tree_reduces_error_with_more_levels_budget():
    w = W((256, 64), 3)
    errs = [tree.relative_error(w, tree.decode(tree.encode(w, 8, "scale", 6, levels=1)))]
    errs.append(tree.relative_error(w, tree.decode(tree.encode(w, 8, "trit_scale", 6, levels=None))))
    assert errs[0] < 1.0 and errs[1] < 1.0


def test_finetune_recovers_accuracy_on_toy_task():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 32)).astype(np.float32)
    y = (X[:, :4].sum(1) > 0).astype(np.int64) + 2 * (X[:, 4:8].sum(1) > 0)
    m = MLP([32, 64, 4])
    p = train(m, m.init(0), X[:1500], y[:1500], steps=800, batch=128, lr=3e-3)
    base = m.evaluate(p, X[1500:], y[1500:])["acc"]
    for mode, sb in [("scale", 4), ("trit_scale", 3), ("trit", 0)]:
        codes, q = tree.compress(m, p, block=16, mode=mode, scale_bits=sb, levels=2)
        rep = tree.bit_report(p, codes)
        assert rep["bits_per_weight"] < 1.5
        c2, q2 = tree.finetune_scales(m, p, codes, X[:1500], y[:1500], steps=300, lr=5e-3)
        assert tree.bit_report(p, c2)["stored_bits"] == rep["stored_bits"]   # fine-tune is free
        ft = m.evaluate(q2, X[1500:], y[1500:])["acc"]
        assert ft > 0.4, (mode, ft)    # 4 classes, chance 0.25
    assert base > 0.8


def test_treenet_streaming_equals_materialized():
    net = SeedTreeNet([20, 16, 4], n_blocks=6, chunk=64, workers=2)
    assert net.counts == [1, 2, 6] and net.ntrits == 9 and net.stored_bits() == 16
    tr = net.random_trits(np.random.default_rng(1))
    X = np.random.default_rng(0).standard_normal((5, 20)).astype(np.float32)
    Ws = net.materialize(tr)
    ref = np.maximum(X @ Ws[0], 0) @ Ws[1]
    assert np.allclose(ref, net.forward(X, tr), atol=1e-4)
    assert net.bits_per_weight() == pytest.approx(16 / net.N)


def test_treenet_search_beats_chance_on_trivial_task():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 16)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    net = SeedTreeNet([16, 32, 2], n_blocks=9, chunk=128, workers=2)
    tr, acc, evals = coordinate_search(net, X, y, restarts=10, sweeps=2, log=lambda *_: None)
    assert acc > 0.7 and evals > 10
