"""WINPROBE helpers (scripts/dflash_port/winprobe): windows, spans, pooling, metrics and the TopK SAE."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/dflash_port/winprobe"))

import common as C  # noqa: E402
from sae import TopKSAE  # noqa: E402


# ----------------------------------------------------------------------------------------------- rows and windows
def test_select_rows_dedupes_and_separates():
    rng = np.random.default_rng(0)
    rows = []
    for c in C.CATS:
        for j in range(30):
            rows.append({"id": f"{c}-{j:03d}", "category": c, "prompt_token_ids": rng.integers(0, 1000, 5).tolist()})
    rows.append({"id": "zzz-dup", "category": "math", "prompt_token_ids": rows[0]["prompt_token_ids"]})
    df = pd.DataFrame(rows)
    probe, train = C.select_rows(df, per=10, seed=1)
    assert probe.groupby("category").size().to_dict() == {c: 10 for c in C.CATS}
    assert "zzz-dup" not in set(probe.id) | set(train.id)
    pk = {tuple(x) for x in probe.prompt_token_ids}
    assert not pk & {tuple(x) for x in train.prompt_token_ids}
    assert len(probe) + len(train) == len(df) - 1
    p2, _ = C.select_rows(df, per=10, seed=1)
    assert list(p2.id) == list(probe.id)


def test_think_end():
    assert C.think_end([5, 6, C.THINK_END, 7]) == 3
    assert C.think_end([5, 6, 7]) is None


def test_windows_bounds_nesting_and_prev():
    L, t = 5000, 4200
    w = pd.DataFrame(C.make_windows("row-a", L, t))
    for r in w.itertuples():
        assert 0 <= r.start < r.end <= L
        assert r.short == (r.end - r.start < r.k)
    for place in C.PLACES:
        ends = w[w.place == place].end.unique()
        assert len(ends) == 1  # nested: same end for every length
    e = w[(w.place == "end")].set_index("k")
    assert (e.end == L).all() and e.loc[512, "start"] == L - 512
    th = w[(w.place == "think") & (w.k == 1024)].iloc[0]
    assert (th.start, th.end) == (t - 1024, t)
    pv = w[(w.place == "end-prev") & (w.k == 2048)].iloc[0]
    assert (pv.start, pv.end) == (L - 4096, L - 2048)
    r1 = w[w.place == "rand1"].end.iloc[0]
    assert 2048 <= r1 <= L
    again = pd.DataFrame(C.make_windows("row-a", L, t))
    assert again.equals(w)


def test_windows_short_answer_and_no_think():
    w = pd.DataFrame(C.make_windows("row-b", 700, None))
    assert "think" not in set(w.place) and "think-prev" not in set(w.place)
    e2048 = w[(w.place == "end") & (w.k == 2048)].iloc[0]
    assert e2048.start == 0 and e2048.short
    assert w[(w.place == "end-prev") & (w.k == 1024)].empty  # 700 - 1024 <= 0
    assert set(w[w.place == "rand1"].end) == {700}  # lo = min(L, 2048) = L


def test_pair_valid():
    a = {"start": 0, "end": 512, "short": False}
    b = {"start": 512, "end": 1024, "short": False}
    assert C.pair_valid(a, b)
    assert not C.pair_valid(a, {"start": 300, "end": 812, "short": False})
    assert not C.pair_valid(a, {"start": 600, "end": 900, "short": True})
    assert not C.pair_valid(a, None)


def test_window_keys_cover_all_places():
    keys = C.window_keys()
    assert len(keys) == len(C.LENGTHS) * (len(C.PLACES) + len(C.PREV))
    assert len(set(keys)) == len(keys)


# ----------------------------------------------------------------------------------------------- text spans
class ByteTok:
    """Toy byte-level tokenizer: token i = one byte, ids >= 256 are added tokens."""

    added = {300: "<think>", 301: "</think>"}

    def __call__(self, t):
        return self.added[t].encode() if t in self.added else bytes([t])


def test_text_with_offsets_multibyte_and_added():
    tb = ByteTok()
    s = "aé</think>ü!"
    ids = []
    for ch in ["a", "é", "</think>", "ü", "!"]:
        ids += [301] if ch == "</think>" else list(ch.encode())
    text, off = C.text_with_offsets(ids, tb)
    assert text == s
    assert len(off) == len(ids) + 1 and off[-1] == len(s)
    # boundary inside 'é' (2 bytes: ids[1], ids[2]) snaps to the char start
    assert off[2] == 1 and off[3] == 2
    k = ids.index(301)
    assert text[off[k]:off[k + 1]] == "</think>"


def test_tokens_in_span():
    offsets = np.array([[0, 0], [0, 3], [3, 7], [7, 10], [10, 12]])
    special = np.array([1, 0, 0, 0, 0])
    assert C.tokens_in_span(offsets, 3, 10, special).tolist() == [2, 3]
    assert C.tokens_in_span(offsets, 2, 10, special).tolist() == [2, 3]  # straddling token excluded
    assert C.tokens_in_span(offsets, 0, 12, special).tolist() == [1, 2, 3, 4]


# ----------------------------------------------------------------------------------------------- pooling
def test_pool_windows_matches_loop():
    g = torch.Generator().manual_seed(0)
    st = torch.randn(50, 3, 4, generator=g)
    mean, last = C.pool_windows(st, 10, [(0, 5), (20, 40)])
    assert torch.allclose(mean[0], st[10:15].mean(0))
    assert torch.allclose(mean[1], st[30:50].mean(0))
    assert torch.equal(last[0], st[14]) and torch.equal(last[1], st[49])


# ----------------------------------------------------------------------------------------------- metrics
def planted(n_per=50, d=40, sep=3.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.array(C.CATS), n_per)
    means = rng.normal(size=(4, d)) * sep
    X = means[np.repeat(np.arange(4), n_per)] + rng.normal(size=(4 * n_per, d))
    return X, y, means


def test_eta2_and_gram_agree_and_planted():
    X, y, means = planted()
    e = C.eta2(X, y)
    assert e == pytest.approx(C.eta2_gram(X @ X.T, y), rel=1e-9)
    Xn, _, _ = planted(sep=0.0)
    assert C.eta2(Xn, y) < 0.05
    assert e > 0.8
    boots = C.stratified_boot(y, 5)
    assert all(pd.Series(y[b]).value_counts().to_dict() == {c: 50 for c in C.CATS} for b in boots)


def test_nearest_centroid():
    X, y, _ = planted(sep=3.0)
    assert C.nearest_centroid_cv(X, y) > 0.95
    Xn, y2, _ = planted(sep=0.0, seed=1)
    assert C.nearest_centroid_cv(Xn, y2) < 0.45


def test_cos_stats_and_pr():
    X, y, _ = planted(sep=3.0)
    same, diff = C.cos_stats(X, y)
    assert same > diff
    rng = np.random.default_rng(0)
    r = 5
    Z = rng.normal(size=(400, r)) @ np.linalg.qr(rng.normal(size=(60, r)))[0].T
    assert C.participation_ratio(Z, np.repeat(np.array(C.CATS), 100)) == pytest.approx(r, rel=0.15)


def test_retrieval():
    rng = np.random.default_rng(0)
    y = np.repeat(np.array(C.CATS), 50)
    A = rng.normal(size=(200, 30))
    r = C.retrieval(A, A + 0.01 * rng.normal(size=A.shape), y)
    assert r["top1"] == 1.0 and r["n"] == 200 and r["chance"] == pytest.approx(1 / 50)
    r0 = C.retrieval(A, rng.normal(size=A.shape), y)
    assert r0["top1"] < 0.1 and r0["top1_ci"][0] <= r0["top1"] <= r0["top1_ci"][1]


def test_same_row_cos():
    rng = np.random.default_rng(0)
    y = np.repeat(np.array(C.CATS), 50)
    A = rng.normal(size=(200, 30))
    s, d = C.same_row_cos(A, A + 0.1 * rng.normal(size=A.shape), y)
    assert s > 0.95 and abs(d) < 0.05


def test_cka_properties():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 20))
    Q = np.linalg.qr(rng.normal(size=(20, 20)))[0]
    assert C.cka(X, X) == pytest.approx(1.0, abs=1e-9)
    assert C.cka(X, 3.0 * X @ Q) == pytest.approx(1.0, abs=1e-9)
    assert abs(C.cka(X, rng.normal(size=(300, 50)))) < 0.03
    assert 0.2 < C.cka(X, np.hstack([X[:, :10], rng.normal(size=(300, 10))])) < 0.9


def test_standardize_drops_constant_dims():
    X = np.hstack([np.random.default_rng(0).normal(size=(10, 3)), np.ones((10, 1))])
    X[2] = np.nan
    mu, sd, keep = C.standardize_fit([X])
    assert keep.tolist() == [True, True, True, False]
    Z = C.standardize_apply(X[[0, 1, 3]], mu, sd, keep)
    assert Z.shape == (3, 3)


# ----------------------------------------------------------------------------------------------- SAE
def test_sae_topk_and_unit_decoder():
    sae = TopKSAE(16, 64, k=4, seed=0)
    x = torch.randn(32, 16)
    z = sae.encode(x)
    assert ((z > 0).sum(1) <= 4).all() and (z >= 0).all()
    assert torch.allclose(sae.W_dec.norm(dim=0), torch.ones(64), atol=1e-5)
    with torch.no_grad():
        sae.W_dec.mul_(3.0)
    sae.normalize_decoder()
    assert torch.allclose(sae.W_dec.norm(dim=0), torch.ones(64), atol=1e-5)


def test_sae_learns_planted_dictionary():
    torch.manual_seed(0)
    d, m, k = 32, 64, 3
    D = torch.randn(d, m)
    D /= D.norm(dim=0, keepdim=True)

    def batch(n=512):
        idx = torch.stack([torch.randperm(m)[:k] for _ in range(n)])
        z = torch.zeros(n, m).scatter_(1, idx, torch.rand(n, k) + 0.5)
        return z @ D.t()

    sae = TopKSAE(d, m, k=k, dead_after=10_000, seed=1)
    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for _ in range(1500):
        loss, st = sae.loss(batch())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()
    _, st = sae.loss(batch(2048))
    assert st["fvu"] < 0.1


def test_mlp_up_interface_and_learning():
    from sae import MLPUp

    torch.manual_seed(0)
    a, b = MLPUp(16, 32, seed=3), MLPUp(16, 32, seed=3)
    assert torch.equal(a.up.weight, b.up.weight)  # seeded init (the random-init control is reproducible)
    x = torch.randn(64, 16)
    xh, h = a(x)
    assert xh.shape == x.shape and h.shape == (64, 32) and a.m == 32
    opt = torch.optim.Adam(a.parameters(), lr=3e-3)
    first = a.loss(x)[1]["fvu"]
    for _ in range(400):
        loss, st = a.loss(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        a.normalize_decoder()
    assert st["fvu"] < 0.1 < first


def test_retrieval_hits_matches_retrieval():
    rng = np.random.default_rng(1)
    y = np.repeat(np.array(C.CATS), 30)
    A_ = rng.normal(size=(120, 20))
    B_ = A_ + 1.0 * rng.normal(size=A_.shape)
    h = C.retrieval_hits(A_, B_, y)
    assert h.mean() == pytest.approx(C.retrieval(A_, B_, y)["top1"])
