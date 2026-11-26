"""BACKBONES analysis maths (dynamism, knockouts, probes helpers) against explicit dense computations."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
for sub in ("scripts/dflash_port/backbones", "scripts/dflash_port/gendiag", "scripts/dflash_port"):
    sys.path.insert(0, str(ROOT / sub))

import dynamism  # noqa: E402
import knockouts  # noqa: E402
import probes  # noqa: E402

from speculators.generator.offline_eval import gram  # noqa: E402


def factors(n=12, seed=0, shared=0.0):
    g = torch.Generator().manual_seed(seed)
    base = {k: (torch.randn(3, 5, generator=g), torch.randn(4, 3, generator=g)) for k in ("l0_q", "l0_v", "l1_q", "l1_v")}
    out = []
    for _ in range(n):
        out.append({k: (shared * a + torch.randn(3, 5, generator=g), shared * b + torch.randn(4, 3, generator=g))
                    for k, (a, b) in base.items()})
    return out


LAYOUT = {"l0_q": ("q", 0), "l0_v": ("v", 0), "l1_q": ("q", 1), "l1_v": ("v", 1)}
SCALES = {k: 0.5 for k in LAYOUT}


def dense(fs, keys):
    return torch.stack([torch.cat([(SCALES[k] * f[k][1] @ f[k][0]).flatten() for k in keys]) for f in fs]).double()


def test_gram_stats_match_dense_definitions():
    fs = factors(shared=1.5)
    labels = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    keys = list(LAYOUT)
    g = sum(gram([f[k] for f in fs], SCALES[k]) for k in keys)
    stats = dynamism.gram_stats(g, labels, spectrum=5)
    x = dense(fs, keys)
    mean = x.mean(0)
    dev = x - mean
    torch.testing.assert_close(torch.tensor(stats["norm_mean"], dtype=torch.float64), mean.norm(), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(torch.tensor(stats["rho"], dtype=torch.float64), dev.norm(dim=1).mean() / mean.norm(), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(
        torch.tensor(stats["dynamic_share"], dtype=torch.float64), dev.pow(2).sum(1).mean() / mean.pow(2).sum(), rtol=1e-6, atol=1e-9
    )
    between = sum(4 * (x[i:i + 4].mean(0) - mean).pow(2).sum() for i in (0, 4, 8))
    torch.testing.assert_close(torch.tensor(stats["eta2"], dtype=torch.float64), between / dev.pow(2).sum(), rtol=1e-6, atol=1e-9)
    s = torch.linalg.svdvals(dev) ** 2
    p = s / s.sum()
    torch.testing.assert_close(torch.tensor(stats["erank"], dtype=torch.float64), torch.exp(-(p * p.log()).sum()), rtol=1e-5, atol=1e-6)
    assert stats["k90"] == int((torch.cumsum(p, 0) < 0.9).sum()) + 1
    assert len(stats["explained"]) == 5 and abs(stats["explained"][-1] - float(p[:5].sum())) < 1e-6


def test_static_lora_has_zero_dynamism_and_routing_is_eta2_one():
    same = factors(1)[0]
    stats = dynamism.gram_stats(sum(gram([same[k]] * 6, SCALES[k]) for k in LAYOUT), ["a"] * 3 + ["b"] * 3)
    assert stats["rho"] < 1e-6 and stats["dynamic_share"] < 1e-10 and stats["k90"] == 0
    a, b = factors(2, seed=3)
    routed = [a] * 3 + [b] * 3
    stats = dynamism.gram_stats(sum(gram([f[k] for f in routed], SCALES[k]) for k in LAYOUT), ["a"] * 3 + ["b"] * 3)
    assert abs(stats["eta2"] - 1) < 1e-9 and stats["k90"] == 1


def test_analyse_factors_groups_by_type_and_layer():
    fs = factors()
    labels = ["a", "b"] * 6
    result = dynamism.analyse_factors(fs, labels, SCALES, LAYOUT, None, spectrum=3)
    assert set(result["modules"]) == set(LAYOUT) and set(result["types"]) == {"q", "v"} and set(result["layers"]) == {"0", "1"}
    x = dense(fs, ["l0_q", "l1_q"])
    torch.testing.assert_close(torch.tensor(result["types"]["q"]["norm_mean"], dtype=torch.float64), x.mean(0).norm(), rtol=1e-6, atol=1e-9)
    assert len(result["pooled"]["explained"]) == 3


def test_first_per_subset_keeps_order():
    rows = [("m-0", 1), ("m-0", 2), ("c-0", 3), ("m-0", 4), ("c-0", 5), ("c-0", 6)]
    assert dynamism.first_per_subset(rows, 2) == [("m-0", 1), ("m-0", 2), ("c-0", 3), ("c-0", 5)]


def test_knockout_dense_pairs_and_means_are_exact():
    fs = factors(5)
    mean = knockouts.mean_dense(fs, SCALES, "cpu")
    for k in LAYOUT:
        want = sum(SCALES[k] * f[k][1] @ f[k][0] for f in fs) / 5
        torch.testing.assert_close(mean[k], want)
        a, b = knockouts.dense_pair(mean[k], SCALES[k])
        torch.testing.assert_close(SCALES[k] * b @ a, want)
    own = fs[0]
    replaced = knockouts.variant_factors(own, {"l0_q", "l1_q"}, {k: ("X", k) for k in LAYOUT})
    assert replaced["l0_q"] == ("X", "l0_q") and replaced["l0_v"] is own["l0_v"]
    assert knockouts.module_types(LAYOUT) == ["q", "v"]


def test_probe_helpers():
    w = torch.randn(6, 4, 3)
    s = probes.spectrum(w)
    full = torch.linalg.svdvals(w.reshape(6, -1))
    assert abs(s["max"] - float(full[0])) < 1e-5 and 1 <= s["erank"] <= 6

    class Gen:
        token_keys = ["a", "b", "c"]
        rank = 2

    assert probes.key_groups(Gen()).tolist() == [0, 0, 1, 1, 2, 2]
