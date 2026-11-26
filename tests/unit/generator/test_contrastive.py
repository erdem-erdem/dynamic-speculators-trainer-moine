"""BACKBONES (2026-11-26): cross-apply contrastive hinge in train_update (PLAN §4)."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from speculators.generator import campaign, campaign_train
from speculators.generator.campaign_train import Contrastive, contrastive_partners
from tests.unit.generator.test_campaign import build_tiny_campaign


def test_partners_have_no_fixed_points_are_seeded_and_uniform():
    for count in (2, 3, 18):
        for seed in range(50):
            partners = contrastive_partners(count, seed)
            assert len(partners) == count
            assert all(j != i and 0 <= j < count for i, j in enumerate(partners))
    assert contrastive_partners(18, 7) == contrastive_partners(18, 7)
    assert contrastive_partners(18, 7) != contrastive_partners(18, 8)
    # Uniform over the other 17 episodes (not a derangement: partners may repeat).
    hits = torch.zeros(18)
    for seed in range(4000):
        hits[contrastive_partners(18, seed)[0]] += 1
    assert hits[0] == 0
    assert (hits[1:] / 4000 - 1 / 17).abs().max() < 0.015
    with pytest.raises(ValueError, match="at least 2"):
        contrastive_partners(1, 0)


class ToyRuntime:
    """loss(batch, leaves) = mean((B @ A - target)^2) over the batch's target."""

    def forward(self, batch, leaves):
        a, b = leaves["k"]
        return None, (b @ a - batch["target"]).pow(2).mean(), None


def toy(weight=0.1, margin=0.05, count=4, same=None):
    cfg = SimpleNamespace(
        seed=3,
        optimization=SimpleNamespace(
            contrastive_weight=weight, contrastive_margin=margin, contrastive_microbatches=1
        ),
    )
    subsets = same or [f"d{i % 2}-00000" for i in range(count)]
    episodes = [{"subset": s, "indices": [i]} for i, s in enumerate(subsets)]
    return Contrastive.create(cfg, episodes, update=5, batched=True), episodes


def leaves(values):
    a = torch.stack([torch.eye(2)] * len(values)).requires_grad_(True)
    b = torch.stack(values).requires_grad_(True)
    return {"k": (a, b)}


def batch(target):
    return {"target": target, "loss_mask": torch.ones(3)}


TIMERS = SimpleNamespace(measure=lambda _name: nullcontext())


def test_zero_weight_and_serial_path():
    cfg = SimpleNamespace(seed=0, optimization=SimpleNamespace(contrastive_weight=0.0))
    assert Contrastive.create(cfg, [], 0, batched=False) is None  # lambda = 0: the old code path
    with pytest.raises(ValueError, match="generator_batching"):
        toy()[0].create(
            SimpleNamespace(seed=0, optimization=SimpleNamespace(contrastive_weight=0.1)), [], 0, batched=False
        )


def test_hinge_is_zero_once_the_gap_reaches_the_margin():
    con, _ = toy()
    targets = [torch.full((2, 2), float(i)) for i in range(4)]  # each own LoRA fits its rows exactly
    lv = leaves([t.clone() for t in targets])
    for i in range(4):
        con.keep(batch(targets[i]))
        con.episode(ToyRuntime(), i, lv, TIMERS)
    m = con.metrics()
    assert m["train/contrastive_loss"] == 0 and m["train/contrastive_active_frac"] == 0
    assert m["train/contrastive_gap"] > 0
    assert lv["k"][1].grad is None  # no backward when the hinge is inactive


def test_active_hinge_sends_gradient_to_both_loras():
    con, _ = toy(weight=0.1, margin=0.5)
    same = torch.ones(2, 2)
    lv = leaves([same.clone() for _ in range(4)])  # identical LoRAs: gap 0 < margin
    targets = [torch.full((2, 2), 2.0 + i) for i in range(4)]
    con.keep(batch(targets[0]))
    con.episode(ToyRuntime(), 0, lv, TIMERS)
    j = con.partners[0]
    grad = lv["k"][1].grad
    assert con.terms[0] > 0
    assert grad[0].abs().sum() > 0 and grad[j].abs().sum() > 0
    others = [k for k in range(4) if k not in (0, j)]
    assert all(grad[k].abs().sum() == 0 for k in others)
    # The gradient is exactly lambda / E * d relu(mu * L_own.detach() - (L_cross - L_own)).
    a, b = torch.eye(2), torch.ones(2, 2).requires_grad_(True)
    own = (b @ a - targets[0]).pow(2).mean()
    expected = torch.autograd.grad(0.1 / 4 * own, b)[0]  # d(+L_own) on theta_i
    torch.testing.assert_close(grad[0], expected)
    torch.testing.assert_close(grad[j], -expected)  # d(-L_cross) on theta_j (same LoRA, same rows)


def test_metrics_split_gaps_by_domain_and_log_the_same_share():
    con, episodes = toy(count=6, same=["math-00000", "math-00001", "code-00000", "code-00002", "chat-00000", "math-00003"])
    lv = leaves([torch.full((2, 2), float(i)) for i in range(6)])
    for i in range(6):
        con.keep(batch(torch.full((2, 2), float(i))))
        con.episode(ToyRuntime(), i, lv, TIMERS)
    m = con.metrics()
    domains = [e["subset"].rsplit("-", 1)[0] for e in episodes]
    same = [domains[i] == domains[con.partners[i]] for i in range(6)]
    assert m["train/contrastive_same_share"] == sum(same) / 6
    gaps = con.gaps
    if any(same):
        assert m["train/contrastive_gap_same"] == pytest.approx(
            sum(g for g, s in zip(gaps, same) if s) / sum(same)
        )
    assert m["train/contrastive_gap_cross"] == pytest.approx(
        sum(g for g, s in zip(gaps, same) if not s) / (6 - sum(same))
    )


# ------------------------------------------------- production training path


def tiny_cfg(tmp_path, monkeypatch, weight, batching=True):
    cfg, _ = build_tiny_campaign(tmp_path, monkeypatch, "dflash", [])
    opt = cfg.optimization.model_copy(update={"contrastive_weight": weight})
    return cfg.model_copy(update={"optimization": opt, "generator_batching": batching})


def capture_metrics(monkeypatch):
    seen = []
    original = campaign_train.train_update

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    monkeypatch.setattr(campaign_train, "train_update", spy)
    return seen


def test_zero_weight_reproduces_the_old_training_exactly(tmp_path, monkeypatch):
    """lambda = 0 (explicit) equals the code path without the contrastive term:
    identical identity, metrics, and trained weights."""
    seen = capture_metrics(monkeypatch)
    cfg = tiny_cfg(tmp_path / "a", monkeypatch, 0.0)
    first = campaign.run_one(cfg, campaign.jobs(cfg)[0])
    old = seen[:]
    seen.clear()
    monkeypatch.setattr(Contrastive, "create", classmethod(lambda *a, **k: None))
    cfg = tiny_cfg(tmp_path / "b", monkeypatch, 0.0)
    second = campaign.run_one(cfg, campaign.jobs(cfg)[0])
    assert "contrastive_weight" not in cfg.optimization.model_dump()
    a = torch.load(first["checkpoint_path"], weights_only=False)["model"]
    b = torch.load(second["checkpoint_path"], weights_only=False)["model"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert old and not any(k.startswith("train/contrastive") for m in old for k in m)
    drop = ("seconds", "_ms_", "fraction", "bytes", "rss")  # host-side timing and memory counters
    for x, y in zip(old, seen, strict=True):
        assert {k: v for k, v in x.items() if not any(d in k for d in drop)} == {
            k: v for k, v in y.items() if not any(d in k for d in drop)
        }


def test_contrastive_training_runs_and_logs(tmp_path, monkeypatch):
    seen = capture_metrics(monkeypatch)
    cfg = tiny_cfg(tmp_path, monkeypatch, 0.1)
    assert cfg.optimization.model_dump()["contrastive_weight"] == 0.1
    result = campaign.run_one(cfg, campaign.jobs(cfg)[0])
    assert result["history"]
    keys = {"train/contrastive_loss", "train/contrastive_gap", "train/contrastive_active_frac",
            "train/contrastive_same_share", "train/contrastive_forward_seconds"}
    assert seen and all(keys <= set(m) for m in seen)
    assert all(0 <= m["train/contrastive_same_share"] <= 1 for m in seen)
    assert any("train/contrastive_gap_cross" in m for m in seen)


def test_contrastive_on_the_serial_path_raises(tmp_path, monkeypatch):
    cfg = tiny_cfg(tmp_path, monkeypatch, 0.1, batching=False)
    with pytest.raises(ValueError, match="generator_batching"):
        campaign.run_one(cfg, campaign.jobs(cfg)[0])
