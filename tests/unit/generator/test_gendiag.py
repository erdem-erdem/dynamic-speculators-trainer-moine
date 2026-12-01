"""GENDIAG (2026-11-16): training-time diagnostics observe without changing
training; the context-free twin ignores its input."""

import json

import pytest
import torch

from speculators.generator import campaign
from speculators.generator.config import Architecture
from speculators.generator.diagnostics import group_of, spread_stats
from speculators.generator.model import LoRAGenerator
from tests.unit.generator.test_campaign import build_tiny_campaign

SHAPES = {"l0_q": (8, 8), "l1_q": (8, 8), "l0_v": (8, 4), "l1_v": (8, 4)}
LAYOUT = {"l0_q": ("q", 0), "l1_q": ("q", 1), "l0_v": ("v", 0), "l1_v": ("v", 1)}
ARCH = dict(encoder_hidden=8, example_dim=4, condition_dim=4, descriptor_dim=2, decoder_width=8)


def _generator(sharing, mode="prompt"):
    torch.manual_seed(0)
    return LoRAGenerator(
        6, SHAPES, 2, Architecture(**ARCH, input_mode=mode), 8,
        layout=LAYOUT, head_sharing=sharing,
    )


@pytest.mark.parametrize("sharing", ["per_module", "per_type", "per_type_bias"])
def test_every_parameter_has_a_group(sharing):
    for name, _ in _generator(sharing).named_parameters():
        group_of(name)


def test_input_mode_default_is_omitted_from_the_identity():
    assert "input_mode" not in Architecture().model_dump(mode="json")
    assert Architecture(input_mode="constant").model_dump(mode="json")["input_mode"] == "constant"


def test_constant_input_twin_ignores_the_summary():
    gen = _generator("per_module", "constant")
    for p in gen.parameters():  # make the heads non-zero so ΔW depends on z
        torch.nn.init.normal_(p, std=0.3)
    one = gen(torch.randn(1, 6), torch.tensor([5]))
    two = gen(torch.randn(1, 6) * 9, torch.tensor([300]))
    for key in one:
        assert torch.equal(one[key][0], two[key][0])
        assert torch.equal(one[key][1], two[key][1])
    real = _generator("per_module")
    for p in real.parameters():
        torch.nn.init.normal_(p, std=0.3)
    a = real(torch.randn(1, 6), torch.tensor([5]))
    b = real(torch.randn(1, 6) * 9, torch.tensor([300]))
    assert not torch.equal(a["l0_q"][0], b["l0_q"][0])


def test_spread_stats_constant_rows_have_zero_spread():
    x = torch.ones(6, 5)
    stats = spread_stats(x + 1e-12 * torch.randn(6, 5), list("aabbcc"))
    assert stats["spread"] < 1e-20
    assert stats["cos_mean"] > 0.999999


def _checkpoint(result):
    return torch.load(result["checkpoint_path"], weights_only=False)["model"]


def test_diagnostics_do_not_change_training(tmp_path, monkeypatch):
    """Same checkpoint tensors and history with and without GENDIAG."""
    results = {}
    for mode in ("plain", "diag"):
        root = tmp_path / mode
        root.mkdir()
        if mode == "diag":
            monkeypatch.setenv("GENDIAG_DIR", str(root / "gendiag"))
            monkeypatch.setenv("GENDIAG_INTERVAL", "1")
            monkeypatch.setenv("GENDIAG_SNAPSHOTS", "1")
            monkeypatch.setenv("GENDIAG_PROBE_PER_CATEGORY", "2")
        else:
            monkeypatch.delenv("GENDIAG_DIR", raising=False)
        cfg, _ = build_tiny_campaign(root, monkeypatch, "dflash", [])
        job = campaign.jobs(cfg)[0]
        assert job["arm"] != "fresh_lora"
        results[mode] = campaign.run_one(cfg, job)
    plain, diag = (_checkpoint(results[m]) for m in ("plain", "diag"))
    assert plain.keys() == diag.keys()
    for key in plain:
        assert torch.equal(plain[key], diag[key]), key
    assert [h["score"] for h in results["plain"]["history"]] == [
        h["score"] for h in results["diag"]["history"]
    ]
    lines = [
        json.loads(x)
        for x in (tmp_path / "diag/gendiag/diag.jsonl").read_text().splitlines()
    ]
    assert lines[0]["kind"] == "meta"
    steps = [x for x in lines if x["kind"] == "step"]
    assert steps and steps[0]["update"] == 1
    first = steps[0]
    assert {"grad", "step", "init", "probe", "zgrad"} <= set(first)
    assert "headB_w" in first["grad"] and first["grad"]["headB_w"]["sumsq"] > 0
    # Zero-initialised head weights: no gradient reaches the trunk at step 1.
    assert first["grad"]["enc1"]["sumsq"] == 0
    assert {"summary", "z", "dW", "headA"} <= set(first["probe"]["val"])
    assert (tmp_path / "diag/gendiag/snapshots/u00001.pt").is_file()


def test_centred_heads_put_the_shared_part_in_the_biases():
    torch.manual_seed(0)
    gen = LoRAGenerator(
        6, SHAPES, 2, Architecture(**ARCH, head_centering=True), 8,
        layout=LAYOUT, head_sharing="per_module",
    )
    for name, p in gen.named_parameters():
        torch.nn.init.normal_(p, std=0.3)
    contexts = [(torch.randn(1, 6), torch.tensor([3 + i])) for i in range(5)]
    gen.train()
    out = gen.forward_cohorts(contexts)
    # Training: the head weights see centred inputs, so the batch mean of
    # every factor equals the head bias exactly.
    for key, (a, b) in out.items():
        head = gen.heads[key]
        assert torch.allclose(a.reshape(5, -1).mean(0), head["A"].bias, atol=1e-5)
        assert torch.allclose(b.reshape(5, -1).mean(0), head["B"].bias, atol=1e-5)
    assert int(gen.decoded_batches) == 1
    # Evaluation centres with the running mean (= this batch's mean after one
    # batch, cumulative average): the same factors.
    gen.eval()
    again = gen.forward_cohorts(contexts)
    for key in out:
        assert torch.allclose(out[key][0], again[key][0], atol=1e-5)
    assert "decoded_mean__l0_q" in gen.state_dict()
    assert "head_centering" not in Architecture().model_dump(mode="json")


def test_core_probe_grams_match_explicit_factors():
    """amb_rank (2026-12-01): r×r Grams equal the per-row factor computation."""
    from speculators.generator.diagnostics import core_probe_grams, spread_from_gram
    from speculators.generator.offline_eval import gram

    torch.manual_seed(0)
    n, r = 5, 3
    shapes = {"q": (7, 6), "v": (7, 2)}  # name: (in, out)
    core_m = {k: torch.eye(r) + 0.3 * torch.randn(n, r, r) for k in shapes}
    core_a = {k: torch.randn(r, i) for k, (i, _) in shapes.items()}
    core_b = {k: torch.randn(o, r) for k, (_, o) in shapes.items()}
    scales = {"q": 2.0, "v": 0.5}
    grams = core_probe_grams(core_m, core_a, core_b, scales)
    labels = ["a", "a", "b", "b", "b"]
    explicit_dw = sum(
        gram([(core_a[k], core_b[k] @ core_m[k][i]) for i in range(n)], scales[k]) for k in shapes
    )
    torch.testing.assert_close(grams["dW"], explicit_dw, rtol=1e-6, atol=1e-6)
    b_rows = torch.cat([(core_b[k] @ core_m[k]).reshape(n, -1) for k in shapes], 1).double()
    torch.testing.assert_close(grams["B"], b_rows @ b_rows.T, rtol=1e-6, atol=1e-6)
    a_rows = torch.cat([core_a[k].expand(n, -1, -1).reshape(n, -1) for k in shapes], 1).double()
    torch.testing.assert_close(grams["A"], a_rows @ a_rows.T, rtol=1e-6, atol=1e-6)
    m_rows = torch.cat([core_m[k].reshape(n, -1) for k in shapes], 1).double()
    assert spread_from_gram(grams["M"], labels) == pytest.approx(spread_stats(m_rows, labels), rel=1e-5)


def test_trajectory_windows_observe_without_changing_training(tmp_path, monkeypatch):
    """GENDIAG_TRAJECTORY=1: per-update windows; checkpoint and history unchanged."""
    results = {}
    for mode in ("plain", "traj"):
        root = tmp_path / mode
        root.mkdir()
        if mode == "traj":
            monkeypatch.setenv("GENDIAG_DIR", str(root / "gendiag"))
            monkeypatch.setenv("GENDIAG_INTERVAL", "2")
            monkeypatch.setenv("GENDIAG_SNAPSHOTS", "")
            monkeypatch.setenv("GENDIAG_PROBE_PER_CATEGORY", "2")
            monkeypatch.setenv("GENDIAG_TRAJECTORY", "1")
        else:
            monkeypatch.delenv("GENDIAG_DIR", raising=False)
        cfg, _ = build_tiny_campaign(root, monkeypatch, "dflash", [])
        results[mode] = campaign.run_one(cfg, campaign.jobs(cfg)[0])
    plain, traj = (_checkpoint(results[m]) for m in ("plain", "traj"))
    for key in plain:
        assert torch.equal(plain[key], traj[key]), key
    lines = [json.loads(x) for x in (tmp_path / "traj/gendiag/diag.jsonl").read_text().splitlines()]
    windows = [x for x in lines if x["kind"] == "window"]
    updates = results["traj"]["updates"] if "updates" in results["traj"] else None
    assert windows and all(w["updates"] >= 1 for w in windows)
    if updates is not None:
        assert sum(w["updates"] for w in windows) == updates - updates % 2
    first = windows[0]["groups"]
    assert first["headB_w"]["step_sq_sum"] > 0 and first["headB_w"]["rel_step_mean"] > 0
    # A descent step lowers its own batch loss to first order: Σ g·Δθ < 0 overall.
    assert sum(g["in_batch"] for g in first.values()) < 0
    for w in windows:
        for g in w["groups"].values():
            assert all(v == v for v in g.values())  # finite, no NaN
