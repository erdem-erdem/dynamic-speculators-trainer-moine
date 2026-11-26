"""BACKBONES (2026-11-26): TokenLoRAGenerator and its 8 backbones (PLAN §2–§3, §6 step 6)."""

import json

import pytest
import torch

from speculators.generator import campaign
from speculators.generator.backbones import (
    DEFAULT_DEPTH,
    TokenLoRAGenerator,
    build_generator,
)
from speculators.generator.config import Architecture, Optimization
from speculators.generator.model import LoRAGenerator, backward_factors, detached_factors
from tests.unit.generator.test_campaign import build_tiny_campaign

BACKBONES = tuple(DEFAULT_DEPTH)
TYPES = {"q": (16, 16), "k": (16, 8), "v": (16, 8), "o": (16, 16)}
SHAPES = {f"l{l}_{t}": s for l in range(2) for t, s in TYPES.items()}
LAYOUT = {f"l{l}_{t}": (t, l) for l in range(2) for t in TYPES}
RANK = 4
INPUT = 5 * 16  # 5 verifier layers of 16 (= 4 x 4 for hyperconv)


def arch(backbone, **kw):
    return Architecture(backbone=backbone, width=32, depth=2, heads=4, **kw)


def make(backbone, seed=0, max_examples=3, **kw):
    torch.manual_seed(seed)
    return TokenLoRAGenerator(INPUT, SHAPES, RANK, arch(backbone, **kw), max_examples, layout=LAYOUT)


def contexts(n=3, seed=1, sizes=None):
    g = torch.Generator().manual_seed(seed)
    sizes = sizes or [1] * n
    return [
        (torch.randn(k, INPUT, generator=g), torch.randint(1, 50, (k,), generator=g)) for k in sizes
    ]


def randomise(gen, std=0.05, seed=5):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in gen.named_parameters():
            if "norm" in name and name.endswith("weight"):
                continue
            p.add_(torch.randn_like(p) * std)
    return gen


def toy_loss(out):
    total = 0
    for key, (a, b) in out.items():
        in_f, out_f = SHAPES[key]
        w = torch.linspace(-1, 1, in_f * out_f).view(out_f, in_f)
        total = total + ((b @ a) * w).sum(dim=(-2, -1)).pow(2).sum() + a.pow(2).mean()
    return total


# ----------------------------------------------------------------- config


def test_legacy_dump_is_unchanged_and_backbone_fields_are_recorded():
    legacy = Architecture().model_dump(mode="json")
    assert set(legacy) == {
        "encoder_hidden", "example_dim", "condition_dim", "descriptor_dim",
        "decoder_width", "residual_blocks",
    }
    # Setting backbone fields on the legacy generator still leaves the dump unchanged.
    assert Architecture(width=7, depth=3).model_dump(mode="json") == legacy
    dumped = Architecture(backbone="mlp").model_dump(mode="json")
    assert dumped["backbone"] == "mlp" and dumped["width"] == 1024 and dumped["depth"] is None
    assert {"heads", "denoise_steps", "denoise_sigma", "checkpointing", "condition_layers"} <= set(dumped)
    assert not {"contrastive_weight", "contrastive_margin", "contrastive_microbatches"} & set(
        Optimization().model_dump(mode="json")
    )
    assert Optimization(contrastive_weight=0.1).model_dump(mode="json")["contrastive_weight"] == 0.1


def test_invalid_backbone_combinations_are_refused():
    with pytest.raises(ValueError, match="factors"):
        Architecture(backbone="mlp", parameterization="core")
    with pytest.raises(ValueError, match="head_centering"):
        Architecture(backbone="mlp", head_centering=True)
    with pytest.raises(ValueError, match="divisible"):
        Architecture(backbone="attn_self", width=30, heads=4)
    with pytest.raises(ValueError, match="feedback"):
        TokenLoRAGenerator(INPUT, SHAPES, RANK, arch("mlp"), 1, layout=LAYOUT, feedback_dim=3)
    with pytest.raises(ValueError, match="verifier layers"):
        TokenLoRAGenerator(81, SHAPES, RANK, arch("mlp"), 1, layout=LAYOUT)
    with pytest.raises(ValueError, match="square"):
        TokenLoRAGenerator(5 * 8, SHAPES, RANK, arch("hyperconv"), 1, layout=LAYOUT)


def test_factory_builds_the_legacy_generator_identically():
    cfg = Architecture(encoder_hidden=8, example_dim=4, condition_dim=4, descriptor_dim=2, decoder_width=8)
    torch.manual_seed(3)
    old = LoRAGenerator(INPUT, SHAPES, RANK, cfg, 3, layout=LAYOUT, head_sharing="per_type")
    torch.manual_seed(3)
    new = build_generator(INPUT, SHAPES, RANK, cfg, 3, layout=LAYOUT, head_sharing="per_type")
    assert type(new) is LoRAGenerator
    assert old.state_dict().keys() == new.state_dict().keys()
    assert all(torch.equal(v, new.state_dict()[k]) for k, v in old.state_dict().items())
    ctx = contexts(2)
    a, b = old.forward_cohorts(ctx), new.forward_cohorts(ctx)
    assert all(torch.equal(a[k][i], b[k][i]) for k in a for i in range(2))
    assert type(build_generator(INPUT, SHAPES, RANK, arch("mlp"), 1, layout=LAYOUT)) is TokenLoRAGenerator


# ------------------------------------------------------------- per backbone


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("count", [1, 18])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_outputs_match_the_legacy_contract(backbone, count, dtype):
    gen = make(backbone).to(dtype)
    out = gen.forward_cohorts(contexts(count))
    assert list(out) == list(SHAPES)
    for key, (a, b) in out.items():
        in_f, out_f = SHAPES[key]
        assert a.shape == (count, RANK, in_f) and b.shape == (count, out_f, RANK)
        # Float32 like the AMB core generator (static float32 masters + generated delta).
        assert a.dtype == torch.float32 and b.dtype == torch.float32
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
    single = gen(*contexts(1)[0])
    assert all(single[k][0].shape == (RANK, SHAPES[k][0]) for k in SHAPES)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_identity_at_initialisation(backbone):
    gen = make(backbone)
    gen.train()  # D3 draws noise in training; the zero unembedding hides it
    out = gen.forward_cohorts(contexts(4))
    for key, (a, b) in out.items():
        for i in range(4):
            assert torch.equal(a[i], gen.static_a[key])
            assert torch.equal(b[i], gen.static_b[key])
        assert torch.count_nonzero(b) == 0  # B0 = 0, so dW = 0: the static LoRA at update 0
    assert gen.prompt_free_factors()["l0_q"][0] is gen.static_a["l0_q"]


@pytest.mark.parametrize("backbone", BACKBONES)
def test_cohorts_equal_serial_calls_without_leakage(backbone):
    gen = randomise(make(backbone)).eval()
    ctx = contexts(4)
    batched = gen.forward_cohorts(ctx)
    for i, c in enumerate(ctx):
        single = gen(*c)
        for key in single:
            torch.testing.assert_close(batched[key][0][i], single[key][0], atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(batched[key][1][i], single[key][1], atol=2e-5, rtol=1e-4)
    # Changing one cohort's input leaves every other cohort's LoRA unchanged.
    changed = list(ctx)
    changed[2] = (ctx[2][0] + 1.0, ctx[2][1])
    other = gen.forward_cohorts(changed)
    for key in batched:
        for i in (0, 1, 3):
            torch.testing.assert_close(other[key][1][i], batched[key][1][i], atol=2e-5, rtol=1e-4)
        assert not torch.allclose(other[key][1][2], batched[key][1][2])


@pytest.mark.parametrize("backbone", BACKBONES)
def test_several_examples_per_context(backbone):
    gen = randomise(make(backbone, max_examples=3)).eval()
    ctx = contexts(sizes=[1, 3, 2, 3])
    batched = gen.forward_cohorts(ctx)
    for i, c in enumerate(ctx):
        single = gen(*c)
        for key in single:
            torch.testing.assert_close(batched[key][1][i], single[key][1], atol=2e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="conditioning examples"):
        gen.forward_cohorts(contexts(sizes=[4]))


@pytest.mark.parametrize("backbone", BACKBONES)
def test_constant_input_twin_ignores_the_prompt(backbone):
    gen = randomise(make(backbone, input_mode="constant")).eval()
    if backbone == "denoise":
        gen.backbone.sigma = 0.0  # noise is keyed by the row; the twin's point is the input
    out = gen.forward_cohorts(contexts(3))
    for key, (a, b) in out.items():
        assert torch.equal(a[0], a[1]) and torch.equal(b[0], b[2])
    assert "input_mode" in Architecture(backbone="mlp", input_mode="constant").model_dump()


@pytest.mark.parametrize("backbone", BACKBONES)
def test_gradients_reach_unembed_then_backbone_and_reader(backbone):
    gen = make(backbone).train()
    toy_loss(gen.forward_cohorts(contexts(3))).backward()
    groups = gen.diagnostic_groups()
    grad = {g: 0.0 for g in set(groups.values())}
    for name, p in gen.named_parameters():
        if p.grad is not None:
            grad[groups[name]] += float(p.grad.abs().sum())
    assert grad["unembed"] > 0 and grad["static"] > 0
    assert grad["backbone"] == 0 and grad.get("reader", 0) == 0  # U = 0: nothing flows back yet
    gen.zero_grad(set_to_none=True)
    with torch.no_grad():
        for lin in gen.unembed.values():
            lin.weight.normal_(0, 0.1)
        # Zero-initialised gates (FiLM, adaLN) would hide the reader / backbone.
        for name, p in gen.named_parameters():
            if name.endswith(("film.weight", "ada.weight")):
                p.normal_(0, 0.1)
    toy_loss(gen.forward_cohorts(contexts(3))).backward()
    grad = {g: 0.0 for g in set(groups.values())}
    for name, p in gen.named_parameters():
        if p.grad is not None:
            grad[groups[name]] += float(p.grad.abs().sum())
    assert grad["backbone"] > 0 and grad["reader"] > 0


@pytest.mark.parametrize("backbone", BACKBONES)
def test_detached_leaf_routing_matches_direct_backward(backbone):
    gen = randomise(make(backbone)).eval()  # eval: D3 noise fixed, so both passes agree
    ctx = contexts(3)
    toy_loss(gen.forward_cohorts(ctx)).backward()
    want = {n: p.grad.clone() for n, p in gen.named_parameters() if p.grad is not None}
    gen.zero_grad(set_to_none=True)
    generated = gen.forward_cohorts(ctx)
    leaves = detached_factors(generated)
    toy_loss(leaves).backward()
    backward_factors(generated, leaves)
    for n, p in gen.named_parameters():
        if n in want:
            torch.testing.assert_close(p.grad, want[n], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_bfloat16_keeps_float32_masters_and_state_round_trips(backbone):
    gen = randomise(make(backbone)).to(torch.bfloat16).eval()
    assert gen.pos_rank.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in (*gen.static_a.values(), *gen.static_b.values()))
    out = gen.forward_cohorts(contexts(2))
    fresh = make(backbone, seed=9).to(torch.bfloat16).eval()
    fresh.load_state_dict(gen.state_dict())
    again = fresh.forward_cohorts(contexts(2))
    assert all(torch.equal(out[k][j], again[k][j]) for k in out for j in (0, 1))
    assert not any(k.startswith("token_") for k in gen.state_dict())  # index buffers are not state


@pytest.mark.parametrize("backbone", BACKBONES)
def test_checkpoint_reload_gives_identical_next_step(backbone, tmp_path):
    def step(gen, opt, ctx, seed):
        torch.manual_seed(seed)
        opt.zero_grad(set_to_none=True)
        loss = toy_loss(gen.forward_cohorts(ctx))
        loss.backward()
        opt.step()
        return loss.item()

    gen = make(backbone).train()
    opt = torch.optim.AdamW(gen.parameters(), lr=1e-2, weight_decay=0.01)
    ctx = contexts(3)
    for s in range(3):
        step(gen, opt, ctx, s)
    torch.save({"model": gen.state_dict(), "optimizer": opt.state_dict()}, tmp_path / "c.pt")
    want = step(gen, opt, ctx, 99)
    saved = torch.load(tmp_path / "c.pt", weights_only=True)
    fresh = make(backbone, seed=11).train()
    fresh.load_state_dict(saved["model"])
    fresh_opt = torch.optim.AdamW(fresh.parameters(), lr=1e-2, weight_decay=0.01)
    fresh_opt.load_state_dict(saved["optimizer"])
    assert step(fresh, fresh_opt, ctx, 99) == want
    assert all(torch.equal(p, q) for p, q in zip(gen.parameters(), fresh.parameters(), strict=True))


@pytest.mark.parametrize("backbone", BACKBONES)
def test_determinism_with_a_fixed_seed(backbone):
    a, b = randomise(make(backbone, seed=4)), randomise(make(backbone, seed=4))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    ctx = contexts(3)
    a.eval()
    b.eval()
    first, second = a.forward_cohorts(ctx), b.forward_cohorts(ctx)
    assert all(torch.equal(first[k][1], second[k][1]) for k in first)
    a.train()
    b.train()
    torch.manual_seed(1)
    first = a.forward_cohorts(ctx)
    torch.manual_seed(1)
    second = b.forward_cohorts(ctx)
    assert all(torch.equal(first[k][1], second[k][1]) for k in first)


def test_denoise_evaluation_noise_is_fixed_per_row_and_seedable():
    gen = randomise(make("denoise")).eval()
    ctx = contexts(3)
    first = gen.forward_cohorts(ctx)
    torch.manual_seed(123)  # the global RNG does not matter in evaluation
    again = gen.forward_cohorts(ctx)
    assert all(torch.equal(first[k][1], again[k][1]) for k in first)
    reordered = gen.forward_cohorts([ctx[2], ctx[0]])
    torch.testing.assert_close(reordered["l0_q"][1][0], first["l0_q"][1][2], atol=2e-5, rtol=1e-4)
    gen.backbone.noise_seed = 1
    other = gen.forward_cohorts(ctx)
    assert not torch.allclose(other["l0_q"][1], first["l0_q"][1])
    gen.backbone.noise_seed = 0
    gen.backbone.eval_steps = 1
    fewer = gen.forward_cohorts(ctx)
    assert not torch.allclose(fewer["l0_q"][1], first["l0_q"][1])
    gen.train()
    torch.manual_seed(1)
    noisy = gen.forward_cohorts(ctx)
    torch.manual_seed(2)
    assert not torch.allclose(gen.forward_cohorts(ctx)["l0_q"][1], noisy["l0_q"][1])


@pytest.mark.parametrize("backbone", BACKBONES)
def test_large_learning_rate_steps_stay_finite(backbone):
    gen = make(backbone).train()
    opt = torch.optim.AdamW(gen.parameters(), lr=3e-2)
    for s in range(5):
        torch.manual_seed(s)
        opt.zero_grad(set_to_none=True)
        loss = toy_loss(gen.forward_cohorts(contexts(3, seed=s)))
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 0.85)
        opt.step()
    assert all(torch.isfinite(p).all() for p in gen.parameters())


@pytest.mark.parametrize("backbone", BACKBONES)
def test_checkpointing_changes_no_number(backbone):
    plain = randomise(make(backbone)).train()
    ckpt = randomise(make(backbone, checkpointing=True)).train()
    ctx = contexts(2)
    torch.manual_seed(0)
    toy_loss(plain.forward_cohorts(ctx)).backward()
    torch.manual_seed(0)
    toy_loss(ckpt.forward_cohorts(ctx)).backward()
    for p, q in zip(plain.parameters(), ckpt.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_every_parameter_has_a_diagnostics_group(backbone):
    gen = make(backbone)
    groups = gen.diagnostic_groups()
    assert set(groups) == {n for n, _ in gen.named_parameters()}
    assert set(groups.values()) <= {"reader", "backbone", "unembed", "static"}
    assert groups["static_a.l0_q"] == "static" and groups["unembed.q.weight"] == "unembed"


# --------------------------------------------------------- full-size budget


def full_size(backbone):
    shapes, layout = {}, {}
    for layer in range(5):
        for t, s in {"q": (4096, 4096), "k": (4096, 1024), "v": (4096, 1024), "o": (4096, 4096)}.items():
            shapes[f"l{layer}_{t}"], layout[f"l{layer}_{t}"] = s, (t, layer)
    with torch.device("meta"):
        return TokenLoRAGenerator(20480, shapes, 64, Architecture(backbone=backbone), 1, layout=layout)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_default_depths_land_in_the_plan_budget(backbone):
    gen = full_size(backbone)
    counts = gen.parameter_counts()
    assert 0.9 * 330e6 <= counts["backbone_module"] <= 1.1 * 330e6, counts  # PLAN §2.5 (±10 % of 330M)
    assert counts["unembed"] == 1024 * (8192 + 5120 + 5120 + 8192) + (8192 + 5120 + 5120 + 8192) + 2048
    assert counts["static"] == 8_519_680  # = static r64
    assert gen.n_tokens == 1280
    if backbone != "hyperconv":  # shared 4096 -> 1024 projection + LN + layer emb + length
        assert gen.cond_proj.weight.shape == (1024, 4096)
    assert counts["total"] < 448_790_720  # below the big generator


# -------------------------------------------------- production integration


def test_serving_refuses_token_backbones():
    from speculators.generator.serving.bundle import load_generator

    meta = {"input_dim": INPUT, "shapes": SHAPES, "rank": RANK, "max_examples": 1,
            "architecture": arch("mlp").model_dump(mode="json")}
    with pytest.raises(ValueError, match="legacy LoRAGenerator"):
        load_generator(meta, {})


def tiny_backbone_cfg(tmp_path, monkeypatch, backbone, runtimes=None):
    cfg, _ = build_tiny_campaign(tmp_path, monkeypatch, "dflash", runtimes)
    layers = 6 if backbone == "hyperconv" else 3  # summary width 24: 6 x (2 x 2) or 3 x 8
    architecture = cfg.architecture.model_copy(
        update={"backbone": backbone, "width": 16, "depth": 1, "heads": 2, "condition_layers": layers}
    )
    return cfg.model_copy(update={"architecture": architecture, "generator_batching": True})


@pytest.mark.parametrize("backbone", ["mlp", "attn_cross", "denoise", "hyperconv"])
def test_token_generator_trains_end_to_end_in_a_tiny_campaign(tmp_path, monkeypatch, backbone):
    runtimes = []
    cfg = tiny_backbone_cfg(tmp_path, monkeypatch, backbone, runtimes)
    job = campaign.jobs(cfg)[0]
    result = campaign.run_one(cfg, job)
    model = torch.load(result["checkpoint_path"], weights_only=False)["model"]
    assert any(k.startswith("backbone.") for k in model) and any(k.startswith("unembed.") for k in model)
    assert any(torch.count_nonzero(model[k]) > 0 for k in model if k.startswith("unembed."))
    assert result["history"] and all(h["score"] == h["score"] for h in result["history"])
    resolved = json.loads((tmp_path / "output").rglob("resolved_experiment.json").__next__().read_text())
    assert backbone in json.dumps(resolved)


def test_training_diagnostics_support_token_generators(tmp_path, monkeypatch):
    monkeypatch.setenv("GENDIAG_DIR", str(tmp_path / "gendiag"))
    monkeypatch.setenv("GENDIAG_INTERVAL", "1")
    monkeypatch.setenv("GENDIAG_SNAPSHOTS", "1")
    monkeypatch.setenv("GENDIAG_PROBE_PER_CATEGORY", "2")
    cfg = tiny_backbone_cfg(tmp_path, monkeypatch, "attn_self")
    campaign.run_one(cfg, campaign.jobs(cfg)[0])
    lines = [json.loads(x) for x in (tmp_path / "gendiag/diag.jsonl").read_text().splitlines()]
    meta = next(x for x in lines if x["kind"] == "meta")
    assert meta["backbone"] == "attn_self"
    assert set(meta["groups"]) == {"reader", "backbone", "unembed", "static"}
    step = next(x for x in lines if x["kind"] == "step")
    assert {"reader", "backbone", "unembed", "static"} <= set(step["grad"])
    assert step["grad"]["unembed"]["sumsq"] > 0
    probe = step["probe"]["val"]
    assert {"summary", "cond", "hidden", "A", "B", "deltaA", "deltaB", "dW"} <= set(probe)
    assert "zgrad" in step


@pytest.mark.parametrize("backbone", ["mlp", "attn_self"])
def test_unembed_multiplier_scales_only_the_generated_delta(backbone):
    plain = randomise(make(backbone)).eval()
    scaled = randomise(make(backbone, unembed_multiplier=0.25)).eval()
    ctx = contexts(2)
    a, b = plain.forward_cohorts(ctx), scaled.forward_cohorts(ctx)
    for key in a:
        for i in (0, 1):
            torch.testing.assert_close(
                b[key][1][i] - scaled.static_b[key], 0.25 * (a[key][1][i] - plain.static_b[key]), atol=1e-6, rtol=1e-4
            )
    assert Architecture(backbone="mlp").model_dump()["unembed_multiplier"] == 1.0
    assert "unembed_multiplier" not in Architecture().model_dump()
