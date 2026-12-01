"""AMB (2026-11-21): core-matrix generator dW = scale * B @ (I + g(x)) @ A.

A and B are trained static parameters shared by all prompts (float32 masters);
the generator emits only the r x r matrix g(x) per key. These tests pin the
contract the training and analysis code relies on."""

import pytest
import torch

from speculators.generator import campaign
from speculators.generator.config import Architecture
from speculators.generator.diagnostics import group_of
from speculators.generator.model import LoRAGenerator
from tests.unit.generator.test_campaign import build_tiny_campaign

SHAPES = {"l0_q": (8, 8), "l1_q": (8, 8), "l0_v": (8, 4), "l1_v": (8, 4)}
LAYOUT = {"l0_q": ("q", 0), "l1_q": ("q", 1), "l0_v": ("v", 0), "l1_v": ("v", 1)}
ARCH = dict(encoder_hidden=8, example_dim=4, condition_dim=4, descriptor_dim=2, decoder_width=8)
RANK = 3


def _core(sharing="per_type", seed=0, **arch):
    torch.manual_seed(seed)
    return LoRAGenerator(
        6, SHAPES, RANK, Architecture(**ARCH, parameterization="core", **arch), 8,
        layout=LAYOUT, head_sharing=sharing,
    )


def _contexts(n=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(1 + i % 2, 6, generator=g), torch.tensor([3 + i] * (1 + i % 2))) for i in range(n)]


def _dw(a, b):
    return b @ a


def _randomise(gen, std=0.3, seed=5):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in gen.parameters():
            p.normal_(0, std)


def test_identity_is_omitted_and_core_is_recorded():
    assert "parameterization" not in Architecture().model_dump(mode="json")
    assert Architecture(parameterization="core").model_dump(mode="json")["parameterization"] == "core"


def test_invalid_combinations_are_refused():
    with pytest.raises(ValueError, match="head_centering"):
        Architecture(parameterization="core", head_centering=True)
    with pytest.raises(ValueError, match="per_module or per_type"):
        _core("per_type_bias")


@pytest.mark.parametrize("sharing", ["per_type", "per_module"])
def test_parameters_heads_and_init(sharing):
    gen = _core(sharing)
    heads = {"q", "v"} if sharing == "per_type" else set(SHAPES)
    assert set(gen.heads) == heads
    for head in gen.heads.values():
        assert set(head) == {"M"}
        assert head["M"].out_features == RANK * RANK
        assert torch.count_nonzero(head["M"].weight) == 0
        assert torch.count_nonzero(head["M"].bias) == 0
    for key, (in_f, out_f) in SHAPES.items():
        assert gen.core_a[key].shape == (RANK, in_f)
        assert gen.core_b[key].shape == (out_f, RANK)
        assert torch.count_nonzero(gen.core_b[key]) == 0  # dW = 0 at init, like a static LoRA
        assert torch.count_nonzero(gen.core_a[key]) > 0
    out = gen.forward_cohorts(_contexts())
    for key, (a, b) in out.items():
        assert a.shape == (3, RANK, SHAPES[key][0])
        assert b.shape == (3, SHAPES[key][1], RANK)
        assert torch.count_nonzero(b) == 0
        assert torch.equal(a[1], gen.core_a[key])


def test_zero_heads_give_the_static_lora_for_every_prompt():
    gen = _core()
    with torch.no_grad():
        for b in gen.core_b.values():
            b.normal_()
    out = gen.forward_cohorts(_contexts(4))
    for key, (a, b) in out.items():
        static = _dw(gen.core_a[key], gen.core_b[key])
        for i in range(4):
            torch.testing.assert_close(_dw(a[i], b[i]), static, atol=0, rtol=0)


def test_generated_core_matches_the_formula_and_varies_only_through_m():
    gen = _core()
    _randomise(gen)
    contexts = _contexts(3)
    out = gen.forward_cohorts(contexts)
    for key, (a, b) in out.items():
        assert torch.equal(a[0], a[2])  # A is shared by every prompt
        assert not torch.allclose(b[0], b[2])  # B @ M(x) is not
        for i in range(3):
            assert torch.linalg.matrix_rank(_dw(a[i], b[i])) <= RANK
    # Recompute M = I + g(x) by hand for one cohort and key.
    key, (in_f, out_f) = "l1_v", SHAPES["l1_v"]
    serial = gen(*contexts[1])
    z = gen.condition(gen.pool_examples(gen.encode_examples(*contexts[1])))
    module_type, layer = LAYOUT[key]
    desc = torch.cat([z, gen.module_embedding.weight[gen.module_types.index(module_type)], gen.layer_embedding.weight[layer]])
    g = gen.heads[module_type]["M"](gen.decoder(desc)).view(RANK, RANK)
    expected_b = gen.core_b[key] @ (torch.eye(RANK) + g)
    torch.testing.assert_close(serial[key][1], expected_b)
    torch.testing.assert_close(out[key][1][1], expected_b, atol=1e-6, rtol=1e-5)


def test_batched_cohorts_equal_serial_calls():
    gen = _core()
    _randomise(gen)
    contexts = _contexts(4)
    batched = gen.forward_cohorts(contexts)
    for i, ctx in enumerate(contexts):
        single = gen(*ctx)
        for key in single:
            torch.testing.assert_close(batched[key][0][i], single[key][0])
            torch.testing.assert_close(batched[key][1][i], single[key][1], atol=1e-6, rtol=1e-5)


def _loss(out):
    """A fixed nonlinear function of every row's dW (stands in for the drafter loss)."""
    total = 0
    for key, (a, b) in out.items():
        w = torch.linspace(-1, 1, SHAPES[key][0] * SHAPES[key][1]).view(SHAPES[key][1], SHAPES[key][0])
        total = total + ((b @ a) * w).sum(dim=(-2, -1)).pow(2).sum()
    return total


def test_gradients_reach_a_b_and_heads_trunk_after_heads_move():
    gen = _core()
    with torch.no_grad():
        for b in gen.core_b.values():
            b.normal_()
    _loss(gen.forward_cohorts(_contexts())).backward()
    grads = {n: p.grad for n, p in gen.named_parameters()}
    assert all(grads[f"core_a.{k}"] is not None and grads[f"core_a.{k}"].abs().sum() > 0 for k in SHAPES)
    assert all(grads[f"core_b.{k}"] is not None and grads[f"core_b.{k}"].abs().sum() > 0 for k in SHAPES)
    assert grads["heads.q.M.weight"].abs().sum() > 0 and grads["heads.q.M.bias"].abs().sum() > 0
    # Zero head weights: no gradient reaches the trunk yet (as for factor heads).
    assert grads["encoder.0.weight"] is None or grads["encoder.0.weight"].abs().sum() == 0
    gen.zero_grad(set_to_none=True)
    with torch.no_grad():
        for head in gen.heads.values():
            head["M"].weight.normal_(0, 0.1)
    _loss(gen.forward_cohorts(_contexts())).backward()
    assert gen.encoder[0].weight.grad.abs().sum() > 0


def test_detached_leaf_routing_matches_direct_backward():
    """The training path: drafter grads land on detached leaves, then flow back once."""
    from speculators.generator.model import backward_factors, detached_factors

    gen = _core()
    _randomise(gen)
    contexts = _contexts(3)
    direct = gen.forward_cohorts(contexts)
    _loss(direct).backward()
    want = {n: p.grad.clone() for n, p in gen.named_parameters()}
    gen.zero_grad(set_to_none=True)
    generated = gen.forward_cohorts(contexts)
    leaves = detached_factors(generated)
    _loss({k: (v[0], v[1]) for k, v in leaves.items()}).backward()
    backward_factors(generated, leaves)
    for n, p in gen.named_parameters():
        torch.testing.assert_close(p.grad, want[n], rtol=1e-4, atol=1e-5)


def test_bfloat16_generator_keeps_float32_masters_and_round_trips():
    gen = _core().to(torch.bfloat16)
    _randomise(gen)
    assert gen.encoder[0].weight.dtype == torch.bfloat16
    assert gen.heads["q"]["M"].weight.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in (*gen.core_a.values(), *gen.core_b.values()))
    out = gen.forward_cohorts(_contexts())
    assert all(a.dtype == torch.float32 and b.dtype == torch.float32 for a, b in out.values())
    state = gen.state_dict()
    assert "core_eye" not in state
    fresh = _core(seed=9).to(torch.bfloat16)
    fresh.load_state_dict(state)
    again = fresh.forward_cohorts(_contexts())
    for key in out:
        assert torch.equal(out[key][0], again[key][0])
        assert torch.equal(out[key][1], again[key][1])


def test_prompt_free_factors_are_the_head_bias_core():
    gen = _core()
    _randomise(gen)
    free = gen.prompt_free_factors()
    for key in SHAPES:
        c = gen.heads[LAYOUT[key][0]]["M"].bias.view(RANK, RANK)
        a, b = free[key]
        torch.testing.assert_close(a, gen.core_a[key])
        torch.testing.assert_close(b, gen.core_b[key] @ (torch.eye(RANK) + c))


def test_factor_parameterization_is_unchanged_by_the_refactor():
    """head_factors / prompt_free_factors reproduce the factor heads exactly."""
    torch.manual_seed(0)
    gen = LoRAGenerator(6, SHAPES, RANK, Architecture(**ARCH), 8, layout=LAYOUT, head_sharing="per_type_bias")
    _randomise(gen)
    out = gen.forward_cohorts(_contexts())
    free = gen.prompt_free_factors()
    for key, (in_f, out_f) in SHAPES.items():
        assert out[key][0].shape == (3, RANK, in_f) and out[key][1].shape == (3, out_f, RANK)
        torch.testing.assert_close(free[key][0], gen.biases[f"{key}__A"].view(RANK, in_f))
        torch.testing.assert_close(free[key][1], gen.biases[f"{key}__B"].view(out_f, RANK))


def test_every_core_parameter_has_a_diagnostics_group():
    for name, _ in _core().named_parameters():
        group_of(name)


def test_core_generator_trains_end_to_end_in_a_tiny_campaign(tmp_path, monkeypatch):
    """Production training path (DFlash family, batched cohorts) with a core generator."""
    cfg, _ = build_tiny_campaign(tmp_path, monkeypatch, "dflash", [])
    cfg = cfg.model_copy(update={"architecture": cfg.architecture.model_copy(update={"parameterization": "core"})})
    job = campaign.jobs(cfg)[0]
    assert job["arm"] != "fresh_lora"
    result = campaign.run_one(cfg, job)
    model = torch.load(result["checkpoint_path"], weights_only=False)["model"]
    core_b = [k for k in model if k.startswith("core_b.")]
    assert core_b and any(torch.count_nonzero(model[k]) > 0 for k in core_b)  # B moved from zero
    assert [k for k in model if k.startswith("heads.") and k.endswith(".M.weight")]
    assert not [k for k in model if k.endswith(".A.weight") or k.endswith(".B.weight")]
    assert result["history"] and all(h["score"] == h["score"] for h in result["history"])


def test_training_diagnostics_support_core_generators(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("GENDIAG_DIR", str(tmp_path / "gendiag"))
    monkeypatch.setenv("GENDIAG_INTERVAL", "1")
    monkeypatch.setenv("GENDIAG_SNAPSHOTS", "1")
    monkeypatch.setenv("GENDIAG_PROBE_PER_CATEGORY", "2")
    cfg, _ = build_tiny_campaign(tmp_path, monkeypatch, "dflash", [])
    cfg = cfg.model_copy(update={"architecture": cfg.architecture.model_copy(update={"parameterization": "core"})})
    campaign.run_one(cfg, campaign.jobs(cfg)[0])
    lines = [json.loads(x) for x in (tmp_path / "gendiag/diag.jsonl").read_text().splitlines()]
    step = [x for x in lines if x["kind"] == "step"][0]
    assert {"headM_w", "core_A", "core_B"} <= set(step["grad"])
    # Update 1: B = 0, so only B gets a gradient (as for a static LoRA); A and the M heads follow once B moves.
    assert step["grad"]["core_B"]["sumsq"] > 0 and step["grad"]["core_A"]["sumsq"] == 0
    assert "headM" in step["probe"]["val"] and "dW" in step["probe"]["val"]


def test_full_finetune_trains_drafter_weights_and_evaluation_reloads_them(tmp_path, monkeypatch):
    """Full fine-tune (2026-11-21): drafter weights train (float32 masters), adapters stay at B = 0
    and frozen, the checkpoint holds exactly the trained weights, and offline evaluation reloads them."""
    from speculators.generator import offline_eval
    from speculators.generator.engine import full_finetune_parameters

    runtimes = []
    cfg, _ = build_tiny_campaign(tmp_path, monkeypatch, "dflash", runtimes)
    job = dict(campaign.jobs(cfg)[0], arm="fresh_lora", full_finetune=True, full_dtype="float32",
               label="scale-1-full")
    result = campaign.run_one(cfg, job)
    runtime = runtimes[-1]
    trained = full_finetune_parameters(runtime)
    assert trained and not any("embed_tokens" in k or "lm_head" in k or "verifier_norm" in k for k in trained)
    assert not any(k.endswith((".a", ".b")) for k in trained)
    model = torch.load(result["checkpoint_path"], weights_only=False)["model"]
    assert set(model) == set(trained)
    assert all(v.dtype == torch.float32 for v in model.values())
    for a, b in runtime.adapter_state().values():
        assert not a.requires_grad and not b.requires_grad and torch.count_nonzero(b) == 0
    # Gradients reached every trained weight: AdamW moments are non-zero for (almost) all of them.
    saved = torch.load(result["checkpoint_path"], weights_only=False)
    moments = [s["exp_avg"] for s in saved["optimizer"]["state"].values()]
    assert len(moments) == len(trained)
    assert sum(bool(torch.count_nonzero(m)) for m in moments) >= len(moments) - 2
    record = offline_eval.evaluate_job(cfg, job, name="full", similarity_analysis=False, cost_cohorts=0,
                                       continuity_group_size=None)
    assert record["reproduction"]["reproduces_training_validation"]
    assert record["ablations"] == {}
    cohorts = [c for s in record["validation"]["subsets"].values() for c in s["cohorts"]]
    assert cohorts and all("counts" in c and c["primary_ids"] for c in cohorts)  # per-row in real runs (group size 1)


def test_host_factors_share_core_a_and_gram_matches_the_general_path():
    """amb_rank (2026-12-01): one host copy of the static A; shared-A Gram == per-row Gram."""
    from speculators.generator.offline_eval import gram, host_factors

    gen = _core()
    with torch.no_grad():
        for p in gen.parameters():
            p.add_(0.05 * torch.randn_like(p))  # move B and the M heads off zero
        cache = {}
        rows = [host_factors(gen(*ctx), cache, gen) for ctx in _contexts(n=4)]
    for key in rows[0]:
        assert all(r[key][0] is rows[0][key][0] for r in rows)  # shared, not copied per row
        assert torch.equal(rows[0][key][0], gen.core_a[key].detach())
        shared = gram([r[key] for r in rows], 1.7)
        general = gram([(r[key][0].clone(), r[key][1]) for r in rows], 1.7)  # distinct objects: old path
        torch.testing.assert_close(shared, general, rtol=1e-6, atol=1e-9)
    # A factor generator never shares (per-row A differ).
    torch.manual_seed(0)
    legacy = LoRAGenerator(6, SHAPES, RANK, Architecture(**ARCH), 8, layout=LAYOUT, head_sharing="per_type")
    with torch.no_grad():
        rows = [host_factors(legacy(*ctx), {}, legacy) for ctx in _contexts(n=2)]
    key = next(iter(rows[0]))
    assert rows[0][key][0] is not rows[1][key][0]
