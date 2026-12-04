"""LHTRAIN B1/B2: precomputed generator inputs replace the last-token summary."""

import json

import pytest
import torch

from speculators.generator import campaign
from speculators.generator.campaign_config import SummaryFeaturesSettings
from speculators.generator.local_campaign import load_local_inputs
from speculators.generator.summary_features import (
    SummaryFeatures,
    check_recorded,
    prompt_key,
    write_features,
)
from tests.unit.generator.test_campaign import tiny_campaign  # noqa: F401
from tests.unit.generator.test_online_campaign import online_campaign  # noqa: F401

WIDTH = 6


def _file(tmp_path, prompts, name="tmean", width=WIDTH, seed=0):
    keys = sorted({prompt_key(p) for p in prompts})
    values = torch.randn(len(keys), width, generator=torch.Generator().manual_seed(seed))
    path = tmp_path / f"{name}.safetensors"
    write_features(path, keys, values, name=name)
    return path, dict(zip(keys, values, strict=True))


def test_lookup_name_and_missing(tmp_path):
    path, table = _file(tmp_path, [[1, 2, 3], [1, 2], [7]])
    features = SummaryFeatures(SummaryFeaturesSettings(path=path, name="tmean"))
    assert features.width == WIDTH
    assert torch.equal(features.get([1, 2]), table[prompt_key([1, 2])])
    assert torch.equal(features.get((1, 2, 3)), table[prompt_key([1, 2, 3])])
    with pytest.raises(KeyError):
        features.get([2, 1])
    with pytest.raises(ValueError, match="recipe asks for"):
        SummaryFeatures(SummaryFeaturesSettings(path=path, name="ultrabert"))
    with pytest.raises(ValueError, match="Duplicate"):
        write_features(tmp_path / "d.safetensors", [b"x" * 32] * 2, torch.zeros(2, 3), name="d")


def test_check_recorded(tmp_path):
    path, _ = _file(tmp_path, [[1]])
    features = SummaryFeatures(SummaryFeaturesSettings(path=path, name="tmean"))
    run = tmp_path / "run"
    run.mkdir()
    check_recorded(run, None)  # trained and evaluated with the default condition
    with pytest.raises(ValueError, match="trained with summary features None"):
        check_recorded(run, features)
    features.record(run)
    check_recorded(run, features)
    with pytest.raises(ValueError, match="this evaluation uses None"):
        check_recorded(run, None)
    other_path, _ = _file(tmp_path, [[1]], seed=1)
    other = SummaryFeatures(SummaryFeaturesSettings(path=other_path, name="tmean"))
    with pytest.raises(ValueError):
        check_recorded(run, other)  # same name, different file: refused


def test_campaign_trains_on_features_without_prompt_requests(
    online_campaign,  # noqa: F811
    tmp_path,
):
    cfg, _, requests = online_campaign
    rows = load_local_inputs(cfg).rows
    prompts = [r["input_ids"][: r["prompt_length"]] for r in rows]
    path, _ = _file(tmp_path, prompts)
    cfg.online.summary_features = SummaryFeaturesSettings(path=path, name="tmean")
    assert campaign.run_campaign(cfg, "all")["runs"] == 4
    lengths = {len(p) for p in prompts}
    # No prompt-only extraction: the generator inputs come from the file.
    assert requests
    assert not [r for r in requests if len(r) in lengths]
    checked = 0
    for checkpoint in cfg.output_root.rglob("checkpoint.pt"):
        state = torch.load(checkpoint, weights_only=False)["model"]
        encoder = [v for k, v in state.items() if k == "encoder.0.weight"]
        if not encoder:
            continue  # ordinary LoRA arm: no generator
        assert encoder[0].shape[1] == WIDTH + 1  # features + prompt length
        recorded = json.loads((checkpoint.parent / "summary_features.json").read_text())
        assert recorded["name"] == "tmean"
        assert recorded["width"] == WIDTH
        checked += 1
    assert checked


def test_missing_prompt_fails_loudly(online_campaign, tmp_path):  # noqa: F811
    cfg, _, _ = online_campaign
    path, _ = _file(tmp_path, [[999, 998]])
    cfg.online.summary_features = SummaryFeaturesSettings(path=path, name="tmean")
    with pytest.raises(KeyError, match="No tmean features"):
        campaign.run_campaign(cfg, "all")


def test_window_mean_pool(online_campaign):  # noqa: F811
    from speculators.generator.summary_features import (  # noqa: PLC0415
        check_pool,
        pool_states,
        record_pool,
        summary_condition,
    )

    cfg, _, _ = online_campaign
    states = torch.randn(10, 3, 4, dtype=torch.bfloat16)
    assert torch.equal(pool_states(states, 7, cfg.online), states[6, :-1].flatten().float())
    assert summary_condition(cfg.online) == "last"
    cfg.online.summary_pool, cfg.online.summary_window = "window_mean", 4
    expected = states[3:7, :-1].float().mean(0).flatten()
    assert torch.allclose(pool_states(states, 7, cfg.online), expected)
    # fewer positions than the window at the start of a row
    assert torch.allclose(pool_states(states, 2, cfg.online), states[:2, :-1].float().mean(0).flatten())
    assert summary_condition(cfg.online) == {"pool": "window_mean", "window": 4}
    run = cfg.output_root / "pool-run"
    run.mkdir(parents=True)
    check_pool(run, None)
    record_pool(run, cfg.online)
    check_pool(run, cfg.online)
    with pytest.raises(ValueError, match="summary pool"):
        check_pool(run, None)


def test_campaign_trains_with_window_mean(online_campaign):  # noqa: F811
    cfg, _, _ = online_campaign
    cfg.online.summary_pool = "window_mean"
    cfg.online.summary_window = 3
    assert campaign.run_campaign(cfg, "all")["runs"] == 4
    recorded = [json.loads(p.read_text()) for p in cfg.output_root.rglob("summary_pool.json")]
    assert recorded
    assert all(r == {"pool": "window_mean", "window": 3} for r in recorded)


def test_no_upfront_summaries_pools_from_full_rows(online_campaign):  # noqa: F811
    """summaries_upfront false: no prompt-only requests; inputs come from the rows' own
    full extractions (cut-point rows, whose prompt is prompt + c)."""
    cfg, _, requests = online_campaign
    cfg.online.summaries_upfront = False
    cfg.online.summary_pool = "window_mean"
    rows = load_local_inputs(cfg).rows
    lengths = {r["prompt_length"] for r in rows}
    full = {r["seq_len"] for r in rows}
    assert campaign.run_campaign(cfg, "all")["runs"] == 4
    assert requests
    assert not [r for r in requests if len(r) in lengths - full]
