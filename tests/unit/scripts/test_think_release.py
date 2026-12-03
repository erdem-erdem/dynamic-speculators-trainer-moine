"""t0001 thinking release helpers: template switch, think/answer split, quotas, held-out split and subset layout."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/dflash_port/thinkdata"))

import build_think_release as b  # noqa: E402


def test_thinking_prompt_strips_empty_think_block():
    assert b.thinking_prompt([1, 2, 151667, 271, 151668, 271]) == [1, 2]
    with pytest.raises(ValueError):
        b.thinking_prompt([1, 2, 3, 4, 5])


def test_split_think():
    assert b.split_think([5, 6, b.THINK_END, 7, 8, b.IM_END]) == (3, 3, True)
    assert b.split_think([5, 6, 7]) == (3, 0, False)


def test_tail_period_detects_loop():
    loop = [1, 2, 3] * 400
    assert b.tail_period(loop) == 3
    rng = np.random.default_rng(0)
    assert b.tail_period(list(rng.integers(0, 50_000, 1200))) is None


@pytest.mark.parametrize("avail,total,want", [
    ({"a": 10, "b": 10}, 20, {"a": 10, "b": 10}),
    ({"code": 20_752, "math": 25_288, "stem": 27_200, "chat": 27_107}, 100_000,
     {"code": 20_752, "math": 25_288, "stem": 26_980, "chat": 26_980}),
    ({"a": 3, "b": 100, "c": 100}, 100, {"a": 3, "b": 49, "c": 48}),
])
def test_allocate(avail, total, want):
    assert b.allocate(avail, total) == want


def test_allocate_too_few():
    with pytest.raises(ValueError):
        b.allocate({"a": 1}, 2)


def test_held_out_disjoint_and_ordered():
    n_val = b.VAL_PER_CAT + b.TEST_PER_CAT + 7
    c = pd.DataFrame({"source_split": ["train"] * 20 + ["validation"] * n_val})
    val, test, train = b.held_out(c, np.random.default_rng(0))
    assert len(val) == b.VAL_PER_CAT and len(test) == b.TEST_PER_CAT
    assert train[:20] == list(range(20)) and len(train) == 27
    assert not (set(val) & set(test)) and not ((set(val) | set(test)) & set(train))
    assert all(c.source_split[i] == "validation" for i in val + test)


def test_subset_layout():
    held = {"validation": list(range(150)), "test": list(range(150))}
    tr, hs = b.subset_layout(2_500, held)
    assert tr[0] == 0 and tr[999] == 0 and tr[1000] == 1 and tr[-1] == 2
    assert sorted(set(hs["validation"])) == list(b.VAL_SUBSETS)
    assert sorted(set(hs["test"])) == list(b.TEST_SUBSETS)
    assert all(hs["validation"].count(s) == b.HELD_PER_SUBSET for s in b.VAL_SUBSETS)
