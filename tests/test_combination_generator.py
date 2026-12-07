"""组合生成器测试（§7.7）。"""

import numpy as np
import pandas as pd

from src.prediction.combination_generator import generate_candidates


def scores_df(numbers, values):
    return pd.DataFrame({"number": numbers, "score": values})


def valid_candidate(c):
    return (
        len(c.reds) == 6
        and len(set(c.reds)) == 6
        and all(1 <= x <= 33 for x in c.reds)
        and 1 <= c.blue <= 16
    )


def test_generates_valid_candidates():
    r = scores_df(list(range(1, 34)), np.arange(33))
    b = scores_df(list(range(1, 17)), np.arange(16))
    g = generate_candidates(r, b, candidate_count=5, seed=1)
    assert len(g.candidates) == 5
    for c in g.candidates:
        assert valid_candidate(c)


def test_unique_candidates():
    r = scores_df(list(range(1, 34)), np.ones(33))
    b = scores_df(list(range(1, 17)), np.ones(16))
    g = generate_candidates(r, b, candidate_count=10, seed=3)
    keys = {(c.reds, c.blue) for c in g.candidates}
    assert len(keys) == len(g.candidates)


def test_reproducible_with_seed():
    r = scores_df(list(range(1, 34)), np.arange(33))
    b = scores_df(list(range(1, 17)), np.arange(16))
    g1 = generate_candidates(r, b, 5, seed=7)
    g2 = generate_candidates(r, b, 5, seed=7)
    assert [c.reds for c in g1.candidates] == [c.reds for c in g2.candidates]
    assert [c.blue for c in g1.candidates] == [c.blue for c in g2.candidates]


def test_different_seed_differs():
    r = scores_df(list(range(1, 34)), np.ones(33))
    b = scores_df(list(range(1, 17)), np.ones(16))
    g1 = generate_candidates(r, b, 5, seed=1)
    g2 = generate_candidates(r, b, 5, seed=2)
    assert {c.reds for c in g1.candidates} != {c.reds for c in g2.candidates}


def test_uniform_fallback_on_empty_scores():
    empty = pd.DataFrame(columns=["number", "score"])
    g = generate_candidates(empty, empty, candidate_count=3, seed=1)
    assert g.is_uniform_fallback
    assert g.strategy == "uniform"
    for c in g.candidates:
        assert valid_candidate(c)


def test_uniform_flag_forced():
    r = scores_df(list(range(1, 34)), np.arange(33))
    b = scores_df(list(range(1, 17)), np.arange(16))
    g = generate_candidates(r, b, 3, seed=1, uniform=True)
    assert g.is_uniform_fallback


def test_overlap_constraint():
    r = scores_df(list(range(1, 34)), np.arange(33))
    b = scores_df(list(range(1, 17)), np.arange(16))
    g = generate_candidates(r, b, 5, seed=5, max_overlap=2)
    cs = g.candidates
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            assert len(set(cs[i].reds) & set(cs[j].reds)) <= 2


def test_scores_sorted_descending():
    r = scores_df(list(range(1, 34)), np.arange(33))
    b = scores_df(list(range(1, 17)), np.arange(16))
    g = generate_candidates(r, b, 5, seed=1)
    vals = [c.score for c in g.candidates]
    assert vals == sorted(vals, reverse=True)


def test_default_seed_reproducible():
    r = scores_df(list(range(1, 34)), np.ones(33))
    b = scores_df(list(range(1, 17)), np.ones(16))
    g1 = generate_candidates(r, b, 3)
    g2 = generate_candidates(r, b, 3)
    assert g1.seed == g2.seed
    assert [c.reds for c in g1.candidates] == [c.reds for c in g2.candidates]
