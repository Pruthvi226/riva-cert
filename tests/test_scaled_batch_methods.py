"""Check the scaling adapters against direct, unchanged trace calculations."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from scaled_batch_methods import capped, greedy, residual
sys.path.pop(0)


def test_matched_bait_greedy_and_pruning_match_independent_objective():
    rng = np.random.default_rng(174)
    a, q = rng.normal(size=(14, 5)), rng.normal(size=(8, 5))
    m, w = np.eye(5)*3, (q.T@q)[None]
    choose = []
    for _ in range(8):
        choose.append(min((i for i in range(len(a)) if i not in choose),
                          key=lambda i: residual(m, w, a[choose+[i]])[0]))
    while len(choose) > 4:
        lose = min(choose, key=lambda j: residual(m, w, a[[i for i in choose if i != j]])[0])
        choose.remove(lose)
    np.testing.assert_array_equal(greedy(m, w, a, 4, backward=True), choose)


def test_unchanged_singleton_trace_matches_direct_minimax():
    rng = np.random.default_rng(178)
    a, z = rng.normal(size=(16, 4)), rng.normal(size=(3, 4, 4))
    w = z@z.transpose(0, 2, 1)
    m = np.eye(4)*2
    chosen, result = capped(m, w, a, 1, {})
    direct = [residual(m, w, a[[i]]).max() for i in range(len(a))]
    assert chosen[0] == np.argmin(direct)
    np.testing.assert_allclose(result["objective"], min(direct))
