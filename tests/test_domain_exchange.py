import numpy as np
import pytest
from pathlib import Path

from riva_cert.acquisition.domain_exchange import solve_catalog


def test_exchange_checks_all_domains_and_reuses_scores():
    data = np.array([[0., 4., 0.], [1., 0., 3.], [2., 2., 2.]])

    def evaluate(indices, domains):
        return data[np.ix_(indices, domains)]

    ordinary = solve_catalog(3, 3, evaluate, method="exchange", start_domain=0, chunk_size=1)
    cached = solve_catalog(3, 3, evaluate, method="cached_exchange", start_domain=0, chunk_size=1)
    assert ordinary["index"] == cached["index"] == 2
    assert ordinary["objective"] == cached["lower_bound"] == 2
    assert ordinary["certified"] and cached["certified"]
    assert cached["active_domains"] == [0, 1, 2]
    assert cached["domain_evaluations"] == data.size
    assert ordinary["domain_evaluations"] > data.size


def test_timeout_keeps_feasible_incumbent_and_no_unproved_bound():
    result = solve_catalog(1, 3, lambda i, d: np.ones((len(i), len(d))),
                           method="cached_exchange", start_domain=0, seconds=0)
    assert result["index"] == 0 and result["objective"] == 1
    assert result["lower_bound"] is None and not result["certified"]


def test_catalog_rejects_bad_evaluator_shape():
    with pytest.raises(ValueError, match="Evaluator"):
        solve_catalog(2, 3, lambda i, d: np.array([0.]), method="exhaustive", start_domain=0)


def test_posterior_batch_scores_match_direct_inversion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from benchmark_published_optimizers import PosteriorMenu

    precision = np.array([[2., .7], [.7, 3.]])
    targets = np.array([[[1., .3], [.3, .5]], [[2., -.5], [-.5, 1.]]])
    actions = np.array([[.2, .8], [1., .5], [.3, -.2]])
    batches = np.array([[0, 1], [0, 2], [1, 2]])
    menu = PosteriorMenu(precision, targets, actions, batches, persist_posterior=True)
    expected = [np.einsum("dij,ji->d", targets, np.linalg.inv(precision+actions[s].T@actions[s]))
                for s in batches]
    np.testing.assert_allclose(menu.scores(np.arange(3), [0, 1]), expected)
    np.testing.assert_allclose(menu.scores(np.arange(3), [0]), np.array(expected)[:, :1])
    assert menu.factorizations == len(batches)
