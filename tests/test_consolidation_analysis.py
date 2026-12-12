from pathlib import Path
import pytest


def test_confirmatory_cluster_grid_rejects_missing_pairs_and_preserves_primary(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import analyze_confirmatory_predictions as report

    rows = [
        dict(method=method, seed=seed, budget=budget, domain="domain", unit="cluster",
             brier_positive_tp_tn=[.2, .5, .4, .4] if method == "adaptive_info" else [.3, .5, .3, .3])
        for method in report.METHODS for seed in report.SEEDS for budget in report.BUDGETS
    ]
    result = report.analyze({"records": rows}, minimum_units=5, replicates=2)
    assert result["methods"]["adaptive_info"] == pytest.approx(.8)
    assert result["paired_effects"]["random"]["mean"] == pytest.approx(.2)
    assert result["paired_effects"]["random"]["conditional_ci"] is None
    assert report.holm([.01, .04, .02]) == {0: .03, 1: .04, 2: .04}
    with pytest.raises(ValueError, match="paired unit"):
        report.analyze({"records": rows[:-1]}, minimum_units=5, replicates=2)
