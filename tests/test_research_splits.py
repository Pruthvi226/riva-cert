import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_data_manifests import officehome_folds


def test_duplicates_are_grouped_or_removed_without_labels():
    pool = pd.DataFrame({
        "sample_id": list("abcdef"), "checksum": ["x", "x", "y", "y", "z", "w"],
        "domain_id": ["a", "b", "a", "a", "b", "b"],
    })
    folds, summary = officehome_folds(pool, 42)
    assert summary["removed_samples"] == 2
    assert "x" not in set(folds.checksum)
    assert folds.groupby(["held_out_domain", "checksum"]).split.nunique().eq(1).all()
    assert (folds.split.eq("test") == folds.domain_id.eq(folds.held_out_domain)).all()
