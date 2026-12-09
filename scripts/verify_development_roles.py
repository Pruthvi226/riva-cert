"""Check purchases against the label-free development role manifests."""
import argparse
import json
from pathlib import Path

import pandas as pd

from run_officehome_development import digest


def verify_training(path, run, pool):
    initial = set(run["initial_sample_ids"])
    if not initial <= pool:
        raise ValueError(f"{path}: initial purchases outside the development pool")
    for policy, record in run["results"].items():
        purchased = initial.copy()
        for acquisition in record["acquisitions"]:
            item = acquisition["sample_id"]
            if item not in pool or item in purchased:
                raise ValueError(f"{path}: invalid training purchase for {policy}")
            purchased.add(item)


def verify_officehome(paths, folds_path):
    folds = pd.read_parquet(folds_path)
    fingerprint = digest(folds_path)
    for path in paths:
        run = json.loads(path.read_text())
        held_out = run["held_out_domain"]
        fold = folds.loc[folds.held_out_domain.eq(held_out) & folds.split.ne("test")]
        if (run["fold_sha256"] != fingerprint or fold.empty or held_out in set(fold.domain_id)
                or fold.groupby("checksum").split.nunique().gt(1).any()):
            raise ValueError(f"{path}: wrong folds or overlapping development roles")
        for domain, ids in run["audit_sample_ids"].items():
            scoring = fold.loc[fold.split.eq("audit") & fold.domain_id.eq(domain), "sample_id"]
            if not set(ids) <= set(scoring):
                raise ValueError(f"{path}: scoring purchases outside the declared domain and role")
        verify_training(path, run, set(fold.loc[fold.split.eq("pool"), "sample_id"]))


def verify_camelyon17(paths, manifest_path):
    manifest = pd.read_parquet(manifest_path)
    fingerprint = digest(manifest_path)
    if (set(manifest.hospital) != {0, 3, 4} or set(manifest.role) != {"pool", "scoring", "outcome"}
            or manifest.groupby("patient_id").role.nunique().gt(1).any()
            or manifest.groupby("slide_id").role.nunique().gt(1).any()
            or not manifest.checksum.is_unique):
        raise ValueError("Expected disjoint manifest roles within official training hospitals")
    pool = set(manifest.loc[manifest.role.eq("pool"), "sample_id"])
    scoring = set(manifest.loc[manifest.role.eq("scoring"), "sample_id"])
    outcome = manifest.loc[manifest.role.eq("outcome")].groupby("hospital").patient_id
    expected = {str(hospital): set(patients.astype(str)) for hospital, patients in outcome}
    for path in paths:
        run = json.loads(path.read_text())
        if run["manifest_sha256"] != fingerprint or not set(run["scoring_sample_ids"]) <= scoring:
            raise ValueError(f"{path}: wrong manifest or scoring purchase outside the declared role")
        verify_training(path, run, pool)
        for record in run["results"].values():
            for step in record["metrics"]:
                actual = {hospital: set(cohort["patients"]) for hospital, cohort in step["outcomes"].items()}
                if actual != expected:
                    raise ValueError(f"{path}: unexpected development outcome cohorts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--artifact-directory", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    officehome = sorted((args.run_directory / "officehome").glob("*/*_*.json"))
    camelyon17 = sorted((args.run_directory / "camelyon17").glob("seed_*.json"))
    if not officehome or not camelyon17:
        parser.error("Expected run artifacts for both OfficeHome and CAMELYON17")
    verify_officehome(officehome, args.artifact_directory / "data_manifests/exploratory/officehome_loho.parquet")
    verify_camelyon17(camelyon17, args.artifact_directory / "camelyon17_development/manifest.parquet")
    print(f"Verified development roles for {len(officehome)} OfficeHome and {len(camelyon17)} CAMELYON17 runs")


if __name__ == "__main__":
    main()
