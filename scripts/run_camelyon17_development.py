"""Run clean-label replay on disjoint patients inside official WILDS training hospitals."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from prepare_camelyon17_development import TRAINING_CENTERS
from riva_cert.acquisition.crossfit import initial_folds, select_crossfit
from riva_cert.acquisition.point import fit_evidence, select
from riva_cert.models.convex_reference import risk_vectors
from riva_cert.oracle.replay import ReplayOracle
from run_officehome_development import digest


POLICIES = ("random", "entropy", "entropy_full", "eer", "robust_eer", "crossfit_robust_eer")
INITIAL = 32
ROUNDS = 12
SCORING_PER_HOSPITAL = 8
SHORTLIST = 12
PENALTY = 0.1


def metrics(weights, cohorts):
    values = {}
    for hospital, patient_groups in cohorts.items():
        patients = list(patient_groups)
        losses = risk_vectors(weights, list(patient_groups.values()))
        values[str(hospital)] = {"brier": float(losses.mean()),
                                 "patients": dict(zip(patients, losses.tolist(), strict=True))}
    return values


def select_scoring_rows(manifest, rng):
    groups = []
    for _, hospital in manifest.loc[manifest.role == "scoring"].groupby("hospital"):
        patients = list(hospital.groupby("patient_id"))
        if not 2 <= len(patients) <= SCORING_PER_HOSPITAL:
            raise ValueError("Scoring budget does not cover distinct patient clusters")
        base, remainder = divmod(SCORING_PER_HOSPITAL, len(patients))
        for index, (_, patient) in enumerate(patients):
            chosen = rng.choice(patient.index, base + int(index < remainder), replace=False)
            groups.append(manifest.loc[chosen])
    return pd.concat(groups)


def replay(policy, pool_features, pool, truth, labels, initial, candidate_orders, scoring, outcome,
           reused_folds):
    score_policy = policy in {"eer", "robust_eer"}
    scoring_units = sum(len(features) for groups in scoring.values() for features, _ in groups.values())
    scoring_cost = scoring_units if score_policy else 0
    training_budget = INITIAL + ROUNDS + scoring_units - scoring_cost
    oracle = ReplayOracle({sample: truth[sample] for sample in pool}, training_budget)
    initial_observed = [oracle.purchase(pool[index]) for index in initial]
    evidence = {index: labels[label] for index, label in zip(initial, initial_observed, strict=True)}
    rows, purchases = [], []

    def score(weights):
        risks = [group["brier"] for group in metrics(weights, scoring).values()]
        return max(risks) if policy == "robust_eer" else float(np.mean(risks))

    for step in range(training_budget - INITIAL + 1):
        weights = fit_evidence(pool_features, evidence, PENALTY)
        rows.append({"initial_cost": INITIAL, "training_cost": oracle.spent, "scoring_cost": scoring_cost,
                     "reannotation_cost": 0, "total_cost": oracle.spent + scoring_cost,
                     "outcomes": metrics(weights, outcome)})
        if oracle.spent == training_budget:
            break
        unobserved = [index for index in candidate_orders[step] if index not in evidence]
        if policy != "entropy_full":
            unobserved = unobserved[:SHORTLIST]
        if policy == "crossfit_robust_eer":
            selected, utility, rule = select_crossfit(pool_features, evidence, unobserved, weights,
                                                      PENALTY, reused_folds)
        else:
            rule = policy
            scorer = score if score_policy else None
            selected, utility = select("entropy" if policy == "entropy_full" else policy,
                                       pool_features, evidence, unobserved, weights, PENALTY, scorer)
        observed = oracle.purchase(pool[selected])
        evidence[selected] = labels[observed]
        purchases.append({"sample_id": pool[selected], "observed_label": observed, "cost": 1,
                          "utility": utility, "selection_rule": rule})
    return {"initial_labels": initial_observed, "metrics": rows, "acquisitions": purchases,
            "final_weights": weights.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/camelyon17_development"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    manifest_path = args.input / "manifest.parquet"
    manifest = pd.read_parquet(manifest_path).sort_values("sample_id").reset_index(drop=True)
    if (set(manifest.hospital) != TRAINING_CENTERS or not manifest.sample_id.is_unique
            or not manifest.checksum.is_unique or set(manifest.role) != {"pool", "scoring", "outcome"}
            or manifest.groupby("patient_id").role.nunique().gt(1).any()
            or manifest.groupby("slide_id").role.nunique().gt(1).any()):
        raise ValueError("Use only verified and group-disjoint WILDS development roles")
    scoring_rows = select_scoring_rows(manifest, rng)
    root = manifest.loc[manifest.role == "pool"]
    evaluation = manifest.loc[manifest.role == "outcome"]
    retained = pd.concat([root, scoring_rows, evaluation])
    permitted = set(retained.sample_id)
    labels = pd.read_parquet(args.input / "restricted" / "labels.parquet",
                             filters=[("sample_id", "in", list(permitted))])
    if not labels.sample_id.is_unique or set(labels.sample_id) != permitted:
        raise ValueError("Development label table does not match the permitted manifest")
    truth = dict(zip(labels.sample_id, labels.label, strict=True))
    one_hot = np.eye(2)

    provenance = json.loads((args.features / "provenance.json").read_text())
    if provenance["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Embedding manifest differs from development manifest")
    vectors = {}
    chunks = sorted(args.features.glob("*.npz"))
    for path in chunks:
        with np.load(path) as chunk:
            for sample, feature in zip(chunk["sample_ids"], chunk["features"], strict=True):
                if sample in permitted:
                    if sample in vectors:
                        raise ValueError("Duplicate development feature")
                    vectors[sample] = feature
    if set(vectors) != permitted:
        raise ValueError("Development feature cache is incomplete")
    dims = 64
    projection = np.random.default_rng(0).normal(0, dims**-0.5, (2048, dims))
    features = np.stack([vectors[sample] for sample in retained.sample_id]) @ projection
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    features = np.column_stack([features, np.ones(len(features))])
    positions = dict(zip(retained.sample_id, range(len(retained)), strict=True))
    pool = root.sample_id.tolist()

    def cohorts(frame):
        return {
            int(hospital): {
                str(patient): (features[[positions[sample] for sample in group.sample_id]],
                               one_hot[[truth[sample] for sample in group.sample_id]])
                for patient, group in rows.groupby("patient_id")
            }
            for hospital, rows in frame.groupby("hospital")
        }

    scoring = cohorts(scoring_rows)
    outcome = cohorts(evaluation)
    initial = rng.permutation(len(pool))[:INITIAL].tolist()
    reused_folds = initial_folds(initial, root.hospital.tolist())
    orders = [rng.permutation(len(pool)).tolist() for _ in range(ROUNDS + len(scoring_rows))]
    results = {policy: replay(policy, features[:len(pool)], pool, truth, one_hot, initial, orders,
                              scoring, outcome, reused_folds) for policy in POLICIES}
    manifest_report = json.loads((args.input / "subset.json").read_text())
    artifact = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": digest(Path(__file__)), "feature_provenance": provenance,
        "feature_chunks": {path.name: digest(path) for path in chunks}, "manifest_sha256": digest(manifest_path),
        "subset": manifest_report, "scope": "development within official WILDS training hospitals",
        "seed": args.seed, "initial_sample_ids": [pool[index] for index in initial],
        "scoring_sample_ids": scoring_rows.sample_id.tolist(), "projection_dimensions": dims,
        "penalty": PENALTY, "shortlist": SHORTLIST, "results": results,
        "elapsed_seconds": perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
