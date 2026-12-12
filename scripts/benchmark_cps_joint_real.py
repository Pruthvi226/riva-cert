"""Fit classifier/channel heads using recovered development purchase ledgers."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_dominance import time_searches
from run_channel_replay import digest, group_targets
from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.models.binary_channel import fit, noisy_rows, precision, predictive_targets, reference_rows


DATASETS = ("camelyon17", "cifar10n", "midog25")
SEEDS = (42, 43, 44, 45, 46)
BUDGETS = (48, 68)


def recovered_features(dataset, base, clean, provenance):
    if dataset == "camelyon17":
        manifest = base / "artifacts/camelyon17_development/manifest.parquet"
        if digest(manifest) != provenance["manifest_sha256"]:
            raise ValueError("CAMELYON17 manifest changed")
        table = pd.read_parquet(manifest).sort_values("sample_id")
        if set(table.hospital) != {0, 3, 4} or table.groupby("patient_id").role.nunique().gt(1).any():
            raise ValueError("Unexpected CAMELYON17 development split")
        chunks = clean / "artifacts/camelyon17_resnet50"
        features = {}
        for name, sha in provenance["embedding_chunks"].items():
            path = chunks / name
            if digest(path) != sha:
                raise ValueError("CAMELYON17 embedding chunk changed")
            with np.load(path) as encoded:
                features.update(zip(encoded["sample_ids"], encoded["features"], strict=True))
        return (table.sample_id.to_numpy(), np.stack([features[i] for i in table.sample_id]),
                table.role.to_numpy(), table.hospital.to_numpy(), table.patient_id.to_numpy())
    cache = base / f"artifacts/{dataset}_channel/features.npz"
    if digest(cache) != provenance["cache_sha256"]:
        raise ValueError("Embedding cache changed")
    with np.load(cache) as encoded:
        ids = encoded["ids"]
        domain = encoded["domain"] if dataset == "midog25" else np.zeros(len(ids))
        units = encoded["specimen"] if dataset == "midog25" else ids
        return ids, encoded["features"], encoded["role"], domain, units


def fit_budget(run, budget, candidate_features):
    votes = np.full(len(candidate_features), -1)
    refs = votes.copy()
    spent = 0
    for action in run["results"]["pair_dense"]["ledger"]:
        if spent + action["cost"] > budget:
            break
        (votes if action["action"] == "vote" else refs)[action["index"]] = action["value"]
        spent += action["cost"]
    paid = votes >= 0
    start = perf_counter()
    params = fit(candidate_features[paid], votes[paid], refs[paid])
    elapsed_ms = (perf_counter() - start) * 1000
    return params, votes, refs, elapsed_ms, spent


def evaluate(dataset, base, clean, *, geometry_audit=None, trajectory_audit=None, seed_filter=SEEDS, budgets=BUDGETS):
    root = base / "runs/cps_development_2026_12_09" / ("midog" if dataset == "midog25" else "replay")
    runs = [json.loads((root / f"{dataset}-{seed}.json").read_text(encoding="utf-8")) for seed in seed_filter]
    ids, features, roles, domains, units = recovered_features(dataset, base, clean, runs[0]["provenance"])
    dim = runs[0]["dimensions"]
    if any(r["provenance"] != runs[0]["provenance"] or r["dimensions"] != dim for r in runs):
        raise ValueError("Archived runs do not share feature provenance")
    projection = np.random.default_rng(0).normal(0, dim**-.5, (features.shape[1], dim))
    features = features @ projection
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    features = np.column_stack([features, np.ones(len(features))])
    lookup = {key: i for i, key in enumerate(ids)}
    records = []
    for run in runs:
        pool = np.array([lookup[i] for i in run["pool_ids"]])
        scoring = np.array([lookup[i] for i in run["target_ids"]])
        calibration = np.array(run["calibration"])
        if (set(roles[pool]) - {"pool", "scoring"} or set(roles[scoring]) != {"scoring"}
                or set(roles[pool[calibration]]) != {"scoring"} or np.intersect1d(pool, scoring).size):
            raise ValueError("Unexpected development role crossing")
        candidate_features = features[pool]
        targets = group_targets(features[scoring], domains[scoring], units[scoring])
        reference_costs = {row["cost"] for row in run["results"]["pair_dense"]["ledger"]
                           if row["action"] == "reference"}
        if len(reference_costs) != 1:
            raise ValueError("Archived reference purchases do not have one common cost")
        reference_cost = reference_costs.pop()
        if run.get("reference_cost", reference_cost) != reference_cost:
            raise ValueError("Archived reference cost disagrees with the purchases")
        for budget in budgets:
            params, votes, refs, fit_ms, spent = fit_budget(run, budget, candidate_features)
            paid = votes >= 0
            remaining = calibration[(votes[calibration] >= 0) & (refs[calibration] < 0)]
            metadata = dict(seed=run["seed"], fit_budget=budget, spent=spent, fit_ms=fit_ms,
                            candidates=len(remaining), training_labels=int(paid.sum()),
                            reference_labels=int((refs >= 0).sum()))
            if not len(remaining):
                records.append({**metadata, "queries": 0})
                continue
            geometry_start = perf_counter()
            matrix = precision(params, candidate_features[paid], votes[paid], refs[paid])
            factors = [np.linalg.qr(t, mode="r") for t in predictive_targets(params, targets)]
            _, updates = reference_rows(params, candidate_features[remaining], votes[remaining])
            probs, actions = noisy_rows(params, candidate_features[(votes < 0) & (roles[pool] == "pool")])
            queries = actions[np.argsort(abs(probs - .5), kind="stable")[:12]]
            if trajectory_audit is not None:
                metadata['geometry_ms'] = (perf_counter()-geometry_start)*1000
                audit = trajectory_audit(metadata, matrix, factors, queries, updates, remaining, reference_cost, params)
                records.append(dict(**metadata, queries=int(audit is not None), domains=len(factors), audit=audit))
                continue
            start = perf_counter()
            design = PartnerDesign(matrix, factors, updates, np.full(len(updates), reference_cost))
            setup_ms = (perf_counter() - start) * 1000
            if geometry_audit is not None:
                audit = geometry_audit(design, queries[0], 1 + reference_cost, 1) if len(queries) else None
                records.append(dict(**metadata, queries=int(bool(len(queries))), domains=len(factors), audit=audit))
                continue
            methods = {
                "dense": lambda u, b: design.exhaustive(u, b, 1),
                "cascade": lambda u, b: design.screened_domains(u, b, 1),
                "independent": lambda u, b: design.screened_domains(u, b, 1, domain_envelope=True),
                "joint": lambda u, b: design.screened_domains(u, b, 1, joint_envelope=True),
            }
            timings = time_searches(methods, queries, [1 + reference_cost], run["seed"], None)
            methods_summary = {}
            for method in methods:
                measurements = [r[method] for r in timings]
                methods_summary[method] = dict(query_ms=median(r["query_ms"] for r in measurements),
                                               index_matches=sum(r["same_index"] for r in measurements),
                                               max_error=max(r["error"] for r in measurements))
                if measurements[0]["domains"] is not None:
                    methods_summary[method]["active_domains"] = median(r["domains"] for r in measurements)
            records.append(dict(**metadata, setup_ms=setup_ms, queries=len(timings), domains=len(factors),
                                methods=methods_summary))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version-two", type=Path, required=True)
    parser.add_argument("--version-one", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        results = {dataset: evaluate(dataset, args.version_two, args.version_one) for dataset in DATASETS}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
