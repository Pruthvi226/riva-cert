"""Compare larger-budget clean OfficeHome development controls including frozen-head BADGE."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy
from sklearn.metrics import balanced_accuracy_score, f1_score

from riva_cert.acquisition.point import fit_evidence
from riva_cert.oracle.replay import ReplayOracle
from run_officehome_development import digest


BUDGETS = (130, 260, 520, 1040)
INITIAL = 64
BATCH = 32
POLICIES = ("random", "entropy", "badge")
FOLDS = ("Art", "Clipart", "Product", "Real World")


def badge(features, probabilities, size, rng):
    """D² seeding on the last-layer loss gradient using its Kronecker inner product."""
    residual = probabilities.copy()
    residual[np.arange(len(residual)), residual.argmax(axis=1)] -= 1
    squared_norm = np.einsum("ij,ij->i", features, features) * np.einsum("ij,ij->i", residual, residual)
    distance = np.full(len(features), np.inf)
    selected = []
    remaining = np.ones(len(features), dtype=bool)
    index = int(np.argmax(squared_norm))
    for position in range(size):
        selected.append(index)
        remaining[index] = False
        if position == size - 1:
            break
        cross = (features @ features[index]) * (residual @ residual[index])
        distance = np.minimum(distance, np.maximum(0, squared_norm + squared_norm[index] - 2 * cross))
        distance[~remaining] = 0
        total = distance.sum()
        index = int(rng.choice(len(distance), p=distance / total) if total > 0
                    else rng.choice(np.flatnonzero(remaining)))
    return np.array(selected)


def load(development_fold):
    manifests = Path("artifacts/data_manifests")
    fold_path = manifests / "exploratory/officehome_loho.parquet"
    frame = pd.read_parquet(fold_path, filters=[("held_out_domain", "==", development_fold),
                                               ("split", "in", ["pool", "fit"])])
    if (frame.empty or development_fold in set(frame.domain_id) or not frame.sample_id.is_unique
            or frame.checksum.isna().any() or frame.groupby("checksum").split.nunique().gt(1).any()
            or frame.groupby("checksum").domain_id.nunique().gt(1).any()):
        raise ValueError("Require disjoint development-only OfficeHome roles")
    frame = frame.sort_values("sample_id").drop_duplicates(["split", "checksum"])
    allowed = set(frame.sample_id)
    restricted = pd.read_parquet(manifests / "restricted/officehome_labels.parquet",
                                 filters=[("sample_id", "in", list(allowed))]).set_index("sample_id")
    if not restricted.index.is_unique or set(restricted.index) != allowed:
        raise ValueError("Development labels and role manifest disagree")
    classes = {name: i for i, name in enumerate(json.loads((manifests / "officehome_classes.json").read_text()))}
    chunks = sorted(Path("artifacts/officehome_resnet50").glob("*.npz"))
    vectors = {}
    for path in chunks:
        with np.load(path) as chunk:
            for key, embedding in zip(chunk["sample_ids"], chunk["features"], strict=True):
                if key in allowed:
                    if key in vectors:
                        raise ValueError("Duplicate feature cache item")
                    vectors[key] = embedding
    raw = np.stack([vectors[key] for key in frame.sample_id])
    matrix = np.random.default_rng(0).normal(0, 32**-.5, (raw.shape[1], 32))
    x = raw @ matrix
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    x = np.column_stack((x, np.ones(len(x))))
    y = restricted.loc[frame.sample_id, "label"].map(classes).to_numpy()
    provenance = {"fold_sha256": digest(fold_path), "feature_chunks": {p.name: digest(p) for p in chunks}}
    return frame, x, y, provenance


def run(method, seed, pool, features, truth, outcome, initial):
    rng = np.random.default_rng(seed)
    oracle = ReplayOracle(dict(zip(pool, truth, strict=True)), BUDGETS[-1])
    one_hot = np.eye(65)
    evidence = {}
    ledger = []
    results = []

    def purchase(indices):
        for i in indices:
            label = oracle.purchase(pool[i])
            evidence[i] = one_hot[label]
            ledger.append({"index": int(i), "label": int(label), "cost": 1})

    purchase(initial)
    for budget in BUDGETS:
        while oracle.spent < budget:
            weights = fit_evidence(features, evidence, .1)
            remaining = np.array([i for i in range(len(pool)) if i not in evidence])
            size = min(BATCH, budget - oracle.spent)
            if method == "random":
                choice = rng.choice(remaining, size, replace=False)
            else:
                probabilities = softmax(features[remaining] @ weights, axis=1)
                if method == "badge":
                    choice = remaining[badge(features[remaining], probabilities, size, rng)]
                else:
                    information = -np.sum(xlogy(probabilities, probabilities), axis=1)
                    choice = remaining[np.argsort(-information, kind="stable")[:size]]
            purchase(choice)
        weights = fit_evidence(features, evidence, .1)
        scores, predictions = {}, {}
        for domain, (x, y) in outcome.items():
            p = softmax(x @ weights, axis=1)
            predicted = p.argmax(axis=1)
            predictions[domain] = predicted.tolist()
            scores[domain] = {"balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
                              "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
                              "brier": float(np.mean(np.sum((p - one_hot[y])**2, axis=1)))}
        results.append({"budget": budget, "scores": scores})
    return {"checkpoints": results, "ledger": ledger, "weights": weights.tolist(),
            "final_predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    frame, x, y, provenance = load(args.fold)
    train = frame.split.to_numpy() == "pool"
    test = ~train
    pool = frame.loc[train, "sample_id"].tolist()
    initial = np.random.default_rng(args.seed).choice(len(pool), INITIAL, replace=False)
    domains = frame.domain_id.to_numpy()
    mask = {d: test & (domains == d) for d in sorted(set(domains))}
    outcome = {d: (x[m], y[m]) for d, m in mask.items()}
    record = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": digest(Path(__file__)), "provenance": provenance,
        "fold": args.fold, "seed": args.seed, "budgets": BUDGETS, "batch_size": BATCH,
        "pool": pool, "outcome": {d: frame.loc[m, "sample_id"].tolist() for d, m in mask.items()},
        "initial": initial.tolist(), "results": {p: run(p, args.seed, pool, x[train], y[train], outcome,
                                                       initial) for p in POLICIES},
        "elapsed_seconds": perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
