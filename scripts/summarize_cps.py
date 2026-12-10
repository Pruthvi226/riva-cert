"""Validate development cost ledgers and publish aggregate evidence without oracle labels."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import spearmanr


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verified_replay(data):
    pool, outcome, target = map(set, (data["pool_ids"], data["outcome_ids"], data["target_ids"]))
    if pool & outcome or pool & target or outcome & target or len(pool) != len(data["pool_ids"]):
        raise ValueError("Replay roles overlap or duplicate")
    reference_cost = data.get("reference_cost", 1)
    initial = set(data["initial"]) | set(data["calibration"])
    setup = None
    for method, result in data["results"].items():
        if len(result["final_probabilities"]) != len(data["outcome_ids"]):
            raise ValueError("Outcome predictions and IDs disagree")
        votes, refs = set(), set()
        costs = {}
        spent = 0
        for row in result["ledger"]:
            index, action = row["index"], row["action"]
            if not 0 <= index < len(pool) or row["value"] not in (0, 1):
                raise ValueError("Invalid purchase identity or outcome")
            if action == "vote" and row["cost"] == 1 and index not in votes:
                votes.add(index)
            elif (action == "reference" and row["cost"] == reference_cost and index in votes
                  and index in data["calibration"] and index not in refs):
                refs.add(index)
            else:
                raise ValueError("Duplicate, unpurchased or mispriced evidence")
            spent += row["cost"]
            costs[spent] = len(refs)
        prefix = result["ledger"][:len(initial) + 4]
        if setup is None:
            setup = prefix
        if (setup != prefix or {r["index"] for r in prefix if r["action"] == "vote"} != initial
                or spent != data["budgets"][-1]):
            raise ValueError("Matched allocation or maximum budget check failed")
        for c in result["checkpoints"]:
            if costs[c["budget"]] != c["references"]:
                raise ValueError("Reported reference counts do not match purchased evidence")
        if method.startswith("pair_") and len(result["decisions"]) == 0:
            raise ValueError("Missing optimized decision sequence")
    methods = data["results"]
    if {"pair_dense", "pair_screened"} <= methods.keys():
        dense, screened = methods["pair_dense"], methods["pair_screened"]
        if dense["ledger"] != screened["ledger"] or dense["checkpoints"] != screened["checkpoints"]:
            raise ValueError("Dense and screened action trajectories differ")
    return setup


def outcome_rows(data, method, result):
    rows = []
    for row in result["checkpoints"]:
        outcomes = row["outcomes"]
        rows.append({"seed": data["seed"], "budget": row["budget"], "method": method,
                     "worst_brier": max(x["brier"] for x in outcomes.values()),
                     "average_domain_brier": mean(x["brier"] for x in outcomes.values()),
                     "worst_balanced_accuracy": min(x["balanced_accuracy"] for x in outcomes.values()),
                     "worst_macro_f1": min(x["macro_f1"] for x in outcomes.values()),
                     "references": row["references"], "domains": outcomes})
    return rows


def search_summary(data):
    rows = []
    for dimension, size, scenario in sorted({(c["dimension"], c["size"], c["scenario"])
                                             for c in data["cases"]}):
        cases = [c for c in data["cases"] if (c["dimension"], c["size"], c["scenario"])
                 == (dimension, size, scenario)]
        for method in cases[0]["summary"]:
            metrics = [c["summary"][method] for c in cases]
            rows.append({"dimension": dimension, "size": size, "scenario": scenario, "method": method,
                         "median_query_ms": median(m["median_seconds"] for m in metrics) * 1000,
                         "optimum_recall": mean(m["exact_optimum_recall"] for m in metrics),
                         "exact_scores_fraction": mean(m["mean_exact_evaluated_fraction"] for m in metrics),
                         "max_objective_error": max(m["max_objective_error"] for m in metrics),
                         "replicate_queries": sum(len(c["queries"][method]) for c in cases),
                         "median_setup_ms": median(c["setup_seconds"] for c in cases) * 1000})
    return rows


def office_rows(path):
    data = json.loads(path.read_text())
    initial = None
    for method, result in data["results"].items():
        ids = [a["index"] for a in result["ledger"]]
        if (len(ids) != len(set(ids)) or len(ids) != data["budgets"][-1]
                or not all(0 <= idx < len(data["pool"]) for idx in ids)
                or any(a["cost"] != 1 for a in result["ledger"])
                or ids[:len(data["initial"])] != data["initial"]):
            raise ValueError("Mismatched OfficeHome labels or budgets")
        prefix = result["ledger"][:len(data["initial"])]
        if initial is not None and initial != prefix:
            raise ValueError("OfficeHome initial evidence differs")
        initial = prefix
        for row in result["checkpoints"]:
            yield {"fold": data["fold"], "seed": data["seed"], "method": method, **row,
                   "worst_balanced_accuracy": min(m["balanced_accuracy"] for m in row["scores"].values())}


def roles_for(root, dataset):
    if dataset == "camelyon17":
        import pandas as pd

        data = pd.read_parquet(root / "camelyon17_development/manifest.parquet")
        if (data.patient_id.nunique() != 26 or data.groupby("patient_id").role.nunique().gt(1).any()
                or data.groupby("slide_id").role.nunique().gt(1).any() or set(data.hospital) != {0, 3, 4}):
            raise ValueError("CAMELYON17 development groups failed verification")
        return dict(zip(data.sample_id, data.role, strict=True))
    with np.load(root / (dataset + "_channel") / "features.npz") as data:
        if dataset == "midog25":
            specimen_roles = {}
            for specimen, role in zip(data["specimen"], data["role"], strict=True):
                if specimen_roles.setdefault(specimen, role) != role:
                    raise ValueError("MIDOG specimen crosses replay roles")
        if len(set(data["ids"])) != len(data["ids"]):
            raise ValueError("Image cache contains duplicate IDs")
        return dict(zip(data["ids"].tolist(), data["role"].tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--artifacts", default=Path("artifacts"), type=Path)
    args = parser.parse_args()
    root = args.run_dir
    benchmark_path = root / "search_batched.json"
    benchmark = json.loads(benchmark_path.read_text())
    sources = {benchmark_path.relative_to(root).as_posix(): digest(benchmark_path)}
    verified = {}
    results, regression, scopes, timings = {}, {}, {}, {}
    roles = {key: roles_for(args.artifacts, key) for key in ("camelyon17", "cifar10n", "midog25")}
    files = sorted(p for directory in ("replay", "ablations", "midog") for p in (root / directory).glob("*.json"))
    for path in files:
        data = json.loads(path.read_text())
        key = data["dataset"]
        prefix = verified_replay(data)
        observed_roles = roles[key]
        calibration = set(data["calibration"])
        if (any(observed_roles[i] != "outcome" for i in data["outcome_ids"])
                or any(observed_roles[i] != "scoring" for i in data["target_ids"])
                or any(observed_roles[i] != ("scoring" if j in calibration else "pool")
                       for j, i in enumerate(data["pool_ids"]))):
            raise ValueError("Replay IDs conflict with development role provenance")
        run_id = (key, data["seed"])
        split = tuple(data[k] for k in ("pool_ids", "target_ids", "outcome_ids"))
        if run_id in verified and verified[run_id] != (prefix, split):
            raise ValueError("Ablation and primary replay roles or initial evidence differ")
        verified[run_id] = (prefix, split)
        scopes[key] = {"scope": data["scope"], "reference_cost": data.get("reference_cost", 1)}
        for method, values in data["results"].items():
            results.setdefault(key, []).extend(outcome_rows(data, method, values))
            timings.setdefault(key, []).append({"method": method, "seed": data["seed"],
                                                 "seconds": values["elapsed_seconds"]})
            decisions = [d for d in values["decisions"] if "predicted_gain" in d]
            if len(decisions) >= 3:
                gain, brier = (np.array([d[k] for d in decisions])
                               for k in ("predicted_gain", "actual_brier_change"))
                coefficient = spearmanr(gain, brier).statistic if np.ptp(gain) and np.ptp(brier) else None
                regression.setdefault(key, []).append({"method": method, "seed": data["seed"],
                    "coefficient": coefficient, "steps": len(decisions), "gains": gain.tolist(), "changes": brier.tolist()})
        sources[path.relative_to(root).as_posix()] = digest(path)
    baseline = []
    for path in sorted((root / "officehome").glob("*.json")):
        baseline.extend(office_rows(path))
        sources[path.relative_to(root).as_posix()] = digest(path)
    expected_seeds = set(range(42, 47))
    if set(results) != {"camelyon17", "cifar10n", "midog25"}:
        raise ValueError("Missing development replays")
    for key in results:
        for method in set(r["method"] for r in results[key]):
            rows = [r for r in results[key] if r["method"] == method]
            if len(rows) != 20 or {r["seed"] for r in rows} != expected_seeds:
                raise ValueError("Incomplete paired replay grid")
    if len(baseline) != 144:
        raise ValueError("Incomplete OfficeHome grid")
    memory = []
    for path in sorted((root / "memory").glob("*.json")):
        memory.extend(json.loads(path.read_text()))
        sources[path.relative_to(root).as_posix()] = digest(path)
    data = {"run_root": str(root), "source_sha256": sources, "search_git_sha": benchmark["git_sha"],
            "search": search_summary(benchmark), "replay": results, "scope": scopes,
            "search_memory": memory, "surrogate_association": regression, "replay_timings": timings,
            "officehome": baseline}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
