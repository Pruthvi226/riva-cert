"""Run development-only, reference-supported binary annotation replay."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.models.binary_channel import fit, noisy_rows, precision, predictive_targets, reference_rows


POLICIES = ("random", "entropy", "fixed", "greedy", "pair_dense", "pair_screened")
BUDGETS = (48, 68, 96, 130)
SHORTLIST = 12
INITIAL_TRAIN = 24
INITIAL_VOTES = 16
INITIAL_REF = 4


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Observations:
    """Expose acquired evidence through chargeable actions on replay-eligible items."""

    def __init__(self, votes, references, initial, calibration):
        self._votes = votes
        self._reference = references
        self.calibration = frozenset(calibration)
        self.votes = np.full(len(votes), -1)
        self.references = self.votes.copy()
        self.ledger = []
        for i in initial:
            self.purchase("vote", i)
        for i in calibration:
            self.purchase("vote", i)
        # Buy reference support from both observed vote strata where possible.
        ordered = sorted(calibration, key=lambda i: self.votes[i])
        for i in ordered[:INITIAL_REF // 2] + ordered[-(INITIAL_REF // 2):]:
            self.purchase("reference", i)

    def purchase(self, action, index):
        if action == "vote" and self.votes[index] < 0:
            self.votes[index] = self._votes[index]
            value = self.votes[index]
        elif (action == "reference" and index in self.calibration
              and self.votes[index] >= 0 and self.references[index] < 0):
            self.references[index] = self._reference[index]
            value = self.references[index]
        else:
            raise ValueError("Invalid or repeated annotation action")
        self.ledger.append({"action": action, "index": int(index), "value": int(value), "cost": 1})


def group_targets(features, domains, units):
    results = []
    for domain in np.unique(domains):
        mask = domains == domain
        group = units[mask]
        _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
        results.append((features[mask], 1 / (len(counts) * counts[inverse])))
    return results


def evaluator(features, reference, domains, units):
    cohorts = []
    for domain in np.unique(domains):
        mask = domains == domain
        _, inverse, counts = np.unique(units[mask], return_inverse=True, return_counts=True)
        cohorts.append((str(domain), mask, inverse, counts))

    def evaluate(parameters):
        probabilities = expit(features @ parameters[:-2])
        metrics = {}
        for domain, mask, inverse, counts in cohorts:
            p, y = probabilities[mask], reference[mask]
            prediction = p >= .5
            macro = np.bincount(inverse, weights=2 * (p - y)**2) / counts
            recalls = [np.mean(prediction[y == c] == c) for c in (0, 1) if np.any(y == c)]
            f1 = [2 * np.sum((prediction == c) & (y == c)) / max(1, np.sum(prediction == c) + np.sum(y == c))
                  for c in (0, 1)]
            metrics[domain] = {"brier": float(macro.mean()), "balanced_accuracy": float(np.mean(recalls)),
                               "macro_f1": float(np.mean(f1)), "units": len(counts)}
        return metrics, probabilities

    return evaluate


def choose(method, features, votes, references, parameters, targets, eligible, remaining, rng, step):
    if method == "random":
        return [("vote", int(rng.choice(eligible)))], None
    calibrated = np.flatnonzero((votes >= 0) & (references < 0))
    # The last INITIAL_VOTES feature rows are the fixed calibration candidates.
    calibrated = calibrated[calibrated >= len(features) - INITIAL_VOTES]
    vote, training = noisy_rows(parameters, features[eligible])
    entropy_order = np.argsort(abs(vote - .5), kind="stable")
    if method == "entropy":
        return [("vote", int(eligible[entropy_order[0]]))], None
    if method == "fixed":
        if len(calibrated) and step % 4 == 0:
            return [("reference", int(calibrated[0]))], None
        return [("vote", int(eligible[entropy_order[0]]))], None

    paid = votes >= 0
    matrix = precision(parameters, features[paid], votes[paid], references[paid])
    factors = predictive_targets(parameters, targets)
    _, calibration = reference_rows(parameters, features[calibrated], votes[calibrated])
    if method == "greedy" or not len(calibrated) or remaining == 1:
        actions = np.vstack((training, calibration))
        design = PartnerDesign(matrix, factors, actions, np.ones(len(actions)))
        choice = design.exhaustive(np.zeros(len(parameters)), 1)
        action = (("vote", int(eligible[choice.index])) if choice.index < len(eligible)
                  else ("reference", int(calibrated[choice.index - len(eligible)])))
        return [action], {"predicted_gain": float(design.prior.max() - choice.risk),
                          "evaluated": choice.evaluated}

    design = PartnerDesign(matrix, factors, calibration, np.ones(len(calibration)))
    selector = design.screened if method == "pair_screened" else design.exhaustive
    shortlist = entropy_order[:SHORTLIST]
    candidates = [selector(training[i], 2, 1, chunk_size=4) for i in shortlist]
    pos = int(np.argmin([v.risk for v in candidates]))
    choice = candidates[pos]
    return [("vote", int(eligible[shortlist[pos]])), ("reference", int(calibrated[choice.index]))], {
        "predicted_gain": float(design.prior.max() - choice.risk),
        "evaluated": sum(v.evaluated for v in candidates), "feasible_pairs": len(shortlist) * len(calibrated),
    }


def replay(method, seed, features, votes, references, targets, initial, calibration, evaluate):
    start_time = perf_counter()
    obs = Observations(votes, references, initial, calibration)
    if not np.array_equal(np.sort(calibration), np.arange(len(features) - INITIAL_VOTES, len(features))):
        raise ValueError("Calibration design and replay roles disagree")
    rng = np.random.default_rng(seed)
    checkpoints, decisions = [], []
    parameters, previous = None, None
    for budget in BUDGETS:
        while True:
            paid = obs.votes >= 0
            parameters = fit(features[paid], obs.votes[paid], obs.references[paid], parameters)
            outcomes, probabilities = evaluate(parameters)
            worst = max(value["brier"] for value in outcomes.values())
            if previous is not None and decisions[-1]["actual_brier_change"] is None:
                decisions[-1]["actual_brier_change"] = previous - worst
            previous = worst
            spent = len(obs.ledger)
            if spent == budget:
                checkpoints.append({"budget": budget, "outcomes": outcomes,
                                    "references": int(np.sum(obs.references >= 0))})
                break
            eligible = np.flatnonzero(obs.votes < 0)
            chosen, detail = choose(method, features, obs.votes, obs.references, parameters, targets,
                                    eligible, budget - spent, rng, len(decisions))
            for action, index in chosen:
                obs.purchase(action, index)
            decisions.append({"before": spent, "after": len(obs.ledger),
                              "actual_brier_change": None, **(detail or {})})
    evidence = obs.references[obs.references >= 0]
    return {"checkpoints": checkpoints, "ledger": obs.ledger, "decisions": decisions,
            "parameters": parameters.tolist(), "final_probabilities": probabilities.tolist(),
            "reference_class_counts": np.bincount(evidence, minlength=2).tolist(),
            "channel_estimate": expit(parameters[-2:]).tolist(), "elapsed_seconds": perf_counter() - start_time}


def load_camelyon():
    root = Path("artifacts/camelyon17_development")
    manifest_path = root / "manifest.parquet"
    frame = pd.read_parquet(manifest_path).sort_values("sample_id").reset_index(drop=True)
    if (set(frame.hospital) != {0, 3, 4} or len(frame) != 3328 or frame.patient_id.nunique() != 26
            or frame.groupby("patient_id").role.nunique().gt(1).any()
            or frame.groupby("slide_id").role.nunique().gt(1).any()):
        raise ValueError("Unexpected WILDS development roles")
    cache = Path("artifacts/camelyon17_resnet50")
    provenance = json.loads((cache / "provenance.json").read_text())
    if provenance["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Unverified CAMELYON17 embedding manifest")
    vectors = {}
    chunks = sorted(cache.glob("*.npz"))
    for path in chunks:
        with np.load(path) as chunk:
            vectors.update(zip(chunk["sample_ids"], chunk["features"], strict=True))
    if set(vectors) != set(frame.sample_id):
        raise ValueError("CAMELYON17 cache and development manifest disagree")
    labels = pd.read_parquet(root / "restricted/labels.parquet",
                             filters=[("sample_id", "in", frame.sample_id.tolist())]).set_index("sample_id")
    x = np.stack([vectors[i] for i in frame.sample_id])
    return (x, frame.sample_id.to_numpy(), frame.role.to_numpy(), frame.hospital.to_numpy(),
            frame.patient_id.to_numpy(), labels.loc[frame.sample_id, "label"].to_numpy(), None,
            {"manifest_sha256": digest(manifest_path), "embedding_chunks": {p.name: digest(p) for p in chunks}})


def load_cifar():
    root = Path("artifacts/cifar10n_channel")
    source = json.loads((root / "provenance.json").read_text())
    if source["cache_sha256"] != digest(root / "features.npz"):
        raise ValueError("CIFAR cache checksum failed")
    with np.load(root / "features.npz") as cache, np.load(root / "restricted/observations.npz") as obs:
        ids = cache["ids"]
        if not np.array_equal(ids, obs["ids"]):
            raise ValueError("CIFAR cached observation alignment failed")
        return (cache["features"], ids, cache["role"], np.zeros(len(ids)), ids,
                obs["reference"].astype(int), obs["votes"][:, 0].astype(int), source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["camelyon17", "cifar10n"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--dimensions", type=int, default=32)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    source = load_camelyon() if args.dataset == "camelyon17" else load_cifar()
    x, ids, roles, domains, units, truth, votes, provenance = source
    projection = np.random.default_rng(0).normal(0, args.dimensions**-.5, (x.shape[1], args.dimensions))
    x = x @ projection
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    x = np.column_stack([x, np.ones(len(x))])
    if votes is None:
        error_rates = np.array([.15, .28])
        votes = truth ^ (rng.random(len(truth)) < error_rates[truth])
    score = np.flatnonzero(roles == "scoring")
    outcome = roles == "outcome"
    pool = np.r_[np.flatnonzero(roles == "pool"), rng.choice(score, INITIAL_VOTES, replace=False)]
    target_rows = np.setdiff1d(score, pool[-INITIAL_VOTES:])
    targets = group_targets(x[target_rows], domains[target_rows], units[target_rows])
    evaluate = evaluator(x[outcome], truth[outcome], domains[outcome], units[outcome])
    initial = rng.choice(len(pool) - INITIAL_VOTES, INITIAL_TRAIN, replace=False)
    calibration = np.arange(len(pool) - INITIAL_VOTES, len(pool))
    result = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": digest(Path(__file__)), "provenance": provenance,
        "dataset": args.dataset, "seed": args.seed, "dimensions": args.dimensions,
        "scope": "simulated votes on official training hospitals" if args.dataset == "camelyon17"
        else "released real first votes and original CIFAR benchmark references",
        "simulated_rates": error_rates.tolist() if args.dataset == "camelyon17" else None,
        "outcome_ids": ids[outcome].tolist(), "pool_ids": ids[pool].tolist(), "initial": initial.tolist(),
        "target_ids": ids[target_rows].tolist(), "calibration": calibration.tolist(), "budgets": BUDGETS,
        "results": {p: replay(p, args.seed, x[pool], votes[pool], truth[pool], targets, initial, calibration,
                              evaluate) for p in args.methods},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
