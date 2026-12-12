"""Check domain-elimination work on the geometry of a newly fitted development head."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.prototype import ReplayData


SEEDS = (6113, 6119, 6121)
QUERIES = 32
BUDGET = 4


def benchmark(data, checkpoint, *, joint=False, geometry_audit=None):
    observed = np.array([data.pool_index[sample] for sample in data.initial])
    classes = np.array(list(data.initial.values()))
    chosen = int(np.bincount(classes, minlength=len(data.classes)).argmax())
    labels = classes == chosen
    if len(np.unique(labels)) != 2:
        raise ValueError("Archived purchases need both binary outcomes")
    X = data.pool_features[observed]
    head = LogisticRegression(C=1, fit_intercept=False, solver="lbfgs", tol=1e-9, max_iter=1000)
    start = perf_counter()
    head.fit(X, labels)
    fit_ms = (perf_counter() - start) * 1000
    if head.n_iter_[0] >= head.max_iter:
        raise ArithmeticError("Binary head did not converge within the frozen iteration limit")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    np.savez(checkpoint, coefficients=head.coef_, positive_class=chosen)

    p = head.predict_proba(X)[:, 1]
    precision = np.eye(X.shape[1]) + X.T @ ((p * (1 - p))[:, None] * X)
    training_objective = np.logaddexp(0., head.decision_function(X)).sum()
    training_objective -= labels @ head.decision_function(X)
    training_objective += np.sum(head.coef_**2) / 2
    targets, development = [], {}
    for domain, (features, outcome) in data.outcomes.items():
        probabilities = head.predict_proba(features)[:, 1]
        gradients = (probabilities * (1 - probabilities))[:, None] * features
        targets.append(np.linalg.qr(gradients / np.sqrt(len(gradients)), mode="r"))
        # Outcome labels are used here for descriptive fixed-model evaluation
        # only. The precision, target factors and candidate ordering do not use them.
        target_labels = outcome[:, chosen]
        development[domain] = dict(samples=len(features), positives=int(target_labels.sum()),
                                   brier=float(np.mean((probabilities - target_labels)**2)),
                                   prevalence_brier=float(np.mean((labels.mean() - target_labels)**2)))
    available = np.setdiff1d(np.arange(len(data.pool)), observed)
    remaining_features = data.pool_features[available]
    p = head.predict_proba(remaining_features)[:, 1]
    actions = remaining_features * np.sqrt(p * (1 - p))[:, None]

    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(actions))
        queries, partners = actions[order[:QUERIES]], actions[order[QUERIES:]]
        costs = rng.integers(1, 5, len(partners))
        start = perf_counter()
        design = PartnerDesign(precision, targets, partners, costs)
        setup_ms = (perf_counter() - start) * 1000
        if geometry_audit is not None:
            records.append(dict(seed=seed, queries=1, audit=geometry_audit(design, queries[0], BUDGET, 1)))
            continue
        methods = (
            ("dense", design.exhaustive),
            ("cascade", design.screened_domains),
            ("envelope", lambda q, b, c: design.screened_domains(q, b, c, domain_envelope=True)),
        )
        if joint:
            methods += (("joint", lambda q, b, c: design.screened_domains(q, b, c, joint_envelope=True)),)
        for _, method in methods:
            method(queries[0], BUDGET, 1)
        for step, query in enumerate(queries):
            values = {}
            shift = (seed + step) % len(methods)
            for name, method in methods[shift:] + methods[:shift]:
                start = perf_counter()
                choice = method(query, BUDGET, 1)
                values[name] = (choice, (perf_counter() - start) * 1000)
            exact, dense_ms = values["dense"]
            cascade, cascade_ms = values["cascade"]
            screened, envelope_ms = values["envelope"]
            record = dict(seed=seed, query=step, partners=len(partners), setup_ms=setup_ms,
                                dense_ms=dense_ms, cascade_ms=cascade_ms, envelope_ms=envelope_ms,
                                active_domains=screened.active_domains,
                                envelope_domain_evaluations=screened.domain_evaluations,
                                cascade_domain_evaluations=cascade.domain_evaluations,
                                matches_partner=screened.index == exact.index,
                                absolute_error=abs(screened.risk - exact.risk))
            if joint:
                joint_choice, joint_ms = values["joint"]
                record["joint"] = dict(query_ms=joint_ms, active_domains=joint_choice.active_domains,
                                       domain_evaluations=joint_choice.domain_evaluations,
                                       same_partner=joint_choice.index == exact.index,
                                       absolute_error=abs(joint_choice.risk - exact.risk))
            records.append(record)
    return dict(scope="fixed-information diagnostic with clean OfficeHome labels and simulated candidate costs",
                source_sha256=data.source_hash, held_out_domain=data.held_out, width=X.shape[1],
                train_observations=len(X), train_positives=int(labels.sum()), positive_class=chosen,
                converged_iterations=int(head.n_iter_[0]), fit_ms=fit_ms,
                training_objective=float(training_objective), development=development,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                medians={} if geometry_audit is not None else {key: median(row[key] for row in records) for key in (
                    "dense_ms", "cascade_ms", "envelope_ms", "active_domains",
                    "envelope_domain_evaluations", "cascade_domain_evaluations"
                )}, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = benchmark(ReplayData(args.workspace), args.checkpoint, joint=args.joint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
