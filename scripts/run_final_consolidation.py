"""Equal-cost pathology development factorial and common-menu baseline replay."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit, xlogy
from threadpoolctl import threadpool_limits

from benchmark_final_development import activelab_scores
from benchmark_information_risk import planning_scores, purchase_scoring, refit_candidates
from benchmark_platform import cpu_model, peak_rss_kib
from information_risk_data import load_channel
from riva_cert.risk.annotation_alignment import (
    REFERENCE, REPEAT, VOTE, candidate_information, conditional_probability, fit_evidence,
)
from riva_cert.risk.information_alignment import Groups


CONFIG = Path("configs/final_consolidation.json")
REPLAY = Path("configs/final_development_replay.json")
ALLOCATION = (
    ("training", False, False, False, False),
    ("calibration_blind", True, False, False, False),
    ("calibration", True, False, True, False),
    ("scoring_blind", False, True, False, False),
    ("scoring", False, True, False, True),
    ("both_blind", True, True, False, False),
    ("both_calibration", True, True, True, False),
    ("both_scoring", True, True, False, True),
    ("both", True, True, True, True),
)
BASELINES = ("information", "risk", "random", "entropy", "badge", "bait", "epig",
             "bemps", "eer", "activelab", "reactive")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def expanded_roles(study, fold):
    """Use thirds of the cached evaluation specimens, without touching the pool."""
    old = (study.scoring, study.outcome)
    features, domains, units = (np.concatenate([getattr(group, key) for group in old])
                                for key in ("features", "domains", "units"))
    reference = np.r_[study.score_reference, study.outcome_reference]
    flags = np.zeros(len(units), dtype=bool)
    for j, domain in enumerate(np.unique(domains)):
        mask = domains == domain
        cohort = np.unique(units[mask])
        if len(cohort) < 3:
            raise ValueError("Need three specimens per development domain")
        scoring = np.array_split(np.random.default_rng([48271, j]).permutation(cohort), 3)[fold]
        flags |= mask & np.isin(units, scoring)
    if np.intersect1d(units[flags], units[~flags]).size or np.intersect1d(study.pool.units, units).size:
        raise ValueError("Development roles intersect")
    groups = [Groups(features[side], domains[side], units[side]) for side in (flags, ~flags)]
    return replace(study, scoring=groups[0], outcome=groups[1],
                   score_reference=reference[flags], outcome_reference=reference[~flags])


def outcome_summaries(groups, truth, probability):
    """Aggregate sufficient statistics within each independent specimen."""
    decisions = probability >= .5
    values = np.column_stack(((probability-truth)**2, truth == 1,
                              (truth == 1) & decisions, (truth == 0) & ~decisions))
    result = {}
    for domain in groups.names:
        mask = groups.domains == domain
        _, codes, counts = np.unique(groups.units[mask], return_inverse=True, return_counts=True)
        summary = np.zeros((len(counts), values.shape[1]))
        np.add.at(summary, codes, values[mask])
        result[str(domain)] = (summary/counts[:, None]).tolist()
    return result


def domain_metrics(values):
    brier, prevalence, tp, tn = np.moveaxis(np.asarray(values), -1, 0)
    negative = 1-prevalence
    valid = (prevalence > 1e-14) & (negative > 1e-14)
    recall_pos = np.divide(tp, prevalence, out=np.full_like(tp, np.nan), where=valid)
    recall_neg = np.divide(tn, negative, out=np.full_like(tn, np.nan), where=valid)
    f1_pos = np.divide(2*tp, 1+tp-tn, out=np.full_like(tp, np.nan), where=valid)
    f1_neg = np.divide(2*tn, 1+tn-tp, out=np.full_like(tn, np.nan), where=valid)
    return np.stack([brier, (recall_pos+recall_neg)/2, (f1_pos+f1_neg)/2,
                     np.where(prevalence <= .5, recall_pos, recall_neg)], axis=-1)


def evaluate(study, model):
    stats = outcome_summaries(study.outcome, study.outcome_reference,
                              expit(study.outcome.features@model.coefficients))
    pooled = domain_metrics([np.mean(x, axis=0) for x in stats.values()])
    def extrema(values, fn):
        return float(fn(values)) if np.isfinite(values).all() else None
    return dict(worst_brier=float(max(pooled[:, 0])), worst_balanced_accuracy=extrema(pooled[:, 1], min),
                balanced_accuracy=extrema(pooled[:, 1], np.mean), macro_f1=extrema(pooled[:, 2], np.mean),
                minority_recall=extrema(pooled[:, 3], np.mean)), stats


def scores_for(method, study, evidence, model, ids, kinds, rng, audit):
    x, groups = study.pool.features, study.scoring
    costs = np.ones(len(ids))
    q, _, rates = candidate_information(x, evidence, model, ids, kinds)
    if method == "entropy":
        return -xlogy(q, q)-xlogy(1-q, 1-q)
    if method == "activelab":
        return activelab_scores(x, evidence, model, ids, kinds)
    if method == "reactive":
        # Unit-weight, local ambiguity-change approximation to impact sampling.
        p = conditional_probability(x[ids], evidence[ids], model)
        error = np.minimum(p, 1-p)
        after = np.minimum(p*rates[:, 1], (1-p)*rates[:, 0])
        after += np.minimum(p*(1-rates[:, 1]), (1-p)*(1-rates[:, 0]))
        return error-after
    if method == "eer":
        fits = refit_candidates(x, evidence, model, ids, kinds, None)
        coef = np.array([[fit.coefficients for fit in pair] for pair in fits])
        posterior = expit(coef@groups.features.T)
        loss = groups.reduce(np.minimum(posterior, 1-posterior)).mean(axis=-1)
        return -(loss*np.column_stack([1-q, q])).sum(axis=1)
    name = {"information": "riva", "risk": "paid_residual", "bemps": "bayes_brier"}.get(method, method)
    return planning_scores(x, study.pool.domains, groups, evidence, model, ids, kinds,
                           costs, (name,), rng, audit)[0][name]


def trajectory(study, config, seed, method, allocation, opening, schedule, lane):
    begin, begin_cpu = perf_counter(), process_time()
    name, buy_cal, buy_score, use_cal, use_score = allocation
    initial, initial_cost, opening_counts = opening
    evidence = initial.copy()
    max_cost = config["budgets"][-1]
    n_cal = config["calibration_references"] if buy_cal else 0
    paid_score = len(study.scoring.names)*config["scoring_references_per_domain"]*study.reference_cost if buy_score else 0
    paid_cal = n_cal*study.reference_cost
    oracle = study.open_pool(max_cost-paid_score, seed, initial)
    audit = ([], [])
    rng = np.random.default_rng([seed, 62621])
    if buy_score:
        audit = purchase_scoring(study, rng, config["scoring_references_per_domain"])
        if len(audit[0])*study.reference_cost != paid_score:
            raise ArithmeticError("Scoring cost differs from purchased labels")
    calibrators = rng.permutation(np.flatnonzero((initial[:, VOTE] >= 0) & (initial[:, REFERENCE] < 0)))
    for item in calibrators[:n_cal]:
        result = oracle.purchase(item, REFERENCE)
        if use_cal:
            evidence[item, REFERENCE] = result
    audit = audit if use_score and method == "risk" else ([], [])
    model = fit_evidence(study.pool.features, evidence, study.mode)
    physical = np.zeros(3, dtype=int)
    physical[REFERENCE] = n_cal
    start_cost = paid_score+paid_cal
    metrics, unit_stats = evaluate(study, model)
    opening_model = fit_evidence(study.pool.features, initial, study.mode)
    opening_metrics, _ = evaluate(study, opening_model)
    curve = [opening_metrics]*start_cost + [metrics]
    decision_ms, fit_ms, endpoints, choices = [], [], {}, []
    fixed_repeats = np.flatnonzero((initial[:, VOTE] >= 0) & (initial[:, REPEAT] < 0) & (initial[:, REFERENCE] < 0))
    repeat_schedule = np.random.default_rng([seed, 66142]).permutation(fixed_repeats).reshape(-1)
    if lane == "baselines" and len(repeat_schedule) < max_cost:
        raise ValueError("Baseline replay needs a new reserved repeat per round")
    for target in config["budgets"]:
        while oracle.spent+paid_score < target:
            unit = oracle.spent+paid_score
            options = schedule[unit]
            ids, kinds = options, np.full(len(options), VOTE)
            if lane == "baselines":
                ids = np.r_[ids, repeat_schedule[unit]]
                kinds = np.r_[kinds, REPEAT]
            tick = perf_counter()
            values = scores_for(method, study, evidence, model, ids, kinds,
                                np.random.default_rng([seed, unit, 59197]), audit)
            if not np.isfinite(values).all():
                raise ArithmeticError(f"Non-finite acquisition score for {method}")
            choice = int(np.argmax(values))
            decision_ms.append((perf_counter()-tick)*1000)
            item, kind = int(ids[choice]), int(kinds[choice])
            evidence[item, kind] = oracle.purchase(item, kind)
            physical[kind] += 1
            choices.append([unit, choice])
            tick = perf_counter()
            model = fit_evidence(study.pool.features, evidence, study.mode, start=model.coefficients)
            fit_ms.append((perf_counter()-tick)*1000)
            metrics, unit_stats = evaluate(study, model)
            curve.append(metrics)
        if len(curve) != target+1 or oracle.spent+paid_score != target:
            raise ArithmeticError("Invalid annotation ledger")
        endpoints[str(target)] = dict(metrics=metrics, specimens=unit_stats)
    return dict(dataset=study.name, seed=seed, method=method, allocation=name, lane=lane,
                opening_cost=initial_cost, opening_counts=opening_counts, ledger=physical.tolist(),
                scoring_cost=paid_score, total_cost=oracle.spent+paid_score, choices=choices,
                curve=curve, endpoints=endpoints, selection_ms=sum(decision_ms), refit_ms=sum(fit_ms),
                wall_seconds=perf_counter()-begin, cpu_seconds=process_time()-begin_cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("camelyon17", "midog25"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = CONFIG.read_bytes()
    config, spec = json.loads(frozen), json.loads(REPLAY.read_bytes())
    runs, provenance = [], []
    with threadpool_limits(limits=1):
        for fold, seeds in enumerate(config["seeds_by_role"]):
            study = load_channel(args.dataset, Path("checkpoints/recovered_cps_v2/restored"),
                                 Path("checkpoints/recovered_replay_v1/restored"), Path("runs/information_risk_sources"),
                                 0, None, spec)
            study = expanded_roles(study, fold)
            scope = {}
            for key in ("pool", "scoring", "outcome"):
                groups = getattr(study, key)
                scope[key] = {str(domain): dict(rows=int((groups.domains == domain).sum()),
                                                units=len(np.unique(groups.units[groups.domains == domain])))
                              for domain in groups.names}
                scope[key+"_sha256"] = digest(repr(sorted(zip(groups.domains.tolist(), groups.units.tolist()))).encode())
            provenance.append(dict(fold=fold, dataset=study.provenance, scope=scope))
            for seed in seeds:
                opening = study.opening(seed, config["opening_votes"])
                evidence = opening[0]
                eligible = np.flatnonzero(evidence[:, VOTE] < 0)
                total = config["budgets"][-1]*config["candidate_votes"]
                schedule = np.random.default_rng([seed, 45231]).permutation(eligible)[:total]
                schedule = schedule.reshape(config["budgets"][-1], config["candidate_votes"])
                for lane, arms in (("factorial", ((m, a) for a in ALLOCATION for m in ("information", "risk"))),
                                   ("baselines", ((m, ALLOCATION[0]) for m in BASELINES))):
                    for method, allocation in arms:
                        row = trajectory(study, config, seed, method, allocation, opening, schedule, lane)
                        runs.append(row | dict(fold=fold))
                print(args.dataset, fold, seed, len(runs), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(config_sha256=digest(frozen), cpu=cpu_model(),
                                           peak_rss_kib=peak_rss_kib(), provenance=provenance, records=runs),
                                      allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
