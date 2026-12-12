"""Shared-inventory development replay with paid threshold calibration."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from benchmark_information_risk import purchase_scoring
from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_published_optimizers import PATHS, PosteriorMenu
from information_risk_data import load_channel
from riva_cert.acquisition.domain_exchange import solve_catalog
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from run_final_consolidation import domain_metrics, expanded_roles, scores_for


CONFIG = Path("configs/equal_resource_validation.json")
METHODS = ("riva", "badge", "bait", "epig", "bemps", "eer", "activelab", "entropy", "random")


def threshold_metrics(study, probability, threshold):
    g, y = study.outcome, study.outcome_reference
    prediction = probability >= threshold
    values = np.column_stack(((probability-y)**2, y, y*prediction, (1-y)*~prediction))
    stats = {}
    for d in g.names:
        mask = g.domains == d
        _, groups, counts = np.unique(g.units[mask], return_inverse=True, return_counts=True)
        out = np.zeros((len(counts), 4))
        np.add.at(out, groups, values[mask])
        stats[str(d)] = (out/counts[:, None]).tolist()
    metrics = domain_metrics([np.mean(x, axis=0) for x in stats.values()])
    result = {}
    for column, label, fn in ((0, "worst_brier", max), (1, "worst_balanced_accuracy", min),
                               (2, "macro_f1", np.mean), (3, "minority_recall", np.mean)):
        x = metrics[:, column]
        result[label] = float(fn(x)) if np.isfinite(x).all() else None
    return result, stats


def choose_threshold(scores, labels, domains):
    grid = np.r_[np.arange(.05, .5, .025), .5, np.arange(.525, .951, .025)]
    valid = [domains == d for d in np.unique(domains) if len(np.unique(labels[domains == d])) == 2]
    if not valid:
        return .5, 0
    balanced = []
    for cut in grid:
        grouped = []
        for yes in valid:
            positive = yes & (labels == 1)
            negative = yes & (labels == 0)
            grouped.append(((scores[positive] >= cut).mean()+(scores[negative] < cut).mean())/2)
        balanced.append(min(grouped))
    index = min(range(len(grid)), key=lambda i: (-balanced[i], abs(grid[i]-.5)))
    return float(grid[index]), len(valid)


def diagnosis(study, evidence, probability, threshold, audited, viable_domains, calibration_units):
    g, y = study.outcome, study.outcome_reference
    domains = []
    for j, name in enumerate(g.names):
        w = g.weights[:, j]
        mask = w > 0
        positive = (y == 1) & mask
        negative = (y == 0) & mask
        auc = roc_auc_score(y[mask], probability[mask], sample_weight=w[mask]) if positive.any() and negative.any() else None
        ece = 0.
        for bucket in np.array_split(np.arange(10), 10):
            selected = np.minimum(9, (probability*10).astype(int)) == bucket[0]
            ece += abs(w@((probability-y)*selected))
        domains.append(dict(domain=str(name), specimens=len(np.unique(g.units[mask])),
                            positive_specimens=len(np.unique(g.units[positive])),
                            negative_specimens=len(np.unique(g.units[negative])),
                            prevalence=float(w@y), auc=None if auc is None else float(auc),
                            ece=float(ece), score_range=[float(probability[mask].min()), float(probability[mask].max())],
                            predicted_positive_default=float(w@(probability >= .5)),
                            predicted_positive_tuned=float(w@(probability >= threshold))))
    return dict(default=threshold_metrics(study, probability, .5)[0],
                tuned=threshold_metrics(study, probability, threshold)[0],
                threshold=threshold, eligible_tuning_domains=viable_domains,
                calibration_references=len(audited[0]), calibration_positive=int(sum(audited[1])),
                calibration_units=calibration_units, opening_positive=int((evidence[:, VOTE] == 1).sum()),
                opening_reference_positive=int((evidence[:, 2] == 1).sum()), outcomes=domains)


def exact_eer(x, groups, evidence, model, ids, kinds):
    probabilities, _, _ = candidate_information(x, evidence, model, ids, kinds)
    scores = np.empty(len(ids))
    retries = 0
    for j, item in enumerate(ids):
        updated = evidence.copy()
        branch = []
        for vote in (0, 1):
            updated[item, VOTE] = vote
            try:
                fit = fit_evidence(x, updated, model.mode, start=model.coefficients)
            except ArithmeticError:
                # Recover a failed line search with the same likelihood and cold initialization.
                fit = fit_evidence(x, updated, model.mode)
                retries += 1
            p = expit(groups.features@fit.coefficients)
            branch.append(groups.reduce(np.minimum(p, 1-p)).mean())
        scores[j] = -(1-probabilities[j])*branch[0]-probabilities[j]*branch[1]
    return scores, retries


def trajectory(study, seed, menus, method, opening, initial, threshold):
    evidence, _, _ = opening
    evidence = evidence.copy()
    model = initial
    x, groups = study.pool.features, study.scoring
    oracle = study.open_pool(len(menus), seed, evidence)
    acquisition_cpu = fit_cpu = total_cpu = acquisition_wall = fit_wall = total_wall = 0.
    curve = []
    final_stats = {}
    retries = 0

    def score(cost):
        probability = expit(study.outcome.features@model.coefficients)
        metrics, stats = threshold_metrics(study, probability, threshold)
        return dict(cost=cost, **metrics, acquisition_cpu=acquisition_cpu, fit_cpu=fit_cpu, total_cpu=total_cpu,
                    acquisition_wall=acquisition_wall, fit_wall=fit_wall, total_wall=total_wall), stats

    curve.append(score(0)[0])
    for unit, ids in enumerate(menus, 1):
        begin_cpu, begin_wall = process_time(), perf_counter()
        kinds = np.full(len(ids), VOTE)
        if method == "riva":
            _, atoms, _ = candidate_information(x, evidence, model, ids, kinds)
            m = information_precision(x, evidence, model)
            p = expit(groups.features@model.coefficients)
            f = (p*(1-p))[:, None]*groups.features
            h = np.einsum("ni,nd,nj->dij", f, groups.weights, f)
            design = PosteriorMenu(m, h, atoms, np.arange(len(ids))[:, None])
            result = solve_catalog(len(h), len(ids), design.scores, method="exchange",
                                   start_domain=int(design.prior.argmax()))
            if not result["certified"]:
                raise ArithmeticError("RIVA singleton solve did not certify")
            chosen = result["index"]
        elif method == "eer":
            values, retried = exact_eer(x, groups, evidence, model, ids, kinds)
            retries += retried
            chosen = int(values.argmax())
        else:
            values = scores_for(method, study, evidence, model, ids, kinds,
                                np.random.default_rng([seed, unit, 5884]), ([], []))
            if not np.isfinite(values).all():
                raise ArithmeticError(f"Invalid acquisition scores from {method}")
            chosen = int(values.argmax())
        acquisition_cpu += process_time()-begin_cpu
        acquisition_wall += perf_counter()-begin_wall
        index = ids[chosen]
        evidence[index, VOTE] = oracle.purchase(index, VOTE)
        refit_cpu, refit_wall = process_time(), perf_counter()
        try:
            model = fit_evidence(x, evidence, study.mode, start=model.coefficients)
        except ArithmeticError:
            model = fit_evidence(x, evidence, study.mode)
            retries += 1
        fit_cpu += process_time()-refit_cpu
        fit_wall += perf_counter()-refit_wall
        total_cpu += process_time()-begin_cpu
        total_wall += perf_counter()-begin_wall
        row, final_stats = score(unit)
        curve.append(row | dict(menu_position=chosen))
    return dict(method=method, curve=curve, final_stats=final_stats, refit_retries=retries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = CONFIG.read_bytes()
    config = json.loads(frozen)
    spec = json.loads(Path("configs/final_development_replay.json").read_bytes())
    runs, diagnostics = [], []
    with threadpool_limits(limits=1):
        for fold, seed in enumerate(config["seeds_by_role"]):
            study = expanded_roles(load_channel(args.dataset, *PATHS, 0, None, spec), fold)
            begin_cpu, begin_wall = process_time(), perf_counter()
            opening = study.opening(seed, config["opening_votes"])
            model = fit_evidence(study.pool.features, opening[0], study.mode)
            audited = purchase_scoring(study, np.random.default_rng([seed, 260613]),
                                       config["scoring_references_per_domain"])
            cut, viable = choose_threshold(expit(study.scoring.features[audited[0]]@model.coefficients),
                                           audited[1], study.scoring.domains[audited[0]])
            opening_cpu, opening_wall = process_time()-begin_cpu, perf_counter()-begin_wall
            diagnostics.append(diagnosis(study, opening[0], expit(study.outcome.features@model.coefficients),
                                         cut, audited, viable, len(audited[0])*study.reference_cost) | dict(fold=fold, seed=seed))
            eligible = study.available[opening[0][study.available, VOTE] < 0]
            max_width, updates = max(config["widths"]), config["updates"]
            ids = np.random.default_rng([seed, 79420]).permutation(eligible)[:max_width*updates]
            catalogs = ids.reshape(updates, max_width)
            for width in config["widths"]:
                menu = catalogs[:, :width]
                menu_sha = hashlib.sha256(menu.astype("<i8").tobytes()).hexdigest()
                for method in METHODS:
                    runs.append(trajectory(study, seed, menu, method, opening, model, cut) |
                                dict(width=width, fold=fold, seed=seed, menu_sha256=menu_sha,
                                     opening_cpu=opening_cpu, opening_wall=opening_wall,
                                     opening_cost=opening[1]+len(audited[0])*study.reference_cost))
                print(args.dataset, fold, width, flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(dataset=args.dataset, runs=runs, diagnostics=diagnostics,
                                           cpu=cpu_model(), rss_kib=peak_rss_kib(), config_sha256=hashlib.sha256(frozen).hexdigest()),
                                      allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
