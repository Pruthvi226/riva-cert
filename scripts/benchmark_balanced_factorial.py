"""Run the frozen matched class-balanced factorial on development data."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit, logit, xlogy
from threadpoolctl import threadpool_limits

from benchmark_headroom_active import groups
from benchmark_information_risk import purchase_scoring
from benchmark_platform import cpu_model
from benchmark_predictive_headroom import calibrate, transform
from benchmark_published_optimizers import PATHS
from information_risk_data import load_channel, load_office
from run_final_consolidation import scores_for
from balanced_factorial_statistics import Outcome, endpoints
from riva_cert.prototype import checksum
from riva_cert.risk.annotation_alignment import (
    VOTE, candidate_information, conditional_probability, fit_evidence, information_precision, posterior_target_scores,
)
from riva_cert.risk.information_alignment import Groups


CONFIG = Path("configs/balanced_factorial.json")
CELLS = {
    "A": ("ordinary", "mean"), "B": ("ordinary", "minimax"),
    "C": ("balanced", "mean"), "D": ("balanced", "minimax"), "E": ("legacy", "minimax"),
}
BASELINES = ("badge", "epig", "bemps", "activelab", "entropy", "random", "cbal", "medial_entropy")


def cohort(dataset, config, replay):
    if dataset == "officehome":
        return load_office(Path("checkpoints/officehome_workbench"), 0), 32, 0.
    from types import SimpleNamespace
    from benchmark_cps_joint_real import recovered_features

    study = load_channel(dataset, *PATHS, 0, None, replay)
    ids, features, roles, domains, units = recovered_features(dataset, *PATHS[:2], study.provenance["feature_provenance"])
    encoder, reduction = config["representations"][dataset].split("_")
    embed_provenance = {}
    if encoder == "dino":
        path = Path("runs/predictive_headroom/midog-dino.npz")
        expected = json.loads(Path("docs/evidence/predictive_headroom/oracle_confusion_and_metrics.json").read_bytes())
        embed_provenance = expected["oracle-midog25-dino.json"]["provenance"]
        if checksum(path) != embed_provenance["embedding_sha256"]:
            raise ValueError("DINOv2 features differ from the verified representation audit")
        with np.load(path, allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], ids):
                raise ValueError("DINOv2 feature order differs from the replay order")
            features = cache["features"]
    start = perf_counter()
    x = transform(SimpleNamespace(x=features, role=roles), reduction)
    data = SimpleNamespace(role=roles, domain=domains, unit=units)
    design = np.column_stack([x, np.ones(len(x))])
    matrices = [groups(data, role, design) for role in ("pool", "scoring", "outcome")]
    return replace(study, pool=matrices[0], scoring=matrices[1], outcome=matrices[2],
                   provenance=study.provenance | embed_provenance), x.shape[1], perf_counter()-start


def score_menu(method, pool, scoring, evidence, model, ids, rng, opening_pi, config):
    actions = np.full(len(ids), VOTE)
    if method in CELLS or method in config["prevalence_sensitivity"]:
        p = expit(scoring.features@model.coefficients)
        target, aggregation = CELLS.get(method, CELLS["D"])
        pi = scoring.reduce(p)
        prevalence = None
        if method == "opening":
            prevalence = opening_pi
        elif method == "pooled":
            prevalence = np.full_like(pi, pi.mean())
        elif method in {"half_odds", "double_odds"}:
            odds = .5 if method == "half_odds" else 2.
            prevalence = odds*pi/(1-pi+odds*pi)
        _, atoms, _ = candidate_information(pool.features, evidence, model, ids, actions)
        precision = information_precision(pool.features, evidence, model)
        score = posterior_target_scores(precision, scoring, p, atoms, target=target, aggregation=aggregation,
                                        prevalence=prevalence)
        return score, pi if prevalence is None else prevalence
    if method in {"cbal", "medial_entropy"}:
        p = expit(pool.features[ids]@model.coefficients)
        entropy = -xlogy(p, p)-xlogy(1-p, 1-p)
        observed = evidence[:, VOTE] >= 0
        if method == "cbal":
            # Bengar Eq. 8 for b=1, using posterior soft counts for already paid noisy responses.
            post = conditional_probability(pool.features[observed], evidence[observed], model)
            counts = np.array([(1-post).sum(), post.sum()])
            quota = np.maximum((len(post)+1)/2-counts, 0)
            return entropy-config["cbal_lambda"]*np.abs(quota-np.column_stack([1-p, p])).sum(axis=1), None
        # Singleton version of uniform medial sampling. The common fit remains unweighted.
        target = (observed.sum()-config["opening_votes"]) % 2
        in_stratum = (p >= .5) == target
        return entropy + in_stratum, None
    from types import SimpleNamespace
    visible = SimpleNamespace(pool=pool, scoring=scoring)
    return scores_for(method, visible, evidence, model, ids, actions, rng, ([], [])), None


def trajectory(study, opening, initial, outcome, seed, menus, method, threshold, config):
    evidence = opening.copy()
    oracle = study.open_pool(len(menus), seed, evidence)
    opening_pi = study.scoring.reduce(expit(study.scoring.features@initial.coefficients))
    model = initial
    clocks = np.zeros(6)
    curve, groups_by_step, checkpoint_p, choices, prevalences = [], [], [], [], []
    retries = 0
    for step in range(len(menus)+1):
        evaluation_start = perf_counter()
        probability = expit(study.outcome.features@model.coefficients)
        stats = outcome.collapse(probability, threshold)
        values = endpoints(stats, outcome.average_precision(probability))
        groups_by_step.append([v.tolist() for v in stats])
        if step in config["checkpoints"]:
            checkpoint_p.append(probability.tolist())
        curve.append(dict(cost=oracle.spent, **values,
                          **dict(zip(("acquisition_cpu", "fit_cpu", "total_cpu", "acquisition_wall",
                                     "fit_wall", "total_wall"), clocks.tolist(), strict=True)),
                          evaluation_wall=perf_counter()-evaluation_start))
        if step == len(menus):
            break
        cpu, wall = process_time(), perf_counter()
        ids = menus[step]
        score, pi = score_menu(method, study.pool, study.scoring, evidence, model, ids,
                               np.random.default_rng([seed, step+1, 5884]), opening_pi, config)
        if not np.isfinite(score).all():
            raise ArithmeticError(f"Invalid acquisition scores for {method}")
        # Use the first shared-menu position when machine-precision arithmetic creates a tie.
        selected = int(np.flatnonzero(score >= score.max()-1e-14)[0])
        choices.append(selected)
        if pi is not None:
            prevalences.append(pi.tolist())
        clocks[[0, 3]] += process_time()-cpu, perf_counter()-wall
        item = ids[selected]
        evidence[item, VOTE] = oracle.purchase(item, VOTE)
        fit_cpu, fit_wall = process_time(), perf_counter()
        try:
            model = fit_evidence(study.pool.features, evidence, study.mode, start=model.coefficients)
        except ArithmeticError:
            model = fit_evidence(study.pool.features, evidence, study.mode)
            retries += 1
        clocks[[1, 4]] += process_time()-fit_cpu, perf_counter()-fit_wall
        clocks[[2, 5]] += process_time()-cpu, perf_counter()-wall
    return dict(method=method, curve=curve, group_stats=groups_by_step, checkpoint_probability=checkpoint_p,
                choices=choices, prevalences=prevalences, retries=retries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("camelyon17", "midog25", "cifar10n", "officehome"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    with threadpool_limits(config["threads"]):
        study, width, setup_seconds = cohort(args.dataset, config, replay)
        outcome = Outcome(study.outcome, study.outcome_reference)
        result = dict(dataset=args.dataset, hardware=cpu_model(), scope=study.provenance, width=width,
                      representation_setup_wall=setup_seconds, config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                      outcome=outcome.metadata(), results=[])
        args.output.parent.mkdir(exist_ok=True, parents=True)
        for seed in config["seeds"]:
            start = perf_counter()
            state, paid, counts = study.opening(seed, config["opening_votes"])
            initial = fit_evidence(study.pool.features, state, study.mode)
            eligible = study.available[state[study.available, VOTE] < 0]
            n, w = config["updates"], config["candidate_width"]
            menus = np.random.default_rng([seed, 74521]).permutation(eligible)[:n*w].reshape(n, w)
            i, y = purchase_scoring(study, np.random.default_rng([seed, 313]), config["scoring_references_per_domain"])
            calibration = Groups(study.scoring.features[i], study.scoring.domains[i], study.scoring.units[i])
            threshold, _ = calibrate(calibration, y, expit(calibration.features@initial.coefficients))
            opening_wall = perf_counter()-start
            audit_cost = len(i)*study.reference_cost
            for method in (*CELLS, *BASELINES, *config["prevalence_sensitivity"]):
                print(args.dataset, seed, method, flush=True)
                row = trajectory(study, state, initial, outcome, seed, menus, method, threshold, config)
                result["results"].append(row | dict(seed=seed, threshold=threshold, paid_opening=paid+audit_cost,
                                                    opening_wall=opening_wall, opening_counts=counts,
                                                    menu_sha256=hashlib.sha256(menus.astype("<i8").tobytes()).hexdigest()))
            if len(study.scoring.names) == 1:
                paired = {r["method"]: r["choices"] for r in result["results"] if r["seed"] == seed}
                if paired["A"] != paired["B"] or paired["C"] != paired["D"]:
                    raise ArithmeticError("Single-domain mean and minimax choices diverged")
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
