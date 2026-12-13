"""Development-only pilot for the original RIVA posterior trace."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time, sleep
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from balanced_factorial_statistics import Outcome, endpoints
from benchmark_balanced_factorial import cohort
from benchmark_equal_inventory import rank_audit
from benchmark_information_risk import purchase_scoring
from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_predictive_headroom import DATASETS, calibrate, fit, load, metrics, transform
from information_risk_data import PaidObservations
from run_final_consolidation import scores_for
from scaled_batch_methods import bait_inputs, capped, diverse, entropy, greedy, moments, posterior_batch, rank_one, residual
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.prototype import checksum
from riva_cert.risk.annotation_alignment import REFERENCE, REPEAT, VOTE, candidate_information, fit_evidence, information_precision
from riva_cert.risk.information_alignment import Groups


SPEC = Path("configs/original_riva_scaling.json")
DEST = Path("runs/scaled")


def archive(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
    for attempt in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(.05*2**attempt)


def setup(name, lane, cfg, replay):
    if name == "officehome" and lane != "legacy":
        study, _, _ = cohort(name, cfg, replay)
        data = load(name)
        x = transform(data, "pca128")
        # Preserve the legacy oracle index while adding the verified native features.
        root = Path("checkpoints/officehome_workbench")
        from riva_cert.prototype import ReplayData
        replay_data = ReplayData(root)
        pool_map = {key: i for i, key in enumerate(data.ids)}
        pool_ids = [pool_map[key] for key in replay_data.pool]
        pool = Groups(np.c_[x[pool_ids], np.ones(len(pool_ids))], study.pool.domains, study.pool.units)
        groups = []
        truths = []
        for side in ("scoring", "outcome"):
            rows = data.role == side
            if np.intersect1d(data.unit[pool_ids], data.unit[rows]).size:
                raise ValueError("An OfficeHome checksum crosses training and evaluation roles")
            groups.append(Groups(np.c_[x[rows], np.ones(rows.sum())], data.domain[rows], data.unit[rows]))
            truths.append(data.y[rows])
        return replace(study, pool=pool, scoring=groups[0], outcome=groups[1],
                       score_reference=truths[0], outcome_reference=truths[1],
                       provenance=study.provenance | dict(scaling_features="native ResNet-50 adapted to PCA128",
                                                         outcome_assignment="hash-deduplicated development fit split"))
    if name == "cifar10n" and lane == "expanded":
        path = DEST/"assets/cifar-expanded.npz"
        manifest = json.loads(path.with_suffix(".json").read_bytes())
        if checksum(path) != manifest["cache_sha256"]:
            raise ValueError("Expanded development feature cache failed verification")
        study, _, _ = cohort(name, cfg, replay)
        with np.load(path, allow_pickle=False) as data:
            ids, role, responses = (data[k] for k in ("ids", "role", "responses"))
            x = transform(SimpleNamespace(x=data["features"], role=role), "pca128")
        x = np.c_[x, np.ones(len(x))]
        groups = [Groups(x[role == s], np.zeros((role == s).sum()), ids[role == s])
                  for s in ("pool", "scoring", "outcome")]
        original = len(study.pool.features)
        if not np.array_equal(groups[0].units[:original], study.pool.units):
            raise ValueError("Expansion moved the original acquisition inventory")
        values = responses[role == "pool"]

        def open_pool(budget, seed=0, existing=None):
            del seed
            oracle = PaidObservations(values, (1, replay["repeat_cost"], replay["reference_cost"]), budget)
            if existing is not None:
                oracle.bought.update(map(tuple, np.argwhere(existing >= 0)))
            return oracle

        return replace(study, pool=groups[0], scoring=groups[1], outcome=groups[2], open_pool=open_pool,
                       available=np.arange(len(values)), provenance=study.provenance | dict(expanded=manifest))
    if name == "camelyon17" and lane == "expanded":
        path = DEST/"assets/camelyon-expanded.npz"
        manifest = json.loads(path.with_suffix(".json").read_bytes())
        if checksum(path) != manifest["checksum"]:
            raise ValueError("Training mirror feature cache failed verification")
        study, _, _ = cohort(name, cfg, replay)
        with np.load(path, allow_pickle=False) as data:
            role, domain, units, truth = (data[k] for k in ("role", "domains", "units", "truth"))
            x = transform(SimpleNamespace(x=data["features"], role=role), "pca128")
        x = np.c_[x, np.ones(len(x))]
        groups = [Groups(x[role == s], domain[role == s], units[role == s]) for s in ("pool", "scoring", "outcome")]
        labels = truth[role == "pool"]
        if not np.array_equal(truth[role == "outcome"], study.outcome_reference):
            raise ValueError("CAMELYON17 expansion changed the original outcome role")

        def open_pool(budget, seed=0, existing=None):
            rate = np.asarray(replay["error_rates_simulated"])[labels]
            rng = np.random.default_rng([88181, seed])
            values = np.column_stack([labels^(rng.random(len(labels))<rate),
                                      labels^(rng.random(len(labels))<rate), labels])
            oracle = PaidObservations(values, (1, replay["repeat_cost"], replay["reference_cost"]), budget)
            if existing is not None:
                oracle.bought.update(map(tuple, np.argwhere(existing >= 0)))
            return oracle

        return replace(study, pool=groups[0], scoring=groups[1], outcome=groups[2], open_pool=open_pool,
                       score_reference=truth[role=="scoring"], available=np.arange(len(labels)),
                       provenance=study.provenance | dict(expanded=manifest))
    study, _, _ = cohort(name, cfg, replay)
    if lane == "clean":
        if name != "camelyon17":
            raise ValueError("The clean-control lane is CAMELYON17 only")
        data = load(name)
        labels = data.y[data.role == "pool"]
        if not np.array_equal(data.unit[data.role == "pool"], study.pool.units):
            raise ValueError("Original CAMELYON17 pool alignment failed")

        def open_pool(budget, seed=0, existing=None):
            del seed
            oracle = PaidObservations(np.repeat(labels[:, None], 3, axis=1), (1, 1, 1), budget)
            if existing is not None:
                oracle.bought.update(map(tuple, np.argwhere(existing >= 0)))
            return oracle

        return replace(study, open_pool=open_pool, mode="clean")
    return study


def open_state(study, seed, count, cfg, replay, calibrators=4):
    x = study.pool.features
    state = np.full((len(x), 3), -1, dtype=np.int8)
    order = np.random.default_rng([seed, 319]).permutation(study.available)
    bought = order[:count]
    cost = count if study.mode == "clean" else count+calibrators*(replay["repeat_cost"]+replay["reference_cost"])
    oracle = study.open_pool(cost, seed, state)
    # OfficeHome's replay excludes the 94 historical purchases from available.
    for i in bought:
        state[i, VOTE] = oracle.purchase(i, VOTE)
    if study.mode == "noisy":
        ordered = bought[np.lexsort((np.arange(len(bought)), state[bought, VOTE]))]
        for i in np.r_[ordered[:calibrators//2], ordered[-calibrators//2:]]:
            state[i, REPEAT] = oracle.purchase(i, REPEAT)
            state[i, REFERENCE] = oracle.purchase(i, REFERENCE)
    if oracle.spent != cost:
        raise ArithmeticError("Opening charge differs from physical purchases")
    rows, truth = purchase_scoring(study, np.random.default_rng([seed, 313]), cfg["scoring_references"])
    targets = Groups(study.scoring.features[rows], study.scoring.domains[rows], study.scoring.units[rows])
    return state, cost+len(rows)*study.reference_cost, order[count:], targets, truth


def evaluated(study, outcome, head, threshold, detailed=False):
    p = expit(study.outcome.features@head.coefficients)
    stats = outcome.collapse(p, threshold)
    observed = endpoints(stats, outcome.average_precision(p))
    if detailed:
        observed["auroc"] = metrics(study.outcome, study.outcome_reference, p, threshold)["auroc"]
    return observed, [v.tolist() for v in stats]


def target_rows(groups, rng):
    selected = []
    for j in range(len(groups.names)):
        rows = np.flatnonzero(groups.weights[:, j] > 0)
        selected.extend(rng.choice(rows, 16, p=groups.weights[rows, j]))
    return groups.features[selected]


def choose(method, study, head, state, ids, size, rng, cfg):
    x, scoring = study.pool.features, study.scoring
    if method == "random":
        return rng.choice(len(ids), size, replace=False), {}
    if method in {"badge", "coreset"}:
        labeled = x[state[:, VOTE] >= 0] if method == "coreset" else None
        return diverse(x[ids], expit(x[ids]@head.coefficients), size, rng, labeled=labeled), {}
    kinds = np.full(len(ids), VOTE)
    q, atoms, rates = candidate_information(x, state, head, ids, kinds)
    if method == "entropy":
        return np.argsort(-entropy(q), kind="stable")[:size], {}
    if method in {"activelab", "bemps"}:
        scores = scores_for(method, SimpleNamespace(pool=study.pool, scoring=scoring), state, head, ids, kinds, rng, ([], []))
        return np.argsort(-scores, kind="stable")[:size], {}
    if method in {"bait_paper", "bait_clean"}:
        bait_head = head if method == "bait_paper" else replace(head, mode="clean")
        precision, goals, factors, _, _ = bait_inputs(study.pool, bait_head, state, ids, size)
        return greedy(precision, goals, factors, size, backward=True), {}
    precision = information_precision(x, state, head)
    if method in {"batch_epig", "batchbald"}:
        return posterior_batch(precision, head.coefficients, x[ids], target_rows(scoring, rng), rates, size, rng, method), {}
    goals = moments(scoring, head, "ordinary" if method == "mean_fisher" else "legacy")
    if method == "greedy_minimax":
        return greedy(precision, goals, atoms, size), {}
    if method in {"mean_fisher", "mean_same_target"}:
        goals = goals.mean(axis=0, keepdims=True)
    if cfg.get("exact_catalog") and method in {"riva_joint", "mean_fisher", "mean_same_target"} and size > 1:
        compared = BatchDesign(precision, goals, atoms, np.ones(len(atoms), int)).exhaustive(size, size,
                                                                                          tolerance=cfg["tolerance"])
        minimum = compared["risk"]
        chosen = np.asarray(compared["ties"][0])
        info = dict(objective=minimum, lower_bound=minimum, gap=0., certified=True, timed_out=False)
    else:
        chosen, info = capped(precision, goals, atoms, size, cfg)
    tick = perf_counter()
    observed = float(residual(precision, goals, atoms[chosen]).max())
    if abs(observed-info["objective"]) > cfg["tolerance"] or len(set(chosen)) != size:
        raise ArithmeticError("Batch feasibility or original objective verification failed")
    return chosen, info | dict(verify_wall=perf_counter()-tick)


def trajectory(method, study, seed, opening, cost, order, cutoff, head, width, cfg, outcome, *, selector=choose):
    paid = opening.copy()
    oracle = study.open_pool(cfg["horizon"], seed, paid)
    policy = SimpleNamespace(pool=study.pool, scoring=study.scoring)
    size = cfg["batch_size"]
    points, checks, stats, model_checkpoints = [], [], [], []
    acquisition = refit = 0.
    algorithm_cpu = 0.
    start = perf_counter()
    for used in range(0, cfg["horizon"]+1, size):
        audit = used in cfg.get("audit_grid", (0, 16, 32, 48, 64))
        result, groups = evaluated(study, outcome, head, cutoff, audit)
        points.append(result | dict(added=oracle.spent, cost=cost+oracle.spent, algorithm_cpu=algorithm_cpu))
        if audit:
            stats.append(groups)
            model_checkpoints.append(dict(votes=oracle.spent, coefficients=head.coefficients.tolist(),
                                          first=head.first.tolist(), repeat=head.repeat.tolist()))
        if used == cfg["horizon"]:
            break
        # A common, outcome-independent order. Fixed-width rounds use disjoint menus.
        ids = order[paid[order, VOTE] < 0] if width == "full" else order[used//size*width:used//size*width+width]
        if len(ids) < size or (paid[ids, VOTE] >= 0).any():
            raise ValueError("The common menu is exhausted or repeated")
        steps = size if method == "riva_sequential" else 1
        for _ in range(steps):
            cpu_started = process_time()
            tick = perf_counter()
            if method == "riva_sequential":
                eligible = ids[paid[ids, VOTE] < 0]
                choice, info = selector("riva_joint", policy, head, paid, eligible, 1, np.random.default_rng(seed), cfg)
                selected = eligible[choice]
            else:
                choice, info = selector(method, policy, head, paid, ids, size,
                                      np.random.default_rng([seed, used, 414]), cfg)
                selected = ids[choice]
            acquisition += perf_counter()-tick
            if info:
                checks.append(info)
            for i in selected:
                paid[i, VOTE] = oracle.purchase(i, VOTE)
            tick = perf_counter()
            head = fit_evidence(study.pool.features, paid, study.mode, start=head.coefficients)
            refit += perf_counter()-tick
            algorithm_cpu += process_time()-cpu_started
    if oracle.spent != cfg["horizon"]:
        raise ArithmeticError("Trajectory did not charge the full vote budget")
    return dict(method=method, seed=seed, width=width, points=points, statistics=stats, solve=checks,
                acquisition_wall=acquisition, refit_wall=refit, wall=perf_counter()-start,
                checkpoints=model_checkpoints)


def profile(study, head, state, order, cfg, seed):
    x, scoring = study.pool.features, study.scoring
    start = perf_counter()
    precision = information_precision(x, state, head)
    target = moments(scoring, head, "legacy")
    _, atoms, _ = candidate_information(x, state, head, order, np.zeros(len(order), int))
    preparation = perf_counter()-start
    complete = np.linalg.inv(precision)
    full = rank_one(complete, target, atoms[:128])
    before = np.einsum("dij,ji->d", target, complete)
    reference = -(before-full).max(axis=1)
    ordering = np.random.default_rng([seed, 944]).permutation(len(scoring.features))
    within = {}
    for i in ordering:
        within.setdefault((str(scoring.domains[i]), str(scoring.units[i])), []).append(i)
    convergence = []
    for limit in cfg["group_rows"]:
        rows = np.array([i for group in within.values() for i in group[:limit]])
        sample = Groups(scoring.features[rows], scoring.domains[rows], scoring.units[rows])
        approx = moments(sample, head, "legacy")
        error = np.linalg.norm(approx-target, axis=(1, 2))/np.maximum(1e-15, np.linalg.norm(target, axis=(1, 2)))
        base = np.einsum("dij,ji->d", approx, complete)
        scores = -(base-rank_one(complete, approx, atoms[:128])).max(axis=1)
        rho = spearmanr(scores, reference).statistic if np.ptp(scores) and np.ptp(reference) else None
        convergence.append(dict(rows_per_unit=limit, rows=len(rows), median_rel_error=float(np.median(error)),
                                max_rel_error=float(error.max()), score_rho=rho,
                                same_top=bool(scores.argmax()==reference.argmax())))
    cases = []
    for width in cfg["widths"]:
        if width != "full" and width > len(atoms):
            continue
        for size in cfg["batch_sizes"]:
            a = atoms if width == "full" else atoms[:width]
            start = perf_counter()
            chosen, result = capped(precision, target, a, size, cfg)
            search = perf_counter()-start
            start = perf_counter()
            checked = float(residual(precision, target, a[chosen]).max())
            verify = perf_counter()-start
            if abs(checked-result["objective"]) > cfg["tolerance"]:
                raise ArithmeticError("Independent matrix inverse disagrees with optimizer")
            cases.append(dict(width=width, candidates=len(a), size=size, search_wall=search, verify_wall=verify,
                              **result))
    screened = []
    if seed == cfg["seeds"][0] and 1 < len(target) and len(atoms) >= 48:
        rank_size = 48
        screened = rank_audit(precision, target, atoms[:rank_size])
        design = BatchDesign(precision, target, atoms[:32], np.ones(32, int))
        start = perf_counter()
        ref = design.exhaustive(4, 4, tolerance=cfg["tolerance"])
        full = perf_counter()-start
        start = perf_counter()
        kept = design.joint_domains(4, 4)
        verified = design.inventory_domains(4, 4, kept)
        screening = perf_counter()-start
        start = perf_counter()
        reduced = design.exhaustive(4, 4, verified, tolerance=cfg["tolerance"])
        reduced_time = perf_counter()-start
        if ref["ties"] != reduced["ties"] or abs(ref["risk"]-reduced["risk"]) > cfg["tolerance"]:
            raise ArithmeticError("Screening changed exhaustive objectives or ties")
        screened.append(dict(rank=4, domains=len(target), removed=len(target)-len(verified),
                             screening_wall=screening, full_wall=full, reduced_wall=reduced_time,
                             batches=ref["evaluated"], ties=len(ref["ties"]),
                             exhaustive_risk=ref["risk"], screened_risk=reduced["risk"]))
    return dict(preparation_wall=preparation, convergence=convergence, optimizer=cases, screening=screened)


def mixed_probe(study, outcome, state, head, order, cutoff, cfg, replay, seed):
    if study.mode == "clean":
        return []
    first = order[:24]
    earlier = np.flatnonzero((state[:, VOTE]>=0) & (state[:, REFERENCE]<0) & (state[:, REPEAT]<0))
    reserved = np.random.default_rng([seed, 129]).choice(earlier, 16, replace=False)
    ids, kinds = np.r_[first, reserved[:8], reserved[8:]], np.repeat([VOTE, REPEAT, REFERENCE], [24, 8, 8])
    costs = np.asarray([1, replay["repeat_cost"], replay["reference_cost"]])[kinds]
    budget = 4
    observed = []
    precision = information_precision(study.pool.features, state, head)
    _, atoms, _ = candidate_information(study.pool.features, state, head, ids, kinds)
    for target in ("legacy", "ordinary"):
        goals = moments(study.scoring, head, target)
        if target == "ordinary":
            goals = goals.mean(axis=0, keepdims=True)
        design = BatchDesign(precision, goals, atoms, costs)
        results = []
        for size in (2, 3, 4):
            # Equal spend, allowing the number of annotation actions to differ.
            from itertools import combinations
            choices = np.asarray([index for index in combinations(range(len(ids)), size)
                                  if costs[list(index)].sum() == budget])
            risk = design.scores(choices)
            results.append((float(risk.min()), choices[int(risk.argmin())]))
        score, selected = min(results, key=lambda item: item[0])
        opened = state.copy()
        oracle = study.open_pool(budget, seed, opened)
        for i, kind in zip(ids[selected], kinds[selected], strict=True):
            opened[i, kind] = oracle.purchase(i, kind)
        if oracle.spent != budget:
            raise ArithmeticError("Mixed batch violates its exact tariff")
        new = fit_evidence(study.pool.features, opened, study.mode, start=head.coefficients)
        result, _ = evaluated(study, outcome, new, cutoff)
        observed.append(dict(target=target, cost=oracle.spent, kinds=np.bincount(kinds[selected], minlength=3).tolist(),
                             trace=score, **result))
    return observed


def preliminary(study, name, lane, cfg, replay, outcome):
    diagnostics = []
    for seed in cfg["seeds"]:
        for count in cfg["screening_pilot_openings"]:
            evidence, cost, _order, reference, truth = open_state(study, seed, count, cfg, replay)
            head = fit_evidence(study.pool.features, evidence, study.mode)
            cut, _ = calibrate(reference, truth, expit(reference.features@head.coefficients))
            observed, _ = evaluated(study, outcome, head, cut, True)
            diagnostics.append(dict(seed=seed, opening=count, cost=cost, threshold=cut,
                                    voting_positive=int((evidence[:, VOTE]==1).sum()), **observed))
    calibration = []
    if study.mode == "noisy":
        for seed in cfg["seeds"]:
            for price in cfg["calibration_counts"]:
                evidence, cost, _order, reference, truth = open_state(study, seed, cfg["opening_votes"], cfg, replay, price)
                head = fit_evidence(study.pool.features, evidence, study.mode)
                cut, _ = calibrate(reference, truth, expit(reference.features@head.coefficients))
                observed, _ = evaluated(study, outcome, head, cut, True)
                held = evidence[:, REFERENCE]
                calibration.append(dict(seed=seed, tuples=price, cost=cost, rates=head.first.tolist(),
                                        repeat=head.repeat.tolist(), reference_support=np.bincount(held[held>=0], minlength=2).tolist(),
                                        precision_condition=float(np.linalg.cond(information_precision(study.pool.features, evidence, head))),
                                        **observed))
    supervised = []
    if name == "officehome" and lane != "legacy":
        data = load(name)
        features = transform(data, "pca128")
        train, scoring, testing = (data.role == role for role in ("pool", "scoring", "outcome"))
        groups = Groups(features[scoring], data.domain[scoring], data.unit[scoring])
        testing_groups = Groups(features[testing], data.domain[testing], data.unit[testing])
        for classifier in ("logistic", "logistic_balanced", "mlp", "mlp_balanced"):
            model, warnings = fit(features[train], data.y[train], classifier, 1., cfg["seeds"][0], 16)
            cut, validation = calibrate(groups, data.y[scoring], model.predict_proba(features[scoring])[:, 1])
            supervised.append(dict(head=classifier, cut=cut, scoring_ba=validation, convergence_warnings=warnings,
                                   pool_labels=int(train.sum()), outcome=metrics(testing_groups, data.y[testing],
                                   model.predict_proba(features[testing])[:, 1], cut)))
    return dict(openings=diagnostics, calibration=calibration, supervised=supervised)


def execute(name, lane, cfg, digest, command):
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    started = process_time()
    study = setup(name, lane, cfg, replay)
    for before, after in ((study.pool, study.scoring), (study.pool, study.outcome), (study.scoring, study.outcome)):
        if name != "officehome" and np.intersect1d(before.units, after.units).size:
            raise ValueError("A group is shared by different roles")
    outcome = Outcome(study.outcome, study.outcome_reference)
    path = DEST/f"{name}-{lane}-{command}.json"
    protocol = dict(hash=digest, cohort=name, lane=lane, command=command, mode=study.mode,
                    roles={role: dict(rows=len(g.features), units=len(np.unique(g.units)), width=g.features.shape[1],
                                      assignment_sha256=sha256(json.dumps(g.units.tolist()).encode()).hexdigest())
                           for role in ("pool", "scoring", "outcome") if (g := getattr(study, role))},
                    domains={name: len(sizes) for name, _, _, _, sizes in outcome.rows},
                    provenance=study.provenance, cpu=cpu_model())
    if path.exists():
        result = json.loads(path.read_bytes())
        if result["protocol"] != protocol:
            raise ValueError("A checkpoint has a different data or experiment configuration")
    else:
        result = dict(protocol=protocol, records=[], cpu_seconds=0.)
    if command == "diagnostic":
        if not result["records"]:
            result["records"] = [preliminary(study, name, lane, cfg, replay, outcome)]
    else:
        seeds = cfg["seeds"][:cfg["width_pilot_seeds"]] if command in {"profile", "mixed", "exact"} else cfg["seeds"]
        for seed in seeds:
            state, cost, order, groups, labels = open_state(study, seed, cfg["opening_votes"], cfg, replay)
            head = fit_evidence(study.pool.features, state, study.mode)
            cutoff, _ = calibrate(groups, labels, expit(groups.features@head.coefficients))
            if command in {"mixed", "eer", "exact"}:
                if not any(row["seed"] == seed for row in result["records"]):
                    if command == "mixed":
                        item = dict(seed=seed, methods=mixed_probe(study, outcome, state, head, order, cutoff, cfg, replay, seed))
                    elif command == "eer":
                        from benchmark_equal_candidates import trajectory as first_vote
                        menus = order[:16*32].reshape(16, 32)
                        records = [first_vote(study, seed, menus, method, (state, cost, None), head, cutoff)
                                   for method in ("riva", "bait", "eer")]
                        item = dict(seed=seed, opening_cost=cost, methods=records)
                    else:
                        study_cfg = cfg | dict(horizon=16, exact_catalog=True)
                        records = [trajectory(method, study, seed, state, cost, order, cutoff, head, 32, study_cfg, outcome)
                                   for method in ("riva_joint", "greedy_minimax", "mean_fisher", "bait_paper", "badge")]
                        item = dict(seed=seed, opening_cost=cost, methods=records)
                    result["records"].append(item)
                    archive(path, result)
                print(name, lane, command, seed, flush=True)
                continue
            if command == "profile":
                result["records"] = [r for r in result["records"] if "preparation_wall" in r]
                if not any(row["seed"] == seed for row in result["records"]):
                    result["records"].append(profile(study, head, state, order, cfg, seed) | dict(seed=seed))
                print(name, lane, command, seed, flush=True)
                archive(path, result)
                continue
            width = min(cfg["long_width"], len(order)//(cfg["horizon"]//cfg["batch_size"]))
            controls = cfg["methods"]+["bait_clean"] if study.mode == "noisy" else cfg["methods"]
            regimes = [(width, controls)]
            if seed in cfg["seeds"][:cfg["width_pilot_seeds"]]:
                regimes.append(("full", cfg["full_pool_methods"]))
            for width, methods in regimes:
                for method in methods:
                    if any((r["seed"], r["width"], r["method"]) == (seed, width, method) for r in result["records"]):
                        continue
                    row = trajectory(method, study, seed, state, cost, order, cutoff, head, width, cfg, outcome)
                    result["records"].append(row | dict(cutoff=cutoff, opening_cost=cost))
                    print(name, lane, seed, width, method, flush=True)
                    archive(path, result)
    result["cpu_seconds"] += process_time()-started
    result["peak_rss_kib"] = peak_rss_kib()
    archive(path, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("command", choices=("profile", "diagnostic", "replay", "mixed", "eer", "exact"))
    p.add_argument("--lane", choices=("cache", "clean", "legacy", "expanded"), default="cache")
    args = p.parse_args()
    config = SPEC.read_bytes().replace(b"\r\n", b"\n")
    cfg = json.loads(config)
    DEST.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(cfg["threads"]):
        execute(args.dataset, args.lane, cfg, sha256(config).hexdigest(), args.command)


if __name__ == "__main__":
    main()
