"""Match acquisition methods across legacy and development-selected representations."""

import argparse
import hashlib
from importlib.metadata import version
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_equal_candidates import METHODS, trajectory
from benchmark_equal_inventory import rank_audit
from benchmark_platform import cpu_model
from benchmark_predictive_headroom import CONFIG, calibrate, load, transform
from benchmark_published_optimizers import PATHS
from information_risk_data import load_channel
from riva_cert.acquisition.frank_wolfe import optimize_batch
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from riva_cert.risk.information_alignment import Groups


def groups(data, role, x):
    mask = data.role == role
    return Groups(x[mask], data.domain[mask], data.unit[mask])


def select_geometry(m, h, atoms, costs):
    output = {}
    for solver in ("branch", "frank_wolfe"):
        value = optimize_batch(m, h, atoms, costs, 3, 4, backend=solver, seconds=1.)
        started = perf_counter()
        selected = atoms[value["index"]]
        full = float(np.einsum("dij,ji->d", h, np.linalg.inv(m+selected.T@selected)).max())
        if abs(full-value["objective"]) > 1e-8:
            raise ArithmeticError("Batch solver objective differs from direct evaluation")
        output[solver] = value | dict(direct_objective=full, verify_ms=1000*(perf_counter()-started))
    ref, fw = output["branch"], output["frank_wolfe"]
    if not fw["lower_bound"] <= ref["objective"]+1e-8 or fw["certified"] and abs(fw["objective"]-ref["objective"]) > 1e-8:
        raise ArithmeticError("FW certificate disagrees with exact branch reference")
    return output


def backend_probe(study, model, state, items, seed):
    x, s = study.pool.features, study.scoring
    start = perf_counter()
    m = information_precision(x, state, model)
    _, atoms, _ = candidate_information(x, state, model, items, np.full(len(items), VOTE))
    p = expit(s.features@model.coefficients)
    g = (p*(1-p))[:, None]*s.features
    h = np.einsum("ni,nd,nj->dij", g, s.weights, g)
    costs = np.ones(len(items), int)
    setup_ms = (perf_counter()-start)*1000
    result = select_geometry(m, h, atoms, costs)
    for entry in result.values():
        started = perf_counter()
        evidence = state.copy()
        oracle = study.open_pool(3, seed, evidence)
        for position in entry["index"]:
            item = items[position]
            evidence[item, VOTE] = oracle.purchase(item, VOTE)
        fit_evidence(x, evidence, study.mode, start=model.coefficients)
        entry["update_ms"] = 1000*(perf_counter()-started)
        entry["complete_ms"] = setup_ms+entry["total_ms"]+entry["verify_ms"]+entry["update_ms"]
    # Existing certificate is bounded to the legacy-width arm for this diagnostic.
    screening = rank_audit(m, h, atoms) if len(m) <= 40 and len(items) >= 48 else []
    return dict(setup_ms=setup_ms, width=len(m), domains=len(h), solvers=result, screening=screening)


def run(name, oracle_path, embedding):
    cfg = json.loads(CONFIG.read_bytes())
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    study = load_channel(name, *PATHS, 0, None, replay)
    data = load(name)
    opening_eligible = {}
    records, profiles, settings = [], [], []
    choices = [row for row in json.loads(oracle_path.read_bytes())["models"]
               if row["supervision"] == "limited" and row["head"] == "logistic"]
    candidates = [row for row in choices if row["representation"] in {"legacy", "pca128"}]
    if embedding:
        extra = json.loads(embedding.with_name("oracle-midog25-dino.json").read_bytes())
        candidates.extend(r for r in extra["models"] if r["supervision"] == "limited"
                          and r["head"] == "logistic" and r["representation"] == "pca128")
    stronger = min(candidates, key=lambda r: (-(r["validation_ba"] or 0), r["validation_brier"]))
    native_x = data.x
    arms = {"legacy": {"encoder": "resnet50", "representation": "legacy"}, "selected": stronger}
    if stronger["representation"] == "legacy":
        arms["pca128_control"] = next(r for r in choices if r["representation"] == "pca128")
    for arm, target in arms.items():
        data.x = native_x
        if target["encoder"] == "dino":
            with np.load(embedding, allow_pickle=False) as enc:
                if not np.array_equal(enc["ids"], data.ids):
                    raise ValueError("Alternative cache disagrees with the verified item order")
                data.x = enc["features"]
        start = perf_counter()
        x = transform(data, target["representation"])
        x = np.column_stack([x, np.ones(len(x))])
        transform_ms = (perf_counter()-start)*1000
        configured = replace(study, pool=groups(data, "pool", x), scoring=groups(data, "scoring", x),
                             outcome=groups(data, "outcome", x))
        settings.append(dict(arm=arm, encoder=target["encoder"], representation=target["representation"],
                             width=x.shape[1]-1, transform_ms=transform_ms))
        for seed in (95731, 95773):
            opening = study.opening(seed, 64)
            state, cost, _ = opening
            m = fit_evidence(configured.pool.features, state, configured.mode)
            eligible = study.available[state[study.available, VOTE] < 0]
            schedule = np.random.default_rng([seed, 74521]).permutation(eligible)
            count = cfg["acquisition_steps"]*cfg["candidate_width"]
            menus = schedule[:count].reshape(cfg["acquisition_steps"], cfg["candidate_width"])
            if seed not in opening_eligible:
                opening_eligible[seed] = menus.copy()
            if not np.array_equal(opening_eligible[seed], menus):
                raise ArithmeticError("Representation changed the candidate menu")
            # The opening and audit charge follow the same rules across all arms.
            from benchmark_information_risk import purchase_scoring
            ix, audit_y = purchase_scoring(configured, np.random.default_rng([seed, 313]), 8)
            calibration = Groups(configured.scoring.features[ix], configured.scoring.domains[ix],
                                 configured.scoring.units[ix])
            cut, _ = calibrate(calibration, audit_y, expit(calibration.features@m.coefficients))
            profiles.append(backend_probe(configured, m, state, schedule[:48], seed) | dict(arm=arm, seed=seed))
            menu_sha = hashlib.sha256(menus.astype("<i8").tobytes()).hexdigest()
            for method in (name for name in METHODS if name != "eer"):
                row = trajectory(configured, seed, menus, method, opening, m, cut)
                records.append(row | dict(arm=arm, seed=seed, threshold=cut, menu_sha256=menu_sha,
                                          opening_cost=cost+len(ix)*configured.reference_cost))
            print(name, arm, seed, flush=True)
    return dict(dataset=name, hardware=cpu_model(), configurations=settings, records=records, backend=profiles,
                cleanlab=version("cleanlab"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("camelyon17", "midog25", "cifar10n"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--embedding", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        r = run(args.dataset, args.output.parent/f"oracle-{args.dataset}.json", args.embedding)
    args.output.write_text(json.dumps(r, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
