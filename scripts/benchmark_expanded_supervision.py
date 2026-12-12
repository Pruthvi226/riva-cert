"""Replay unchanged acquisition policies with nested paid development supervision."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from balanced_factorial_statistics import Outcome
from benchmark_balanced_factorial import CONFIG as REPRESENTATION, cohort, trajectory
from benchmark_information_risk import purchase_scoring
from benchmark_platform import cpu_model
from benchmark_predictive_headroom import DATASETS, calibrate
from riva_cert.risk.annotation_alignment import VOTE, fit_evidence
from riva_cert.risk.information_alignment import Groups


CONFIG = Path("configs/expanded_development_supervision.json")
DEST = Path("runs/expanded_supervision")


def protocol():
    data = CONFIG.read_bytes().replace(b"\r\n", b"\n")
    return json.loads(data), sha256(data).hexdigest()


def run(dataset, cfg, digest):
    started = process_time()
    base = json.loads(REPRESENTATION.read_bytes())
    base.update(cfg)
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    study, width, setup_wall = cohort(dataset, base, replay)
    for before, after in ((study.pool, study.scoring), (study.pool, study.outcome), (study.scoring, study.outcome)):
        if np.intersect1d(before.units, after.units).size:
            raise ValueError("An evaluation unit crosses development roles")
    outcome = Outcome(study.outcome, study.outcome_reference)
    path = DEST/f"{dataset}.json"
    archive = dict(dataset=dataset, protocol_sha256=digest, width=width, representation=base["representations"][dataset],
                   provenance=study.provenance, hardware=cpu_model(), mode=study.mode, setup_wall=setup_wall,
                   pool_rows=len(study.pool.features), pool_units=len(np.unique(study.pool.units)),
                   scoring_units=len(np.unique(study.scoring.units)),
                   outcome_domains={name: len(sizes) for name, _, _, _, sizes in outcome.rows}, rows=[])
    for seed in cfg["seeds"]:
        opened, spent, _ = study.opening(seed, cfg["opening_votes"])
        eligible = study.available[opened[study.available, VOTE] < 0]
        schedule = np.random.default_rng([seed, 71117]).permutation(eligible)
        extra = cfg["expanded_opening_votes"]-cfg["opening_votes"]
        width, updates = cfg["candidate_width"], cfg["updates"]
        if len(np.unique(schedule)) != len(schedule) or len(schedule) < extra+width*updates:
            raise ValueError("Insufficient distinct development pool items for the frozen design")
        menus = schedule[extra:extra+width*updates].reshape(updates, width)
        expanded = opened.copy()
        votes = study.open_pool(extra, seed, expanded)
        for item in schedule[:extra]:
            expanded[item, VOTE] = votes.purchase(item, VOTE)
        if votes.spent != extra:
            raise ArithmeticError("Additional first votes must be fully charged")
        refs, labels = purchase_scoring(study, np.random.default_rng([seed, 313]), cfg["scoring_references_per_domain"])
        calibration = Groups(study.scoring.features[refs], study.scoring.domains[refs], study.scoring.units[refs])
        audit_cost = len(refs)*study.reference_cost
        menu_hash = sha256(menus.astype("<i8").tobytes()).hexdigest()
        for size, state, cost in ((cfg["opening_votes"], opened, spent),
                                  (cfg["expanded_opening_votes"], expanded, spent+extra)):
            tick = perf_counter()
            model = fit_evidence(study.pool.features, state, study.mode)
            threshold, _ = calibrate(calibration, labels, expit(calibration.features@model.coefficients))
            opening_wall = perf_counter()-tick
            for method in cfg["methods"]:
                row = trajectory(study, state, model, outcome, seed, menus, method, threshold, base)
                if [stop["cost"] for stop in row["curve"]] != list(range(updates+1)):
                    raise ArithmeticError("Incomplete paid budget grid")
                row.pop("checkpoint_probability")
                row.pop("prevalences")
                row["group_stats"] = [row["group_stats"][k] for k in cfg["checkpoints"]]
                archive["rows"].append(row | dict(seed=seed, opening_votes=size, paid_opening=cost+audit_cost,
                                                  threshold=threshold, opening_fit_wall=opening_wall,
                                                  menu_sha256=menu_hash))
            print(dataset, seed, size, flush=True)
        archive["cpu_seconds"] = process_time()-started
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(archive, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    name = parser.parse_args().dataset
    cfg, digest = protocol()
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(cfg["threads"]):
        run(name, cfg, digest)


if __name__ == "__main__":
    main()
