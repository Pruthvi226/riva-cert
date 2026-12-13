"""Measure independent group availability and common-model development headroom."""

import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_information_quality import CACHE, ROOT, SPEC, study_data
from benchmark_original_riva_scaling import archive
from benchmark_predictive_headroom import calibrate, fit, load, metrics, transform
from riva_cert.risk.information_alignment import Groups
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, information_precision
from riva_cert.prototype import checksum
from scaled_batch_methods import greedy, moments, rank_one, residual


def group_inventory():
    from prepare_scaled_camelyon_metadata import local_training_groups

    with np.load(CACHE, allow_pickle=False) as cache:
        roles, domains, units = (cache[key] for key in ("role", "domains", "units"))
    current = set()
    admitted = {}
    for role in ("pool", "scoring", "outcome"):
        admitted[role] = {}
        for d in np.unique(domains):
            patients = set(map(int, units[(roles == role) & (domains == d)]))
            admitted[role][str(d)] = len(patients)
            current.update((int(d), p) for p in patients)
    shards, whole = local_training_groups()
    known = {str(h): len({p for d, p, _ in whole if d == h}) for h in (0, 3, 4)}
    new = {str(h): len({p for d, p, _ in whole if d == h and (d, p) not in current}) for h in (0, 3, 4)}
    midog_groups = []
    for source in (Path("runs/information_risk_sources/midog25-train.csv"), Path("runs/scaled/assets/midog-v3-train.csv")):
        with source.open(encoding="utf-8-sig", newline="") as handle:
            files = {(r["Tumor"], r["filename"]) for r in csv.DictReader(handle)}
        midog_groups.append(files)
    z = NormalDist().inv_cdf
    power = []
    for sd in (.05, .10, .20, .30):
        scale = z(1-.05/8)*sd
        power.append(dict(sd=sd, n80=int(np.ceil(((z(1-.025/2)+z(.8))*sd/.01)**2)),
                          n_for_half_width_01=int(np.ceil((scale/.01)**2)),
                          half_width_with_6=scale/np.sqrt(6), half_width_with_30=scale/np.sqrt(30)))
    return dict(admitted=admitted, train_shards=shards, local_metadata_patients=known,
                locally_found_previously_unassigned_patients=new, midog_v1_specimen_keys=len(midog_groups[0]),
                midog_v3_specimen_keys=len(midog_groups[1]), midog_new_keys=len(midog_groups[1]-midog_groups[0]),
                power=power)


def model_audit(name):
    data = load(name)
    encoder = "resnet50"
    if name == "midog25":
        dino = Path("runs/predictive_headroom/midog-dino.npz")
        old = json.loads(Path("docs/evidence/predictive_headroom/oracle_confusion_and_metrics.json").read_bytes())
        expected = old["oracle-midog25-dino.json"]["provenance"]["embedding_sha256"]
        if checksum(dino) != expected:
            raise ValueError("MIDOG features differ from the audited checkpoint")
        with np.load(dino, allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], data.ids):
                raise ValueError("MIDOG feature order changed")
            data.x = cache["features"]
        encoder = "dinov2"
    p, s, o = [np.flatnonzero(data.role == role) for role in ("pool", "scoring", "outcome")]
    if any(np.intersect1d(data.unit[i], data.unit[j]).size for i,j in ((p,s), (p,o), (s,o))):
        raise ValueError("An independent unit crossed roles")
    train = np.random.default_rng(96501).permutation(p)
    records = []
    for reduction in ("pca128", "native"):
        x = transform(data, reduction)
        scoring, outcome = [Groups(x[i], data.domain[i], data.unit[i]) for i in (s, o)]
        for marker, ids in [("512", train[:512]), ("full", p)]:
            for head in ("logistic", "logistic_balanced"):
                model, warnings = fit(x[ids], data.y[ids], head, 1., 96501, 16)
                forecast = model.predict_proba(x[o])[:, 1]
                cut, val = calibrate(scoring, data.y[s], model.predict_proba(x[s])[:, 1])
                records.append(dict(representation=reduction, width=x.shape[1], supervision=marker,
                                    labels=len(ids), positives=int(data.y[ids].sum()), head=head, cutoff=cut,
                                    scoring_ba=val, default=metrics(outcome, data.y[o], forecast, .5),
                                    outcome=metrics(outcome, data.y[o], forecast, cut), warnings=warnings))
    return dict(cohort=name, encoder=encoder, models=records, provenance=data.provenance)


def numerical_audit():
    cfg = json.loads(SPEC.read_bytes())
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    make_study, scoring, _, _ = study_data(cfg, replay)
    rows = []
    for seed in cfg["seeds"][:2]:
        view, _, paid, _, head, _, order = make_study(seed)
        x = view(True, scoring).pool.features
        precision = information_precision(x, paid, head)
        goals = moments(scoring, head, "legacy")
        for w in (32, 128, 2048, "full"):
            ids = order if w == "full" else order[:w]
            _, atoms, _ = candidate_information(x, paid, head, ids, np.full(len(ids), VOTE))
            direct, updated = [], []
            for _ in range(3):
                tick = perf_counter()
                reference = greedy(precision, goals, atoms, 4)
                direct.append(perf_counter()-tick)
                tick = perf_counter()
                covariance = np.linalg.inv(precision)
                choices = []
                for _ in range(4):
                    before = np.einsum("dij,ji->d", goals, covariance)
                    value = (before-rank_one(covariance, goals, atoms)).max(axis=1)
                    value[choices] = np.inf
                    j = int(value.argmin())
                    direction = covariance@atoms[j]
                    covariance -= np.outer(direction, direction)/(1+atoms[j]@direction)
                    choices.append(j)
                updated.append(perf_counter()-tick)
                if not np.array_equal(reference, choices):
                    raise ArithmeticError("Cached inverse update changed the greedy sequence")
            checked = np.linalg.inv(precision+atoms[choices].T@atoms[choices])
            error = np.linalg.norm(checked-covariance, ord=2)
            if error > 1e-10:
                raise ArithmeticError("Cached rank-one update disagrees with direct inversion")
            rows.append(dict(seed=seed, width=w, candidates=len(ids), original_wall=float(np.median(direct)),
                             updated_wall=float(np.median(updated)), inverse_error=float(error),
                             trace=float(residual(precision, goals, atoms[choices]).max())))
    rng = np.random.default_rng(98521)
    check = []
    for rank in (1, 2, 4, 8):
        cap = rng.uniform(.10, .85, rank+2)
        beta = float(cap[-3:].min())
        tri = np.array([[.5, -1.5, 1.], [-1.5, .5, 1.], [-1.5, .5, 1.]])
        g = np.array([np.diag(d)-np.eye(3)*beta/(4*(3-beta)) for d in tri])
        g[1, 0, 1] = g[1, 1, 0] = 2.
        g[2, 0, 1] = g[2, 1, 0] = -2.
        coefficients = np.zeros((3, rank+2, rank+2))
        coefficients[:, -3:, -3:] = g
        if rank > 1:
            force = cap[:-3]
            penalty = 7*np.max(np.abs(np.linalg.eigvalsh(g)))/force.min()
            for i in range(len(force)):
                coefficients[:, i, i] = -penalty
            coefficients[:, -1, -1] += penalty*np.sum(1-force)
        witness = np.diag(np.r_[cap[:-3], beta/2, beta/2, 0.])
        basis, _ = np.linalg.qr(rng.normal(size=(rank+2, rank+2)))
        coefficients = basis @ coefficients @ basis.T
        witness = basis @ witness @ basis.T
        contraction, _ = np.linalg.qr(rng.normal(size=(128, rank+2, rank)))
        atoms = (basis*np.sqrt(cap)) @ contraction
        decrements = atoms @ atoms.swapaxes(-1, -2)
        contrasts = np.einsum("dij,nji->nd", coefficients, np.eye(rank+2)-decrements)
        margin = float(np.einsum("dij,ji->d", coefficients, np.eye(rank+2)-witness).min())
        if not np.isclose(margin, beta/4, atol=1e-10) or np.min(contrasts, axis=1).max() >= 0:
            raise ArithmeticError("Anisotropic separation fixture failed")
        check.append(dict(rank=rank, support=rank+2, convex_witness_margin=margin,
                          max_sampled_rank_margin=float(np.min(contrasts, axis=1).max())))
    return dict(updates=rows, arbitrary_cap=check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", choices=("groups", "midog25", "officehome", "cifar10n", "numerical"))
    name = p.parse_args().audit
    ROOT.mkdir(parents=True, exist_ok=True)
    started = process_time()
    with threadpool_limits(1):
        if name == "groups":
            evidence = group_inventory()
        elif name == "numerical":
            evidence = numerical_audit()
        else:
            evidence = model_audit(name)
    archive(ROOT/f"audit-{name}.json", evidence | dict(process_cpu=process_time()-started))
