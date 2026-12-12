"""Compare paid-size and fully supervised heads on verified development partitions."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_real import recovered_features
from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_published_optimizers import PATHS
from information_risk_data import channel_labels
from riva_cert.prototype import ReplayData, checksum
from riva_cert.risk.information_alignment import Groups


CONFIG = Path("configs/predictive_headroom.json")
DATASETS = ("camelyon17", "midog25", "cifar10n", "officehome")


@dataclass
class Data:
    x: np.ndarray
    y: np.ndarray
    role: np.ndarray
    domain: np.ndarray
    unit: np.ndarray
    ids: np.ndarray
    labels: np.ndarray | None
    provenance: dict
    legacy_width: int
    legacy_seed: int


def load(name):
    base, clean, source = PATHS
    if name != "officehome":
        archived = json.loads((base/"runs/cps_development_2026_12_09"/
                               ("midog" if name == "midog25" else "replay")/f"{name}-42.json").read_bytes())
        ids, x, roles, domains, units = recovered_features(name, base, clean, archived["provenance"])
        labels = channel_labels(name, source, ids, domains, units)[0][:, 2]
        return Data(x, labels, roles, domains, units, ids, None,
                    archived["provenance"], archived["dimensions"], 0)
    root = Path("checkpoints/officehome_workbench")
    data = ReplayData(root)
    spec = json.loads(data.source_path.read_bytes())
    artifacts = root/"artifacts"
    folds = pd.read_parquet(artifacts/"data_manifests/exploratory/officehome_loho.parquet",
                            filters=[("held_out_domain", "==", data.held_out), ("split", "in", ["pool", "fit"])])
    rows = folds.sort_values("sample_id").drop_duplicates(["split", "checksum"]).copy()
    rows["role"] = "pool"
    for i, (_, group) in enumerate(rows.loc[rows.split == "fit"].groupby("domain_id")):
        order = np.random.default_rng([74119, i]).permutation(group.index)
        score, outcome = np.array_split(order, 2)
        rows.loc[score, "role"], rows.loc[outcome, "role"] = "scoring", "outcome"
    ids = rows.sample_id.to_numpy()
    labels = pd.read_parquet(artifacts/"data_manifests/restricted/officehome_labels.parquet",
                             filters=[("sample_id", "in", ids.tolist())]).set_index("sample_id")
    classes = np.array([data.classes.index(s) for s in labels.loc[ids, "label"]])
    positive = np.bincount(list(data.initial.values())[:64], minlength=len(data.classes)).argmax()
    wanted, embeddings = set(ids), {}
    for chunk, digest in spec["feature_chunk_sha256"].items():
        file = artifacts/"officehome_resnet50"/chunk
        if checksum(file) != digest:
            raise ValueError("OfficeHome cache differs from its frozen manifest")
        with np.load(file, allow_pickle=False) as f:
            embeddings.update((i, x) for i, x in zip(f["sample_ids"], f["features"], strict=True) if i in wanted)
    return Data(np.stack([embeddings[i] for i in ids]), (classes == positive).astype(int), rows.role.to_numpy(),
                rows.domain_id.to_numpy(), rows.checksum.to_numpy(), ids, classes,
                spec["feature_provenance"] | dict(positive_class=data.classes[positive]),
                data.saved_model.shape[0]-1, spec["projection_seed"])


def normal(x):
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def transform(data, reduction):
    if reduction == "legacy":
        d = data.legacy_width
        return normal(data.x@np.random.default_rng(data.legacy_seed).normal(0, d**-.5, (data.x.shape[1], d)))
    x = normal(data.x.astype(float))
    if reduction == "pca128":
        pca = PCA(n_components=min(128, x.shape[1]), svd_solver="randomized", random_state=599)
        pca.fit(x[data.role == "pool"])
        return normal(pca.transform(x))
    if reduction != "native":
        raise ValueError(reduction)
    return x


def weights(y, balanced):
    if not balanced:
        return None
    counts = np.bincount(y)
    return len(y)/(np.count_nonzero(counts)*counts[y])


def fit(x, y, head, penalty, seed, hidden):
    if len(np.unique(y)) != 2:
        raise ValueError("The binary diagnostic needs both classes")
    if head.startswith("logistic"):
        model = LogisticRegression(C=penalty, max_iter=400, random_state=seed)
    else:
        model = MLPClassifier(hidden_layer_sizes=(hidden,), solver="lbfgs", alpha=penalty,
                              max_iter=220, random_state=seed)
        if head.endswith("balanced"):
            rng = np.random.default_rng(seed)
            parts = [np.flatnonzero(y == j) for j in (0, 1)]
            n = max(map(len, parts))
            sample = np.concatenate([rng.choice(part, n, replace=True) if len(part) < n else part
                                     for part in parts])
            x, y = x[sample], y[sample]
    with warnings.catch_warnings(record=True) as ledger:
        warnings.simplefilter("always", ConvergenceWarning)
        if head.startswith("logistic"):
            model.fit(x, y, sample_weight=weights(y, head.endswith("balanced")))
        else:
            model.fit(x, y)
    return model, sum(issubclass(m.category, ConvergenceWarning) for m in ledger)


def metrics(groups, truth, predictions, cut):
    by_domain = []
    for j, key in enumerate(groups.names):
        w = groups.weights[:, j]
        mask = w > 0
        pred = predictions >= cut
        confusion = [float(w@b) for b in ((truth == 0) & ~pred, (truth == 0) & pred,
                                          (truth == 1) & ~pred, (truth == 1) & pred)]
        tn, fp, fn, tp = confusion
        raw = [int(np.count_nonzero(mask & b)) for b in ((truth == 0) & ~pred, (truth == 0) & pred,
                                                        (truth == 1) & ~pred, (truth == 1) & pred)]
        both = min(tn+fp, tp+fn) > 1e-14
        tpr, tnr = (tp/(tp+fn), tn/(tn+fp)) if both else (None, None)
        y, p, weight = truth[mask], predictions[mask], w[mask]
        minority = y if float(w@truth) <= .5 else 1-y
        forecast = p if float(w@truth) <= .5 else 1-p
        by_domain.append(dict(domain=str(key), units=len(np.unique(groups.units[mask])),
                              minority_units=len(np.unique(groups.units[mask][minority > 0])),
                              prevalence=float(w@truth), confusion=confusion, confusion_counts=raw,
                              balanced_accuracy=(tpr+tnr)/2 if both else None,
                              minority_recall=(tpr if float(w@truth) <= .5 else tnr) if both else None,
                              macro_f1=tp/(1+tp-tn)+tn/(1+tn-tp) if both else None,
                              auroc=float(roc_auc_score(y, p, sample_weight=weight)) if both else None,
                              auprc=float(average_precision_score(minority, forecast, sample_weight=weight)) if both else None,
                              brier=float(w@((predictions-truth)**2))))
    out = {"domains": by_domain}
    for key in ("balanced_accuracy", "minority_recall", "macro_f1", "auroc", "auprc", "brier"):
        values = [r[key] for r in by_domain]
        out[key] = float(np.mean(values)) if None not in values else None
        if key in ("balanced_accuracy", "brier"):
            out["worst_"+key] = (min(values) if key == "balanced_accuracy" else max(values)) if None not in values else None
    return out


def calibrate(g, y, p):
    # Group-weighted prevalence establishes both-class support before threshold search.
    w = g.weights
    positive = y@w
    good = (positive > 0) & (positive < 1-1e-12)
    if not good.any():
        return .5, None
    grid = np.r_[np.arange(.05, .951, .025), .5]
    prediction = p[None] >= grid[:, None]
    tp = (prediction*y)@w[:, good]
    tn = (~prediction*(1-y))@w[:, good]
    value = np.min((tp/positive[good]+tn/(1-positive[good]))/2, axis=1)
    best = min(range(len(grid)), key=lambda i: (-value[i], abs(grid[i]-.5)))
    return float(grid[best]), float(value[best])


def audit(data, config, encoder):
    pool, scoring, outcome = [np.flatnonzero(data.role == role) for role in ("pool", "scoring", "outcome")]
    if any(np.intersect1d(data.unit[a], data.unit[b]).size for a, b in ((pool, scoring), (pool, outcome), (scoring, outcome))):
        raise ValueError("Evaluation roles overlap")
    limited = np.random.default_rng(config["seed"]).choice(pool, config["limited_references"], replace=False)
    stratification_recovery = len(np.unique(data.y[limited])) != 2
    if stratification_recovery:
        missing = 1-int(data.y[limited[0]])
        matching = pool[data.y[pool] == missing]
        if len(matching) == 0:
            raise ValueError("The development training pool contains only one class")
        limited[-1] = np.random.default_rng(config["seed"]).choice(matching)
    records = []
    for reduction in config["reductions"]:
        started = perf_counter()
        x = transform(data, reduction)
        transform_seconds = perf_counter()-started
        g, o = [Groups(x[rows], data.domain[rows], data.unit[rows]) for rows in (scoring, outcome)]
        for label, sample in (("limited", limited), ("full", pool)):
            for head in ("logistic", "logistic_balanced", "mlp", "mlp_balanced"):
                configs = config["logistic_C"] if head.startswith("logistic") else [.1]
                fits = []
                for penalty in configs:
                    started = perf_counter()
                    f, warnings_count = fit(x[sample], data.y[sample], head, penalty, config["seed"], config["hidden_units"])
                    p = f.predict_proba(x[scoring])[:, 1]
                    cut, validation = calibrate(g, data.y[scoring], p)
                    fits.append((validation, metrics(g, data.y[scoring], p, cut)["worst_brier"],
                                 f, cut, penalty, warnings_count, perf_counter()-started))
                val, score, f, cut, penalty, warning_count, _ = min(fits, key=lambda r: (-(r[0] or 0), r[1]))
                prob = f.predict_proba(x[outcome])[:, 1]
                records.append(dict(encoder=encoder, representation=reduction, width=x.shape[1], supervision=label,
                                    train_labels=len(sample), positive_labels=int(data.y[sample].sum()), head=head,
                                    penalty=penalty, threshold=cut, validation_ba=val, validation_brier=score,
                                    transform_seconds=transform_seconds, head_seconds=sum(r[-1] for r in fits),
                                    convergence_warnings=warning_count, default=metrics(o, data.y[outcome], prob, .5),
                                    outcome=metrics(o, data.y[outcome], prob, cut)))
    if data.labels is not None:
        # A separate native multiclass head, reported in its own task and label space.
        x = transform(data, "pca128")
        f = LogisticRegression(C=10., max_iter=400).fit(x[pool], data.labels[pool])
        prob = f.predict_proba(x[outcome])
        from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
        multiclass = []
        for key in np.unique(data.domain[outcome]):
            rows = data.domain[outcome] == key
            y, p = data.labels[outcome][rows], prob[rows]
            chosen = f.classes_[p.argmax(axis=1)]
            multiclass.append(dict(domain=str(key), balanced_accuracy=balanced_accuracy_score(y, chosen),
                                   macro_f1=f1_score(y, chosen, average="macro"), labels=f.classes_.tolist(),
                                   confusion=confusion_matrix(y, chosen, labels=f.classes_).tolist()))
    else:
        multiclass = []
    return dict(models=records, multiclass=multiclass, provenance=data.provenance,
                stratification_recovery=stratification_recovery)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--embedding", type=Path)
    parser.add_argument("--encoder", default="resnet50")
    args = parser.parse_args()
    data = load(args.dataset)
    if args.embedding:
        with np.load(args.embedding, allow_pickle=False) as replacement:
            if not np.array_equal(replacement["ids"], data.ids):
                raise ValueError("Alternative embedding must match the frozen sample order")
            data.x = replacement["features"]
        provenance = args.embedding.with_suffix(".json")
        data.provenance = json.loads(provenance.read_bytes()) | dict(embedding_sha256=checksum(args.embedding))
    with threadpool_limits(limits=1):
        result = audit(data, json.loads(CONFIG.read_bytes()), args.encoder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(dataset=args.dataset, cpu=cpu_model(), rss=peak_rss_kib(), **result),
                                      allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
