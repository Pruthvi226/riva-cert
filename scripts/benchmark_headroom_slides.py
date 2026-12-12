"""Run matched patient-grouped CAMELYON17 slide probes on existing tile bags."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from benchmark_predictive_headroom import metrics, normal, weights
from riva_cert.prototype import checksum
from riva_cert.risk.information_alignment import Groups


def read_bags(root, encoder):
    folder = root/"embeddings"/f"{encoder}_expanded"
    info = json.loads((folder/"embedding_run.json").read_bytes())
    metadata = folder/"embedding_metadata.csv"
    features = folder/"tile_embeddings.npz"
    for path, field in ((metadata, "metadata_sha256"), (features, "feature_sha256"),
                        (folder/"tile_sampling_manifest.csv", "tile_manifest_sha256")):
        if checksum(path) != info[field]:
            raise ValueError(f"Invalid cached slide artifact {path.name}")
    # Read only case/slide identifiers before applying the approved development scope.
    index = pd.read_csv(metadata, usecols=["seed", "slide", "source_case_id", "center"])
    g = index.loc[(index.seed == 42) & index.center.isin([0, 3, 4])].copy()
    # Labels in the slide-level stage inventory are matched to the permitted slide IDs only.
    stages = root/"data/original/CAMELYON17/stages.csv"
    import csv
    by_slide = {}
    slides = set(g.slide)
    with stages.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["patient"] in slides:
                by_slide[row["patient"]] = row["stage"]
    g["stage"] = g.slide.map(by_slide)
    if g.stage.isna().any() or not set(g.stage) <= {"negative", "itc", "micro", "macro"}:
        raise ValueError("Development slide stages did not resolve")
    with np.load(features, allow_pickle=False) as artifact:
        if not np.array_equal(artifact["slides"][g.index], g.slide) or (artifact["seeds"][g.index] != 42).any():
            raise ValueError("Cache order disagrees with the matched manifest")
        x = artifact["embeddings"][g.index]
    return x, g, info


def attention(train, y, test):
    width = train.shape[-1]
    wts = weights(y, True)

    def predict(x, p):
        q, w, bias = p[:width], p[width:-1], p[-1]
        mass = softmax(x@q, axis=1)
        pooled = np.einsum("nt,ntd->nd", mass, x)
        return pooled@w+bias, mass, pooled

    def loss(p):
        logits, mass, pooled = predict(train, p)
        residual = wts*(expit(logits)-y)/len(y)
        w = p[width:-1]
        d_attention = np.einsum("n,nt,nt,ntd->d", residual, mass,
                                (train-pooled[:, None, :])@w, train)
        gradient = np.r_[d_attention, pooled.T@residual, residual.sum()]
        penalty = .05
        gradient[:-1] += penalty*p[:-1]
        value = wts@(np.logaddexp(0, logits)-y*logits)/len(y) + penalty/2*(p[:-1]@p[:-1])
        return value, gradient

    start = np.zeros(2*width+1)
    start[:width] = np.random.default_rng(42).normal(0, .1, width)
    fit = minimize(loss, start, method="L-BFGS-B", jac=True)
    return expit(predict(test, fit.x)[0]), bool(fit.success)


def audit(root):
    results = []
    for encoder in ("phikon", "phikon_v2"):
        x, g, info = read_bags(root, encoder)
        if results and results[0]["provenance"]["tile_manifest_sha256"] != info["tile_manifest_sha256"]:
            raise ValueError("The encoders must use the same tile manifest")
        y = g.stage.isin(["micro", "macro"]).to_numpy(dtype=int)
        folds = list(GroupKFold(5).split(x, y, g.source_case_id))
        grouping = Groups(np.ones((len(g), 1)), g.center.to_numpy(), g.source_case_id.to_numpy())
        for head in ("mean_native", "mean_pca16", "attention_pca16"):
            started = perf_counter()
            prob, convergence = np.zeros(len(y)), 0
            for train, test in folds:
                if head == "mean_native":
                    z = normal(x.mean(axis=1))
                else:
                    pca = PCA(16, svd_solver="randomized", random_state=42)
                    pca.fit(x[train].reshape(-1, x.shape[-1]))
                    z = normal(pca.transform(x.reshape(-1, x.shape[-1]))).reshape(len(x), x.shape[1], -1)
                    if head == "mean_pca16":
                        z = z.mean(axis=1)
                if head == "attention_pca16":
                    prob[test], ok = attention(z[train], y[train], z[test])
                    convergence += int(ok)
                else:
                    fit = LogisticRegression(C=10., max_iter=400, class_weight="balanced").fit(z[train], y[train])
                    prob[test] = fit.predict_proba(z[test])[:, 1]
            results.append(dict(encoder=encoder, head=head, native_width=x.shape[-1], tiles=x.shape[1],
                                slides=len(y), positive_slides=int(y.sum()), patients=g.source_case_id.nunique(),
                                fold_patients=[g.source_case_id.iloc[test].nunique() for _, test in folds],
                                seconds=perf_counter()-started, attention_converged=convergence,
                                metrics=metrics(grouping, y, prob, .5), provenance=info))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        results = audit(args.legacy_root)
    args.output.write_text(json.dumps(results, allow_nan=False, indent=2)+"\n", encoding="utf-8")
