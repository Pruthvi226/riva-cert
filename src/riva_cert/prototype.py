"""Local development replay with persisted, bounded purchases."""
import argparse
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

from riva_cert.acquisition.point import fit_evidence, select
from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.models.convex_reference import risk_vectors
from riva_cert.oracle.replay import ReplayOracle


Policy = Literal["random", "entropy", "entropy_full"]
MAX_ADDITIONAL_PURCHASES = 16
MAX_REPLAY_PURCHASES = 256


def read_json(path):
    return json.loads(path.read_text())


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ReplayData:
    """Load one fixed, artifact-linked OfficeHome development fold."""

    def __init__(self, workspace):
        import pandas as pd

        project = workspace / "artifacts"
        self.source_path = workspace / "runs/recovery_officehome/low/art_42.json"
        self.source_hash = checksum(self.source_path)
        source = read_json(self.source_path)
        self.initial_units = source["results"]["random"]["metrics"][-1]["total_cost"]
        self.classes = source["classes"]
        self.penalty = source["penalty"]
        self.shortlist = source["shortlist"]
        self.seed = source["seed"]
        self.held_out = source["held_out_domain"]
        self.saved_model = np.asarray(source["results"]["random"]["final_weights"])
        self.initial = {
            row["sample_id"]: row["observed_label"] for row in (
                source["initial_observations"] + source["results"]["random"]["acquisitions"]
            )
        }
        folds_path = project / "data_manifests/exploratory/officehome_loho.parquet"
        if checksum(folds_path) != source["fold_sha256"]:
            raise ValueError("OfficeHome fold fingerprint differs from the experiment")
        folds = pd.read_parquet(folds_path, filters=[
            ("held_out_domain", "==", self.held_out), ("split", "in", ["pool", "fit"]),
        ])
        if (folds.empty or self.held_out in set(folds.domain_id)
                or folds.groupby("checksum").split.nunique().gt(1).any()):
            raise ValueError("Replay requires disjoint, development-only data")
        folds = folds.sort_values("sample_id").drop_duplicates(["split", "checksum"])
        self.pool = folds.loc[folds.split == "pool", "sample_id"].tolist()
        self.pool_domains = folds.loc[folds.split == "pool", "domain_id"].to_numpy()
        self.pool_index = {sample: index for index, sample in enumerate(self.pool)}
        fit = folds.loc[folds.split == "fit"]
        ids = self.pool + fit.sample_id.tolist()
        labels = pd.read_parquet(project / "data_manifests/restricted/officehome_labels.parquet",
                                 filters=[("sample_id", "in", ids)])
        if not labels.sample_id.is_unique or set(labels.sample_id) != set(ids):
            raise ValueError("Replay label scope differs from the verified development fold")
        class_index = {name: index for index, name in enumerate(self.classes)}
        by_sample = dict(zip(labels.sample_id, labels.label.map(class_index), strict=True))
        self.__pool_truth = {sample: by_sample[sample] for sample in self.pool}
        if any(self.__pool_truth.get(sample) != label for sample, label in self.initial.items()):
            raise ValueError("Archived observations differ from the verified replay source")
        cache = project / "officehome_resnet50"
        if read_json(cache / "provenance.json") != source["feature_provenance"]:
            raise ValueError("Replay encoder provenance differs from the source run")
        ids_set = set(ids)
        features = {}
        for name, expected in source["feature_chunk_sha256"].items():
            shard = cache / name
            if checksum(shard) != expected:
                raise ValueError("Replay feature checksum differs from the source run")
            with np.load(shard) as array:
                features.update((sample, vector) for sample, vector in zip(
                    array["sample_ids"], array["features"], strict=True
                ) if sample in ids_set)
        if set(features) != ids_set:
            raise ValueError("Replay features are incomplete")
        dimensions = self.saved_model.shape[0] - 1
        projection = np.random.default_rng(source["projection_seed"]).normal(
            0, dimensions**-0.5, (2048, dimensions)
        )
        design = np.stack([features[sample] for sample in ids]) @ projection
        design /= np.maximum(np.linalg.norm(design, axis=1, keepdims=True), 1e-12)
        design = np.column_stack([design, np.ones(len(design))])
        self.pool_features = design[:len(self.pool)]
        indices = dict(zip(ids, range(len(ids)), strict=True))
        self.one_hot = np.eye(len(self.classes))
        self.outcomes = {
            domain: (design[[indices[sample] for sample in group.sample_id]],
                     self.one_hot[[by_sample[sample] for sample in group.sample_id]])
            for domain, group in fit.groupby("domain_id")
        }
        self.inventory = {
            "scope": "OfficeHome development only",
            "held_out": self.held_out,
            "domains": {domain: {"pool": int(group.split.eq("pool").sum()),
                                 "outcome": int(group.split.eq("fit").sum())}
                        for domain, group in folds.groupby("domain_id")},
            "classes": self.classes,
            "base_units": self.initial_units,
            "model": "Frozen ImageNet ResNet-50 V2 with a regularized linear head",
            "source_sha256": self.source_hash,
            "maximum_additional_units": MAX_ADDITIONAL_PURCHASES,
        }

    def measure(self, weights):
        brier = risk_vectors(weights, list(self.outcomes.values()))
        return dict(zip(self.outcomes, brier.tolist(), strict=True))

    def development_oracle(self, budget):
        """Provide a budgeted purchase interface over the verified development pool."""
        return ReplayOracle({sample: value for sample, value in self.__pool_truth.items()
                             if sample not in self.initial}, budget)

    def advance(self, policy, history):
        observed = self.initial | {event["sample_id"]: event["label"] for event in history}
        evidence = {self.pool_index[sample]: self.one_hot[label] for sample, label in observed.items()}
        weights = fit_evidence(self.pool_features, evidence, self.penalty) if history else self.saved_model
        order = np.random.default_rng([self.seed, len(history)]).permutation(len(self.pool))
        candidates = [int(index) for index in order if index not in evidence]
        if policy != "entropy_full":
            candidates = candidates[:self.shortlist]
        item, _ = select("entropy" if policy == "entropy_full" else policy, self.pool_features,
                         evidence, candidates, weights, self.penalty, None)
        sample = self.pool[item]
        oracle = ReplayOracle({sample: self.__pool_truth[sample]}, budget=1)
        annotation = oracle.purchase(sample)
        evidence[item] = self.one_hot[annotation]
        updated = fit_evidence(self.pool_features, evidence, self.penalty)
        return {"sample_id": sample, "label": annotation, "class_name": self.classes[annotation],
                "unit_cost": oracle.spent, "domain_brier": self.measure(updated)}


class NewSession(BaseModel):
    policy: Policy
    additional_units: int = Field(ge=1, le=MAX_ADDITIONAL_PURCHASES, strict=True)


class NextRound(BaseModel):
    expected_round: int = Field(ge=1, le=MAX_ADDITIONAL_PURCHASES, strict=True)


class PartnerQuery(BaseModel):
    scenario: Literal["zero_target", "direct_target"]
    budget: int = Field(ge=1, le=5, strict=True)


def create_app(workspace: Path, database: Path, frontend: Path | None = None, *, search_only=False):
    data = None if search_only else ReplayData(workspace)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS replay (
                id INTEGER PRIMARY KEY, source TEXT NOT NULL, policy TEXT NOT NULL,
                additional_units INTEGER NOT NULL, rounds TEXT NOT NULL
            );
        """)

    @contextmanager
    def transaction(write=False):
        with closing(sqlite3.connect(database, timeout=15)) as connection, connection:
            connection.row_factory = sqlite3.Row
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection

    initial_brier = data.measure(data.saved_model) if data is not None else {}

    def session_payload(row):
        rounds = json.loads(row["rounds"])
        return {"id": row["id"], "policy": row["policy"], "base_units": data.initial_units,
                "additional_units": row["additional_units"], "spent_additional_units": len(rounds),
                "initial_domain_brier": initial_brier, "rounds": rounds, "source_sha256": data.source_hash}

    def fetch(connection, session_id):
        row = connection.execute("SELECT * FROM replay WHERE id = ? AND source = ?",
                                 (session_id, data.source_hash)).fetchone()
        if row is None:
            raise HTTPException(404, "Replay session is unavailable for this model artifact")
        return row

    app = FastAPI(title="RIVA AI Research Workbench")

    @app.get("/api/research")
    def research():
        reports = {
            "officehome": workspace / "runs/recovery_officehome/comparison.json",
            "camelyon17": workspace / "runs/camelyon17_development/comparison.json",
            "newton": workspace / "runs/officehome_newton/comparison.json",
            "nucls": workspace / "artifacts/nucls_anchor_inventory.json",
            "complementarity": workspace / "artifacts/local_information/complementarity.json",
        }
        available = {key: read_json(path) for key, path in reports.items() if path.is_file()}
        cps = workspace / "docs/evidence/cps_development_2026_12_09.json"
        if cps.is_file():
            available["cps"] = [
                row for row in read_json(cps)["search"]
                if row["dimension"] == 48 and row["size"] == 100_000 and row["scenario"] == "general"
            ]
        return {"dataset": data.inventory if data is not None else None, "model_domain_brier": initial_brier,
                "reports": available}

    @app.post("/api/partner-search")
    def partner_search(body: PartnerQuery):
        training = np.array([1., 0., 1.])
        zero_target = body.scenario == "zero_target"
        candidates = np.array([[0., 0., 1.], [0. if zero_target else .9, 0., 2.],
                               [0., 0., -3.], [0. if zero_target else 1., 0., 0.]])
        costs = [1, 2, 3, 1]
        design = PartnerDesign(np.eye(3), [[1., 0., 0.], [0., .5, 0.]], candidates, costs)
        exact = design.exhaustive(training, body.budget, 1)
        select = design.restricted if zero_target else design.screened_batch
        screened = select(training, body.budget, 1)
        return {"training_cost": 1, "training_risk": design.training_risk(training),
                "budget": body.budget, "costs": costs, "dense": vars(exact) if exact else None,
                "screened": vars(screened) if screened else None}

    @app.get("/api/replays")
    def history():
        if data is None:
            return []
        with transaction() as connection:
            rows = connection.execute("SELECT * FROM replay WHERE source = ? ORDER BY id DESC LIMIT 25",
                                      (data.source_hash,)).fetchall()
            return [session_payload(row) for row in rows]

    @app.post("/api/replays", status_code=201)
    def create(body: NewSession):
        if data is None:
            raise HTTPException(503, "Acquisition replay requires verified OfficeHome artifacts")
        with transaction(write=True) as connection:
            session = connection.execute(
                "INSERT INTO replay (source, policy, additional_units, rounds) VALUES (?, ?, ?, '[]')",
                (data.source_hash, body.policy, body.additional_units),
            )
            return session_payload(fetch(connection, session.lastrowid))

    @app.post("/api/replays/{session_id}/round")
    def advance(session_id: int, body: NextRound):
        if data is None:
            raise HTTPException(503, "Acquisition replay requires verified OfficeHome artifacts")
        with transaction(write=True) as connection:
            row = fetch(connection, session_id)
            rounds = json.loads(row["rounds"])
            if body.expected_round <= len(rounds):
                return session_payload(row)
            if body.expected_round != len(rounds) + 1:
                raise HTTPException(409, "Replay is at a different round")
            if len(rounds) >= row["additional_units"]:
                raise HTTPException(409, "Replay has spent its annotation budget")
            purchases = connection.execute(
                "SELECT coalesce(sum(json_array_length(rounds)), 0) FROM replay"
            ).fetchone()[0]
            if purchases >= MAX_REPLAY_PURCHASES:
                raise HTTPException(409, "Local replay allowance is exhausted")
            rounds.append(data.advance(row["policy"], rounds))
            connection.execute("UPDATE replay SET rounds = ? WHERE id = ?",
                               (json.dumps(rounds, allow_nan=False), session_id))
            return session_payload(fetch(connection, session_id))

    @app.get("/api/replays/{session_id}/report")
    def report(session_id: int):
        if data is None:
            raise HTTPException(503, "Acquisition replay requires verified OfficeHome artifacts")
        with transaction() as connection:
            return session_payload(fetch(connection, session_id))

    if frontend is not None:
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--database", type=Path, default=Path("runs/riva_replay.sqlite"))
    parser.add_argument("--frontend", type=Path, default=Path("frontend/dist"))
    parser.add_argument("--port", type=int, default=8721)
    parser.add_argument("--search-only", action="store_true", help="show evidence and controlled partner search")
    args = parser.parse_args()
    app = create_app(args.workspace, args.database, args.frontend, search_only=args.search_only)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
