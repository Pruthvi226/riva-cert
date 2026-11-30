"""Build exploratory OfficeHome folds from label-free metadata."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def officehome_folds(pool: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    needed = ["sample_id", "checksum", "domain_id"]
    if not set(needed).issubset(pool) or pool[needed].isna().any().any() or not pool.sample_id.is_unique:
        raise ValueError("Require complete domains and image hashes with unique sample IDs")
    mixed = pool.groupby("checksum").domain_id.nunique().gt(1)
    removed = pool.checksum.map(mixed)
    clean = pool.loc[~removed, needed].copy()
    domains = sorted(clean.domain_id.unique())
    if len(domains) < 2:
        raise ValueError("At least two domains are required")

    def development_role(digest: str) -> str:
        code = hashlib.sha256(f"{seed}:{digest}".encode()).digest()
        fraction = int.from_bytes(code[:8], "big") / 2**64
        if fraction < 0.15:
            return "audit"
        if fraction < 0.30:
            return "fit"
        return "pool"

    dev = clean.checksum.map(development_role)
    folds = []
    for domain in domains:
        fold = clean.assign(held_out_domain=domain, split=dev.where(clean.domain_id != domain, "test"))
        if fold.groupby("checksum").split.nunique().gt(1).any():
            raise ValueError("Repeated image crosses partitions")
        folds.append(fold)
    result = pd.concat(folds, ignore_index=True)
    counts = result.groupby(["held_out_domain", "split"]).size()
    report = {
        "seed": seed,
        "removed_cross_domain_hash_groups": int(mixed.sum()),
        "removed_samples": int(removed.sum()),
        "fold_counts": {domain: counts.loc[domain].to_dict() for domain in domains},
        "audit_reuse": "Single development partition per fold; not a multi-round fresh audit schedule",
    }
    return result, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data_manifests/officehome_manifest.parquet"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_manifests/exploratory"))
    args = parser.parse_args()
    frame, report = officehome_folds(pd.read_parquet(args.manifest), args.seed)
    report["source_manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output / "officehome_loho.parquet", index=False)
    (args.output / "officehome_loho.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
