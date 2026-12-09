"""Package licensed development results and label-free role caches for private replay storage."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from summarize_cps import digest


EVIDENCE = Path("docs/evidence/cps_development_2026_12_09.json")
PREFIX = "development_reproduction"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(EVIDENCE.read_text())
    root = Path(summary["run_root"])
    paths = [root / name for name in summary["source_sha256"]]
    for path in paths:
        if digest(path) != summary["source_sha256"][str(path.relative_to(root))]:
            raise ValueError(f"Published run hash differs for {path}")
    paths.extend(root / name for name in ("search.json", "search_process.log", "search_batched_process.log"))
    paths.extend(Path("artifacts") / name for name in (
        "camelyon17_development/manifest.parquet", "data_manifests/exploratory/officehome_loho.parquet",
        "cifar10n_channel/features.npz", "cifar10n_channel/provenance.json",
        "midog25_channel/features.npz", "midog25_channel/provenance.json",
    ))
    paths.append(EVIDENCE)
    files = {p.as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(paths)}
    payload = (json.dumps({"name": "RIVA-Cert complementary search development", "files": files},
                          indent=2, sort_keys=True) + "\n").encode()
    args.stage.mkdir(parents=True, exist_ok=True)
    output = args.stage / f"{PREFIX}.tar.gz"
    with tarfile.open(output, "w:gz", compresslevel=2) as archive:
        for path in paths:
            archive.add(path, arcname=f"{PREFIX}/{path.as_posix()}", recursive=False)
        manifest = tarfile.TarInfo(f"{PREFIX}/riva_replay_manifest.json")
        manifest.size = len(payload)
        archive.addfile(manifest, io.BytesIO(payload))
    report = {"manifest_sha256": hashlib.sha256(payload).hexdigest(), "files": len(paths),
              "tar_sha256": digest(output)}
    args.stage.joinpath("dataset-metadata.json").write_text(json.dumps({
        "title": "RIVA-Cert development replay backup",
        "id": "pruthvirajpanduga/riva-cert-development-replay",
        "licenses": [{"name": "other"}],
        "description": "Private noncommercial development checkpoint. Original source terms apply."
    }, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
