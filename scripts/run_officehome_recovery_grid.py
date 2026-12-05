"""Run a fixed two-budget OfficeHome development reproduction grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import subprocess
import sys


FOLDS = {"art": "Art", "clipart": "Clipart", "product": "Product", "real_world": "Real World"}
REGIMES = {"low": (64, range(42, 47)), "larger": (130, range(42, 45))}


def run_job(job, output, environment):
    regime, fold, seed = job
    initial, _ = REGIMES[regime]
    destination = output / regime / f"{fold}_{seed}.json"
    if destination.exists():
        return f"Existing {destination}", True
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "scripts/run_officehome_development.py",
        "--folds", "artifacts/data_manifests/exploratory/officehome_loho.parquet",
        "--classes", "artifacts/data_manifests/officehome_classes.json",
        "--labels", "artifacts/data_manifests/restricted/officehome_labels.parquet",
        "--features", "artifacts/officehome_resnet50",
        "--held-out", FOLDS[fold], "--seed", str(seed), "--initial", str(initial),
        "--rounds", "6", "--scoring-per-domain", "8", "--shortlist", "4",
        "--audit-free-controls", "--output", str(destination),
    ]
    if regime == "low" and seed == 42:
        command.append("--benchmark")
    log = destination.with_suffix(".log")
    with log.open("a") as stream:
        result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        stream.write(f"Exit code {result.returncode}\n")
    return str(destination if result.returncode == 0 else log), result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/recovery_officehome"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--regimes", nargs="+", choices=tuple(REGIMES), default=list(REGIMES))
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.regimes)) != len(args.regimes):
        parser.error("Use positive worker count and unique regimes")
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "src",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    jobs = [(regime, fold, seed) for regime in args.regimes
            for seed, fold in product(REGIMES[regime][1], FOLDS)]
    success = True
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for location, completed in executor.map(lambda job: run_job(job, args.output, environment), jobs):
            print(location, flush=True)
            success = completed and success
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
