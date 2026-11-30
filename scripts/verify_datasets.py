"""Reverify the acquired NuCLS release and regenerate its integrity report."""
import argparse
from pathlib import Path

from prepare_datasets import ROOT, inspect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", required=True, help="Verify all currently acquired artifacts")
    parser.parse_args()
    report = inspect(ROOT / "release", ROOT / "nucls-single-rater.zip",
                     ROOT.parent / "nucls-multi-reference" / "anchors.csv", Path("artifacts/data_manifests"))
    for key, result in report.items():
        print(key, result)


if __name__ == "__main__":
    main()
