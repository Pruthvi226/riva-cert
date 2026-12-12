"""Acquire compatible public archives into the remote dataset directory."""
import argparse
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from dataset_paths import dataset_root
from download_domainbed import download_officehome

ROOT = dataset_root()
WILDS_BYTES = 10_658_894_493
SINGLE_BYTES = 804_928_754
REFERENCE_ID = "1HhNDlk0xgk4VS4H9gTGe593m7JHhQTVW"
REFERENCE_BYTES = 2_863_336


def acquire(dataset: str) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    if dataset == "camelyon17":
        if shutil.disk_usage(ROOT).free < WILDS_BYTES:
            raise RuntimeError(f"Official archive alone requires {WILDS_BYTES:,} bytes. Attach a verified read-only copy.")
        raise RuntimeError("Attach a verified WILDS 1.0 copy or provision space for both archive and extraction.")
    if dataset == "pacs":
        raise RuntimeError("DomainBed returned 404 and the author archive requires Drive sign-in.")
    if dataset == "officehome":
        print(download_officehome(ROOT))
    if dataset in {"nucls", "nucls_single"}:
        folder = ROOT / "nucls-single"
        archive = folder / "nucls-single-rater.zip"
        if archive.exists():
            if archive.stat().st_size != SINGLE_BYTES:
                raise RuntimeError("Existing NuCLS archive has unexpected size; inspect before replacing")
            with ZipFile(archive) as zipped:
                if bad := zipped.testzip():
                    raise RuntimeError(f"NuCLS archive failed CRC: {bad}")
        else:
            if shutil.disk_usage(ROOT).free < 2 * SINGLE_BYTES + 256 * 1024**2:
                raise RuntimeError("Insufficient space for NuCLS archive and extraction")
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run(["kaggle", "datasets", "download", "-d", "andreacamilloni/nucls-single-rater",
                            "-p", str(folder)], check=True)
            acquire("nucls_single")
    if dataset in {"nucls", "nucls_multi_reference"}:
        folder = ROOT / "nucls-multi-reference"
        target = folder / "anchors.csv"
        if not target.exists():
            if shutil.disk_usage(ROOT).free < REFERENCE_BYTES + 256 * 1024**2:
                raise RuntimeError("Insufficient space for the evaluation reference table")
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run(["gdown", "--continue", "--no-cookies",
                            f"https://drive.google.com/uc?id={REFERENCE_ID}", "-O", str(target)], check=True)
        if target.stat().st_size != REFERENCE_BYTES:
            raise RuntimeError("Unexpected NuCLS evaluation reference size")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--dataset", choices=["camelyon17", "nucls", "nucls_single",
                                              "nucls_multi_reference", "pacs", "officehome"])
    select.add_argument("--priority", choices=["P0"])
    args = parser.parse_args()
    failures = []
    for dataset in ["camelyon17", "nucls_single", "nucls_multi_reference"] if args.priority else [args.dataset]:
        try:
            acquire(dataset)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            failures.append(dataset)
            print(f"{dataset}: {error}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
