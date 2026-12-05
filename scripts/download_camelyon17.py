"""Recover the WILDS-pinned Camelyon17 patch archive on Kaggle."""
import argparse
import hashlib
from pathlib import Path
import shutil
import time

import requests


URL = ("https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/"
       "2ed40cf44d4e63de0e89f756e5ef95108127c1df/camelyon17_v1.0.tar.gz")
SIZE = 10_658_894_493
SHA256 = "9895fa1f425cf4bc3454ca48dc18bd0a861c893d22df2b80cbd0d0e6d9cfe0b0"
RANGE_BYTES = 128 * 1024**2


def verify(path):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != SIZE or checksum != SHA256:
        raise ValueError(f"Camelyon17 archive failed publisher size or SHA-256 verification: {path}")


def download(archive):
    if archive.exists():
        verify(archive)
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".part")
    position = partial.stat().st_size if partial.exists() else 0
    if position > SIZE or shutil.disk_usage(archive.parent).free < SIZE - position + 512 * 1024**2:
        raise OSError("Invalid partial size or inadequate space for the archive and subset extraction")
    failures = 0
    with requests.Session() as session, partial.open("ab", buffering=0) as stream:
        while position < SIZE:
            end = min(SIZE, position + RANGE_BYTES) - 1
            try:
                with session.get(URL, params={"download": "true", "offset": position},
                                 headers={"Range": f"bytes={position}-{end}"},
                                 timeout=(20, 45), stream=True) as response:
                    expected = f"bytes {position}-{end}/{SIZE}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError(f"Unexpected transfer response HTTP {response.status_code}")
                    for chunk in response.iter_content(1024**2):
                        if position + len(chunk) > end + 1:
                            raise RuntimeError("Received bytes outside the requested range")
                        position += stream.write(chunk)
                if position != end + 1:
                    raise RuntimeError("Incomplete requested range")
            except (requests.RequestException, RuntimeError) as error:
                failures += 1
                print(f"Transfer stopped at byte {position} ({type(error).__name__}), attempt {failures}/4",
                      flush=True)
                if failures == 4:
                    raise RuntimeError(f"Publisher transfer stalled at byte {position}") from None
                time.sleep(failures * 2)
            else:
                failures = 0
                print(f"Camelyon17 bytes {position}/{SIZE}", flush=True)
    verify(partial)
    partial.replace(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets/wilds/camelyon17_v1.0.tar.gz"))
    args = parser.parse_args()
    download(args.output)
    print(f"{SHA256}  {args.output}")


if __name__ == "__main__":
    main()
