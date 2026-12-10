"""Recreate the frozen OfficeHome replay labels from the publisher's ZIP directory."""

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
import requests

from download_domainbed import OFFICE_HOME_BYTES, OFFICE_HOME_URL


CATALOG_LIMIT = 8 * 1024**2
CONFIRM_URL = "https://drive.usercontent.google.com/download"


class ConfirmationForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.params = {}

    def handle_starttag(self, tag, attributes):
        values = dict(attributes)
        if tag == "form":
            self.active = values.get("id") == "download-form" and values.get("action") == CONFIRM_URL
        if self.active and tag == "input" and {"name", "value"} <= values.keys():
            self.params[values["name"]] = values["value"]

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False


class ZipCatalog:
    """Seekable view limited to the end of the official archive."""

    def __init__(self, session, params):
        self.session = session
        self.params = params
        self.position = 0
        self.bytes_read = 0

    def seek(self, offset, origin=0):
        position = (0, self.position, OFFICE_HOME_BYTES)[origin] + offset
        if position < 0:
            raise OSError("Cannot seek before archive start")
        self.position = position
        return position

    def tell(self):
        return self.position

    def read(self, size=-1):
        remaining = max(0, OFFICE_HOME_BYTES - self.position)
        count = remaining if size == -1 else min(size, remaining)
        if count == 0:
            return b""
        if self.position < OFFICE_HOME_BYTES - CATALOG_LIMIT or self.bytes_read + count > CATALOG_LIMIT:
            raise RuntimeError("ZIP read exceeded the metadata-only tail budget")
        last = self.position + count - 1
        bounds = f"{self.position}-{last}"
        with self.session.get(CONFIRM_URL, params=self.params, stream=True, timeout=(15, 30),
                              headers={"Range": f"bytes={bounds}", "Accept-Encoding": "identity"}) as response:
            if (response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {bounds}/{OFFICE_HOME_BYTES}"):
                raise RuntimeError("Publisher did not provide the requested metadata range")
            result = response.raw.read(count)
        if len(result) != count:
            raise RuntimeError("Publisher returned an incomplete ZIP directory range")
        self.bytes_read += count
        self.position += count
        return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_labels(backup, output):
    run_path = backup / "runs/reproduction_2026_12_09/officehome/low/art_42.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    fold = backup / "artifacts/data_manifests/exploratory/officehome_loho.parquet"
    fold_sha = digest(fold)
    if fold_sha != run["fold_sha256"]:
        raise ValueError("Frozen fold fingerprint mismatch")
    held_out = run["held_out_domain"]
    rows = pd.read_parquet(fold, columns=["sample_id", "domain_id", "split"], filters=[
        ("held_out_domain", "==", held_out), ("split", "in", ["pool", "fit"])
    ])
    if (rows.empty or held_out in set(rows.domain_id) or set(rows.split) != {"pool", "fit"}
            or rows.groupby("sample_id").domain_id.nunique().gt(1).any()):
        raise ValueError("Unexpected replay scope")
    expected_domains = dict(zip(rows.sample_id, rows.domain_id, strict=True))
    classes = set(run["classes"])
    labels = {}
    with requests.Session() as session:
        with session.get(OFFICE_HOME_URL, stream=True, timeout=(15, 30)) as landing:
            landing.raise_for_status()
            if not landing.headers.get("Content-Type", "").startswith("text/html"):
                raise RuntimeError("Expected the publisher HTML confirmation")
            form = ConfirmationForm()
            form.feed(landing.raw.read(256 * 1024).decode("utf-8", errors="replace"))
        if not form.params:
            raise RuntimeError("Publisher confirmation form was unavailable")
        catalog = ZipCatalog(session, form.params)
        with ZipFile(catalog) as archive:
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if len(path.parts) != 4 or path.parts[0] != "OfficeHomeDataset_10072016":
                    continue
                sample = hashlib.sha256(member.filename.encode()).hexdigest()
                if sample not in expected_domains:
                    continue
                _, domain, label, _ = path.parts
                if domain != expected_domains[sample] or label not in classes or sample in labels:
                    raise ValueError("Publisher directory disagrees with the frozen replay scope")
                labels[sample] = label
    if labels.keys() != expected_domains.keys():
        raise ValueError("Publisher directory did not supply every frozen development observation")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "catalog"
        staging.mkdir()
        table = staging / "officehome_labels.parquet"
        pd.DataFrame(sorted(labels.items()), columns=["sample_id", "label"]).to_parquet(table, index=False)
        report = {
            "scope": "publisher ZIP directory; development pool and fit",
            "fold_sha256": fold_sha, "labels_sha256": digest(table), "labels": len(labels),
            "archive_content_length": OFFICE_HOME_BYTES, "archive_catalog_bytes_read": catalog.bytes_read,
        }
        (staging / "catalog_provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path, help="manifest-verified private version 1 directory")
    parser.add_argument("output", type=Path, help="new ignored directory for the scoped label table")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output directory")
    report = restore_labels(args.backup, args.output)
    print(f"Verified {report['labels']} replay observations from {report['archive_catalog_bytes_read']} ZIP directory bytes.")
