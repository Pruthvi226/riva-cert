# Remote dataset acquisition

From the RIVA-Cert repository, run the supported NuCLS pipeline:

```bash
python scripts/download_datasets.py --dataset nucls
python scripts/prepare_datasets.py
python scripts/verify_datasets.py --all
python -m pytest -q
```

The download command reuses the two acquired source files and tests the ZIP CRC. The preparation command extracts to shared remote disk, reads the images, separates the labels, and writes Parquet manifests plus a JSON validation report. The result is an inventory of corrected single-rater nuclei and the partial evaluation reference, with no research split assignment. Other dataset choices report the known preflight blockers.

See DATASET_REGISTRY.md for measured status and DATA_BLOCKERS.md for remaining dependencies.

OfficeHome is available through the alternate author URL:

```bash
python scripts/download_datasets.py --dataset officehome
python scripts/prepare_officehome.py
```

The old DomainBed URL returned HTTP 404. The author link led to a public large-file confirmation and a 1,132,166,928-byte archive verified by ZIP CRC. PACS attempts reached an author Drive sign-in screen. The sole downloaded multi-rater artifact is the official evaluation reference CSV.
