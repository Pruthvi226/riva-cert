# Resume checkpoint

## Current workspace

The 9 December 2026 continuation started from `05f6edd1855f86c71fad606b60f0ed0a07722e54`, verified against GitHub `main`. That commit contains the source and reports from the 5 December recovery. The ignored `runs/`, `artifacts/`, `datasets/` and `checkpoints/` directories are absent in this checkout, and `/kaggle/input` is empty. The [experiment ledger](EXPERIMENT_LEDGER.csv) records both the historical reviews and current artifact availability. The [decision log](DECISION_LOG.md) records the empirical approval and the review gate for the proposed extensions. [Outer evaluation remains locked](PROTOCOL_LOCK.md).

## Restore and verify

Run the existing test suite from the repository root. The 5 December experiments used single-threaded BLAS, Python 3.13.16, PyTorch 2.11.0+cu130 and torchvision 0.26.0+cu130. Use those revisions when reproducing that study.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TORCH_HOME="$PWD/checkpoints/torch"
python -m pytest -q -p no:cacheprovider
```

The following commands document the earlier study's reproduction workflow. Restore the original artifacts first where possible. Use a separate run ID for reproductions and follow the applicable review decision before starting data preparation or experiments.

```bash
python scripts/run_theory_checks.py --seed 42 --replicates 1000 --output artifacts/paired_audit/seed42_recheck_263846e.json
python scripts/run_complementarity_check.py --output artifacts/local_information/complementarity.json
python scripts/audit_nucls_reference.py datasets/nucls-multi-reference/anchors.csv --output artifacts/nucls_anchor_inventory.json
```

The OfficeHome archive, CAMELYON17 archive and NuCLS anchors were recovered on 5 December. Use the artifact hashes in [experimental findings](EXPERIMENTAL_FINDINGS.md) and the [dataset registry](DATASET_REGISTRY.md) to verify copies. The grid runner skips existing output files and logs each newly executed case.

```bash
python scripts/run_officehome_recovery_grid.py --workers 3
python scripts/summarize_officehome_development.py runs/recovery_officehome/{low,larger}/*.json --output runs/recovery_officehome/comparison.json

python scripts/download_camelyon17.py
python scripts/prepare_camelyon17_development.py
python scripts/extract_officehome_features.py \
  --manifest artifacts/camelyon17_development/manifest.parquet \
  --image-root datasets/wilds/subset --output artifacts/camelyon17_resnet50 --device cuda:1
for seed in 42 43 44 45 46; do
  run="runs/camelyon17_development/seed_$seed.json"
  test -f "$run" || python scripts/run_camelyon17_development.py --features artifacts/camelyon17_resnet50 --seed "$seed" --output "$run" || break
done
python scripts/summarize_camelyon17_development.py runs/camelyon17_development/seed_*.json --output runs/camelyon17_development/comparison.json
python scripts/plot_development_evidence.py --officehome runs/recovery_officehome/comparison.json \
  --camelyon17 runs/camelyon17_development/comparison.json --output runs/publication_figures
```

Use the [README](../README.md) to start the local workbench and run Chromium tests. On this Kaggle image, Chromium needed `libatk1.0-0t64`, `libatk-bridge2.0-0t64`, `libatspi2.0-0t64` and `libxcomposite1`. The tests used Ubuntu packages unpacked under `/tmp` with that directory on `LD_LIBRARY_PATH`. A new session may need to restore the cache, raw outputs and downloaded libraries.
