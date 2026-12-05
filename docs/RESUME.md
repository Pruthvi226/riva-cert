# Resume checkpoint

## Current workspace

The checked-out commit and the remote tip are `263846ea4de4ab18a3e9cdd5decfff8ea8c31843`. Subsequent work is in this working tree and the ignored `runs/`, `artifacts/`, `datasets/` and `checkpoints/` paths. Use the [experiment ledger](EXPERIMENT_LEDGER.csv) to distinguish recovered evidence from the missing earlier run bundle. The [Phase 0 empirical approval](DECISION_LOG.md) covers the development study. Outer evaluation requires preregistration and supervisor approval.

## Restore and verify

Run from the repository root. The CPU experiments use single-threaded BLAS. The recovered Python environment is 3.13.16, PyTorch 2.11.0+cu130 and torchvision 0.26.0+cu130. Use the installed CUDA-compatible PyTorch build for extraction.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TORCH_HOME="$PWD/checkpoints/torch"
python -m pytest -q -p no:cacheprovider
python scripts/run_theory_checks.py --seed 42 --replicates 1000 --output artifacts/paired_audit/seed42_recheck_263846e.json
python scripts/run_complementarity_check.py --output artifacts/local_information/complementarity.json
python scripts/audit_nucls_reference.py datasets/nucls-multi-reference/anchors.csv --output artifacts/nucls_anchor_inventory.json
```

The OfficeHome archive and the NuCLS anchors are already recovered in this session. Use the artifact hashes in [experimental findings](EXPERIMENTAL_FINDINGS.md) and the registry to verify copies. The grid runner skips existing output files and logs each newly executed case.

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
