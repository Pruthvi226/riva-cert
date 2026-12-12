# Resume checkpoint

The Windows release adds an independent computational holdout with a frozen
configuration, an augmented QR diagnostic and a separate result table. Its
commands work from the same repository checkout on Kaggle. The controlled
workbench can run while the private replay workspace is being restored.
[Benchmark commands](../README.md#independent-search-benchmark) · [Holdout results](CPS_RELEASE_RESULTS.md)

The latest complementary search benchmark used source `3ef20b4`; the primary CAMELYON17 and CIFAR-10N replays used `8b22331`, and their allocation-matched follow-ups used `b78afc3`. Larger-budget OfficeHome ran from `78dd927`. The benchmark and replay source fingerprints are recorded in the raw artifacts. The verified version 2 restore regenerates the aggregate without having to rerun any completed study. [Pinned recovery](ARTIFACT_RECOVERY.md) · [Findings](CPS_DEVELOPMENT_RESULTS.md)

To reproduce the development analysis after authorized source preparation, run these commands from the repository. Retain outer partition boundaries and use a distinct new path for any replay rerun.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
riva_cps_runs="runs/cps_development_2026_12_09"
python scripts/summarize_cps.py "$riva_cps_runs" --output docs/evidence/cps_development_2026_12_09.json
python scripts/plot_cps_evidence.py docs/evidence/cps_development_2026_12_09.json
python scripts/analyze_cps_uncertainty.py "$riva_cps_runs" \
  --output docs/evidence/cps_conditional_uncertainty_2026_12_09.json
tectonic paper/manuscript.tex
```

The following clean-label instructions preserve the previously reproduced checkpoint.

The latest development reproduction started from `d9413693605f55bac60dd4094700dcd4bb868688`. Its measured outputs are under `runs/reproduction_2026_12_09` and its verified assets are in `datasets/`, `artifacts/` and `checkpoints/`. Those paths are ignored by Git. The 5 December raw bundle remains unavailable. The 9 December reproduction has separate run IDs and fingerprints. [Reproducibility report](REPRODUCIBILITY_REPORT.md) · [Experiment ledger](EXPERIMENT_LEDGER.csv)

The recorded approvals cover the reproduced empirical study and the narrower complementary search development study. Broader adaptive allocation and outer evaluation remain outside those development approvals. [Decision log](DECISION_LOG.md) · [Outer evaluation lock](PROTOCOL_LOCK.md)

For a fresh Kaggle session, restore private version 1 into a new directory and verify its file manifest first. This restores the completed replays and encoder caches. Reacquire source archives and re-create any restricted label tables through the original preparation workflow when needed. [Verified recovery commands](ARTIFACT_RECOVERY.md)

## Reproduce the verified 94- and 68-unit comparisons

Run from the repository root in Kaggle. The source checkpoint used Python 3.13.16, PyTorch 2.11.0+cu130 and torchvision 0.26.0+cu130. Use the fingerprints in the [dataset registry](DATASET_REGISTRY.md) to verify archives before preparation. Reuse an existing cache only when its manifest and encoder fingerprints match.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="$PWD/checkpoints/torch"
export RIVA_REPRO="runs/reproduction_2026_12_09"

python -m pytest -q -p no:cacheprovider
python -c 'from pathlib import Path; from scripts.download_domainbed import download_officehome; print(download_officehome(Path("datasets")))'
printf '%s\n' '4b3ee939c181e508109064c484d59bcff0386bdf15960e8d11305ee5c4bb81ff  datasets/officehome/OfficeHomeDataset_10072016.zip' | sha256sum -c -
python scripts/prepare_officehome.py --archive datasets/officehome/OfficeHomeDataset_10072016.zip
python scripts/build_data_manifests.py
python scripts/extract_officehome_features.py \
  --manifest artifacts/data_manifests/officehome_manifest.parquet \
  --image-root datasets/officehome --output artifacts/officehome_resnet50 --device cuda:0
python scripts/run_officehome_recovery_grid.py --output "$RIVA_REPRO/officehome" --regimes low --workers 3
python scripts/summarize_officehome_development.py "$RIVA_REPRO/officehome"/low/*.json \
  --output "$RIVA_REPRO/officehome/low_summary.json"

python scripts/download_camelyon17.py
python scripts/prepare_camelyon17_development.py
python scripts/extract_officehome_features.py \
  --manifest artifacts/camelyon17_development/manifest.parquet \
  --image-root datasets/wilds/subset --output artifacts/camelyon17_resnet50 --device cuda:1
for seed in 42 43 44 45 46; do
  run="$RIVA_REPRO/camelyon17/seed_$seed.json"
  test -f "$run" || python scripts/run_camelyon17_development.py \
    --features artifacts/camelyon17_resnet50 --seed "$seed" --output "$run" || break
done
python scripts/summarize_camelyon17_development.py "$RIVA_REPRO/camelyon17"/seed_*.json \
  --output "$RIVA_REPRO/camelyon17/comparison.json"
python scripts/verify_development_roles.py "$RIVA_REPRO"
python scripts/plot_development_evidence.py --officehome "$RIVA_REPRO/officehome/low_summary.json" \
  --camelyon17 "$RIVA_REPRO/camelyon17/comparison.json" --output "$RIVA_REPRO/figures"
```

The grid runner skips finished files. Restore into the existing reproduction path to continue an interrupted run on the same source revision. Use a distinct run path for a fresh execution and record the Git revision. The CAMELYON17 recipe uses the second T4. On a machine with a single compatible GPU, use `cuda:0` and allow the encoder manifest to record that change.

## Controlled checks and workbench

```bash
python scripts/run_theory_checks.py --seed 42 --replicates 1000 --output "$RIVA_REPRO/paired_audit.json"
python scripts/run_complementarity_check.py --output artifacts/local_information/complementarity.json
mkdir -p datasets/nucls-multi-reference
gdown --continue --no-cookies 'https://drive.google.com/uc?id=1HhNDlk0xgk4VS4H9gTGe593m7JHhQTVW' \
  -O datasets/nucls-multi-reference/anchors.csv
printf '%s\n' 'c648f5efa8c1461624721d5b1810fc5d233f89171aa6f69e67a37c4df6c8af9c  datasets/nucls-multi-reference/anchors.csv' | sha256sum -c -
python scripts/audit_nucls_reference.py datasets/nucls-multi-reference/anchors.csv \
  --output artifacts/nucls_anchor_inventory.json

for dimension in 32 64 96; do
  for method in newton newton_cg; do
    python scripts/benchmark_officehome_newton.py "$RIVA_REPRO/officehome/low/art_42.json" \
      --features artifacts/officehome_resnet50 --labels artifacts/data_manifests/restricted/officehome_labels.parquet \
      --dimension "$dimension" --method "$method" --output "$RIVA_REPRO/newton/${dimension}_${method}.json"
  done
done
python scripts/summarize_officehome_newton.py --directory "$RIVA_REPRO/newton"
```

Generate the draft figures in all three formats and the traceable tables from the restored development evidence. Run the figure command from a workspace where the artifact paths recorded in the two summaries resolve.

```bash
python scripts/plot_development_evidence.py \
  --officehome "$RIVA_REPRO/officehome/low_summary.json" \
  --camelyon17 "$RIVA_REPRO/camelyon17/comparison.json" \
  --newton "$RIVA_REPRO/newton/comparison.json" --learning-curves \
  --formats pdf svg png --output paper/figures
python scripts/export_development_tables.py \
  docs/evidence/development_reproduction_2026_12_09.json paper/tables
```

The [workbench setup](../README.md) uses `runs/recovery_officehome/low/art_42.json` under its workspace argument. The reproduction tests gave the workbench a separate workspace with its `artifacts` directory linked to the verified repository artifacts and its `runs/recovery_officehome/low` directory linked to `$RIVA_REPRO/officehome/low`. The tests used a separate SQLite database. On this Kaggle image, Chromium needed `libatk1.0-0t64`, `libatk-bridge2.0-0t64`, `libatspi2.0-0t64` and `libxcomposite1`. The packages were unpacked under `checkpoints/chromium-libs` and their library directory was added to the browser test process's `LD_LIBRARY_PATH`.
