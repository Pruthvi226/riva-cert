# RIVA-Cert

The complementary annotation study includes exact search benchmarks, reference-supported human and expert-vote replays, and an artifact-backed workbench. [Development results](docs/CPS_DEVELOPMENT_RESULTS.md) · [Compiled manuscript](paper/manuscript.pdf) · [Acceptance gates](docs/COMPLETION_MATRIX.md)

Research repository for budgeted annotation under distribution shift. The proposed joint calibration and adaptive scoring extensions are at the Phase 0 review gate. Outer evaluation remains locked. [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Decision log](docs/DECISION_LOG.md) · [Resume checkpoint](docs/RESUME.md) · [Reported findings and artifact availability](docs/EXPERIMENTAL_FINDINGS.md)

The approved OfficeHome and CAMELYON17 development comparisons and the local clean-label workbench were reproduced on Kaggle. [Reproducibility report](docs/REPRODUCIBILITY_REPORT.md) · [Verified aggregate evidence](docs/evidence/development_reproduction_2026_12_09.json)

The private replay checkpoint passed download and restoration. The proposed complementarity extension has a separate Phase 0 decision package. [Artifact recovery](docs/ARTIFACT_RECOVERY.md) · [Reviewer package](docs/NOVELTY_VERIFICATION.md)

## OfficeHome development runs

Use the author's OfficeHome archive on the remote machine. The prepared dataset, weights, embeddings and raw runs are ignored by Git. The restricted label input is owned by the trusted development runner. The ranking function receives only pool features, purchased training evidence, and a scorer that returns an aggregate development risk.

```bash
export PYTHONPATH=src
export TORCH_HOME="$PWD/checkpoints/torch"
python scripts/prepare_officehome.py --archive datasets/officehome/OfficeHomeDataset_10072016.zip
python scripts/build_data_manifests.py
python scripts/extract_officehome_features.py \
  --manifest artifacts/data_manifests/officehome_manifest.parquet \
  --image-root datasets/officehome --output artifacts/officehome_resnet50
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_officehome_development.py \
  --folds artifacts/data_manifests/exploratory/officehome_loho.parquet \
  --classes artifacts/data_manifests/officehome_classes.json \
  --labels artifacts/data_manifests/restricted/officehome_labels.parquet \
  --features artifacts/officehome_resnet50 --held-out Art \
  --scoring-per-domain 4 --rounds 3 --audit-free-controls --benchmark \
  --output runs/officehome_art_42.json
```

The runner measures development-domain outcomes. With `--audit-free-controls`, random and entropy use the scoring allocation to purchase training labels. Exact and approximate scores use a clean replay channel and a fixed seeded projection. The EER arms reuse their purchased scoring set across rounds. Process-level isolation remains pending.

## Local research workbench

On Windows, run these commands from the repository root in PowerShell. To enable
artifact-backed model refits, prepare the replay workspace described in
[RESUME](docs/RESUME.md) and omit `--search-only`. Pass `--workspace` when the
restored files are in a separate directory.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[prototype,test,benchmark]'
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m riva_cert.prototype --search-only
```

The search-only workbench displays recorded evidence and the controlled exact
partner comparison. A verified OfficeHome workspace enables acquisition replay.
Restore its model, feature cache and scoped label table using the
[workbench recovery instructions](docs/ARTIFACT_RECOVERY.md#officehome-workbench-label-recovery).
For the recovered Windows workspace, launch with
`.\.venv\Scripts\python.exe -m riva_cert.prototype --workspace checkpoints/officehome_workbench`.

### Independent search benchmark

With the `benchmark` extra installed, use the same frozen configuration on
Windows and Kaggle. On Windows, substitute `.\.venv\Scripts\python.exe` for
`python`. The plotting script also needs Matplotlib.

```bash
python scripts/benchmark_cps_release.py --output runs/cps_release.json
python scripts/check_cps_reference_stability.py runs/cps_release.json runs/cps_reference_qr.json
python scripts/summarize_cps_release.py runs/cps_release.json runs/cps_release.csv runs/cps_release_summary.json
python scripts/plot_cps_release.py runs/cps_release.csv runs/cps_release_scaling.png
```

See the [independent Windows results](docs/CPS_RELEASE_RESULTS.md) and
[private artifact recovery instructions](docs/ARTIFACT_RECOVERY.md).
For the optional affordable-domain elimination rule, see the
[proof, synthetic holdout and OfficeHome diagnostic](docs/CPS_DOMAIN_ENVELOPE.md).

To render the crossover and numerical-stability figure, add
`--diagnostics runs/cps_release_summary.json runs/cps_reference_qr.json runs/cps_release_diagnostics.png`
to the plotting command.

Set `RIVA_DATASET_ROOT` to the dataset directory if archives are stored outside
the platform default. Keep raw and restricted inputs outside tracked files.

Regenerate the descriptive paired development table from the verified aggregate
with `python scripts/summarize_cps_paired.py docs/evidence/cps_development_2026_12_09.json runs/cps_development_pairs.csv`.

### Artifact-backed replay on Linux

Build the frontend and launch the loopback server after producing `runs/recovery_officehome/low/art_42.json` and its matching feature and split artifacts.

```bash
python -m pip install -e '.[prototype]'
npm --prefix frontend ci
npm --prefix frontend run build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 riva-workbench
```

Open `http://127.0.0.1:8721`. Choose a policy and an additional-label budget to replay a purchase, refit the loaded model and measure development risk. The workbench persists rounds in SQLite and exports run reports. Start the server using a separate `--database` for browser tests, then run `npm --prefix frontend run test:e2e` with Playwright Chromium installed.
