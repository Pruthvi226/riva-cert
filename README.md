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

## RIVA pathology benchmark

Original RIVA plus the isolated Phase 2/3 extensions (`riva_lap`, `riva_cbpi`, `riva_br*`) are benchmarked on four histopathology datasets across eight pathology settings (CAMELYON17, MHIST, PCam, plus expanded CAMELYON17/PCam), ten seeds and paired domain-shift evaluation. Original RIVA and every earlier method remain unchanged.

```bash
export RIVA_TORCH_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/run_riva_pathology.py prepare --config configs/riva_pathology.json
.venv/bin/python scripts/run_riva_pathology.py extract --config configs/riva_pathology.json
.venv/bin/python scripts/run_riva_pathology.py experiment --config configs/riva_pathology.json --workers 4
.venv/bin/python scripts/run_riva_pathology.py summarize --config configs/riva_pathology.json
.venv/bin/python scripts/analyze_riva_phase2.py
.venv/bin/python scripts/analyze_riva_phase3.py
.venv/bin/python scripts/export_riva_pathology_results.py
.venv/bin/python -m pytest -q
```

Expanded datasets are prepared by `scripts/prepare_riva_expanded.py` before `extract`. Results: [Phase 3 report](docs/RIVA_PHASE3.md), [final research report](docs/reports/RIVA_PATHOLOGY_FINAL_RESEARCH_REPORT.md), [measured results](docs/RIVA_PATHOLOGY_RESULTS.md), [manuscript](paper/manuscript.md), and [claims ledger](docs/CLAIMS_LEDGER.md). Phase 3 measured outcome: `riva_br_cheap` improves over Original RIVA (+0.0439 AULC, p = 1.69e-08) and RIVA-L (+0.0234, p = 9.97e-05) but ties Entropy/Active lab (-0.0006, p = 0.90), so predictive superiority is not established.

## Local research workbench

Build the frontend and launch the loopback server after producing `runs/recovery_officehome/low/art_42.json` and its matching feature and split artifacts.

```bash
python -m pip install -e '.[prototype]'
npm --prefix frontend ci
npm --prefix frontend run build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 riva-workbench
```

Open `http://127.0.0.1:8721`. Choose a policy and an additional-label budget to replay a purchase, refit the loaded model and measure development risk. The workbench persists rounds in SQLite and exports run reports. Start the server using a separate `--database` for browser tests, then run `npm --prefix frontend run test:e2e` with Playwright Chromium installed.
