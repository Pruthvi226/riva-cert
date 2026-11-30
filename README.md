# RIVA-Cert

Phase 0 research scaffold. The [controlling protocol](docs/RESEARCH_PROTOCOL.md) and [gate decision](docs/DECISIONS.md) govern further work. The [VS Code agent prompt](MASTER_AGENT_PROMPT.md) is ready to paste. The [experiment plan](docs/EXPERIMENT_PLAN.md) remains a draft.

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
  --audit-per-domain 4 --rounds 3 --audit-free-controls --benchmark \
  --output runs/officehome_art_42.json
```

The runner measures development-only metrics. The optional audit-free controls spend their unused audit allocation on extra pool labels. Exact and approximate scores use a clean replay channel and a fixed seeded projection. EER policies can reuse their development scoring set, so their scores have no statistical certificate. Process-level isolation remains pending.
