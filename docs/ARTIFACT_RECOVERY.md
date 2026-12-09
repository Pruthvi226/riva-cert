# Private Kaggle recovery checkpoint

Kaggle version 1 is ready and marked private under the authenticated project owner's account. It contains the 25 raw development replays, their fitted heads, benchmark outputs and logs, label-free split manifests, and both frozen-feature caches. The 117 files trace to run source `d941369` and its published evidence at `25d21ed`. Source archives, pretrained checkpoints and restricted oracle-label tables are regenerated from the original releases. The backup is for private noncommercial research under the original source terms. [Kaggle version 1](https://www.kaggle.com/datasets/pruthvirajpanduga/riva-cert-development-replay/versions/1)

A signed-in download of the pinned version was restored into a new directory. All 117 files matched the original manifest's byte counts and SHA-256 digests. The role verifier passed on the restored manifests and all 25 replays. Kaggle expands the upload tarball into a versioned file tree. Download the whole version ZIP and validate its internal manifest.

```bash
riva_backup_dir="checkpoints/recovered_replay_v1"
mkdir -p "$riva_backup_dir"
kaggle datasets download 'pruthvirajpanduga/riva-cert-development-replay/1' \
  --path "$riva_backup_dir" --quiet
python scripts/restore_development_backup.py \
  "$riva_backup_dir/riva-cert-development-replay.zip" "$riva_backup_dir/restored" \
  --manifest-sha256 ec53b5731c59a7c03f450a0f686c12a475ce87698285a1b442d7938cc388811d
PYTHONPATH=src python scripts/verify_development_roles.py \
  "$riva_backup_dir/restored/runs/reproduction_2026_12_09" \
  --artifact-directory "$riva_backup_dir/restored/artifacts"
```

The restored tree can be used for verification without source images or oracle labels. For replay or retraining, regenerate the original authorized data inputs described in the [resume instructions](RESUME.md). Any future backup version should preserve the same public/private boundary and carry its own manifest digest.
