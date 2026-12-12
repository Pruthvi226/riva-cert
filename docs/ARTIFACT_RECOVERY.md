# Private Kaggle recovery checkpoint

## Complementary development bundle · version 2

The second private version contains 53 verified files, including raw noisy-channel and larger-budget replays, fitted head parameters, final predictions, cost ledgers, fixed-matrix profiles, and label-free CIFAR-10N and MIDOG 2025 caches. Version 1 remains available separately for the original clean-label reproduction and its frozen caches. The new version was authenticated, downloaded by pinned version, restored by manifest digest, and used to regenerate the public aggregate with identical results. [Private version 2](https://www.kaggle.com/datasets/pruthvirajpanduga/riva-cert-development-replay/versions/2)

```bash
riva_cps_dir="checkpoints/recovered_cps_v2"
mkdir -p "$riva_cps_dir"
kaggle datasets download 'pruthvirajpanduga/riva-cert-development-replay/2' \
  --path "$riva_cps_dir" --quiet
python scripts/restore_development_backup.py \
  "$riva_cps_dir/riva-cert-development-replay.zip" "$riva_cps_dir/restored" \
  --manifest-sha256 b848227ae6dc6ef83fe2b32c6d3f9da7900ae10de2d7c6a86b1f012bd12c86d9
OPENBLAS_NUM_THREADS=1 python scripts/summarize_cps.py \
  "$riva_cps_dir/restored/runs/cps_development_2026_12_09" \
  --artifacts "$riva_cps_dir/restored/artifacts" --output "$riva_cps_dir/reverified.json"
```

The regenerated JSON records the restored path in its `run_root` field. All other fields matched the committed aggregate. The new archive excludes restricted oracle tables, source images, and pretrained encoder weights. Retraining and conditional resampling require regenerating the appropriate authorized observations from the original releases. [Source checks](DATASET_REGISTRY.md) · [Verified aggregate](evidence/cps_development_2026_12_09.json)

On 10 December 2026, the Windows checkout restored all 53 version 2 files and
regenerated the committed aggregate. Run-relative source keys now use forward
slashes on both platforms. All fields and hashes matched apart from the local
run directory.

From a Windows checkout, place the authorized version 2 ZIP in the ignored
checkpoint directory or download it with an authenticated Kaggle CLI. Verify
the manifest before using the contents.

```powershell
$cpsBackup = 'checkpoints/recovered_cps_v2'
New-Item -ItemType Directory -Force $cpsBackup | Out-Null
kaggle datasets download 'pruthvirajpanduga/riva-cert-development-replay/2' --path $cpsBackup --quiet
.\.venv\Scripts\python.exe scripts/restore_development_backup.py `
  "$cpsBackup/riva-cert-development-replay.zip" "$cpsBackup/restored" `
  --manifest-sha256 b848227ae6dc6ef83fe2b32c6d3f9da7900ae10de2d7c6a86b1f012bd12c86d9
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe scripts/summarize_cps.py `
  "$cpsBackup/restored/runs/cps_development_2026_12_09" `
  --artifacts "$cpsBackup/restored/artifacts" --output "$cpsBackup/reverified.json"
```

## Clean-label reproduction bundle · version 1

Kaggle version 1 is ready and marked private under the authenticated project owner's account. It contains the 25 raw development replays, their fitted heads, benchmark outputs and logs, label-free split manifests, and both frozen-feature caches. The 117 files trace to run source `d941369` and its published evidence at `25d21ed`. Source archives, pretrained checkpoints and restricted oracle-label tables are regenerated from the original releases. The backup is for private noncommercial research under the original source terms. [Kaggle version 1](https://www.kaggle.com/datasets/pruthvirajpanduga/riva-cert-development-replay/versions/1)

A signed-in download of the pinned version was restored into a new directory. All 117 files matched the original manifest's byte counts and SHA-256 digests. The role verifier passed on the restored manifests and all 25 replays. Kaggle expands the upload tarball into a versioned file tree. Download the whole version ZIP and validate its internal manifest.

The Windows release checkout independently restored the pinned bulk ZIP on
10 December 2026. The role verifier passed for 20 OfficeHome replays and
five CAMELYON17 replays.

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

### OfficeHome workbench label recovery

The pinned version 1 archive provides the trained Art-fold head, its label-free
split, and its feature chunks. The workbench also requires reference labels for
the pool and fit roles of that fold. The metadata-only recovery command reads
bounded HTTP ranges from the official OfficeHome ZIP directory. It checks the
published archive length and matches archive paths to sample hashes and domains
in the pinned fold. It writes labels for those two roles only. The Windows run
matched all 11,255 records and read 2,120,868 directory bytes. The full archive
SHA-256 remains the check for a full remote source download. [Author data source](https://www.hemanthdv.org/officeHomeDataset.html)

```powershell
.\.venv\Scripts\python.exe scripts/restore_officehome_replay_labels.py `
  checkpoints/recovered_replay_v1/restored checkpoints/officehome_catalog
```

The command requires `requests`, pandas, and a Parquet engine. Keep the output
under an ignored path. Assemble the workspace with the verified
`artifacts/data_manifests/exploratory` and `artifacts/officehome_resnet50`
directories, the restored `officehome/low` run directory at
`runs/recovery_officehome/low`, and the generated table at
`artifacts/data_manifests/restricted/officehome_labels.parquet`. On Windows,
directory junctions can keep the verified snapshot separate. Pass the resulting
directory to `riva_cert.prototype --workspace`. The local Windows replay
passed all three Chromium tests using this setup.
