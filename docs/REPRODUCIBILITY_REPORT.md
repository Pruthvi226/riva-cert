# Development reproduction · 9 December 2026 UTC

The reproduced experiments use source commit `d9413693605f55bac60dd4094700dcd4bb868688`. The starting Kaggle mount was empty, and the 5 December raw bundles were absent. GitHub had no release or Actions artifact for either research repository. These are fresh executions of the approved development study at the documented 94- and 68-unit budgets. The aggregate evidence includes source and input fingerprints, configuration hashes, all fold–seed or seed endpoints, and raw run checksums. [Aggregate evidence](evidence/development_reproduction_2026_12_09.json) · [Historical and reproduced runs](EXPERIMENT_LEDGER.csv)

## Inputs and isolation

| Input | Verification |
|---|---|
| OfficeHome | Author SHA-256 matched. The archive yielded 15,588 images, 65 classes and four domains. Exact-hash grouping removed 21 cross-domain images in nine groups. The four label-blind folds each excluded their designated domain from acquisition and outcome measurement. |
| CAMELYON17-WILDS | The WILDS-pinned archive matched its publisher SHA-256. The development subset used 3,328 patches, 26 patients and 30 slides from official training hospitals 0, 3 and 4. Patient and slide roles were disjoint. |
| NuCLS | The public anchor CSV matched the recorded hash. It contains 1,358 anchors, 54 fields of view and 20,380 class votes from five patients across five sites. The inventory used identifiers and vote columns. |
| Frozen encoder | ImageNet ResNet-50 V2 with the recorded torchvision transform, float32 features and a checksum-verified checkpoint. Kaggle used two Tesla T4 GPUs with PyTorch 2.11.0+cu130. The classifier fits used single-threaded CPU BLAS. |

The existing summarizers verified the simulated purchase ledgers and recomputed endpoints. An independent check matched every purchased item and CAMELYON17 outcome cohort against the label-free role manifests. It rejected modified copies that tried to substitute an OfficeHome outer-domain item or a CAMELYON17 outcome item as a purchase. The OfficeHome development outcome partitions represented 65 classes in Clipart, Product and Real World, and 64 in Art. Balanced accuracy averages the recalls of classes present in each partition. [Role checks](../scripts/verify_development_roles.py) · [Dataset registry](DATASET_REGISTRY.md)

## Validation

- All 23 existing Python tests passed. In an additional scalar logistic check, the maximum clean-branch logit difference against an independent root solve was `1.89e-12`. A direct latent-class enumeration matched the model's repeat-vote probabilities within `5.55e-17`.
- Both Chromium and API tests passed against a model from the reproduced Art fold. The loaded Brier scores matched the saved model's measurements exactly across three development domains. Three successful test sessions, using entropy and random, each purchased one additional annotation and exported an updated report. The test also exercised budget rejection and idempotent retry. The Python package built from the source snapshot and its installed CLI displayed help.
- The audit simulation at 512 independent synthetic clusters per domain reproduced positive-bound frequencies of 0%, 100% and 100% for the rectangular, paired and combined rules under shared noise. The corresponding switch-scenario frequencies were 39.7%, 0% and 3.3%. All three bounds covered in the simulated runs at that size. These frequencies are specific to the fixed-loss simulation.
- The original public Minor_Project history has two commits on one branch. Its latest tree contains a setup and data-access notebook and a README. The original DAPA planner, prediction logs and matched allocation data are still needed for a direct comparison. [Original checkpoint](https://github.com/Pruthvi226/Minor_Project/tree/b578921c16739618c8ecb183e784c23994b27fd5)

## Outputs

| Evidence | Kaggle run location |
|---|---|
| OfficeHome raw replays, worker logs and paired summary | `runs/reproduction_2026_12_09/officehome/` |
| CAMELYON17 raw replays and patient-macro summary | `runs/reproduction_2026_12_09/camelyon17/` |
| Newton branch outputs and comparison | `runs/reproduction_2026_12_09/newton/` |
| Controlled audit and workbench tests | `runs/reproduction_2026_12_09/` |
| Datasets, manifests, embedding caches and encoder | `datasets/`, `artifacts/` and `checkpoints/` |

The GitHub evidence contains aggregate scores and digests. The raw replays, fitted heads, label-free feature caches and working manifests are in a verified private Kaggle version. Oracle-label tables and source images are recovered from the original releases. See the [private restore check](ARTIFACT_RECOVERY.md) and [reproduction commands](RESUME.md).

The comparison concerns development groups and simulated unit costs. The fixed scoring sets are reused across rounds. The CAMELYON17 outcome groups contain only two patients per hospital, and the NuCLS sites each have one patient. Novelty, unseen-hospital benefit, independent audit validity and journal readiness remain open. [Phase 0 decision](DECISION_LOG.md) · [Outer evaluation lock](PROTOCOL_LOCK.md)
# Final publication replay

The final protocol is in [final_development_replay.json](../configs/final_development_replay.json). On Python 3.13, run the commands below from the repository root after restoring authorized versioned caches. The four source paths identify the pinned private and development-only assets. The earlier label-restoration commands describe the public joins and their fingerprints. [Recovery](ARTIFACT_RECOVERY.md) · [Label joins](FINAL_PREDICTIVE_EXPERIMENTS.md#reproduction)

```powershell
python -m pip install -r requirements.txt
python -m pip install -e ".[test]"
$replay = @('--version-one', 'checkpoints/recovered_replay_v1/restored',
            '--version-two', 'checkpoints/recovered_cps_v2/restored',
            '--officehome', 'checkpoints/officehome_workbench',
            '--sources', 'runs/information_risk_sources')
$jobs = @(@('officehome','core'), @('camelyon17','core'), @('cifar10n','core'),
          @('midog25','core'), @('midog25','paid'), @('camelyon17','paid'),
          @('midog25','price'), @('camelyon17','price'),
          @('midog25','relabeling'), @('cifar10n','relabeling'))
foreach ($j in $jobs) {
  $stem = $j[0] + '-' + $j[1]
  python scripts/benchmark_final_development.py @replay --dataset $j[0] --arm $j[1] --output "runs/publication/$stem.json" --checkpoints "runs/publication/models/$stem"
  if ($LASTEXITCODE) { throw "Failed replay $stem" }
}
python scripts/benchmark_final_mlp.py @replay --output runs/publication/mlp.json --checkpoints runs/publication/models/mlp
python scripts/summarize_final_development.py runs/publication docs/evidence/final_release
python scripts/build_publication_evidence.py
python -m pytest tests -q
```

The published evidence includes GZIP trajectories, standard model hashes and aggregate sources. Runtime and process memory vary with machine, concurrent activity and thread libraries. The raw public report uses anonymized ordinal outcome units and excludes source identifiers and observed responses. The fitted weights stay in the authorized local checkpoint store. The release manifest records SHA-256 digests for code-adjacent deliverables, including the protocol, evidence, paper and slides. [Final manifest](FINAL_RELEASE_MANIFEST.json)

## Response-conditioned refit investigation

Use the verified local development features and the archived fixed-reference raw JSON in `runs/fixed_reference`. The new runner atomically checkpoints diagnostic cases after each opening. It checks the config fingerprints and prespecified seed prefix before resuming. An existing complete checkpoint is reused. Reported peak RSS covers the recorded process, and a resumed process can have a different peak. These diagnostics reused the existing classifier and cached representations. No candidate model qualified for final release, and the run does not export new fitted weights. [Prior run reproduction](FIXED_REFERENCE_COMPETITIVE_RESULTS.md#reproduction)

```powershell
foreach ($dataset in 'camelyon17','midog25','cifar10n','officehome') {
  python scripts/benchmark_refit_approximation.py $dataset "runs/refit_approximation/$dataset.json"
}
foreach ($dataset in 'camelyon17','midog25','cifar10n','officehome') {
  python scripts/benchmark_refit_approximation.py $dataset "runs/refit_margin/$dataset.json" --margin-config configs/refit_margin_diagnostic.json
}
python scripts/summarize_refit_approximation.py
python -m pytest tests -q
```

The released CSVs contain only opening hashes, aggregate probability error, selected-action summaries, costs and timing. Raw candidate diagnostics and verified feature caches remain local. [Fingerprints and gate](evidence/refit_approximation/verdict.json)

## Final software and publication verification

The complete repository test suite passed 88 tests. Existing tests cover role separation, checkpoint recovery, budgets, numerical updates and exact optimization. The final protocol, numerical tables and release hashes are recorded with the published aggregate artifacts. Unit-level sufficient statistics remain local. Start from the authorized development caches to regenerate the matched replay. [Expanded replay commands](EXPANDED_DEVELOPMENT_SUPERVISION.md) · [Experiment archive manifest](FINAL_EXPERIMENT_MANIFEST.json) · [Release manifest](FINAL_RELEASE_MANIFEST.json)

The Overleaf project builds the manuscript and supplement separately. Generate the shared expanded-supervision table with 'python scripts/build_expanded_publication_table.py'. The beginner's guide uses 'paper/research_explained.tex' from within 'paper'. Rebuild the ZIP and artifact hashes using 'python scripts/build_final_release_manifest.py' after the PDFs and original-template PowerPoint are in their final repository paths.
