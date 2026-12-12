# Development supervision and predictive headroom

Oracle probes compared 64 development reference labels with all permitted pool labels. All transformations and training used the pool. The scoring role selected the regularization and a single decision threshold by worst-domain balanced accuracy, with Brier breaking regularization ties. The outcome role retained its fixed development assignments. Preprocessing used the archived 32-dimensional random projection, train-pool-only PCA to 128 dimensions, or native normalized features. The release records the seed, thresholds, regularization, fit times and class counts. [Configuration](../configs/predictive_headroom.json) · [All fit results](evidence/predictive_headroom/oracle_models.csv)

| Development task | Full train labels | 64, legacy BA | Full, legacy BA | 64, PCA128 BA | Full, PCA128 BA | Full, native BA |
|---|---:|---:|---:|---:|---:|---:|
| CAMELYON17, ResNet-50 | 1,792 | .789 | .809 | .825 | .889 | .913 |
| MIDOG 2025, ResNet-50 | 7,161 | .500 | .499 | .500 | .478 | .489 |
| MIDOG 2025, DINOv2 | 7,161 | .500 | .458 | .498 | .514 | .411 |
| CIFAR-10N, ResNet-50 | 4,800 | .865 | .912 | .978 | .983 | .984 |
| OfficeHome, ResNet-50 | 9,046 | .500 | .597 | .500 | .894 | .897 |

Values are worst-domain outcome balanced accuracy for regularized logistic regression. The frozen OfficeHome random opening contained zero Bucket images. A recorded recovery replaced one sampled development label with one Bucket label, using permitted oracle truth. Its 64-label result is therefore a supervised diagnostic conditional on minority coverage. The other three openings contain 2, 14 and 37 positive labels for CAMELYON17, MIDOG and CIFAR-10N respectively. The dominant class in the CIFAR-10N binary target is positive in the outcome role. [Full confusion matrices and probability metrics](evidence/predictive_headroom/oracle_confusion_and_metrics.json)

The same-width and full-width lanes establish separability for CAMELYON17 and CIFAR-10N on the available development sample. The legacy 32-dimensional projection discarded predictive information. CIFAR-10N gained only 0.0050 at PCA128 from moving from 64 to 4,800 clean labels on this binary task, so its active comparison offers limited headroom at the frozen target. OfficeHome has a joint representation and coverage bottleneck. MIDOG's full-supervision results show weak discrimination across several heads, even with an alternative encoder. More labels alone did not resolve it. CAMELYON17 has two outcome patients per hospital, so its estimates are descriptive. All reported outcomes are development results.

## Reproduction

Use the repository experiment environment and the verified archives described in [artifact recovery](ARTIFACT_RECOVERY.md). Write intermediate and restricted artifacts to `runs/predictive_headroom`. The public comparison uses only grouped aggregate metrics.

```powershell
python -m pip install -e ".[experiments,predictive-benchmark]"
foreach ($dataset in 'camelyon17','midog25','cifar10n','officehome') {
  python scripts/benchmark_predictive_headroom.py $dataset "runs/predictive_headroom/oracle-$dataset.json"
}
python scripts/benchmark_predictive_headroom.py midog25 runs/predictive_headroom/oracle-midog25-dino.json --embedding runs/predictive_headroom/midog-dino.npz --encoder dino
python scripts/benchmark_headroom_active.py camelyon17 runs/predictive_headroom/active-camelyon17.json
python scripts/benchmark_headroom_active.py cifar10n runs/predictive_headroom/active-cifar10n.json
python scripts/benchmark_headroom_active.py midog25 runs/predictive_headroom/active-midog25.json --embedding runs/predictive_headroom/midog-dino.npz
python scripts/summarize_predictive_headroom.py
```

The summarizer also expects the slide diagnostic described in the [representation benchmark](REPRESENTATION_BENCHMARK.md).
