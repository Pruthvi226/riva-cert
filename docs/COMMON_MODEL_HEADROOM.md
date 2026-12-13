# Shared predictive model and headroom

All policies share a regularized binary logistic head, warm-started evidence refits and a threshold selected once per seed from purchased development scoring references. Predictors use 128 principal components fitted only to development pool features, with a common intercept. The optimizer uses the original squared probability-gradient weights. CAMELYON17, CIFAR-10N and OfficeHome use archived or identically encoded ResNet-50 features. MIDOG uses its verified DINOv2 cache. Historical Phikon slide-bag results address a different prediction unit. The present run uses no new pathology foundation weights. [Encoder terms and overlap audit](REPRESENTATION_BENCHMARK.md)

| Development task | Worst-domain balanced accuracy at 64 / 256 / 512 / 1,024 opening first votes | Prior fully supervised diagnostic |
| --- | --- | --- |
| CAMELYON17 archival, simulated | .5778 / .6141 / .6205 / .6846 | .913 with native ResNet-50, compared with .809 with the legacy projection |
| CAMELYON17 expanded, simulated | .5970 / .7052 / .7327 / .7751 | Outcome patients unchanged. Expanded pool and scoring grow together |
| MIDOG25, observed expert votes | .4914 / .4850 / .5000 / .4996 | .514 with DINOv2 PCA128 |
| CIFAR-10N expanded, observed human votes | .9637 / .9693 / .9698 / .9806 | .984 on the earlier, smaller development pool |
| OfficeHome, clean labels, PCA128 | .5682 / .5397 / .5000 / .5000 | .8886 with logistic regression and .9756 with balanced logistic in this cycle |
| OfficeHome, legacy representation control | .4813 / .5000 / .5000 / .5374 | Earlier development diagnostic documented in the archived oracle table |

The opening diagnostics also charge scoring references and any calibration tuples. The supervised diagnostics use substantially more labels, and their difference from the openings combines representation, supervision and fitting effects. CAMELYON17 shows usable headroom. MIDOG's 512-vote opening buys an average of 68.8 recorded positive first responses, yet minority recall is zero. With the currently usable reference panel and representation, data volume alone did not repair cross-domain minority discrimination. CIFAR-10N has little room for an additional .01 area improvement at its observed baseline.

OfficeHome opens with seven positive training votes on average at 512 first votes. Its outcome has only five, one and four rare-class images in Clipart, Product and Real World. On 9,046 development training labels, ordinary and balanced logistic regression obtain minority recall of .9333 and 1.0000. Their worst-domain Brier scores are .0089 and .0445. An ordinary MLP reaches .8935 worst-domain balanced accuracy and .0046 worst-domain Brier, with one recorded convergence warning. These results diagnose rare-class support and threshold sensitivity. Every acquisition policy receives the same PCA128 head and scoring protocol. [The archived oracle grid](evidence/predictive_headroom/oracle_models.csv) · [Per-domain confusion and AUROC/AUPRC](evidence/original_riva_scaling/report.json)
