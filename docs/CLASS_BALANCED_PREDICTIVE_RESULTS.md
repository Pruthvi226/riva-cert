# Matched predictive results for Balanced RIVA

The 272 trajectories trained a common regularized binary head within each opening. The study used frozen development roles and fixed representations. CAMELYON17 used native 2,048-dimensional ResNet-50 features, MIDOG used the verified DINOv2 PCA128 crop features, and CIFAR-10N used ResNet-50 PCA128. OfficeHome used the verified Art-excluded clean Bucket-versus-rest replay and its existing 32-dimensional features. CAMELYON17 first votes were simulated. MIDOG first votes were recorded reader responses and the benchmark majority supplies the evaluation reference. CIFAR-10N also used recorded responses. OfficeHome used known dataset labels as a clean purchase oracle. [Representation evidence](REPRESENTATION_BENCHMARK.md) · [Source hashes and evaluation unit counts](evidence/balanced_factorial/manifest.json)

| Development cohort | Balanced RIVA area | Highest-area matched control | Balanced RIVA minus control |
|---|---:|---|---:|
| CAMELYON17 | .53789 | EPIG adaptation, .54074 | −.00285 |
| MIDOG 2025 | .44678 | Random, .45276 | −.00599 |
| CIFAR-10N | .96875 | Entropy, .97264 | −.00390 |
| OfficeHome | .54793 | Ordinary mean Fisher / singleton BAIT, .57266 | −.02472 |

For MIDOG, the strongest published-method adaptation by area was singleton BAIT at .44288. The difference of +.00390 fell short of .01 and random scored higher. The leading control in each row is an observed ranking among the executed methods. The paired report includes each comparator and the correction covers all listed contrasts. [Baseline definitions and exclusions](CSW_AL_COMPARISON.md) · [Paired effects](evidence/balanced_factorial/paired_effects.csv)

| Balanced RIVA at 16 votes | Worst BA | Worst Brier | Macro-F1 | Minority recall | Specificity | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| CAMELYON17 | .52617 | .37507 | .48298 | .50933 | .86311 | .81456 |
| MIDOG 2025 | .44258 | .18693 | .37028 | .64368 | .42057 | .21260 |
| CIFAR-10N | .97427 | .05404 | .97365 | .97110 | .97110 | .99818 |
| OfficeHome | .51322 | .01799 | .49138 | .15417 | .95382 | .07347 |

In MIDOG, Balanced RIVA increased mean minority recall by .00301 versus legacy RIVA, while worst-domain BA fell by .01554 and worst Brier increased by .00260. In CIFAR-10N it lowered Brier by .00697 compared with entropy and by .00277 compared with legacy RIVA, while entropy had higher BA area. The Brier comparison with entropy cleared the .005 descriptive development effect threshold at this study's 16-vote endpoint. It does not substitute for the primary BA-area decision. The earlier 36-unit endpoint belongs to its own protocol.

The same laptop CPU ran every arm with one numerical-library thread per process. Native CAMELYON17 posterior scoring was costly enough that Balanced RIVA and legacy RIVA each completed one update per opening under the one-second CPU cap. Entropy and CBAL completed all 16. All methods received the identical post-opening cost cap. Separate equal-annotation, equal-CPU and joint summaries use only actual completed updates. [Learning curves](evidence/balanced_factorial/learning_curves.pdf) · [Complete method and budget table](evidence/balanced_factorial/budget_results.csv) · [Runtime figure](evidence/balanced_factorial/runtime.pdf)
