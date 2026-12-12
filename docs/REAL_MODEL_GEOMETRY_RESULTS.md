# Real development model geometry

The replay diagnostic refitted **30 binary classifier/channel heads** from verified archived purchases. It uses five development seeds and purchase budgets 48 and 68 for CAMELYON17-WILDS, CIFAR-10N and MIDOG 2025. Development pool features and disjoint scoring features define the fixed information problems. Vote and reference values are taken only from purchases already recorded at each budget. CAMELYON17 uses its recorded simulated votes, CIFAR-10N uses released first votes, and the MIDOG panel reference can depend on the first expert vote. No outcome labels were opened by this diagnostic. Ten refits had exhausted the eligible calibration set, yielding no partner queries. The remaining geometries generated 240 queries with 6–12 partners each.

| Geometry | Queries | Joint matches | Dense median (ms) | Independent median (ms) | Joint median (ms) |
|---|---:|---:|---:|---:|---:|
| CAMELYON17-WILDS | 60 | 60 | 0.2794 | 0.7119 | 0.8882 |
| CIFAR-10N | 60 | 60 | 0.1365 | 0.2687 | 0.2719 |
| MIDOG 2025 | 120 | 120 | 0.4016 | 0.6869 | 0.6908 |
| OfficeHome | 96 | 96 | 14.58 | 1.56 | 1.43 |

For the first three rows, timings are medians of the per-head query medians. The CIFAR acquisition protocol produces one domain, so its screening comparison is an overhead control. The MIDOG cases include joint elimination from four retained domains to two and from two to one. Dense still wins on these small calibration pools. The OfficeHome row refits the fixed binary head from 94 clean purchases and uses 8,920 partners with simulated costs. Both envelopes retain one domain there. Its timing difference has no demonstrated pruning advantage attributable to the joint rule. All 336 real-geometry selections matched exhaustive search.

This compares optimizers on the same fixed designs. It gives no new predictive comparison. Optimizers selecting the same actions under the same refits and budget have the same acquisition trajectory. The study does not measure whether a larger search enabled by a compute limit improves predictive risk. [Channel refit evidence](evidence/cps_joint_real.json) · [OfficeHome geometry](evidence/cps_joint_officehome.json)
