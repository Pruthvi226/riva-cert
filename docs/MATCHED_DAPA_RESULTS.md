# Matched DAPA comparator

The original DAPA implementation ranks candidates by clipped additive value per cost. Its default coefficients are 0.40 deployment need, 0.40 model uncertainty, and 0.20 fidelity reliability. Candidate uncertainty is one minus the maximum predicted class probability. The historical records used fidelity costs of 1, 3 and 10, distinct underlying domain priorities and a different experimental representation. Their execution revision is unavailable. [Historical planner recovery](DAPA_SOURCE_RECOVERY.md)

The matched adaptation keeps the additive score and the original uncertainty. Domain need is the paid-label coverage deficit relative to the most-covered available group. This proxy uses the same observed labels and domain identifiers available to other policies. For the clean OfficeHome channel the fidelity term is constant. In the noisy training-vote arm it uses the historical 0.80 value for the available first vote. Each candidate has the same price and eligibility as in the matched training-only comparators. All methods use the same initial evidence, shortlist rule, features, head family, evaluation grouping and total annotation budget. This is a transparent matched adapter. The old run and historical figures remain preserved under their own protocol. [Implementation](../scripts/benchmark_information_risk.py)

| Cohort | DAPA final worst Brier | RIVA final worst Brier | DAPA normalized Brier area | RIVA normalized Brier area |
|---|---:|---:|---:|---:|
| OfficeHome | 0.016179 | 0.015633 | 0.016380 | 0.016151 |
| CAMELYON17-WILDS | 0.441845 | 0.424273 | 0.440540 | 0.439512 |
| CIFAR-10N | 0.110701 | 0.107941 | 0.118369 | 0.115164 |
| MIDOG 2025 | 0.205386 | 0.203028 | 0.204329 | 0.201898 |

The mean effects favor local RIVA on these four development comparisons, but the individual paired trajectory differences vary in sign. CIFAR-10N has one domain, so the matched need term is constant. The comparison there isolates the fixed-cost uncertainty variant. The artifact includes per-seed, per-domain, balanced accuracy, macro-F1 and total computation. [Results](evidence/information_risk_adaptive.json)
