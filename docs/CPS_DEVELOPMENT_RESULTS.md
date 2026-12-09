# Complementary annotation partner search results

Development and fixed-matrix results, 9 December 2026 UTC. The outer evaluation remains locked. [Design](CPS_DEVELOPMENT_DESIGN.md) · [Aggregate evidence](evidence/cps_development_2026_12_09.json) · [Compiled manuscript](../paper/manuscript.pdf)

## Exact search

The 864-query matrix grid covers both restricted and general partners, dimensions 24, 48 and 96, and 100 to 100,000 heterogeneously priced candidates. The dense, chunked, streamed and batched methods recovered the same objective on the tested queries. Restricted inner-product retrieval also recovered an optimum in its applicable scenario. The exact restriction requires zero direct value in every target domain. The general bound allows direct value and can become weak when candidate gradients are strongly coupled. [Query artifact table](../paper/tables/cps_search.csv)

| Design at width 48, 100,000 candidates | Dense | Search method | Time | Exact scoring fraction |
|---|---:|---|---:|---:|
| Zero direct target value | 20.12 ms | Restricted inner product | 4.53 ms | One pair |
| Direct target value allowed | 22.33 ms | Batched lower bound | 9.28 ms | 0.147% |
| Direct target value allowed | 22.33 ms | Streaming lower bound | 28.91 ms | 1.019% |

Times are query medians aggregated across three seeds with one BLAS thread. Process RSS includes the design cache. Tested exactness does not establish a universal floating-point certificate or a speed guarantee. The analytic bound applies to a fixed positive definite precision, positive semidefinite target weights and two rank-one actions. Inner-product search and Cauchy-based pruning have established precedents. Priority for this particular integration remains unestablished. [Runtime and scored fraction](../paper/figures/cps_search_scaling.pdf) · [Memory profiles](../paper/tables/cps_memory.csv) · [Goal-oriented design](https://arxiv.org/abs/1802.06517) · [Maximum inner-product search](https://arxiv.org/abs/1202.6101)

At 100,000 general candidates, the isolated width-48 profile reached 225.0 MiB process RSS for dense scoring and 204.5 MiB for batched screening, including common design storage. [RSS and recall](../paper/figures/cps_search_validation.pdf)

## Prediction after refitting

| Development dataset at 130 units | Random | Entropy | Fixed references | Greedy information | Exact pair |
|---|---:|---:|---:|---:|---:|
| CAMELYON17, simulated channel | .52160 | .41698 | .41016 | .43921 | .43739 |
| CIFAR-10N, real human votes | .19756 | .20559 | .20136 | .19296 | .19605 |
| MIDOG 2025, real expert votes | .36985 | .36323 | .36772 | .37090 | .37381 |

Each entry is mean worst-domain Brier across five paired development seeds. Dense and screened pair ledgers agreed on all 15 primary replays. Across the three datasets, the allocation-matched myopic pair scored .42206, .19843 and .37197. Omitting nuisance adjustment during planning yielded .45257, .19287 and .37589. The signs vary by dataset. CAMELYON17 and MIDOG 2025 outcomes are grouped by patient and TIFF specimen respectively. MIDOG 2025 replays atypical versus normal classification at supplied locations, and its panel includes the first expert's vote. [Learning curves](../paper/figures/cps_learning_curves.pdf) · [Paired effects](../paper/figures/cps_paired_effects.pdf) · [Per-domain outcomes](../paper/tables/cps_replay_by_domain.csv)

The mean integrated worst-domain Brier over 48–130 units for exact pairs was .4579, .2258 and .3750 across the three datasets. The corresponding best simpler policies reached .4469 with entropy, .2105 with greedy information, and .3692 with entropy. [Per-seed curve area](../paper/tables/cps_learning_curve_area.csv) · [Domain outcomes and reference spending](../paper/figures/cps_domains_and_spend.pdf)

At 130 units, mean pair-minus-entropy Brier was +.02041 on CAMELYON17, −.00954 on CIFAR-10N and +.01058 on MIDOG 2025. Conditional within-domain bootstrap intervals were [.00460, .06665], [−.01515, −.00332] and [−.00414, .02416], respectively. These intervals resample evaluation units jointly across fitted methods and seeds. They cover neither training-sample variability nor new domains, and the CAMELYON17 result has only two outcome patients per hospital. No multiplicity-adjusted test or clinical claim follows. [Bootstrap evidence](evidence/cps_conditional_uncertainty_2026_12_09.json) · [Information gain and Brier changes](../paper/figures/cps_surrogate_and_brier.pdf)

The 12 larger-budget OfficeHome fold–seed controls cover 130, 260, 520 and 1,040 units. At 1,040 units, the frozen-head BADGE adaptation reached 31.05% mean worst-domain balanced accuracy, random reached 30.22%, and full-pool entropy reached 27.42%. These clean-label controls compare batch policies under the recorded frozen representation. [Per-fold artifact table](../paper/tables/officehome_larger_budgets.csv)

## Internal review decisions

| Milestone | Decision | Rationale |
|---|---|---|
| Restricted theorem and reference | Retain | Direct solves, heterogeneous budgets, ties, positive and negative interaction, and a near-collinear control support the stated rank-one scope. |
| General streaming rule | Retain as a negative runtime control | The rule can skip scores and still lose to optimized dense evaluation. |
| Batched general rule | Retain as the computational prototype | It reduced query time while preserving the tested objective. It still scans candidates and depends on bound tightness and cache size. |
| Pair replay | Report mixed and negative results | Every dataset had a better simpler method at 130 units. Allocation-matched and nuisance ablations changed conclusions across datasets. |
| Real rater provenance | Retain the two qualified replay studies | CIFAR-10N uses original benchmark references. MIDOG 2025 uses a dependent panel rather than an independent expert reference. |
| Outer evaluation | Stay locked | No final predictive method is selected. The preregistration is draft and supervisor authorization is pending. |

The review is an internal artifact and methods check. The pilot does not complete rank-`k` or multi-action optimization, broad backbone sensitivity, canonical BAIT or EPIG comparisons, or external data validation. The original DAPA coefficients and matched logs remain unavailable. [Protocol lock](PROTOCOL_LOCK.md) · [Original source](https://github.com/Pruthvi226/Minor_Project)
