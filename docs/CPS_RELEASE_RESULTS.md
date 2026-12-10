# Independent RIVA-CPS search holdout

The frozen synthetic holdout used three fresh seeds and six queries per case. The Windows run completed 183 cases and 1,098 queries across widths 24–384, 100–200,000 candidates, and one- and two-thread OpenBLAS configurations. All applicable methods selected the same index as vectorized exhaustive search. The largest objective discrepancy against that scorer was 1.78 × 10⁻¹⁵. Restricted retrieval was evaluated only on its 72 structurally eligible queries. [Frozen configuration](../configs/cps_release_benchmark.json) · [Methods and proof](CPS_RELEASE_METHOD.md) · [Measured table](../paper/tables/cps_release_windows.csv)

## One-thread performance

The table shows median query time excluding a cache setup shared by all methods. The fastest exhaustive comparator is the faster of vectorized and chunked dense search in each row.

| Scenario | Candidates | Width | Fastest exhaustive | Batched bounds | Domain screening | Cache setup |
|---|---:|---:|---:|---:|---:|---:|
| Isotropic | 100,000 | 48 | 71.61 ms | 33.00 ms | 33.96 ms | 259.80 ms |
| Shared direction | 100,000 | 48 | 73.16 ms | 122.95 ms | 43.96 ms | 387.66 ms |
| Shared direction | 200,000 | 48 | 121.14 ms | 191.99 ms | 70.47 ms | 581.08 ms |
| Shared direction | 100,000 | 384 | 147.29 ms | 189.86 ms | 60.35 ms | 2,397.78 ms |
| Restricted | 100,000 | 48 | 35.81 ms | 13.30 ms | 14.20 ms | 197.24 ms |

In the 100,000-candidate, width-48 shared-direction case, domain screening ran 1.66× faster than chunked exhaustive search and 2.10× faster than vectorized dense search. It fully scored a median 1.41% of affordable partners and performed 14.90% of the exhaustive domain residual evaluations. Including shared setup amortized over six queries reduces the 1.66× comparison to 1.27×. At 200,000 candidates the query and amortized comparisons were 1.72× and 1.30×. Restricted retrieval ran in 5.66 ms at 100,000 candidates and width 48, 6.33× faster than chunked search in its restricted setting.

Dense search won at 100 candidates in both primary scenarios for all five widths. On the shared-direction grid the first measured candidate count where domain screening won was 10,000 for widths 24–192 and 1,000 for width 384. On the isotropic grid the batched bound often had the lowest median at larger sizes. At width 96 and 100,000 shared-direction candidates, median domain-screened time changed from 40.76 ms to 38.70 ms between one and two BLAS threads. These are single-host results. Candidate coupling still uses a full scan.

The 100,000-candidate width-96 shared-direction profiles used about 203 MiB of cached arrays and peaked near 361 MiB in each fresh worker, including instance construction. This measurement did not resolve method-level working-set differences. The 100,000-candidate width-384 shared-direction cache alone used about 644 MiB. [Scaling figure](../paper/figures/cps_release_scaling.png) · [Host and memory evidence](evidence/cps_release_windows.json)

The diagnostics figure reports the ratio of the fastest exhaustive comparator to domain screening. Values above one favor domain screening. The reference panel floors differences below 10⁻¹⁶ for display on a logarithmic axis. [Crossover, memory and conditioning figure](../paper/figures/cps_release_diagnostics.png)

## Numerical stress

The direct updated-precision solve exceeded the frozen tolerance on 23 of 48 near-parallel checks, with a maximum absolute discrepancy of 6.39 × 10⁻⁹. All other direct checks met tolerance. A separate diagnostic used the QR factorization of the stacked prior Cholesky factor and the two action rows. With the resulting triangular factor, it computed each domain residual as a squared triangular-solve norm. All 48 near-parallel QR checks agreed with the cached evaluator, with maximum absolute discrepancy 7.55 × 10⁻¹⁵. Estimated updated-precision condition numbers ranged from 6.64 × 10⁹ to 1.64 × 10¹⁰. The frozen direct failures remain in the record. The diagnostic supports an explanation based on numerical sensitivity in the direct reference and does not establish a floating-point certificate. [Direct checks](evidence/cps_release_windows.json) · [QR checks](evidence/cps_release_reference_qr.json)

The run used Python 3.13.7, NumPy 2.5.3 and SciPy 1.18.1 from the existing local scientific environment while the repository-pinned environment was being installed. The source revision in the evidence identifies the upstream baseline. The benchmark script digest identifies the Windows portability edits used to run it. [Reproduction commands](../README.md)

A repeat with the same frozen cases and repository-pinned NumPy 2.1.3 and SciPy 1.16.3 also matched every exhaustive index, with maximum objective discrepancy 1.78 × 10⁻¹⁵. In the width-48, 100,000-candidate shared-direction case, domain screening took 42.41 ms and chunked exhaustive search took 67.78 ms, a 1.60× query speedup and 1.27× after six-query setup amortization. The direct solve exceeded tolerance on 19 of 48 near-parallel checks in this repeat. All 48 agreed with augmented QR within tolerance, with maximum absolute discrepancy 2.89 × 10⁻¹⁵. The repeat used the same host and cases and assesses software-version sensitivity. [Pinned timing table](../paper/tables/cps_release_pinned_windows.csv) · [Pinned host and direct checks](evidence/cps_release_pinned_windows.json) · [Pinned QR checks](evidence/cps_release_pinned_reference_qr.json)

## Predictive scope

The search holdout uses synthetic precision matrices and measures acquisition-objective optimization. The earlier five-seed development studies across CAMELYON17, CIFAR-10N and MIDOG 2025 still show lower mean Brier for simpler policies at 130 units. The MIDOG panel reference may share votes with its replay channel. OfficeHome results through 1,040 units remain separate development evidence. The confirmatory outer evaluation remains locked. [Development results](CPS_DEVELOPMENT_RESULTS.md) · [Outer evaluation lock](PROTOCOL_LOCK.md)

Regenerating the aggregate from the 53 verified version 2 files reproduced all committed metrics and source hashes. The release supplement uses the same six comparisons as the existing conditional bootstrap. It reports differences at 130 units and trapezoidal area over the recorded 48–130-unit grid, divided by the grid span. The signs can differ. Against the CAMELYON17 fixed-reference schedule, exact pairs had 0.02724 higher endpoint worst-domain Brier and 0.00416 lower normalized curve area. Against CIFAR-10N entropy, exact pairs had 0.00954 lower endpoint Brier and 0.00393 higher normalized area. Positive Brier differences favor the comparator. [Six paired contrasts](../paper/tables/cps_release_development_pairs.csv) · [Conditional patient and specimen intervals](evidence/cps_conditional_uncertainty_2026_12_09.json)

The exploratory two-sided sign-flip tests enumerate the 32 sign assignments across the five paired seeds on each fixed outcome set. Under sign symmetry, the minimum possible two-sided p-value is 0.0625. Holm adjustment across the six recorded worst-Brier endpoint comparisons gave adjusted values from 0.75 to 1.00. These values describe sensitivity to the seed pairing under the exchangeability assumption. The existing within-domain cluster bootstrap addresses conditional evaluation uncertainty separately. Neither analysis provides inference across unseen hospitals. No threshold was chosen after observing these data.
