# Competitive experiments and negative results

## Support-compression replication

The protocol at commit `7115933` reruns the original failed low-target-rank case using its three seeds, three pool sizes and eight rounds. The independent common-component case uses three new seeds and adds a full-rank shared contribution outside the contrast support. All study paths used one thread. [Frozen configuration](../configs/cps_final_validation.json) · [Support evidence](evidence/cps_final_support.json)

| Case, 72 rounds each | Finite deletions | Uncompressed | Joint spectral | Fixed mixtures | Target support | Contrast support |
|---|---:|---:|---:|---:|---:|---:|
| Original low-target-rank failure | 216 | 0 | 0 | 0 | 216 | 216 |
| Independent common-component case | 216 | 0 | 0 | 0 | 0 | 216 |

All 144 rounds preserved the tested objective vectors and optimal ties to the frozen tolerance. In the original case at 32,768 nominal candidates, median total across eight rounds including whitening and candidate preparation was 222.20 ms for chunked exhaustive scoring, 394.96 ms for checked target support and 384.02 ms for checked contrast support. In the common-component case it was 216.98 ms for chunked exhaustive scoring and 378.55 ms for checked contrast support. The added support-verification cost exceeded the measured scoring savings. The harness process peak was 108,184 KiB. [Support and runtime figure](evidence/cps_final_validation.svg)

## Archived batch geometries

The frozen rank-one candidate catalogs used at most 20 genuine, distinct actions from restored development states. Channel geometries used available vote and reference factors when both were present. OfficeHome used clean actions. Thus the experiment covers constrained shortlists, not the full combinatorial inventory. The exact methods matched enumeration on optima and tested ties in all 12 comparisons. Over all enumerated subsets, screened objective error was at most `6.94×10⁻¹⁸`. The inventory stage did not remove an additional domain after the joint spectral stage in any of the 12 cases. [Batch evidence](evidence/cps_final_batches.json)

Batch size 8. Times are milliseconds after shared setup. Screening costs are included in both screened columns. The branch count includes internal nodes and its separate greedy initialization is reflected in time.

| Geometry | Affordable subsets | Branch nodes | Branch leaves scored | Exhaustive | Unscreened branch | Joint + inventory exhaustive | Joint + inventory branch |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAMELYON17-WILDS | 125,970 | 137 | 2 | 1,489.28 | 4.78 | 1,407.78 | 26.59 |
| CIFAR-10N | 125,970 | 966 | 30 | 1,168.10 | 11.62 | 1,249.37 | 12.41 |
| MIDOG 2025 | 1,245 | 3,079 | 88 | 367.21 | 23.80 | 478.62 | 140.85 |
| OfficeHome | 125,970 | 12,999 | 2,264 | 1,503.68 | 274.88 | 1,516.74 | 330.70 |

Unscreened tangent branch-and-bound was the fastest exact measured path on each size-eight case. The screening hierarchy did not beat it. At sizes two and four the preferable exact method depends on workload, with vectorized enumeration winning several smaller cases. Timing differences between identical masks reflect run-order and hardware variability. The artifact reports greedy and beam solutions alongside the exact references and setup, candidate count, and runtime for all tested batch sizes. Batch process peak was 596,824 KiB including loaded data and every method. The experiment provides no measurement against a full external mixed-integer convex solver.

On the previously unresolved MIDOG inventory, one retaining domain covers all 12 eligible partners and the no-partner action. Exact rational checking gives a positive dominance margin `0.0038780837424182337`. Direct vectorized scoring took `0.4465 ms`; obtaining and rationally validating the coverage proof took `585.9854 ms`. The continuous positive witness from the earlier study remains feasible. This confirms an inventory-specific mathematical distinction and shows why certification is poor as a speed path for this small catalog. [Earlier continuous witness](evidence/cps_persist_midog_witness.json)
