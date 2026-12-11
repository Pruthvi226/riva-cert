# Final computational experiments

| Workload | Correct comparator | Proposed or alternative exact route | Interpretation |
|---|---:|---:|---|
| 100,000 shared-direction rank-one candidates, width 48, pinned | Chunked exhaustive 67.78 ms/query | Partial domain scan 42.41 ms/query | 1.60x per query and 1.27x including common setup over six queries |
| Original compressed-support case, 32,768 candidates across eight rounds | Chunked exhaustive 222.20 ms total | Verified contrast support 384.02 ms total | Certificates recover deletions and add time |
| Common-component case, same round scope | Chunked exhaustive 216.98 ms total | Verified contrast support 378.55 ms total | Preserved values and ties, overhead exceeds scoring gains |
| CAMELYON17 size-eight batch, 125,970 feasible subsets | Unscreened tangent branch-and-bound 4.78 ms | Joint and inventory branch 26.59 ms | Strongest exact comparator wins, 137 nodes and two leaves before screening |
| MIDOG size-eight batch, restricted 20-action catalog | Unscreened tangent branch-and-bound 23.80 ms | Joint and inventory branch 140.85 ms | Screening yielded no extra deletion beyond joint stage |
| MIDOG, 36-unit adaptive acquisition | One-step Brier 2,194.4 ms | Two-step Brier 7,368.5 ms | Different mathematical decision rules. The timing does not compare equal-solution optimizers. |

All 1,098 applicable pinned synthetic queries selected the same exhaustive action. The adaptive batch study also preserved optima and tested ties in all 12 cases. The 144 support rounds preserve objective and ties to tolerance, and the sequential study resumed 315 checked proofs in 288 constructed rounds. Peak process memory was 108,184 KiB for support work and 596,824 KiB for the batch study. These are aggregate process peaks, including data and multiple methods. The final logistic replay stores per-process peaks and actual per-round fit and choice times. [Pinned holdout](CPS_RELEASE_RESULTS.md) · [Batch and support evidence](COMPETITIVE_EXPERIMENTS.md) · [Sequential evidence](COMPETITIVE_SEQUENTIAL_RESULTS.md) · [New replay measurements](evidence/final_release/final_development_metrics.csv)

Canonical exact-design solvers such as mixed-integer convex branch-and-bound are reviewed as methodological comparators. This release has no matched end-to-end external solver run for the same discrete minimax inventory. Random and entropy remain reasonable fast predictive controls where they perform similarly. The computational evidence supports workload-specific gains.
