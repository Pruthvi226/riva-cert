# Batch acquisition and screening costs

For a feasible batch of distinct rank-one items, let `U_S` collect their whitened factors. The shared precomputation stores `G=UᵀU` and `B_d=UᵀH_dU`. Score each batch with

```text
r_d(S) = tr(H_d) − tr((I+G_SS)⁻¹ (B_d)_SS).
```

This is Woodbury and uses a solve of size equal to the local batch length. The continuous benchmark compares all subsets of fixed cardinality within the supplied shortlist and integer spend. An independent branch-and-bound reference starts from a robust greedy incumbent. For an anchor information matrix `A` and covariance `C=A⁻¹`, convexity gives the tangent lower bound

```text
tr(W_d(M+X(S))⁻¹) ≥ tr(W_d C) − tr(C W_d C (M+X(S)−A)).
```

The branch bound subtracts the largest remaining allowable number of nonnegative atom gains in each domain. It separately checks minimum completing cost. Prune only when the resulting upper estimate of possible improvement cannot meet the incumbent within the reporting tolerance. The reference records scored leaves and observed ties. The proof is exact in arithmetic. Implementation tolerances and the matched exhaustive check control numerical comparisons. This is an established tangent technique, with a cheap catalog restriction. [Joshi and Boyd](https://www.web.stanford.edu/~boyd/papers/sensor_selection.html) · [Hendrych et al.](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2024.16)

For the same searched batches, let `s` be the count of evaluated subsets, `q` the mean per-domain scoring cost after a shared Gram solve, and `d−d'` the number of domains removed. A sufficient measured crossover condition is `s q(d−d')>C`, where `C` includes incremental screening and verification. If a search tree also changes, include the difference in node construction and pruning cost. For sequential reuse, charge construction once and each renewal when it occurs. Scores and budgets remain fixed in this comparison. The estimate does not depend on knowing the exhaustive optimum. A condition based on upper and lower time estimates is only useful when those estimates come from a separate workload or calibrated measurements. The study retains exhaustive fallback and does not deploy a learned threshold from the final cases.

The tested hierarchy evaluates original joint spectral screening, then an additional inventory certificate. The exact support verifier is benchmarked separately on structural targets, where its prerequisites are known. The cost evidence determines whether the extra stage is justified. Existing proof replay remains an experimental option. [Verified comparisons](COMPETITIVE_EXPERIMENTS.md)
