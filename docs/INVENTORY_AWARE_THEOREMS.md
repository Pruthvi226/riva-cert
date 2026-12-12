# Inventory-aware posterior bounds

Fix current precision `M≻0` and whiten each rank-one item `u_i` by the same precision. A batch `S` adds `Y=Σ_{i∈S}u_i u_iᵀ` in those coordinates. The normalized covariance is `(I+Y)⁻¹`, and the decrement is `P=Y(I+Y)⁻¹`. The model requires additive information conditional on the current observations. For a reference purchased after a vote, the channel model uses the conditional reference Fisher vector and counts the original vote once. This benchmark excludes a new vote and a new reference on the same item within a batch. The algebra assumes the local quadratic information model and does not establish independence across specimens or annotation mechanisms. [Conditional channel model](../src/riva_cert/models/binary_channel.py)

## A budget-conditioned directional cap

Let `G_ij=u_iᵀu_j`, with positive prices `c_i`, batch cardinality limit `k`, and budget `B`. The nonzero spectra of `Y` and the principal matrix `G_SS` agree. An upper bound on `λ_max(Y)` is the smaller of the sum of the largest `k` affordable squared norms and

```text
max over i with c_i ≤ B of
G_ii + sum of the k−1 largest |G_ij| among j ≠ i with c_i+c_j ≤ B.
```

The second expression follows from Gershgorin on `G_SS`, since every actual row's companions satisfy the pairwise price condition. Known incompatible pairs can also be excluded in this expression when their exclusion is verified. The implementation uses the price restriction. For orthogonal unit directions and `k>1` this reduces the radius from `k` to 1. It is a price-filtered adaptation of cumulative coherence. [Tropp](https://authors.library.caltech.edu/records/m0swv-ba672)

## Converting signed posterior dominance to a knapsack bound

If `Y≼L I`, a scalar spectral calculation gives `Y/(1+L)≼P≼Y`. Take symmetric contrast `D=H_a−H_e` and any `α≥0` with `D+α I≽0`. Then

```text
tr(DP) ≤ tr((D+α I)Y) − α tr(Y)/(1+L)
       = Σ_{i∈S} u_iᵀ[D+α L/(1+L) I]u_i.
```

Maximize those additive coefficients over the price and cardinality limits by integer dynamic programming. If this upper bound is at most `tr(D)`, domain `a` dominates `e` on every affordable batch. The empty set in the knapsack relaxation makes the bound valid for fixed-cardinality as well as at-most-cardinality batches. The shift is validated by rational Gershgorin inequalities. With integer budget `B` the knapsack stage takes at most `O(nkB)` states and transitions. The Gram computation is shared across candidate domains. Strict improvement over the isotropic relaxation is possible when all affordable information lives in directions favorable to the contrast. For a two-dimensional example, use retained `diag(2,1)`, target `diag(2.01,0.97)`, inventory `{(2,0),(1/8,0)}`, and cardinality one. The isotropic spectral upper bound is `0.024`, greater than the nominal margin `0.02`. Both real-eligible directional coefficients are negative under the shifted bound, so it certifies the deletion. [Regression](../tests/test_inventory_batches.py)

The code validates numerical proposals using exact arithmetic on the supplied whitened atoms and target matrices. The general batch constructor does not enclose the preceding floating-point whitening. A tighter radius lowers the one-sided contrast penalty. This method complements the isotropic test and makes no dominance claim against convex relaxations that retain all continuous atom weights. [Implementation](../src/riva_cert/acquisition/inventory_batches.py)

## Exact rank-one inventory coverage

For one physical item `u`, set `C=M⁻¹` and `r=tr(DC)`. The contrast has numerator `r+uᵀ(rC−CDC)u` and positive denominator `1+uᵀCu`. This is the Sherman–Morrison identity. It permits exact small-inventory coverage by storing an available retaining domain for each action and checking its numerator sign. A fixed mixture may also be checked against all signed numerators. The MIDOG audit selects potential winners by vectorized scoring, then checks only the paired witnesses in exact arithmetic. Thus it certifies finite dominance independently of the continuous norm-ball violation. [MIDOG benchmark](COMPETITIVE_EXPERIMENTS.md)
