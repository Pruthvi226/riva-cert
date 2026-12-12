# Collective dominance under precision drift

For each fixed action `X`, let `I_X=[L_X,U_X]` be its exact covariance interval. For contrasts `D_d=W_d−W_e`, the exact robust collective margin is

```text
m(X)=min_{C∈I_X} max_d tr(D_d C)
    =max_{w∈Δ} min_{C∈I_X} tr((Σ_d w_d D_d) C).
```

The maximum over a simplex equals the largest component. The simplex and covariance interval are both compact, convex and nonempty, and the trace is bilinear. Sion's theorem applies. The inner support uses the negative eigenvalues in the preceding derivation. A finite inventory passes exactly when `min_X m(X)≥0`. The maximizing mixture can vary with the action. Selecting a vertex recovers the pairwise check. A single common mixture imposes an extra quantifier restriction. [Sion](https://doi.org/10.2140/pjm.1958.8.171) · [Exact support](EXACT_MATRIX_INTERVAL_SUPPORT.md)

For strict improvement over pairwise drift, use `M₀=I₂`, `X=0`, `ε=1/2` and `D_±=I/10±diag(1,−1)`. Each vertex has negative worst margin. The equally weighted mixture has margin `2/15`, which is optimal by evaluating both contrasts at `L=(2/3)I`. For strict improvement over a global mixture, instead use `D_±=−I/10±diag(1,−1)`, `ε=1/10`, and exactly two actions `diag(4,0)` and `diag(0,4)`. One vertex has a strictly positive exact lower margin for each action, with opposite vertices used. Their nominal covariances average to a scalar identity, on which all mixtures have negative margin. No common weights can pass all actions. All four contrasts are realizable as differences of PSD target matrices by adding a shared positive identity target.

An inexpensive bound uses the nominal best domain for each action, subtracting a certified covariance drift penalty for that domain. For `g_R=min_X max_d tr(D_d C_X)` the more conservative scalar bound uses `max_d ||M₀⁻¹/²D_dM₀⁻¹/²||_*`. The numerical collective reference computes a simplex cutting-plane bracket. It does not certify floating-point eigenvalues. [Finite lifetime](CERTIFICATE_LIFETIME_THEOREM.md)
