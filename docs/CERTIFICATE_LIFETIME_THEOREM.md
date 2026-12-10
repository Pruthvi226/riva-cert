# Certificate lifetime for posterior refits

## A finite-inventory precision radius

For a fixed finite set `F`, contrast `D=W_a−W_e`, and baseline margin `g=min_{X∈F} tr(DC_X)`, put `T=||M₀⁻¹/²DM₀⁻¹/²||_*`. The matrix `M₀^{1/2}C_X^{1/2}` has operator norm at most one because `C_X≼M₀⁻¹`. The ideal property of the trace norm under left and right multiplication gives `||C_X^{1/2}DC_X^{1/2}||_*≤T`. Thus every eligible action has new advantage at least `(g−εT)/(1−ε²)`. With `T>0` and `g≥0`, `ε≤g/T` within `[0,1)` suffices for weak dominance. Strict inequality ensures strict dominance. A zero margin gives a radius of zero by this bound, although the exact interval may certify more. A negative margin already fails at zero. `T=0` implies `D=0`, giving permanent equality for fixed targets. The inventory need only be a subset of the certified set. [Relative and exact support](POSTERIOR_PERTURBATION_THEOREM.md)

For a finite inventory the exact uniform margin is the minimum of the exact interval supports across actions. It is nonincreasing in `ε` because the intervals are nested. It is continuous at every `ε<1` and hence can be bracketed by bisection with a numerical or certified support oracle. The freeze-and-check experiments use the closed-form theorem and the rank proof, while the spectral oracle is a numerical reference.

## Reusing a rank proof without a new LP

In current Cholesky coordinates let `H_{d,t}=L_t⁻¹W_{d,t}L_t⁻ᵀ` for `M_t=L_tL_tᵀ`. For rank at most `k`, the trace-one residual has largest eigenvalue of multiplicity at least `p−k`, regardless of the update norm. A stored fixed-subspace proof specifies signed linear Rayleigh objectives `c_j` with nonnegative dual weights `λ_j`, trace multipliers `ν_j` and verified positive lower bounds `ℓ_j`. Let `A_t x≤0` denote weak collective violation in packed trace-one coordinates for the current whitened contrasts. For each row, on the original box with trace one,

```text
c_j·x ≥ ℓ_j − λ_jᵀ A₀ x.
```

On the current violation region this gives `c_j·x≥ℓ_j+λ_jᵀ(A_t−A₀)x`, because `λ_j≥0`. If each whitened contrast drifts by at most `ρ_d` in operator norm, strict positivity holds whenever `Σ_d λ_{j,d}ρ_d<ℓ_j` for every row. An equal tolerance therefore has sufficient supremum `min_j ℓ_j/||λ_j||₁` over positive denominators, with zero denominators imposing no restriction. This radius is measured in contrast coordinates. It is unchanged under adding one common whitened target matrix to every domain. Independent target perturbation bounds may become arbitrarily poor under such translations.

For a known refit, one can use exact Gershgorin lower bounds on each contrast change, or combine signed coefficient changes with the stored `λ_j` and verify the current box support directly. The second path can capture cross-domain cancellations. Both paths avoid solving a new LP and remain sound whenever they certify. As all signed rows remain strictly positive, the same Rayleigh subspace argument excludes repeated largest eigenvalues on the violation slice. Keeping the domain when any proof row fails preserves exactness for every candidate and every optimum tie. The rank guarantee also covers rank decreases. Precision, target and factor changes enter through current whitened targets and the rank condition. [Implementation](../src/riva_cert/acquisition/collective_dominance.py) · [Exclusions and numerical scope](PERSISTENT_SCREENING_ALGORITHM.md)

The three-domain example gives strict improvement even when contrast changes do not vanish. Its four signed rows have LP weights `(1/4,1/2,1/4)`, `(1/4,1/4,1/2)`, `(3/4,1/4,0)` and `(3/4,0,1/4)`, each with nominal lower bound `1/100`. Let the three contrasts change by `(A,−A,−A)` for `A=diag(3/256,−3/256,0)`. Separate operator-norm bounds lose `3/256`, enough to exhaust the nominal margin. The signed aggregate is `±A/2` in every row. Its worst box loss is `3/512`, so all four transported bounds remain positive. The proof transport regression checks this case with supplied binary floats. [Regression test](../tests/test_persistent_dominance.py)
