# Prior-art reductions for collective screening

## Sequential refits and matrix uncertainty

The new objective remains type-(iv) sufficiency over feasible decisions indexed by a current precision and an action. Appending the current covariance to the decision embedding does not create a new sufficiency predicate. For fixed precision and a proposed violation level `z`, the posterior optimization becomes linear inequalities `a_d+tr(L_dQ)≥z` over a spectral domain `0≤Q≤I`, `rank(Q)≤k`. Li and Xie's LSOP and partial convexification contain this formulation, with convexified `tr Q≤k`. Their general rank bounds and pricing algorithm cover the relaxation principle. The posterior analysis concerns the special affine intercept and residual rank structure. [Li and Xie, formulation and applications](https://doi.org/10.1007/s10107-025-02316-y)

The covariance interval identity uses inverse antitonicity twice. The trace support uses the positive/negative spectral projectors under congruence. The pairwise radius adds the trace-norm ideal property, and the collective support interchanges a linear payoff over two compact convex sets by minimax. These are compositional consequences. Exact perturbation support at a fixed action differs from the outer relative covariance relaxation because the latter also scales the candidate update. [Interval derivation](POSTERIOR_PERTURBATION_THEOREM.md) · [Watrous](https://johnwatrous.com/wp-content/uploads/TQI.pdf) · [Sion](https://doi.org/10.2140/pjm.1958.8.171)

Holding old LP multipliers fixed gives the standard validated lower bound over an input box. Jansson's residual bounds establish this framework for inexact data. The part specific to this project is that current Cholesky normalization preserves the spectral obstruction encoded by the same signed objectives while target contrasts and inventory change. Unlike equality of active constraints, the method rechecks margin positivity and keeps undecided targets active. [Jansson](https://doi.org/10.1137/S1052623402416839) · [Posterior replay proof](CERTIFICATE_LIFETIME_THEOREM.md)

## Multi-criteria dimensionality reduction

Write the posterior target advantages as `f_d(Q)=a_d+tr(L_dQ)`, where `P=K^{1/2}QK^{1/2}`, `a_d=tr(H_e−H_d)` and `L_d=K^{1/2}(H_d−H_e)K^{1/2}`. For integer `k≥1`, every rank-at-most-`k` contraction `Q` is the leading block of a rank-`k` projector `Z` in dimension `p+k`. For a nonzero eigenpair `(λ_i,u_i)` use the unit vector `(√λ_i u_i,√(1−λ_i)e_i)`. Fill the remaining projector dimensions using unused slack coordinates. Conversely the leading block of such a projector is a contraction of rank at most `k`.

Represent the affine `f_d` by the linear projector coefficient `diag(L_d,0)+(a_d/k)I` since `tr Z=k`. The relaxed image agrees under the lift: extend each contraction of trace at most `k` by a slack block with trace `k−tr Q`, eigenvalues in `[0,1]`, and zero cross blocks. A common shift of all lifted coefficient matrices makes them PSD, if required, and adds the same constant to each score. Thus the two-criterion theorem from Tantipongpipat et al. implies posterior two-domain value exactness. The direct Pareto-face proof also gives pointwise recovery on the undominated boundary. [Tantipongpipat et al., Theorems 1.2–1.4](https://arxiv.org/pdf/1902.11281)

The three-criterion rank-one gap transfers from their Lemma 6.2. Zero-pad the three PSD matrices `B_d` from that example to dimension 3 and take `β=1/2`, `τ=8/5`, and `L_d=B_d+[(βτ−tr B_d)/(3−β)]I`. Let `H_e−H_d=−L_d/β`, choosing `H_e` as a large common scalar identity so all domains are positive definite. On a trace-one `Q`, the posterior advantages equal `tr(B_dQ)−τ`. At zero they equal `(tr B_d−3τ)/(3−β)<0`, since all three traces are 3. Every rank-at-most-one contraction lies on a segment between zero and a rank-one projector. The exact rank-one Fair-PCA value `26/17` remains the same after zero-padding because `B_d≥0`. It lies below `τ`, so every rank-feasible `Q` has some negative advantage. The published relaxed witness reaches `7/4>τ` and remains feasible after padding. Therefore three-domain rank-one separation follows from the 2019 result. The rational residual-based example in this project supplies a separate certificate and an exact normalized margin. [Tantipongpipat et al., §6.2 and Lemma 6.2](https://arxiv.org/pdf/1902.11281)

## Problem-driven scenario reduction

The existing embedding below transfers the collective predicate verbatim. For each feasible `x(P)`, there must exist at least one `c_d` for which `c_dᵀx(P)≥c_eᵀx(P)`. This is type (iv). The posterior-specific analysis starts with the set of admissible matrices and determines when the fixed-mixture check is exact. [Fairbrother et al., Definition 2.3.1 and Theorem 2.3.2](https://arxiv.org/pdf/2410.08863)

Fairbrother, Goerigk, and Khosravi define sufficiency type (iii) in Definition 2.3.1. Each discarded scenario must be dominated by a single retained scenario for every feasible decision. Their Theorem 2.3.2 establishes pointwise equality of the reduced and full worst-case objectives. This is an exact match to the logical screening predicate used here, including preservation of all minimizers. [Primary paper](https://arxiv.org/pdf/2410.08863)

The equivalence can be written inside the paper's nonnegative decision and scenario convention. Let `v=vec(P)`, `h_d=−vec(H_d)`, and choose a shared constant `C≥max_d(||h_d||₁−r_d,0)`. Because `0≼P≺I`, every entry of `v` is in [−1,1]. Define

```text
x(P) = (1, 1+v, 1−v)
c_d = (r_d+C−||h_d||₁, (h_d)_+, (h_d)_−)
c_dᵀx(P) = C + R_d(P)
```

Here `(h_d)_−` is the nonnegative negative part. This applies to the affordable finite pool or the rank-limited norm ball because the feasible set can be chosen accordingly. Budget-dependent feasibility and pointwise preservation therefore do not establish priority. Their type (iv) also allows different retained dominating scenarios for different feasible decisions. Their §2.5 discussion relates sufficient sets to convex combinations. The fixed-mixture idea here shares that prior principle. The covariance-specific contribution is the tractable evaluation of the type-(iii) condition over a structured norm ball.

For a rank-one factor `v`, the worst decrement difference is also a classical quadratic quotient. For `B>0`, radiating to the boundary in a direction with positive numerator yields the maximum of `vᵀA(S_aᵀS_a−S_eᵀS_e)Av / [vᵀ(A+B⁻²I)v]`; take the positive part to include the zero action. The resulting generalized eigenvalue is exactly the rank-one formula. This is a simpler special case of the established quadratically constrained fractional optimization family. The rank-`k` construction specializes inverse monotonicity and the Ky Fan principle to this particular posterior update. [Beck, Ben-Tal and Teboulle](https://doi.org/10.1137/040616851) · [Fan](https://pmc.ncbi.nlm.nih.gov/articles/PMC1063464/)
