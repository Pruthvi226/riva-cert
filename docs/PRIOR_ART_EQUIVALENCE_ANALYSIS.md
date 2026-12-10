# Exact overlap with problem-driven scenario reduction

Fairbrother, Goerigk, and Khosravi define sufficiency type (iii) in Definition 2.3.1. Each discarded scenario must be dominated by a single retained scenario for every feasible decision. Their Theorem 2.3.2 establishes pointwise equality of the reduced and full worst-case objectives. This is an exact match to the logical screening predicate used here, including preservation of all minimizers. [Primary paper](https://arxiv.org/pdf/2410.08863)

The equivalence can be written inside the paper's nonnegative decision and scenario convention. Let `v=vec(P)`, `h_d=−vec(H_d)`, and choose a shared constant `C≥max_d(||h_d||₁−r_d,0)`. Because `0≼P≺I`, every entry of `v` is in [−1,1]. Define

```text
x(P) = (1, 1+v, 1−v)
c_d = (r_d+C−||h_d||₁, (h_d)_+, (h_d)_−)
c_dᵀx(P) = C + R_d(P)
```

Here `(h_d)_−` is the nonnegative negative part. This applies to the affordable finite pool or the rank-limited norm ball because the feasible set can be chosen accordingly. Budget-dependent feasibility and pointwise preservation therefore do not establish priority. Their type (iv) also allows different retained dominating scenarios for different feasible decisions. Their §2.5 discussion relates sufficient sets to convex combinations. The fixed-mixture idea here shares that prior principle. The covariance-specific contribution is the tractable evaluation of the type-(iii) condition over a structured norm ball.

For a rank-one factor `v`, the worst decrement difference is also a classical quadratic quotient. For `B>0`, radiating to the boundary in a direction with positive numerator yields the maximum of `vᵀA(S_aᵀS_a−S_eᵀS_e)Av / [vᵀ(A+B⁻²I)v]`; take the positive part to include the zero action. The resulting generalized eigenvalue is exactly the rank-one formula. This is a simpler special case of the established quadratically constrained fractional optimization family. The rank-`k` construction specializes inverse monotonicity and the Ky Fan principle to this particular posterior update. [Beck, Ben-Tal and Teboulle](https://doi.org/10.1137/040616851) · [Fan](https://pmc.ncbi.nlm.nih.gov/articles/PMC1063464/)
