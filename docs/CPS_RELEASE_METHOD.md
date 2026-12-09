# Exact domain screening for complementary annotation partners

The release experiment extends the narrower approved development work. It uses synthetic matrices generated independently of the original pilot and prior implementations' seeds. The configuration freezes widths, counts, computational loading, seeds, tolerances, comparators and failure handling before measuring the holdout. No evaluation labels enter this experiment. [Configuration](../configs/cps_release_benchmark.json)

Let `M = LLᵀ` be a fixed positive definite precision. Define whitened training action `z = L⁻¹u`, normalized calibration action `y = L⁻¹v / sqrt(1 + ||L⁻¹v||²)`, `α = 1 + ||z||²`, and `κ = yᵀz`. For domain factor `T_d`, put `S_d = T_d L⁻ᵀ`, `g_d = S_d z`, and `b_d = S_d y`. A sequential rank-one Woodbury update gives the exact residual

```text
r_d(u,v) = ||S_d||_F² - ||g_d||² / α
           - ||b_d - (κ / α) g_d||² / (1 - κ² / α).
```

The objective is the maximum of these residuals. For any subset of domains, the maximum exact residual over that subset is a lower bound, regardless of domain order. The maximum of this subset bound and the original Cauchy lower bound also remains a lower bound. Starting from a feasible incumbent, the algorithm first applies the original bound and then visits remaining candidates at selected domains in descending training-only residual order. It removes a candidate when an exact domain residual strictly exceeds the incumbent. It evaluates the surviving pairs with the unchanged exact scorer. This proves optimum preservation in exact arithmetic, including nonzero direct calibration value and heterogeneous costs. The ordering affects work only. Candidate ties remain eligible.

One loose-bound case has positively aligned training and partner target projections. The Cauchy worst case permits the opposite sign, allowing a large gain the realized pair cannot attain. An exact residual for the dominant domain detects this case without scoring the remaining domains. For a single domain, a tiny survivor set, or a set whose domain losses are nearly tied, there is little benefit to paying for an extra pass. The implementation falls back to exact scoring for small sets and uses existing stable positive-sum scoring for near-collinear candidates. The real-arithmetic proof does not imply a machine-checked floating-point guarantee.

The per-query work includes a full coupling scan, the cost filter and coarse bounds, partial exact domain evaluations, and exact reranking. Expected savings depend on domain separation, alignment and the remaining set. The release reports incumbent construction, evaluations per domain, total wall time and memory separately. The proof for partial-domain lower bounds extends to arbitrary exact per-domain scores; the optimized implementation and timing claims apply to rank-one partners.

The closest optimization pattern is partial-distance elimination and branch-and-bound. The specific lower bound is an exact residual on a subset of group targets, combined with a rank-one Cauchy bound and a cached incumbent at a fixed precision. We test when this combination helps a grouped variance design. Priority of the combination remains a research question. [Goal-oriented A-optimality](https://arxiv.org/abs/1802.06517) · [Risk-aware GOODE](https://arxiv.org/abs/2609.08023) · [Partial-distance elimination](https://doi.org/10.1155/2013/405680)
