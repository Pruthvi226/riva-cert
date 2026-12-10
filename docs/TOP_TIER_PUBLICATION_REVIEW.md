# Internal publication review

**Recommendation: decline in its current form.** Treat this as a development milestone. The theorem and verifier support a focused technical contribution. Current evidence falls short of a broad ML or optimization submission.

| Criterion | Review |
|---|---|
| Correctness | The exact image argument, both dimension boundaries and the rational construction are inspectable. Rational LP verification is isolated from solver tolerances and upstream floating arithmetic remains outside its guarantee. |
| Novelty | General collective sufficiency transfers exactly from scenario reduction. Two-criterion exactness and a three-criterion rank-one gap transfer from Fair PCA. The uniform posterior boundary, explicit witnesses and fixed-subspace verifier are the best remaining candidates. |
| Depth and scope | The geometry gives a saturation threshold and a sharp three-domain separation below it for every positive definite cap. The completeness and effectiveness of practical subspace searches remain open. |
| Competitive evidence | All synthetic objectives agree and 45 constructed cases demonstrate stronger certificates. There is no end-to-end speed crossover or incremental real-model deletion. |
| Reproducibility | Frozen configuration, proof, code and aggregate evidence are present. Full trained-model reproduction requires the authorized restored development archives. |

For acceptance, the strongest argument is that the residual geometry explains a previously unaccounted-for posterior boundary and yields a verifiable sufficient condition. Against acceptance, close prior art accounts for much of the general rank-relaxation story, the practical gain is absent in measured settings, and the method tests a restricted kind of spectral obstruction. An external review would need to ask whether the fixed subspace test can handle genuinely varied posterior violations and whether it improves over mature nonconvex feasibility or rank-reduction solvers. Needed evidence includes verified counterexamples beyond constructed families, cost-aware end-to-end speed with uncertainty estimates, and broader comparison against Fair-PCA exact or rank-reduction methods. This is an AI-assisted internal assessment. [Priority evidence](SCIENTIFIC_PRIORITY_REVIEW.md) · [Competitive evidence](COMPETITIVE_RESULTS.md)
