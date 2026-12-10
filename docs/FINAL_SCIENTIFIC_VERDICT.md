# Scientific verdict

## Collective rank-constrained milestone

The strongest contribution is the sharp posterior rank/support boundary. Fixed mixtures are complete when `m≤k+1`. For `m≥k+2` and every positive definite cap, three retained PSD domains are necessary and sufficient for a strict separation to exist. A rationally verified certificate exceeds fixed-mixture screening on constructed problems. Fairbrother et al. already establish collective scenario sufficiency. Tantipongpipat et al. imply two-domain exactness and the existence of a rank-one gap with three domains. The reviewed literature left priority of the uniform posterior result and fixed-subspace verifier unresolved. [Priority review](SCIENTIFIC_PRIORITY_REVIEW.md) · [Attribution audit](ORIGINALITY_AUDIT.md)

All 45 constructed positive runs certified deletion while preserving the whole objective vector. All nine nonredundant controls stayed active. No single-use speed crossover, additional real-model deletion or predictive improvement was established. The internal verdict remains a development-stage research contribution. [Synthetic results](COMPETITIVE_RESULTS.md) · [Real-model results](REAL_GEOMETRY_RESULTS.md) · [Publication review](TOP_TIER_PUBLICATION_REVIEW.md)

All 50 repository tests passed, including the original example, the three-domain rank-one proof case and the anisotropic rank-two extension. Run `python -m pytest tests -q` from the project root to test the repository without collecting vendored inspection dependencies.

## Earlier pairwise-screening verdict

**Category C: meaningful empirical scientific contribution with unresolved algorithmic originality.** The posterior-decrement characterization is proved under its stated assumptions, strictly improves the old certificate for some inputs, and provides a compact way to evaluate an established scenario-dominance predicate. The strongest supported empirical claim is conditional acceleration on correlated synthetic geometries with large enough pools. Real calibration queries still favor dense search.

| Internal review | Finding |
|---|---|
| Mathematical optimization | The two inverse maps and the maximizing projector prove the exact relaxed support and give a witness. Distinguish necessity over the norm ball from sufficiency on the discrete pool. The mixture guarantee uses the convexified set for its converse. |
| Scientific originality | The generic pointwise predicate and its preservation guarantee have an exact published-preprint precedent. The inspected works leave priority of the posterior-specific closed form unresolved. |
| Numerical linear algebra | Compressed and dense eigenvalues agree in the tested witness cases. Strict improvement is demonstrated analytically. Roundoff safeguards and a direct solve audit do not amount to a validated floating-point proof. |
| Experimental machine learning | Exact solvers match on the tested synthetic and real geometries. Costs of certification and shared setup are visible. Synthetic speed gains do not transfer consistently to small real calibration pools. |

These are AI-assisted internal reviews. Confirmatory evaluation and external approval remain governed by the existing protocol. The journal-readiness decision remains open. Retain the conditional algorithm and evidence as a development contribution. Keep predictor superiority and absolute priority out of the release claims. [Priority review](SCIENTIFIC_NOVELTY_REPORT.md) · [Benchmarks](COMPETITIVE_BENCHMARK_RESULTS.md)
