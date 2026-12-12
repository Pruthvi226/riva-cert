# Fixed-reference class costs

At an acquisition opening, set \(\pi_d\) to the group-weighted mean of the current posterior predictive probabilities in domain \(d\). Clip it to \([10^{-8},1-10^{-8}]\) before either reciprocal is taken. This value stays fixed across all candidates and responses at that opening. Let \(p_{jr}\) be the posterior predictive probability for target row \(j\) after response \(r\), \(h_{jr}\) its decision using the shared operating threshold, and \(g_{jd}\) its group weight. The implemented loss is

\[
R_d(p_r,h_r)=\frac12\sum_j g_{jd}
\left[\frac{p_{jr}(1-h_{jr})}{\pi_d}
+\frac{(1-p_{jr})h_{jr}}{1-\pi_d}\right].
\]

For fixed decisions \(h_r=h_0\) on every positive-mass branch, \(R_d\) is affine in \(p_r\). Shared-particle conditioning satisfies \(\sum_r z_rp_{jr}=p_{j0}\), where \(z_r\) is response probability. Therefore \(\sum_r z_r R_d(p_r,h_0)=R_d(p_0,h_0)\), even when clipping was needed, and the same holds after mean aggregation. This proof applies to the frozen expected class-cost loss. Empirical balanced accuracy has a class denominator determined by the realized evaluation labels.

In the previous two-particle counterexample, the particles predict \((.85,.49)\) and \((.99,.16)\), each with probability one half. The observed response reveals the particle. At cutoff .5, the response-dependent ratio has opening loss .18350222 and expected future loss .18595988, so score is −.00245766. With frozen \(\pi=.6225\), the same current loss equals the expected future loss to floating-point precision. No hidden labels are used. [Original counterexample](RIVA_DECISION_DERIVATION.md) · [Regression tests](../tests/test_decision_acquisition.py)

The loss is cost-sensitive Bayesian EER with a shared operating threshold and a model-based, fixed class-cost schedule. Fixed class costs, posterior reweighting and expected loss reduction are established. The experiment tests the effect of fixing the denominators in this specific grouped noisy-vote diagnostic. The posterior rank/support theorem remains RIVA's principal mathematical result. [Bayesian EER prior art](BAYESIAN_EER_PRIOR_ART.md) · [Loss-driven Bayesian active learning](https://arxiv.org/html/2604.11995)
